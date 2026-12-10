//! `noldor`: NSA CNSA 2.0 + Hybrid Post-Quantum TLS 1.3 Attestation CLI
//! (`X25519MLKEM768` + `TLS_AES_256_GCM_SHA384` + Dual-QuickSilver + MASCOT OLE-GHASH +
//! Hybrid `ML-KEM-1024` Base OT + Dual `ML-DSA-87 + SLH-DSA-SHA2-256f` Receipts).
//!
//! Subcommands:
//! - `verifier`   : Persistent PQ-authenticated Verifier daemon (zero MITM, zero upstream I/O).
//! - `relay`      : Local HTTP/1.1 keep-alive & RFC 6455 WebSocket relay for Claude Code / Codex /
//!                  Antigravity with persistent upstream TLS 1.3 pooling, live SSE/WS streaming,
//!                  PII scrubbing/blocking, anti-Sybil account nullifiers, and Dual-PQ receipts.
//! - `run`        : All-in-one isolated clean-workspace launcher for `claude` / `codex` / `agy`
//!                  with automatic PII guard, local relay, optional ephemeral Verifier, close-time
//!                  audit, and offline receipt + prefix-chain verification.
//! - `verify`     : Offline Dual-PQ receipt & multi-turn prefix-chain verifier.
//! - `self-bench` : Built-in local end-to-end protocol benchmark.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque, btree_map::Entry},
    net::{IpAddr, SocketAddr},
    path::{Component, Path, PathBuf},
    pin::Pin,
    process::Stdio,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    task::{Context as TaskContext, Poll},
    time::{Duration, Instant},
};

#[cfg(unix)]
use std::os::unix::{
    fs::{MetadataExt as _, OpenOptionsExt as _},
    io::AsRawFd as _,
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use tokio::{
    io::{AsyncWrite, AsyncWriteExt as _},
    net::{TcpListener, TcpStream},
    sync::{Notify, Semaphore, mpsc},
    time::{timeout, timeout_at},
};
use tracing::warn;
use zeroize::{Zeroize as _, Zeroizing};

use noldor::{
    agy_proxy::{
        AgyLoopbackProxy, CredentialHeadRecorder, DEFAULT_AGY_UPSTREAM_HOST, DirectRequestValidator,
    },
    http::{
        HttpRequestReadError, SplitRequest, TypedSecretSlice,
        extract_secret_response_headers_raw, extract_typed_oauth_credentials_from_location_bytes,
        extract_typed_oauth_query_credentials_from_target,
        is_body_mirrored_or_low_entropy_masked_header, is_secret_request_header,
        parse_and_split_http_request, read_http_request_body_after_head_with_trailer_hook,
        scan_for_typed_secret_leaks, zstd_decode_bounded,
    },
    http_sidecar::{SidecarState, serve_http_sidecar},
    jwt_nullifier::{TaskNullifierRegistry, registry_sidecar_lock_path},
    policy::{
        ModelPolicy, PolicyPreset, ReasoningEffort, canonical_policy_hash_sha384_hex,
        canonicalize_model_id, host_matches_canonical_model_provider,
        is_codex_ws_warmup_request_bytes,
    },
    pq::{PqDualKeypair, PqDualVerifyingKey},
    protocol::{
        ChainVerificationReport, ConnectionAuditReport, NoldorReceipt, RelayConfig, RelayDaemon,
        ReleasePolicy, SecretScanReport, SelfBenchConfig, SignedReceipt,
        StreamingReceiptChainVerifier, TurnExecutionResult, TurnMeta, TurnTimings,
        VerifiedReceiptData, VerifierConfig, WsIdleAction, base64_decode,
        compute_turn_leaf_from_payload, is_eligible_primary_generation_route,
        is_eligible_primary_ws_generation_route, is_primary_http_inference,
        local_request_has_upgrade, local_request_path, local_request_wants_close, peak_rss_mb,
        run_self_bench, run_verifier_connection,
        scan_pre_send_request_for_own_secrets_with_typed_extra,
        scan_turn_for_secret_leaks_with_typed_extra, verify_receipt_policy_with_turn_opts,
    },
    proxy_protocol::{IpCidr, canonicalize_ip, parse_proxy_v2_header, per_ip_bucket_key},
    sandbox::{
        AgyPromptTooLong, CleanWorkspace, CommandRunOptions, MAX_AGY_PROMPT_ARG_BYTES,
        PROMPT_STDIN_THRESHOLD, PiiAuditReport, PiiGuard, PiiMode, StagedCredentialSecret,
        build_agy_command_with_run_options, build_claude_command_with_run_options,
        build_codex_command_with_run_options, gunzip_bounded, is_zstd_frame_magic,
        validate_cli_model_arg, validate_extra_args,
    },
    summary::{
        AssuranceTier, LOCAL_AUDIT_ARCHIVE_VERSION, LocalAuditArchive, LocalAuditTurnEntry,
        MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES, MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES,
        MAX_SUMMARY_RECEIPT_FILE_BYTES, RevealedTurnsBundle, SignedSummaryReceipt,
        collect_bundle_protected_paths, create_dir_all_private_durable, decrypt_audit_archive,
        dir_is_case_sensitive_for_path, encrypt_audit_archive, generate_audit_key,
        is_valid_repo_commit_or_digest, parse_revealed_turns_bundle_bounded,
        paths_refer_to_same_target, persist_summary_and_audit_bundle_atomic,
        read_bounded_regular_file_nofollow, read_verified_generation_bundle,
        read_verified_summary_receipt, reveal_turns_from_archive, verify_archive_merkle_root,
        verify_private_file_fd_owner_mode_and_acl, verify_revealed_turns,
        write_private_file_atomic,
    },
    tee::{TeeBackend, TeePolicyPin, compute_tee_key_binding_hex, verify_tee_attestation_pin},
    tls13::RawRecord,
    types::WireMetrics,
    ws::{
        WsMessage, WsStreamDecoder, encode_ws_message, is_codex_ws_turn_request,
        is_websocket_upgrade_request, parse_and_split_ws_upgrade,
    },
};

#[cfg(test)]
use noldor::http::read_http_request_with_expect;
#[cfg(test)]
use noldor::sandbox::collect_local_pii_hints_for_staged_profile;
#[cfg(test)]
use noldor::summary::{
    generation_bundle_sibling_paths, generation_manifest_and_lock_paths, standalone_audit_lock_path,
    standalone_audit_tx_path,
};

/// Maximum concurrent Relay daemon connections accepted by `noldor verifier`.
const MAX_CONCURRENT_VERIFIER_CONNS: usize = 64;

/// Maximum concurrent Verifier daemon connections allowed from any single non-loopback peer IP
/// (prevents one unauthenticated host from exhausting all `MAX_CONCURRENT_VERIFIER_CONNS` slots).
const MAX_VERIFIER_CONNS_PER_IP: usize = 8;

/// Maximum concurrent Verifier daemon connections allowed from a single loopback peer IP.
const MAX_VERIFIER_CONNS_PER_LOOPBACK_IP: usize = 32;

/// Maximum concurrent local client connections accepted by `noldor relay` / `noldor run`.
const MAX_CONCURRENT_LOCAL_RELAY_CONNS: usize = 128;

/// Maximum bytes captured from child CLI stdout in `noldor run` (16 MiB).
const MAX_CHILD_STDOUT_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum bytes captured from child CLI stderr in `noldor run` (1 MiB); excess bytes are
/// drained to EOF so the child never deadlocks on a full stderr pipe (`[R9-SC-H1]`).
const MAX_CHILD_STDERR_BYTES: usize = 1024 * 1024;

/// Reserved exclusive output-directory lockfile name shared by `noldor run` and `noldor relay`.
const RUN_LOCK_FILENAME: &str = ".noldor-run.lock";

/// Maximum error samples retained per daemon error category (bounded anti-DoS cap).
const MAX_RECORDED_DAEMON_ERRORS: usize = 64;

/// Maximum retained failed/recent `ConnectionAuditReport` samples kept in memory by long-running
/// `noldor relay` so daemon memory remains strictly O(1) across lifetime connection counts.
const MAX_RETAINED_RELAY_AUDITS: usize = 256;

/// Per-read idle timeout on local HTTP relay sockets so stalled or partial local clients
/// cannot hold concurrency permits indefinitely while active uploads keep making progress.
const LOCAL_RELAY_HTTP_IDLE_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum wall-clock duration allowed to finish receiving an HTTP/1.1 request head once its
/// first byte arrives (`[R13-SC-M4]`), preventing slow 1-byte-at-a-time head trickles from
/// retaining connection permits past the head deadline.
const LOCAL_RELAY_HTTP_HEAD_COMPLETE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum wall-clock duration allowed to finish receiving an HTTP/1.1 request body and any
/// chunked trailers once the request head has completed (`[R15-SC-M5]`), preventing slow
/// 1-byte-at-a-time body/trailer trickles from retaining local relay connection permits
/// indefinitely while leaving ample headroom for large legitimate local requests.
const LOCAL_RELAY_HTTP_BODY_COMPLETE_TIMEOUT: Duration = Duration::from_secs(180);

/// Maximum size (16 KiB) when reading `--nullifier-postgres-url-file`.
const MAX_NULLIFIER_POSTGRES_URL_FILE_BYTES: u64 = 16 * 1024;

/// Write timeout for interim `HTTP/1.1 100 Continue` responses on local HTTP relay sockets.
const LOCAL_RELAY_HTTP_INTERIM_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum size (4 MiB) when inspecting Codex `auth.json` for OAuth vs API-key routing.
const MAX_CODEX_AUTH_JSON_BYTES: usize = 4 * 1024 * 1024;

// ============================================================================
// Graceful SIGINT / SIGTERM handling (no `tokio/signal` feature required)
// ============================================================================

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    #[cfg(unix)]
    unsafe {
        let handler_fn: extern "C" fn(libc::c_int) = handle_shutdown_signal;
        let handler = handler_fn as libc::sighandler_t;
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGHUP, handler);
        libc::signal(libc::SIGQUIT, handler);
    }
}

async fn wait_for_shutdown_signal() {
    while !SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

// ============================================================================
// CLI Definition
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum RunProvider {
    Claude,
    Codex,
    Agy,
}

fn parse_concurrency(value: &str) -> std::result::Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=Semaphore::MAX_PERMITS).contains(n))
        .ok_or_else(|| "expected a positive concurrency limit within semaphore bounds".into())
}

#[derive(clap::Args, Default)]
struct SigningOptions {
    /// Finalize one dual-signed summary per session.
    #[arg(long, conflicts_with = "signed_per_turn")]
    deferred_summary_signing: bool,
    /// Require a dual-signed receipt for each turn, including in summary-only mode.
    #[arg(long)]
    signed_per_turn: bool,
}

impl SigningOptions {
    fn policy(&self, summary_only: bool) -> ReleasePolicy {
        if (summary_only || self.deferred_summary_signing) && !self.signed_per_turn {
            ReleasePolicy::DeferredSession
        } else {
            ReleasePolicy::SignedPerTurn
        }
    }
}

#[derive(clap::Args)]
struct FleetOptions {
    #[arg(long, default_value_t = noldor::protocol::DEFAULT_PREWARM_QS1_COTS)]
    prewarm_qs1_cots: usize,
    #[arg(long, default_value_t = noldor::protocol::DEFAULT_PREWARM_QS2_COTS)]
    prewarm_qs2_cots: usize,
    /// Require a dual-signed receipt before each turn release.
    #[arg(long)]
    signed_per_turn: bool,
    /// Maximum number of active verifier connections.
    #[arg(long, default_value_t = MAX_CONCURRENT_VERIFIER_CONNS, value_parser = parse_concurrency)]
    max_conns: usize,
    /// Maximum connections per client IPv4 address or IPv6 /64
    /// (defaults to 8 for non-loopback / proxied peers and 32 for direct loopback peers).
    #[arg(long, value_parser = parse_concurrency)]
    max_conns_per_ip: Option<usize>,
    #[arg(long, value_parser = parse_concurrency)]
    max_pq_handshake_concurrency: Option<usize>,
    #[arg(long, value_parser = parse_concurrency)]
    max_pq_sign_concurrency: Option<usize>,
    /// Require PROXY protocol v2 from a trusted TCP peer.
    #[arg(long)]
    proxy_protocol: bool,
    #[arg(long, value_name = "CIDR")]
    trusted_proxy_cidr: Vec<String>,
    /// Serve verifier metadata, liveness and readiness on this address.
    #[arg(long)]
    http_listen: Option<SocketAddr>,
    /// Private mode-0600 file containing the raw 32-byte cluster key.
    #[arg(long)]
    nullifier_hmac_key_file: Option<PathBuf>,
    /// Credential-free Postgres connection URL (must not embed a password).
    /// Pass password-bearing URLs via NOLDOR_NULLIFIER_POSTGRES_URL or --nullifier-postgres-url-file.
    #[arg(
        long,
        conflicts_with = "nullifier_db",
        conflicts_with = "nullifier_postgres_url_file"
    )]
    nullifier_postgres_url: Option<String>,
    /// Private mode-0600 file containing the Postgres connection URL (may contain credentials).
    #[arg(
        long,
        conflicts_with = "nullifier_db",
        conflicts_with = "nullifier_postgres_url"
    )]
    nullifier_postgres_url_file: Option<PathBuf>,
    #[arg(long)]
    nullifier_postgres_ca_cert: Option<PathBuf>,
    #[arg(long)]
    allow_insecure_nullifier_postgres_tls: bool,
    #[arg(long, default_value_t = 16, value_parser = parse_concurrency)]
    nullifier_postgres_max_conns: usize,
    /// Per-account task quota shared by all Postgres verifiers in the epoch.
    #[arg(long, default_value_t = 2048, value_parser = parse_concurrency)]
    nullifier_max_account_tasks: usize,
}

#[derive(Parser)]
#[command(
    name = "noldor",
    version,
    about = "Post-Quantum CNSA 2.0 TLS 1.3 attestation relay, verifier, clean-sandbox runner, and receipt checker"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the persistent Post-Quantum Verifier daemon (`ML-DSA-87 + SLH-DSA-SHA2-256f`).
    Verifier {
        #[command(flatten)]
        fleet: FleetOptions,
        /// TCP listen address for Relay daemon connections.
        #[arg(long, default_value = "127.0.0.1:7443")]
        listen: SocketAddr,
        /// Path to persistent Dual-PQ signing keypair JSON (created if missing; unused when `--ephemeral-key` is set).
        #[arg(long, default_value = "verifier.pqkey.json")]
        key_file: PathBuf,
        /// Generate an ephemeral Dual-PQ signing keypair strictly in RAM (never reads or writes `--key-file`).
        #[arg(long, conflicts_with = "key_file")]
        ephemeral_key: bool,
        /// Optional path to write the Verifier's public verifying key JSON (useful with `--ephemeral-key`).
        #[arg(long)]
        pubkey_out: Option<PathBuf>,
        /// Zero-retention RAM mode: wipe every turn body immediately after policy/continuity checks (paired with `NoldorSummaryReceipt`).
        #[arg(long)]
        summary_only: bool,
        /// Omit plaintext `initial_prompt_text` and `final_output_text` from signed `NoldorSummaryReceipt`s (sign SHA-384 hashes only).
        #[arg(long)]
        redact_summary_text: bool,
        /// Allow deterministic output-forcing parameters (`logit_bias`, `responseSchema`/`text.format`, `stop_sequences`, small `max_tokens`) under `--policy-preset`.
        #[arg(long)]
        allow_output_forcing: bool,
        /// Instruct connecting Relay daemons to pre-warm Dual-Ferret RCOTs at startup.
        #[arg(long)]
        prewarm: bool,
        /// Epoch label used to derive the Verifier's keyed anti-Sybil account nullifier key.
        #[arg(long, default_value = "default-epoch-v1")]
        nullifier_epoch: String,
        /// Optional JSON file path for persistent per-task anti-Sybil nullifier uniqueness storage (auto-enables uniqueness enforcement).
        #[arg(long)]
        nullifier_db: Option<PathBuf>,
        /// Reject duplicate `(task_id, account_nullifier_sha384)` attestations and non-monotonic prompt resets.
        #[arg(long)]
        enforce_unique_task_nullifier: bool,
        /// Allow shared Google consumer project `"aicode-consumers"` under `--enforce-unique-task-nullifier` (weakens per-user Sybil uniqueness; default false).
        #[arg(long)]
        allow_shared_google_consumer_project: bool,
        /// Require `commit_before_decrypt=true` on primary HTTP/WS turns when `task_id` is set.
        #[arg(long)]
        require_commit_before_decrypt: bool,
        /// Built-in model + reasoning effort policy preset (e.g. `frontier-high`).
        #[arg(long, value_name = "PRESET")]
        policy_preset: Option<PolicyPreset>,
        /// Allowed canonical model ID(s) (repeatable; comma-separated entries supported).
        #[arg(long = "allow-model", value_name = "MODEL")]
        allow_model: Vec<String>,
        /// Minimum required reasoning effort level (`none|minimal|low|medium|high|xhigh|max|ultra`).
        #[arg(long, value_name = "LEVEL")]
        min_reasoning_effort: Option<ReasoningEffort>,
    },

    /// Run the local HTTP/1.1 & WebSocket Relay for Claude Code / Codex / Antigravity with persistent upstream TLS 1.3 pooling.
    Relay {
        /// Local plain-HTTP listen address (`ANTHROPIC_BASE_URL` / `openai_base_url`).
        #[arg(long, default_value = "127.0.0.1:8443")]
        listen: SocketAddr,
        /// Explicitly allow binding `--listen` on a non-loopback address (DANGEROUS: exposes plain-HTTP relay to the network).
        #[arg(long)]
        allow_non_loopback_listen: bool,
        /// Upstream HTTPS API hostname (dialed directly from user's own IP).
        #[arg(long, default_value = "api.anthropic.com")]
        upstream_host: String,
        /// Upstream HTTPS port (default 443).
        #[arg(long, default_value_t = 443)]
        upstream_port: u16,
        /// Verifier daemon TCP address.
        #[arg(long, default_value = "127.0.0.1:7443")]
        verifier: SocketAddr,
        /// Pinned Verifier Dual-PQ public key JSON (`verifier.pqpub.json`). Required for non-loopback `--verifier` unless `--allow-unpinned-verifier` is set.
        #[arg(long)]
        verifier_pubkey: Option<PathBuf>,
        /// Explicitly allow unpinned TOFU connection to a non-loopback `--verifier` (insecure against MITM).
        #[arg(long)]
        allow_unpinned_verifier: bool,
        /// Output directory for `wire-NNN.receipt.json` and `wire-NNN.meta.json`.
        #[arg(long, default_value = "./receipts")]
        out_dir: PathBuf,
        /// Output filename prefix (default `"wire"` -> `wire-001.receipt.json`).
        #[arg(long, default_value = "wire")]
        prefix: String,
        /// Prove every HTTP request body record inside QS-1 before sending (100% preventive).
        #[arg(long)]
        strict_body_zk: bool,
        /// Prefer `TLS_AES_128_GCM_SHA256` instead of NSA CNSA 2.0 `TLS_AES_256_GCM_SHA384`.
        #[arg(long)]
        prefer_aes128: bool,
        /// Disable persistent upstream TLS 1.3 keep-alive pooling (close & audit after every turn).
        #[arg(long)]
        no_keep_alive: bool,
        /// Optional local request path prefixes to answer 404 locally without hitting upstream.
        #[arg(long = "refuse-path")]
        refuse_paths: Vec<String>,
        /// Pre-transmission PII protection policy (`scrub`, `block`, or `off`; default `scrub`).
        #[arg(long, value_enum, default_value_t = PiiMode::Scrub)]
        pii_mode: PiiMode,
        /// Exact case-insensitive literal that MUST NEVER appear in transmitted payloads (repeatable).
        #[arg(long = "forbid-pii")]
        forbid_pii: Vec<String>,
        /// Optional anti-Sybil task identifier bound into attested receipts and per-task account nullifiers.
        #[arg(long)]
        task_id: Option<String>,
        /// Hold decrypted response plaintext on Verifier until nullifier checks and Dual-PQ signing succeed.
        #[arg(long)]
        commit_before_decrypt: bool,
        /// Zero-retention summary mode: write `conn-NNN.summary.receipt.json` + local `0o600` encrypted `conn-NNN.audit.enc`/`.key` instead of raw per-turn receipts.
        #[arg(long)]
        summary_only: bool,
        #[command(flatten)]
        signing: SigningOptions,
        /// Omit plaintext `initial_prompt_text` and `final_output_text` from `NoldorSummaryReceipt` (hashes only).
        #[arg(long)]
        redact_summary_text: bool,
        /// Optional pinned repository commit SHA or OCI digest (for `pinned-sandbox` assurance tier).
        #[arg(long)]
        repo_commit_sha: Option<String>,
        /// Optional pinned 96-hex SHA-384 hardware TEE measurement (TDX MRTD / SEV-SNP / Nitro PCR0); fails closed if Verifier lacks matching attestation.
        #[arg(long)]
        tee_measurement: Option<String>,
        /// Optional expected hardware TEE backend (`intel-tdx`, `amd-sev-snp`, or `aws-nitro`) paired with `--tee-measurement`.
        #[arg(long, value_enum)]
        tee_backend: Option<TeeBackend>,
    },

    /// Run `claude`, `codex`, or `agy` inside an ephemeral clean sandbox with PII guard, local relay, and full receipt verification.
    Run {
        /// CLI provider to launch (`claude`, `codex`, or `agy`).
        #[arg(long, value_enum)]
        provider: RunProvider,
        /// Prompt text to send to the provider CLI, or - to read standard input.
        #[arg(
            long,
            required_unless_present = "prompt_file",
            conflicts_with = "prompt_file"
        )]
        prompt: Option<String>,
        /// Read the UTF-8 prompt from a file.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Wall-clock limit for the provider CLI in seconds.
        #[arg(long)]
        timeout: Option<u64>,
        /// Output directory for attested receipts, metadata, audits, and verifier public key.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional external Verifier daemon TCP address (if omitted, starts an ephemeral in-process Verifier on `127.0.0.1:0` and pins its pubkey).
        #[arg(long)]
        verifier: Option<SocketAddr>,
        /// Optional pinned Verifier Dual-PQ public key JSON (used with external `--verifier`).
        #[arg(long, requires = "verifier")]
        verifier_pubkey: Option<PathBuf>,
        /// Explicitly allow unpinned TOFU connection to a non-loopback external `--verifier`.
        #[arg(long)]
        allow_unpinned_verifier: bool,
        /// Optional source profile directory (`CLAUDE_CONFIG_DIR` or `CODEX_HOME`) to read credentials from.
        #[arg(long)]
        source_profile: Option<PathBuf>,
        /// Optional model override passed to `claude --model`, `codex -m`, or `agy --model=...`.
        #[arg(long)]
        model: Option<String>,
        /// Reasoning effort level passed to the launched provider CLI (`none|minimal|low|medium|high|xhigh|max|ultra`).
        #[arg(long, value_name = "LEVEL")]
        reasoning_effort: Option<ReasoningEffort>,
        /// Pre-transmission PII protection policy (`scrub`, `block`, or `off`; default `scrub`).
        #[arg(long, value_enum, default_value_t = PiiMode::Scrub)]
        pii_mode: PiiMode,
        /// Exact case-insensitive literal that MUST NEVER appear in transmitted payloads (repeatable).
        #[arg(long = "forbid-pii")]
        forbid_pii: Vec<String>,
        /// Prove every HTTP request body record inside QS-1 before sending (100% preventive).
        #[arg(long)]
        strict_body_zk: bool,
        /// Prefer `TLS_AES_128_GCM_SHA256` instead of NSA CNSA 2.0 `TLS_AES_256_GCM_SHA384`.
        #[arg(long)]
        prefer_aes128: bool,
        /// Extra arguments forwarded verbatim to `claude`, `codex`, or `agy` (repeatable).
        #[arg(long = "extra-arg")]
        extra_args: Vec<String>,
        /// Relax default per-provider CLI tool restrictions (`claude`: omits `--tools ""`, `codex`: omits `-s read-only`, `agy`: omits `--sandbox`); restricted by default for isolation.
        #[arg(long)]
        allow_tools: bool,
        /// Allow dangerous `--extra-arg` overrides (`--mcp-config`, `--add-dir`, `--dangerously-skip-permissions`, etc.).
        #[arg(long)]
        unsafe_extra_args: bool,
        /// Optional anti-Sybil task identifier bound into attested receipts and per-task account nullifiers.
        #[arg(long)]
        task_id: Option<String>,
        /// Hold decrypted response plaintext on Verifier until nullifier checks and Dual-PQ signing succeed.
        #[arg(long)]
        commit_before_decrypt: bool,
        /// Epoch label for the ephemeral in-process Verifier's keyed anti-Sybil account nullifier key.
        #[arg(long, default_value = "default-epoch-v1")]
        nullifier_epoch: String,
        /// Unsupported on `noldor run` (always rejected; pass `--nullifier-db` to a persistent `noldor verifier` daemon instead).
        #[arg(long)]
        nullifier_db: Option<PathBuf>,
        /// Enforce unique `(task_id, account_nullifier_sha384)` on the ephemeral in-process Verifier.
        #[arg(long)]
        enforce_unique_task_nullifier: bool,
        /// Allow shared Google consumer project `"aicode-consumers"` under `--enforce-unique-task-nullifier` on the ephemeral in-process Verifier (default false).
        #[arg(long)]
        allow_shared_google_consumer_project: bool,
        /// Require `commit_before_decrypt=true` on primary HTTP/WS turns when `task_id` is set (ephemeral in-process Verifier).
        #[arg(long)]
        require_commit_before_decrypt: bool,
        /// Built-in model + reasoning effort policy preset (e.g. `frontier-high`), enforced live on ephemeral Verifier and offline on receipts.
        #[arg(long, value_name = "PRESET")]
        policy_preset: Option<PolicyPreset>,
        /// Allowed canonical model ID(s) (repeatable; comma-separated entries supported).
        #[arg(long = "allow-model", value_name = "MODEL")]
        allow_model: Vec<String>,
        /// Minimum required reasoning effort level (`none|minimal|low|medium|high|xhigh|max|ultra`).
        #[arg(long, value_name = "LEVEL")]
        min_reasoning_effort: Option<ReasoningEffort>,
        /// Zero-retention summary mode: write `conn-NNN.summary.receipt.json` + local `0o600` encrypted `conn-NNN.audit.enc`/`.key` instead of raw per-turn receipts.
        #[arg(long)]
        summary_only: bool,
        #[command(flatten)]
        signing: SigningOptions,
        /// Omit plaintext `initial_prompt_text` and `final_output_text` from `NoldorSummaryReceipt` (hashes only).
        #[arg(long)]
        redact_summary_text: bool,
        /// Optional pinned repository commit SHA or OCI digest (for `pinned-sandbox` assurance tier).
        #[arg(long)]
        repo_commit_sha: Option<String>,
        /// Allow deterministic output-forcing parameters under active model policy.
        #[arg(long)]
        allow_output_forcing: bool,
        /// Optional pinned 96-hex SHA-384 hardware TEE measurement; fails closed if external Verifier lacks matching attestation.
        #[arg(long)]
        tee_measurement: Option<String>,
        /// Optional expected hardware TEE backend (`intel-tdx`, `amd-sev-snp`, or `aws-nitro`) paired with `--tee-measurement`.
        #[arg(long, value_enum)]
        tee_backend: Option<TeeBackend>,
    },

    /// Offline verification of a Dual-PQ signed receipt, multi-turn prefix chain, summary receipt, or selective reveal bundle.
    Verify {
        /// Path to a saved `wire-NNN.receipt.json` file.
        #[arg(long, required_unless_present_any = ["chain", "summary_receipt"])]
        receipt: Option<PathBuf>,
        /// Path to a saved `conn-NNN.summary.receipt.json` (`noldor-cnsa2-summary-v1`) file.
        #[arg(long)]
        summary_receipt: Option<PathBuf>,
        /// Optional selective-reveal bundle JSON (`noldor reveal`) verified against `--summary-receipt`'s Merkle root.
        #[arg(long, requires = "summary_receipt")]
        revealed: Option<PathBuf>,
        /// Minimum required assurance tier for `--summary-receipt` (`api-provenance`, `pinned-sandbox`, or `pure-inference`).
        #[arg(long, value_enum, requires = "summary_receipt")]
        require_tier: Option<AssuranceTier>,
        /// Require preventive QS-1 body ZK across every turn (`strict_body_zk_all_turns == Some(true)` and `anti_body_tamper_mode == Some("preventive-zk")`) for `--summary-receipt`.
        #[arg(long, requires = "summary_receipt")]
        require_strict_body_zk: bool,
        /// Optional expected pinned Git commit SHA or OCI digest for `--summary-receipt` (`pinned-sandbox` verification).
        #[arg(long, requires = "summary_receipt")]
        expected_repo_commit_sha: Option<String>,
        /// Optional pinned 96-hex SHA-384 hardware TEE measurement (fails closed if summary receipt lacks matching verified TEE attestation).
        #[arg(long)]
        tee_measurement: Option<String>,
        /// Optional expected hardware TEE backend (`intel-tdx`, `amd-sev-snp`, or `aws-nitro`) paired with `--tee-measurement`.
        #[arg(long, value_enum)]
        tee_backend: Option<TeeBackend>,
        /// Optional nullifier epoch bound into `--tee-measurement` verification (default `"default-epoch-v1"`).
        #[arg(long, default_value = "default-epoch-v1")]
        nullifier_epoch: String,
        /// Pinned Verifier Dual-PQ public key JSON (`verifier.pqpub.json`). Required unless `--allow-unpinned-verifier` is set.
        #[arg(long)]
        verifier_pubkey: Option<PathBuf>,
        /// Explicitly allow insecure unpinned self-signed verification without `--verifier-pubkey`.
        #[arg(long)]
        allow_unpinned_verifier: bool,
        /// Optional chronological sequence of receipt JSON files for multi-turn prefix-chain check.
        #[arg(long, num_args = 1..)]
        chain: Vec<PathBuf>,
        /// Optional path to write the JSON verification summary.
        #[arg(long)]
        summary: Option<PathBuf>,
        /// Optional path to export the verified decoded request body of `--receipt`.
        #[arg(long, requires = "receipt")]
        request_body_out: Option<PathBuf>,
        /// Built-in model + reasoning effort policy preset (e.g. `frontier-high`).
        #[arg(long, value_name = "PRESET")]
        policy_preset: Option<PolicyPreset>,
        /// Allowed canonical model ID(s) (repeatable; comma-separated entries supported).
        #[arg(long = "allow-model", value_name = "MODEL")]
        allow_model: Vec<String>,
        /// Minimum required reasoning effort level (`none|minimal|low|medium|high|xhigh|max|ultra`).
        #[arg(long, value_name = "LEVEL")]
        min_reasoning_effort: Option<ReasoningEffort>,
        /// Allow deterministic output-forcing parameters under active model policy.
        #[arg(long)]
        allow_output_forcing: bool,
    },

    /// Decrypt selected turns from a local `0o600` encrypted audit archive (`audit.enc`) and emit a Merkle-verified reveal bundle.
    Reveal {
        /// Path to the signed `NoldorSummaryReceipt` JSON (`conn-NNN.summary.receipt.json`).
        #[arg(long)]
        summary_receipt: PathBuf,
        /// Path to the local encrypted audit archive (`conn-NNN.audit.enc`).
        #[arg(long)]
        audit_log: PathBuf,
        /// Path to the local `0o600` AES-256-GCM audit key (`conn-NNN.audit.key`).
        #[arg(long)]
        audit_key: PathBuf,
        /// Comma-separated or repeatable turn indices, or "all" (the default).
        #[arg(long = "turns", value_delimiter = ',')]
        turns: Vec<String>,
        /// Output path for the Merkle-verified `RevealedTurnsBundle` JSON (`0o600`).
        #[arg(long)]
        out: PathBuf,
    },

    /// Built-in local end-to-end protocol benchmark (PQ transport + PQ Base OT + X25519MLKEM768 + Dual-PQ receipts).
    SelfBench {
        #[arg(long)]
        summary_only: bool,
        #[arg(long, default_value_t = 0)]
        simulated_rtt_ms: u64,
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=256))]
        window_records: u32,
        /// Number of sequential multi-turn LLM requests to benchmark.
        #[arg(long, default_value_t = 5)]
        turns: usize,
        /// Benchmark `TLS_AES_128_GCM_SHA256` instead of default CNSA 2.0 `TLS_AES_256_GCM_SHA384`.
        #[arg(long)]
        prefer_aes128: bool,
        /// Enable `--strict-body-zk` preventive body record proofs.
        #[arg(long)]
        strict_body_zk: bool,
        /// Disable persistent upstream TLS 1.3 keep-alive pooling.
        #[arg(long)]
        no_keep_alive: bool,
        /// Pre-warm Dual-Ferret pool at daemon boot before Turn 1.
        #[arg(long)]
        prewarm: bool,
    },
}

fn command_uses_graceful_shutdown_handler(cmd: &Cmd) -> bool {
    matches!(
        cmd,
        Cmd::Verifier { .. } | Cmd::Relay { .. } | Cmd::Run { .. }
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn,noldor=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    // Only install custom graceful-shutdown signal handlers for long-running daemon/runner
    // subcommands that observe SHUTDOWN_REQUESTED; offline `verify`/`reveal` and `self-bench`
    // keep default OS SIGINT/SIGTERM termination.
    if command_uses_graceful_shutdown_handler(&cli.cmd) {
        install_signal_handlers();
    }

    match cli.cmd {
        Cmd::Verifier {
            fleet,
            listen,
            key_file,
            ephemeral_key,
            pubkey_out,
            summary_only,
            redact_summary_text,
            allow_output_forcing,
            prewarm,
            nullifier_epoch,
            nullifier_db,
            enforce_unique_task_nullifier,
            allow_shared_google_consumer_project,
            require_commit_before_decrypt,
            policy_preset,
            allow_model,
            min_reasoning_effort,
        } => {
            cmd_verifier(
                fleet,
                listen,
                key_file,
                ephemeral_key,
                pubkey_out,
                summary_only,
                redact_summary_text,
                allow_output_forcing,
                prewarm,
                nullifier_epoch,
                nullifier_db,
                enforce_unique_task_nullifier,
                allow_shared_google_consumer_project,
                require_commit_before_decrypt,
                policy_preset,
                allow_model,
                min_reasoning_effort,
            )
            .await
        }
        Cmd::Relay {
            listen,
            allow_non_loopback_listen,
            upstream_host,
            upstream_port,
            verifier,
            verifier_pubkey,
            allow_unpinned_verifier,
            out_dir,
            prefix,
            strict_body_zk,
            prefer_aes128,
            no_keep_alive,
            refuse_paths,
            pii_mode,
            forbid_pii,
            task_id,
            commit_before_decrypt,
            summary_only,
            signing,
            redact_summary_text,
            repo_commit_sha,
            tee_measurement,
            tee_backend,
        } => {
            cmd_relay(
                listen,
                allow_non_loopback_listen,
                upstream_host,
                upstream_port,
                verifier,
                verifier_pubkey,
                allow_unpinned_verifier,
                out_dir,
                prefix,
                strict_body_zk,
                prefer_aes128,
                no_keep_alive,
                refuse_paths,
                pii_mode,
                forbid_pii,
                task_id,
                commit_before_decrypt,
                summary_only,
                signing,
                redact_summary_text,
                repo_commit_sha,
                tee_measurement,
                tee_backend,
            )
            .await
        }
        Cmd::Run {
            provider,
            prompt,
            prompt_file,
            timeout,
            out_dir,
            verifier,
            verifier_pubkey,
            allow_unpinned_verifier,
            source_profile,
            model,
            reasoning_effort,
            pii_mode,
            forbid_pii,
            strict_body_zk,
            prefer_aes128,
            extra_args,
            allow_tools,
            unsafe_extra_args,
            task_id,
            commit_before_decrypt,
            nullifier_epoch,
            nullifier_db,
            enforce_unique_task_nullifier,
            allow_shared_google_consumer_project,
            require_commit_before_decrypt,
            policy_preset,
            allow_model,
            min_reasoning_effort,
            summary_only,
            signing,
            redact_summary_text,
            repo_commit_sha,
            allow_output_forcing,
            tee_measurement,
            tee_backend,
        } => {
            let mut summary_written = false;
            let result = async {
                let prompt = read_run_prompt(provider, prompt, prompt_file)?;
                cmd_run(
                    provider,
                    prompt,
                    timeout,
                    out_dir,
                    verifier,
                    verifier_pubkey,
                    allow_unpinned_verifier,
                    source_profile,
                    model,
                    reasoning_effort,
                    pii_mode,
                    forbid_pii,
                    strict_body_zk,
                    prefer_aes128,
                    extra_args,
                    allow_tools,
                    unsafe_extra_args,
                    task_id,
                    commit_before_decrypt,
                    nullifier_epoch,
                    nullifier_db,
                    enforce_unique_task_nullifier,
                    allow_shared_google_consumer_project,
                    require_commit_before_decrypt,
                    policy_preset,
                    allow_model,
                    min_reasoning_effort,
                    summary_only,
                    signing,
                    redact_summary_text,
                    repo_commit_sha,
                    allow_output_forcing,
                    tee_measurement,
                    tee_backend,
                    &mut summary_written,
                )
                .await
            }
            .await;
            if let Err(err) = &result
                && !summary_written
            {
                let (code, reason, hint) = if err.is::<AgyPromptTooLong>() {
                    (
                        "agy_prompt_too_long",
                        AgyPromptTooLong::REASON,
                        AgyPromptTooLong::REMEDIATION,
                    )
                } else {
                    (
                        "run_failed",
                        "run ended before the session summary was available",
                        diagnostic_for("run_failed").1,
                    )
                };
                eprintln!("[run] {code}. {hint}");
                println!(
                    "{}",
                    serde_json::json!({"error_code":code,"error_reason":reason,"remediation":hint})
                );
            }
            result
        }
        Cmd::Verify {
            receipt,
            summary_receipt,
            revealed,
            require_tier,
            require_strict_body_zk,
            expected_repo_commit_sha,
            tee_measurement,
            tee_backend,
            nullifier_epoch,
            verifier_pubkey,
            allow_unpinned_verifier,
            chain,
            summary,
            request_body_out,
            policy_preset,
            allow_model,
            min_reasoning_effort,
            allow_output_forcing,
        } => cmd_verify(
            receipt,
            summary_receipt,
            revealed,
            require_tier,
            require_strict_body_zk,
            expected_repo_commit_sha,
            tee_measurement,
            tee_backend,
            nullifier_epoch,
            verifier_pubkey,
            allow_unpinned_verifier,
            chain,
            summary,
            request_body_out,
            policy_preset,
            allow_model,
            min_reasoning_effort,
            allow_output_forcing,
        ),
        Cmd::Reveal {
            summary_receipt,
            audit_log,
            audit_key,
            turns,
            out,
        } => cmd_reveal(
            summary_receipt,
            audit_log,
            audit_key,
            parse_reveal_turns(&turns)?,
            out,
        ),
        Cmd::SelfBench {
            summary_only,
            simulated_rtt_ms,
            window_records,
            turns,
            prefer_aes128,
            strict_body_zk,
            no_keep_alive,
            prewarm,
        } => {
            cmd_self_bench(
                turns,
                prefer_aes128,
                strict_body_zk,
                !no_keep_alive,
                prewarm,
                summary_only,
                simulated_rtt_ms,
                window_records,
            )
            .await
        }
    }
}

// ============================================================================
// Subcommand: verifier
// ============================================================================

fn format_model_policy(policy: Option<&ModelPolicy>) -> String {
    match policy {
        None => "none".to_string(),
        Some(p) => {
            let models = if p.allowed_models.is_empty() {
                "any".to_string()
            } else {
                p.allowed_models.join(",")
            };
            let min_effort = p.min_reasoning_effort.map(|e| e.as_str()).unwrap_or("any");
            format!("allowed_models=[{models}] min_reasoning_effort={min_effort}")
        }
    }
}

fn validate_distinct_paths(labeled_paths: &[(&str, &Path)]) -> Result<()> {
    for i in 0..labeled_paths.len() {
        let (label_a, path_a) = labeled_paths[i];
        for &(label_b, path_b) in &labeled_paths[(i + 1)..] {
            if paths_refer_to_same_target(path_a, path_b)? {
                bail!(
                    "path alias conflict: {label_a} ({}) and {label_b} ({}) refer to the same target file",
                    path_a.display(),
                    path_b.display()
                );
            }
        }
    }
    Ok(())
}

/// Derives the companion `.pqpub.json` path next to `key_file` using `OsStr`/`OsString` so
/// distinct non-UTF-8 Unix signing-key filenames never collapse onto a single output path.
fn pubkey_path_for_keyfile_os(key_file: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::{OsStrExt as _, OsStringExt as _};
        let raw = key_file
            .file_name()
            .map(|s| s.as_bytes())
            .unwrap_or(b"verifier.pqkey.json");
        let stem = raw
            .strip_suffix(b".pqkey.json")
            .or_else(|| raw.strip_suffix(b".json"))
            .unwrap_or(raw);
        let mut out = Vec::with_capacity(stem.len() + b".pqpub.json".len());
        out.extend_from_slice(stem);
        out.extend_from_slice(b".pqpub.json");
        key_file.with_file_name(OsString::from_vec(out))
    }
    #[cfg(not(unix))]
    {
        noldor::protocol::pubkey_path_for_keyfile(key_file)
    }
}

fn validate_verifier_path_config(
    key_file: &Path,
    ephemeral_key: bool,
    pubkey_out: Option<&Path>,
    nullifier_db: Option<&Path>,
    postgres: bool,
    shared_key: bool,
    input_files: &[(&str, &Path)],
) -> Result<Option<PathBuf>> {
    if ephemeral_key && (nullifier_db.is_some() || postgres) && !shared_key {
        bail!(
            "--ephemeral-key with --nullifier-db or --nullifier-postgres-url requires a shared nullifier HMAC key"
        );
    }

    let effective_pub_path = if ephemeral_key {
        pubkey_out.map(Path::to_path_buf)
    } else {
        Some(
            pubkey_out
                .map(Path::to_path_buf)
                .unwrap_or_else(|| pubkey_path_for_keyfile_os(key_file)),
        )
    };
    // [R12-NS-M2] Derive the exact canonical sidecar lock path shared with `TaskNullifierRegistry`,
    // rejecting directory-form / trailing-slash DB paths BEFORE creating keypairs or publishing pubkeys.
    let lock_path = nullifier_db.map(registry_sidecar_lock_path).transpose()?;

    // Check pairwise target aliasing across ALL effective paths BEFORE loading, creating, or
    // writing any file — including `key_file` even in `--ephemeral-key` mode so `--pubkey-out`
    // can never clobber a default or existing `verifier.pqkey.json`.
    let mut labeled: Vec<(&str, &Path)> = vec![("--key-file", key_file)];
    if let Some(ref p) = effective_pub_path {
        labeled.push(("--pubkey-out", p.as_path()));
    }
    if let Some(db) = nullifier_db {
        labeled.push(("--nullifier-db", db));
    }
    if let Some(ref lp) = lock_path {
        labeled.push(("--nullifier-db lock", lp.as_path()));
    }
    labeled.extend_from_slice(input_files);
    validate_distinct_paths(&labeled)?;

    Ok(effective_pub_path)
}

/// Re-checks target aliasing between the public-key output path, signing key file, and opened
/// nullifier registry DB + sidecar lockfile AFTER the registry has been opened/created (when
/// real filesystem inodes exist on disk, defeating Unicode case-folding mismatches on
/// case-insensitive volumes) and immediately BEFORE publishing the public key (`[R9-NS-M2]`).
fn validate_verifier_pubkey_not_aliasing_registry(
    pub_out_path: &Path,
    key_file: &Path,
    nullifier_db: Option<&Path>,
    input_files: &[(&str, &Path)],
) -> Result<()> {
    let lock_path = nullifier_db.map(registry_sidecar_lock_path).transpose()?;
    let mut labeled: Vec<(&str, &Path)> = vec![
        ("--key-file", key_file),
        ("--pubkey-out", pub_out_path),
    ];
    if let Some(db) = nullifier_db {
        labeled.push(("--nullifier-db", db));
    }
    if let Some(ref lp) = lock_path {
        labeled.push(("--nullifier-db lock", lp.as_path()));
    }
    labeled.extend_from_slice(input_files);
    validate_distinct_paths(&labeled)
}

fn validate_receipt_prefix(prefix: &str) -> Result<()> {
    if prefix.is_empty()
        || prefix == "."
        || prefix == ".."
        || prefix.contains('/')
        || prefix.contains('\\')
        || prefix.bytes().any(|b| b == 0 || b.is_ascii_control())
    {
        bail!(
            "invalid --prefix {prefix:?}: must be a single non-empty filename segment without path separators, '..', or control characters"
        );
    }
    let mut comps = Path::new(prefix).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(seg)), None) if seg == prefix => Ok(()),
        _ => bail!(
            "invalid --prefix {prefix:?}: must be a single non-empty filename segment"
        ),
    }
}

fn build_turn_output_paths(out_dir: &Path, prefix: &str, seq: u64) -> (PathBuf, PathBuf) {
    let receipt_path = out_dir.join(format!("{prefix}-{seq:03}.receipt.json"));
    let meta_path = out_dir.join(format!("{prefix}-{seq:03}.meta.json"));
    (receipt_path, meta_path)
}

fn is_generated_relay_output_filename_with_case(
    file_name: &str,
    prefix: &str,
    case_insensitive: bool,
) -> bool {
    let is_ascii_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let file_cow: std::borrow::Cow<'_, str> = if case_insensitive {
        std::borrow::Cow::Owned(file_name.to_lowercase())
    } else {
        std::borrow::Cow::Borrowed(file_name)
    };
    let prefix_cow: std::borrow::Cow<'_, str> = if case_insensitive {
        std::borrow::Cow::Owned(prefix.to_lowercase())
    } else {
        std::borrow::Cow::Borrowed(prefix)
    };
    let fname = file_cow.as_ref();
    let pfx = prefix_cow.as_ref();

    if let Some(after_prefix) = fname.strip_prefix(pfx)
        && let Some(after_dash) = after_prefix.strip_prefix('-')
    {
        if let Some(seq) = after_dash
            .strip_suffix(".receipt.json")
            .or_else(|| after_dash.strip_suffix(".meta.json"))
            && is_ascii_digits(seq)
        {
            return true;
        }
    }
    if let Some(after_conn) = fname.strip_prefix("conn-") {
        if let Some(cid) = after_conn
            .strip_suffix(".audit.json")
            .or_else(|| after_conn.strip_suffix(".summary.receipt.json"))
            .or_else(|| after_conn.strip_suffix(".audit.enc"))
            .or_else(|| after_conn.strip_suffix(".audit.key"))
            .or_else(|| after_conn.strip_suffix(".manifest.json"))
            && is_ascii_digits(cid)
        {
            return true;
        }
    }
    if let Some(after_dot_conn) = fname.strip_prefix(".conn-") {
        if let Some(cid) = after_dot_conn
            .strip_suffix(".gen.json")
            .or_else(|| after_dot_conn.strip_suffix(".gen.lock"))
            .or_else(|| after_dot_conn.strip_suffix(".gen.json.lock"))
            && is_ascii_digits(cid)
        {
            return true;
        }
    }
    if fname == ".noldor-run.lock" {
        return true;
    }
    false
}

#[cfg(test)]
fn is_generated_relay_output_filename(file_name: &str, prefix: &str) -> bool {
    is_generated_relay_output_filename_with_case(
        file_name,
        prefix,
        cfg!(any(target_os = "macos", target_os = "windows")),
    )
}

fn paths_match_case_insensitive_in_same_dir_with_sensitivity(
    a: &Path,
    b: &Path,
    case_sensitive_override: Option<bool>,
) -> Result<bool> {
    let (Some(name_a), Some(name_b)) = (a.file_name(), b.file_name()) else {
        return Ok(false);
    };
    let parent_a = a
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_b = b
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !paths_refer_to_same_target(parent_a, parent_b)? {
        return Ok(false);
    }
    // [R12-NS-L3] Gate the case-insensitive fallback on the actual volume case-sensitivity so
    // case-sensitive APFS volumes on macOS do NOT reject distinct files differing only in case.
    let is_case_sensitive = case_sensitive_override.unwrap_or_else(|| {
        dir_is_case_sensitive_for_path(parent_a) && dir_is_case_sensitive_for_path(parent_b)
    });
    if is_case_sensitive {
        return Ok(false);
    }
    Ok(name_a.to_string_lossy().to_lowercase() == name_b.to_string_lossy().to_lowercase())
}

#[cfg(test)]
fn paths_match_case_insensitive_in_same_dir(a: &Path, b: &Path) -> Result<bool> {
    paths_match_case_insensitive_in_same_dir_with_sensitivity(a, b, Some(false))
}

fn validate_protected_inputs_against_generated_outputs(
    out_dir: &Path,
    prefix: &str,
    protected_inputs: &[(&str, &Path)],
) -> Result<()> {
    let case_insensitive_out = !dir_is_case_sensitive_for_path(out_dir);
    for &(label, input_path) in protected_inputs {
        let Some(fname) = input_path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !is_generated_relay_output_filename_with_case(fname, prefix, case_insensitive_out) {
            continue;
        }
        let parent = input_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if paths_refer_to_same_target(parent, out_dir)?
            || paths_refer_to_same_target(&out_dir.join(fname), input_path)?
        {
            bail!(
                "path alias conflict: {label} ({}) collides with generated output filename pattern in {} (prefix {prefix:?})",
                input_path.display(),
                out_dir.display()
            );
        }
    }
    Ok(())
}

fn ensure_not_protected_input_path_with_case_override(
    protected_inputs: &[PathBuf],
    dest_path: &Path,
    label: &str,
    case_sensitive_override: Option<bool>,
) -> Result<()> {
    for protected in protected_inputs {
        let same = paths_refer_to_same_target(dest_path, protected)?
            || paths_match_case_insensitive_in_same_dir_with_sensitivity(
                dest_path,
                protected,
                case_sensitive_override,
            )?;
        if same {
            bail!(
                "refusing to overwrite protected input path {} when writing {label} ({})",
                protected.display(),
                dest_path.display()
            );
        }
    }
    Ok(())
}

fn ensure_not_protected_input_path(
    protected_inputs: &[PathBuf],
    dest_path: &Path,
    label: &str,
) -> Result<()> {
    ensure_not_protected_input_path_with_case_override(protected_inputs, dest_path, label, None)
}

fn secret_env(name: &str) -> Result<Option<Zeroizing<String>>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(Zeroizing::new(value))),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => bail!("invalid encoding in {name}"),
    }
}

fn load_nullifier_hmac_key(
    path: Option<&Path>,
    hex_env: Option<Zeroizing<String>>,
) -> Result<Option<Zeroizing<[u8; 32]>>> {
    let mut key = Zeroizing::new([0; 32]);
    match (path, hex_env) {
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => {
            bail!("choose only one of --nullifier-hmac-key-file and NOLDOR_NULLIFIER_HMAC_KEY_HEX")
        }
        (None, Some(encoded)) => hex::decode_to_slice(encoded.as_bytes(), key.as_mut_slice())
            .context("NOLDOR_NULLIFIER_HMAC_KEY_HEX must contain exactly 64 hexadecimal digits")?,
        #[cfg(unix)]
        (Some(path), None) => {
            use std::io::Read;
            let mut file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(path)
                .context("open nullifier HMAC key file")?;
            // [R13-H3 / R13-SC-M1] Verify descriptor ownership, single-link regular file,
            // exact mode 0600, AND absence of any unsafe extended/POSIX/NFSv4 ACL BEFORE
            // reading any secret key bytes.
            verify_private_file_fd_owner_mode_and_acl(&file, path, "nullifier HMAC master key")?;
            let meta = file.metadata()?;
            if meta.len() != 32 {
                bail!("nullifier HMAC key file must contain exactly 32 bytes");
            }
            file.read_exact(key.as_mut_slice())?;
            if file.read(&mut [0; 1])? != 0 {
                bail!("unexpected trailing HMAC key data");
            }
        }
        #[cfg(not(unix))]
        (Some(_), None) => {
            bail!("secure HMAC key file loading requires Unix; use NOLDOR_NULLIFIER_HMAC_KEY_HEX")
        }
    }
    if *key == [0; 32] {
        bail!("nullifier HMAC key must be nonzero");
    }
    Ok(Some(key))
}

/// Decodes `%XX` escape sequences inside a short URI query parameter key (for checking whether a
/// PostgreSQL URI embeds a `password=` parameter even when percent-encoded).
/// Losslessly percent-decodes `%XX` hex escapes into raw octets without UTF-8 replacement
/// (`[R14-HTTP-M6]`).
fn percent_decode_raw_bytes(bytes: &[u8]) -> Zeroizing<Vec<u8>> {
    let mut out = Zeroizing::new(Vec::with_capacity(bytes.len()));
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            )
        {
            out.push(((hi << 4) | lo) as u8);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn form_decode_raw_bytes(bytes: &[u8]) -> Zeroizing<Vec<u8>> {
    let mut out = Zeroizing::new(Vec::with_capacity(bytes.len()));
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            )
        {
            out.push(((hi << 4) | lo) as u8);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn percent_decode_ascii_key(raw: &str) -> String {
    let decoded = percent_decode_raw_bytes(raw.as_bytes());
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Strips a leading case-insensitive `postgres://` or `postgresql://` URI scheme prefix.
/// Returns `None` for libpq keyword/value strings even if a value embeds `://` (`[R14-SC-M3 / R14-NS-M7]`).
fn strip_postgres_uri_scheme(s: &str) -> Option<&str> {
    for prefix in ["postgresql://", "postgres://"] {
        if s.len() >= prefix.len()
            && s.is_char_boundary(prefix.len())
            && s[..prefix.len()].eq_ignore_ascii_case(prefix)
        {
            return Some(&s[prefix.len()..]);
        }
    }
    None
}

fn postgres_url_contains_password_heuristic(trimmed: &str) -> bool {
    if let Some(after_scheme) = strip_postgres_uri_scheme(trimmed) {
        let without_frag = after_scheme
            .split_once('#')
            .map_or(after_scheme, |(before, _)| before);
        let (path_and_auth, query) = without_frag
            .split_once('?')
            .map_or((without_frag, None), |(p, q)| (p, Some(q)));
        let authority = path_and_auth
            .split_once('/')
            .map_or(path_and_auth, |(auth, _)| auth);
        if let Some(at_pos) = authority.rfind('@') {
            let userinfo = &authority[..at_pos];
            if userinfo.contains(':') {
                return true;
            }
        }
        if let Some(q) = query {
            for pair in q.split(['&', ';']) {
                let raw_key = pair.split_once('=').map_or(pair, |(k, _)| k).trim();
                if raw_key.is_empty() {
                    continue;
                }
                let decoded = percent_decode_ascii_key(raw_key);
                if raw_key.eq_ignore_ascii_case("password")
                    || decoded.trim().eq_ignore_ascii_case("password")
                {
                    return true;
                }
            }
        }
        return false;
    }

    // libpq keyword=value format (e.g., `host=db user=noldor password='...'`)
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let key = &trimmed[key_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            if key.eq_ignore_ascii_case("password") {
                return true;
            }
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'\'' {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\'' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            } else {
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    i += 1;
                }
            }
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        }
    }
    false
}

/// Returns `true` if a PostgreSQL connection string embeds a password in ANY form accepted by
/// `tokio-postgres` / libpq (`[R13-M8 / R13-SC-M7 / R14-SC-M3 / R14-NS-M7]`):
/// - Parsed `tokio_postgres::Config::get_password().is_some()` (when compiled with `postgres`)
/// - URI userinfo with `:` before `@` (e.g. `postgres://user:pass@host/db`, `postgresql://:pass@host/db`)
/// - URI query parameter `password=...` (case-insensitive, including percent-encoded key names)
/// - libpq keyword/value string `password=...` or `password = '...'` (even when another value
///   contains `://`, such as `host=db application_name='https://foo' password=secret`)
///
/// Credential-free URLs such as `postgres://fixture`, `postgres://noldor@db.internal:5432/noldor`,
/// `postgres://[::1]:5432/noldor?sslmode=require`, and `host=db.internal user=noldor` return `false`.
fn postgres_url_contains_password(url: &str) -> bool {
    let trimmed = url.trim();
    #[cfg(feature = "postgres")]
    {
        if let Ok(cfg) = url.parse::<tokio_postgres::Config>()
            && cfg.get_password().is_some()
        {
            return true;
        }
        if trimmed != url
            && let Ok(cfg) = trimmed.parse::<tokio_postgres::Config>()
            && cfg.get_password().is_some()
        {
            return true;
        }
    }
    postgres_url_contains_password_heuristic(trimmed)
}

/// Securely loads a PostgreSQL connection URL from a private mode-`0600` file owned by the current
/// effective UID with no hard links and no unsafe extended ACL (`[R13-M8 / R13-SC-M7]`).
fn load_nullifier_postgres_url_file(path: &Path) -> Result<Zeroizing<String>> {
    #[cfg(unix)]
    {
        use std::io::Read as _;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .context("open nullifier Postgres URL file")?;
        verify_private_file_fd_owner_mode_and_acl(&file, path, "nullifier Postgres URL file")?;
        let meta = file.metadata()?;
        if meta.len() > MAX_NULLIFIER_POSTGRES_URL_FILE_BYTES {
            bail!(
                "nullifier Postgres URL file exceeds maximum allowed size ({MAX_NULLIFIER_POSTGRES_URL_FILE_BYTES} bytes)"
            );
        }
        let mut raw = Zeroizing::new(Vec::new());
        file.take(MAX_NULLIFIER_POSTGRES_URL_FILE_BYTES + 1)
            .read_to_end(&mut raw)
            .context("read nullifier Postgres URL file")?;
        if raw.len() as u64 > MAX_NULLIFIER_POSTGRES_URL_FILE_BYTES {
            bail!(
                "nullifier Postgres URL file exceeds maximum allowed size ({MAX_NULLIFIER_POSTGRES_URL_FILE_BYTES} bytes)"
            );
        }
        let text = match String::from_utf8(std::mem::take(&mut *raw)) {
            Ok(s) => Zeroizing::new(s),
            Err(err) => {
                let mut bad = err.into_bytes();
                bad.zeroize();
                bail!("nullifier Postgres URL file is not valid UTF-8");
            }
        };
        let trimmed = Zeroizing::new(text.trim().to_string());
        drop(text);
        if trimmed.is_empty() {
            bail!("nullifier Postgres URL file is empty");
        }
        if trimmed
            .bytes()
            .any(|b| b == 0 || b == b'\r' || b == b'\n')
        {
            bail!("nullifier Postgres URL file must contain a single-line URL with no NUL bytes");
        }
        Ok(trimmed)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        bail!(
            "secure Postgres URL file loading requires Unix; use NOLDOR_NULLIFIER_POSTGRES_URL"
        )
    }
}

/// Resolves the nullifier PostgreSQL URL from at most one source (`--nullifier-postgres-url`,
/// `--nullifier-postgres-url-file`, or `NOLDOR_NULLIFIER_POSTGRES_URL`), rejecting conflicting
/// sources AND rejecting password-bearing CLI arguments (`[R13-M8 / R13-SC-M7]`).
fn resolve_nullifier_postgres_url(
    cli_url: Option<String>,
    url_file: Option<&Path>,
    env_url: Option<Zeroizing<String>>,
) -> Result<Option<Zeroizing<String>>> {
    let cli_url = cli_url.map(Zeroizing::new);
    let source_count =
        usize::from(cli_url.is_some()) + usize::from(url_file.is_some()) + usize::from(env_url.is_some());
    if source_count > 1 {
        bail!(
            "choose only one of --nullifier-postgres-url, --nullifier-postgres-url-file, and NOLDOR_NULLIFIER_POSTGRES_URL"
        );
    }
    if let Some(url) = cli_url {
        if postgres_url_contains_password(&url) {
            bail!(
                "refusing password-bearing --nullifier-postgres-url CLI argument (visible in process arguments); pass credential-bearing URLs via NOLDOR_NULLIFIER_POSTGRES_URL or --nullifier-postgres-url-file"
            );
        }
        return Ok(Some(url));
    }
    if let Some(path) = url_file {
        return Ok(Some(load_nullifier_postgres_url_file(path)?));
    }
    Ok(env_url)
}

#[cfg(unix)]
fn warn_fd_limit(max_conns: usize) {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let needed = max_conns.saturating_mul(2).saturating_add(128) as u64;
    // SAFETY: limit points to a writable rlimit for the duration of the call.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0
        && (limit.rlim_cur as u64) < needed
    {
        warn!(
            "RLIMIT_NOFILE is {}, verifier connection budget needs {needed}",
            limit.rlim_cur
        );
    }
}

/// Only the TCP peer can establish trust in a PROXY header.
async fn verifier_peer_ip(
    stream: &mut (impl tokio::io::AsyncRead + Unpin),
    raw_ip: IpAddr,
    proxy_protocol: bool,
    trusted_cidrs: &[IpCidr],
) -> Result<IpAddr> {
    let peer = canonicalize_ip(raw_ip);
    if !proxy_protocol {
        return Ok(peer);
    }
    if !trusted_cidrs.iter().any(|cidr| cidr.matches(peer)) {
        bail!("untrusted PROXY protocol peer");
    }
    let source = parse_proxy_v2_header(stream, Duration::from_secs(2)).await?;
    Ok(source.map_or(peer, |addr| addr.ip()))
}

type IpCounts = Arc<StdMutex<BTreeMap<IpAddr, usize>>>;

struct PerIpConnGuard {
    counts: IpCounts,
    ip: IpAddr,
}

impl PerIpConnGuard {
    fn acquire(
        counts: &IpCounts,
        ip: IpAddr,
        proxied: bool,
        max_per_ip: Option<usize>,
    ) -> Option<Self> {
        let ip = per_ip_bucket_key(ip);
        // [R13-SC-M3] Apply the higher loopback default (32) ONLY when the operator omitted
        // `--max-conns-per-ip`; an explicit flag value is enforced on loopback as well.
        let limit = match max_per_ip {
            Some(explicit) => explicit,
            None if ip.is_loopback() && !proxied => MAX_VERIFIER_CONNS_PER_LOOPBACK_IP,
            None => MAX_VERIFIER_CONNS_PER_IP,
        };
        let mut map = counts.lock().unwrap_or_else(|e| e.into_inner());
        let count = map.entry(ip).or_default();
        if *count >= limit {
            return None;
        }
        *count += 1;
        Some(Self {
            counts: Arc::clone(counts),
            ip,
        })
    }
}

impl Drop for PerIpConnGuard {
    fn drop(&mut self) {
        let mut map = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = map.get_mut(&self.ip) {
            *count -= 1;
            if *count == 0 {
                map.remove(&self.ip);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_verifier(
    mut fleet: FleetOptions,
    listen: SocketAddr,
    key_file: PathBuf,
    ephemeral_key: bool,
    pubkey_out: Option<PathBuf>,
    summary_only: bool,
    redact_summary_text: bool,
    allow_output_forcing: bool,
    prewarm: bool,
    nullifier_epoch: String,
    nullifier_db: Option<PathBuf>,
    enforce_unique_task_nullifier: bool,
    allow_shared_google_consumer_project: bool,
    require_commit_before_decrypt: bool,
    policy_preset: Option<PolicyPreset>,
    allow_model: Vec<String>,
    min_reasoning_effort: Option<ReasoningEffort>,
) -> Result<()> {
    let model_policy = ModelPolicy::from_parts(policy_preset, &allow_model, min_reasoning_effort)?
        .map(|p| p.with_allow_output_forcing(allow_output_forcing));
    if allow_output_forcing && model_policy.is_none() {
        bail!(
            "--allow-output-forcing requires an active model policy (--policy-preset, --allow-model, or --min-reasoning-effort)"
        );
    }

    let max_conns = fleet.max_conns;
    #[cfg(unix)]
    warn_fd_limit(max_conns);
    let trusted_cidrs = Arc::new(
        fleet
            .trusted_proxy_cidr
            .iter()
            .map(|c| c.parse::<IpCidr>())
            .collect::<Result<Vec<_>>>()
            .context("invalid --trusted-proxy-cidr")?,
    );
    if fleet.proxy_protocol && trusted_cidrs.is_empty() {
        bail!("--proxy-protocol requires at least one --trusted-proxy-cidr");
    }
    let pg_url = resolve_nullifier_postgres_url(
        fleet.nullifier_postgres_url.take(),
        fleet.nullifier_postgres_url_file.as_deref(),
        secret_env("NOLDOR_NULLIFIER_POSTGRES_URL")?,
    )?;
    let postgres = pg_url.is_some();
    if postgres && nullifier_db.is_some() {
        bail!("--nullifier-db conflicts with the nullifier Postgres URL");
    }
    #[cfg(not(feature = "postgres"))]
    if postgres {
        bail!("--nullifier-postgres-url requires a build with --features postgres");
    }
    if !postgres
        && (fleet.nullifier_postgres_ca_cert.is_some()
            || fleet.allow_insecure_nullifier_postgres_tls
            || fleet.nullifier_max_account_tasks != 2048
            || fleet.nullifier_postgres_max_conns != 16)
    {
        bail!("Postgres quota, pool and TLS options require a nullifier Postgres URL");
    }
    let master_key = load_nullifier_hmac_key(
        fleet.nullifier_hmac_key_file.as_deref(),
        secret_env("NOLDOR_NULLIFIER_HMAC_KEY_HEX")?,
    )?;
    let input_files = [
        fleet
            .nullifier_hmac_key_file
            .as_deref()
            .map(|p| ("--nullifier-hmac-key-file", p)),
        fleet
            .nullifier_postgres_url_file
            .as_deref()
            .map(|p| ("--nullifier-postgres-url-file", p)),
        fleet
            .nullifier_postgres_ca_cert
            .as_deref()
            .map(|p| ("--nullifier-postgres-ca-cert", p)),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    let effective_pub_path = validate_verifier_path_config(
        &key_file,
        ephemeral_key,
        pubkey_out.as_deref(),
        nullifier_db.as_deref(),
        postgres,
        master_key.is_some(),
        &input_files,
    )?;

    let (keypair, key_source_label, pub_output_path, print_ephemeral_vk) = if ephemeral_key {
        let kp = Arc::new(PqDualKeypair::generate()?);
        let should_print = effective_pub_path.is_none();
        (
            kp,
            "ephemeral-ram-only".to_string(),
            effective_pub_path,
            should_print,
        )
    } else {
        let pub_path = effective_pub_path
            .expect("non-ephemeral verifier always has an effective pubkey output path");
        let kp = Arc::new(PqDualKeypair::load_or_create(&key_file)?);
        (kp, key_file.display().to_string(), Some(pub_path), false)
    };
    let vk = keypair.verifying_key();
    let vk_json_bytes = serde_json::to_vec_pretty(&vk)?;

    let vk_fp = vk.fingerprint_sha384_hex();
    let enforce_unique = enforce_unique_task_nullifier || nullifier_db.is_some() || postgres;
    let mut config = VerifierConfig::production(prewarm)
        .with_nullifier_epoch(nullifier_epoch.clone())
        .with_enforce_unique_task_nullifier(enforce_unique)
        .with_allow_shared_google_consumer_project(allow_shared_google_consumer_project)
        .with_require_commit_before_decrypt(require_commit_before_decrypt)
        .with_model_policy(model_policy.clone())
        .with_zero_retention(summary_only)
        .with_redact_summary_text(redact_summary_text);
    if fleet.prewarm_qs1_cots > noldor::protocol::MAX_PREWARM_QS1_COTS
        || fleet.prewarm_qs2_cots > noldor::protocol::MAX_PREWARM_QS2_COTS
    {
        bail!("Ferret prewarm budget exceeds protocol limit");
    }
    config.prewarm_qs1_cots = fleet.prewarm_qs1_cots;
    config.prewarm_qs2_cots = fleet.prewarm_qs2_cots;
    if fleet.signed_per_turn {
        config.release_policy = noldor::protocol::ReleasePolicy::SignedPerTurn;
    }
    if let Some(key) = master_key {
        config = config.with_nullifier_hmac_master_key(key)?;
    }
    if let Some(n) = fleet.max_pq_handshake_concurrency {
        config = config.with_pq_handshake_sign_concurrency(n);
    }
    if let Some(n) = fleet.max_pq_sign_concurrency {
        config = config.with_pq_session_sign_concurrency(n);
    }
    let binding = config.store_binding(&keypair);
    if let Some(path) = &nullifier_db {
        let (id, epoch) = binding.file_binding();
        config = config.with_nullifier_registry(Arc::new(
            TaskNullifierRegistry::open_or_create_bound(path, Some(&id), Some(epoch))
                .context("open bound file nullifier registry")?,
        ));
    }
    #[cfg(feature = "postgres")]
    if let Some(url) = pg_url {
        use noldor::postgres_nullifier::{PostgresNullifierConfig, PostgresNullifierStore};
        let cfg = PostgresNullifierConfig {
            url,
            ca_cert_path: fleet.nullifier_postgres_ca_cert.clone(),
            allow_insecure_tls: fleet.allow_insecure_nullifier_postgres_tls,
            max_conns: fleet.nullifier_postgres_max_conns,
            max_account_tasks: fleet
                .nullifier_max_account_tasks
                .try_into()
                .context("Postgres quota exceeds i32 range")?,
            query_timeout: Duration::from_secs(5),
        };
        config = config.with_async_nullifier_store(Arc::new(
            PostgresNullifierStore::connect_and_verify(cfg, binding.clone()).await?,
        ));
    }
    config
        .async_nullifier_store
        .verify_binding(&binding)
        .await?;
    config.skip_per_conn_binding_check = true;

    // [R9-NS-M2] Repeat path-alias verification AFTER opening/creating the registry (when the DB
    // and `.lock` inodes exist on disk) so Unicode-equivalent names on case-insensitive volumes
    // cannot pass the pre-create check and replace the active lock inode.
    if let Some(ref out_p) = pub_output_path {
        validate_verifier_pubkey_not_aliasing_registry(
            out_p,
            &key_file,
            nullifier_db.as_deref(),
            &input_files,
        )?;
    }

    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("bind verifier listener on {listen}"))?;

    let shutting_down = Arc::new(AtomicBool::new(false));
    let (sidecar_stop, sidecar_shutdown) = tokio::sync::watch::channel(false);
    let sidecar = if let Some(addr) = fleet.http_listen {
        let http = TcpListener::bind(addr).await.context("bind HTTP sidecar")?;
        let info = serde_json::json!({
            "version": noldor::VERSION,
            "protocol_version": noldor::protocol::DAEMON_PROTOCOL_VERSION,
            "fingerprint_sha384": vk_fp,
            "nullifier_epoch": nullifier_epoch,
            "nullifier_domain_id": config.nullifier_domain_id_sha384_hex(&keypair),
            "zero_retention": summary_only,
            "require_commit_before_decrypt": require_commit_before_decrypt,
            "policy": model_policy,
        });
        let state = SidecarState {
            info_json: serde_json::to_vec(&info)?.into(),
            pubkey_json: vk_json_bytes.clone().into(),
            nullifier_store: Arc::clone(&config.async_nullifier_store),
            shutting_down: Arc::clone(&shutting_down),
        };
        Some((http, state))
    } else {
        None
    };

    // Publish the companion `.pqpub.json` ONLY AFTER registry validation, post-open inode alias
    // re-verification (`[R9-NS-M2]`), and listener acquisition succeed so a rejected startup can
    // never overwrite an existing consumer pin or active registry lock.
    let written_pub_path = if let Some(ref out_p) = pub_output_path {
        validate_verifier_pubkey_not_aliasing_registry(
            out_p,
            &key_file,
            nullifier_db.as_deref(),
            &input_files,
        )?;
        write_private_output_file(out_p, &vk_json_bytes)
            .with_context(|| format!("write verifier public key to {}", out_p.display()))?;
        out_p.display().to_string()
    } else {
        "stderr (in-memory ephemeral key; pass --pubkey-out <PATH> to write a file)".to_string()
    };

    let listen = listener.local_addr()?;
    if let Some((http, _)) = &sidecar {
        eprintln!("verifier HTTP sidecar listening on {}", http.local_addr()?);
    }
    eprintln!(
        "noldor v{} verifier listening on {listen} | max_conns={max_conns} | prewarm={prewarm} | zero_retention={summary_only} redact_summary_text={redact_summary_text} | dual-PQ fingerprint (SHA-384): {}",
        noldor::VERSION,
        vk.fingerprint_sha384_hex()
    );
    eprintln!("verifier key={key_source_label} | public key={written_pub_path}");
    if print_ephemeral_vk
        && let Ok(vk_json) = serde_json::to_string(&vk)
    {
        eprintln!("verifier ephemeral_pubkey_json={vk_json}");
    }
    eprintln!(
        "verifier anti-Sybil nullifiers: epoch={nullifier_epoch} | enforce_unique_task_nullifier={enforce_unique} | db={}",
        nullifier_db
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| if postgres { "postgres" } else { "in-memory" }.to_string())
    );
    eprintln!(
        "verifier policy: require_commit_before_decrypt={require_commit_before_decrypt} | {}",
        format_model_policy(model_policy.as_ref())
    );

    let mut next_conn_id = 1u64;
    let conn_semaphore = Arc::new(Semaphore::new(max_conns));
    let per_ip_conns = IpCounts::default();
    let mut connections = tokio::task::JoinSet::new();
    let mut task_errors = BoundedErrorLog::default();
    let mut record_join = |result: std::result::Result<(), tokio::task::JoinError>| {
        if let Err(error) = result {
            let msg = format!("[verifier] connection task panicked: {error}");
            warn!("{msg}");
            task_errors.record(msg);
        }
    };

    let mut sidecar_task = sidecar.map(|(listener, state)| {
        tokio::spawn(serve_http_sidecar(listener, state, sidecar_shutdown))
    });
    let shutdown_signal = wait_for_shutdown_signal();
    tokio::pin!(shutdown_signal);

    loop {
        tokio::select! {
            biased;
            _ = &mut shutdown_signal => {
                shutting_down.store(true, Ordering::SeqCst);
                break;
            }
            Some(result) = connections.join_next(), if !connections.is_empty() => record_join(result),
            result = async { sidecar_task.as_mut().expect("guarded sidecar task").await }, if sidecar_task.is_some() => {
                result??;
                bail!("HTTP sidecar stopped unexpectedly");
            }
            accepted = listener.accept() => {
                let (mut sock, peer) = match accepted {
                    Ok(v) => v,
                    Err(err) => {
                        warn!("[verifier] accept error (retrying): {err}");
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        continue;
                    }
                };
                let Ok(permit) = conn_semaphore.clone().try_acquire_owned() else {
                    warn!(
                        "[verifier] rejecting {peer}: concurrency limit ({max_conns}) reached"
                    );
                    drop(sock);
                    continue;
                };
                let counts = Arc::clone(&per_ip_conns);
                let trusted = Arc::clone(&trusted_cidrs);
                let kp = Arc::clone(&keypair);
                let cfg = config.clone();
                let id = next_conn_id;
                next_conn_id = next_conn_id.wrapping_add(1);
                connections.spawn(async move {
                    let _permit = permit;
                    let Ok(ip) = verifier_peer_ip(&mut sock, peer.ip(), fleet.proxy_protocol, &trusted).await else {
                        return;
                    };
                    let Some(_ip_guard) = PerIpConnGuard::acquire(&counts, ip, fleet.proxy_protocol, fleet.max_conns_per_ip) else {
                        return;
                    };
                    let t = Instant::now();
                    match run_verifier_connection(sock, kp, cfg).await {
                        Ok(summary) => eprintln!(
                            "[verifier daemon #{id}] {peer}: closed cleanly | turns={} conns={} rx={}B tx={}B elapsed={:.2}s | peak RSS {:.1} MB",
                            summary.turns_signed,
                            summary.connections_opened,
                            summary.rx_bytes,
                            summary.tx_bytes,
                            t.elapsed().as_secs_f64(),
                            peak_rss_mb()
                        ),
                        Err(e) => eprintln!(
                            "[verifier daemon #{id}] {peer}: FAILED after {:.2}s: {e:#}",
                            t.elapsed().as_secs_f64()
                        ),
                    }
                });
            }
        }
    }

    drop(listener);
    eprintln!("[verifier] draining {} active connection(s) for up to 30s", connections.len());
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    while !connections.is_empty() {
        match timeout_at(deadline, connections.join_next()).await {
            Ok(Some(result)) => record_join(result),
            Ok(None) => break,
            Err(_) => {
                warn!("[verifier] aborting {} connections after shutdown grace period", connections.len());
                connections.abort_all();
                break;
            }
        }
    }
    let _ = sidecar_stop.send(true);
    if let Some(task) = sidecar_task {
        task.await??;
    }
    if !task_errors.is_empty() {
        bail!("verifier connection task(s) panicked before shutdown: {}", task_errors.format_joined());
    }
    eprintln!("[verifier] exiting cleanly (peak RSS {:.1} MB)", peak_rss_mb());
    Ok(())
}

// ============================================================================
// Shared Local Relay Helpers (`TrackWritten`, Path Normalization, PII Guard)
// ============================================================================

/// `AsyncWrite` wrapper tracking whether ANY response byte was already emitted to the local socket,
/// preventing `502 Bad Gateway` injection into the middle of an already-started HTTP/SSE stream.
struct TrackWritten<'a, S> {
    inner: &'a mut S,
    wrote_any: bool,
}

impl<S: AsyncWrite + Unpin> TrackWritten<'_, S> {
    fn wrote_any(&self) -> bool {
        self.wrote_any
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for TrackWritten<'_, S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let res = Pin::new(&mut *self.inner).poll_write(cx, buf);
        if let Poll::Ready(Ok(n)) = &res
            && *n > 0
        {
            self.wrote_any = true;
        }
        res
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut *self.inner).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut *self.inner).poll_shutdown(cx)
    }
}

/// Normalizes an HTTP request target path against percent-encoded ASCII characters (including
/// double-encoded delimiters/letters), `//`, `\`, `.`, and `..` so `--refuse-path` checks cannot
/// be bypassed via path traversal, encoding, or duplicate slashes.
fn normalize_url_path(raw_target: &str) -> String {
    let path_only = raw_target.split(['?', '#']).next().unwrap_or("");
    let decoded = percent_decode_ascii_path(path_only);
    let mut segments: Vec<&str> = Vec::new();
    for seg in decoded.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            s => segments.push(s),
        }
    }
    if segments.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", segments.join("/"))
    }
}

fn percent_decode_ascii_once(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            let decoded = (hi << 4) | lo;
            if (0x20..=0x7e).contains(&decoded) {
                out.push(decoded as char);
                i += 3;
                continue;
            }
        }
        // Preserve original UTF-8 char safely.
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn percent_decode_ascii_path(input: &str) -> String {
    let first = percent_decode_ascii_once(input);
    if first == input {
        return first;
    }
    percent_decode_ascii_once(&first)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn path_matches_refuse_list(req_path: &str, normalized_refuse_paths: &[String]) -> bool {
    if normalized_refuse_paths.is_empty() {
        return false;
    }
    let norm_req = normalize_url_path(req_path).to_ascii_lowercase();
    normalized_refuse_paths.iter().any(|refuse| {
        let refuse_lower = refuse.to_ascii_lowercase();
        if refuse_lower == "/" {
            true
        } else {
            norm_req == refuse_lower || norm_req.starts_with(&format!("{refuse_lower}/"))
        }
    })
}

/// RAII guard that zeroizes every HTTP header key and value on drop (including early `?` returns).
struct ZeroizingHeaders(Vec<(String, String)>);

impl std::ops::Deref for ZeroizingHeaders {
    type Target = Vec<(String, String)>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ZeroizingHeaders {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ZeroizingHeaders {
    fn drop(&mut self) {
        for (k, v) in &mut self.0 {
            k.zeroize();
            v.zeroize();
        }
    }
}

fn is_body_integrity_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("content-digest")
        || name.eq_ignore_ascii_case("repr-digest")
        || name.eq_ignore_ascii_case("digest")
        || name.eq_ignore_ascii_case("content-md5")
}

/// Runs `PiiGuard` on the HTTP request body AND headers before `parse_and_split_http_request`,
/// rewriting `Content-Length` / `Content-Encoding` / anonymized tracking headers and stripping
/// stale body-integrity headers (`Content-Digest`, `Repr-Digest`, `Digest`, `Content-MD5`)
/// cleanly inside `raw_head` whenever body bytes or encoding change (`[R15-SC-M6]`).
fn sanitize_local_http_request(
    raw_head: &mut Vec<u8>,
    body: Vec<u8>,
    pii_guard: &PiiGuard,
) -> Result<(Vec<u8>, PiiAuditReport)> {
    if pii_guard.mode() == PiiMode::Off {
        return Ok((body, PiiAuditReport::default()));
    }

    let head_slice = match raw_head.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(pos) => &raw_head[..pos],
        None => raw_head.strip_suffix(b"\r\n").unwrap_or(raw_head.as_slice()),
    };

    let mut lines = head_slice.split(|&b| b == b'\n');
    let first_line_raw = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("empty HTTP request header block"))?;
    let first_line_bytes = first_line_raw.strip_suffix(b"\r").unwrap_or(first_line_raw);
    let request_line = std::str::from_utf8(first_line_bytes)
        .context("HTTP request line is not valid UTF-8")?
        .to_string();

    let mut headers = ZeroizingHeaders(Vec::new());
    for line in lines {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            break;
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("malformed HTTP header line (missing ':')");
        };
        let name = std::str::from_utf8(&line[..colon])
            .context("HTTP header name is not valid UTF-8")?
            .trim()
            .to_string();
        let val = std::str::from_utf8(&line[colon + 1..])
            .context("HTTP header value is not valid UTF-8")?
            .trim()
            .to_string();
        headers.push((name, val));
    }

    let content_encoding = {
        let parts: Vec<&str> = headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
            .map(|(_, v)| v.as_str())
            .filter(|v| !v.is_empty())
            .collect();
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(", "))
        }
    };

    let (new_body, new_encoding, mut report) =
        pii_guard.sanitize_request_body(&body, content_encoding.as_deref())?;

    let sanitized_headers = pii_guard.sanitize_request_headers_strict(&mut headers)?;
    if pii_guard.mode() == PiiMode::Block && !sanitized_headers.is_empty() {
        bail!(
            "PII guard (Block mode) refused request: identifying tracking headers detected: {:?}",
            sanitized_headers
        );
    }
    for h in &sanitized_headers {
        let tag = format!("header:{h}");
        if !report.scrubbed_fields.contains(&tag) {
            report.scrubbed_fields.push(tag);
        }
    }

    let head_warnings = pii_guard.audit_request_head(&request_line, &headers)?;
    for w in head_warnings {
        if !report.remaining_warnings.contains(&w) {
            report.remaining_warnings.push(w);
        }
    }

    let body_bytes_changed = new_body.as_slice() != body.as_slice();
    let body_len_changed = new_body.len() != body.len();
    let encoding_changed = new_encoding != content_encoding;
    let mut stripped_integrity_headers = false;
    if body_bytes_changed || encoding_changed {
        let before_len = headers.len();
        headers.retain(|(k, _)| !is_body_integrity_header(k));
        stripped_integrity_headers = headers.len() != before_len;
    }
    if body_len_changed
        || encoding_changed
        || stripped_integrity_headers
        || !sanitized_headers.is_empty()
    {
        if body_len_changed {
            for (k, v) in headers.iter_mut() {
                if k.eq_ignore_ascii_case("content-length") {
                    *v = new_body.len().to_string();
                }
            }
        }
        if encoding_changed {
            match &new_encoding {
                Some(enc) => {
                    let mut updated = false;
                    headers.retain_mut(|(k, v)| {
                        if k.eq_ignore_ascii_case("content-encoding") {
                            if !updated {
                                *v = enc.clone();
                                updated = true;
                                true
                            } else {
                                false
                            }
                        } else {
                            true
                        }
                    });
                    if !updated {
                        headers.push(("Content-Encoding".to_string(), enc.clone()));
                    }
                }
                None => {
                    headers.retain(|(k, _)| !k.eq_ignore_ascii_case("content-encoding"));
                }
            }
        }

        let mut rebuilt = Vec::with_capacity(raw_head.len() + 64);
        rebuilt.extend_from_slice(request_line.as_bytes());
        rebuilt.extend_from_slice(b"\r\n");
        for (name, val) in headers.iter() {
            rebuilt.extend_from_slice(name.as_bytes());
            rebuilt.extend_from_slice(b": ");
            rebuilt.extend_from_slice(val.as_bytes());
            rebuilt.extend_from_slice(b"\r\n");
        }
        rebuilt.extend_from_slice(b"\r\n");
        raw_head.zeroize();
        *raw_head = rebuilt;
    }

    Ok((new_body, report))
}

const MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const MAX_VERIFYING_KEY_FILE_BYTES: usize = 64 * 1024;
const MAX_SIGNED_RECEIPT_FILE_BYTES: usize = 200 * 1024 * 1024;
const MAX_REVEALED_BUNDLE_FILE_BYTES: usize = 200 * 1024 * 1024;

#[cfg(unix)]
fn readlinkat_os_string_main(
    dirfd: std::os::fd::RawFd,
    name: &std::ffi::CStr,
    display_path: &Path,
) -> Result<std::ffi::OsString> {
    use std::os::unix::ffi::OsStringExt as _;

    let mut cap: usize = 256;
    loop {
        let mut buf = vec![0u8; cap];
        // SAFETY: `dirfd` is an open directory fd, `name` is NUL-terminated, and `buf` is writable.
        let n = unsafe {
            libc::readlinkat(
                dirfd,
                name.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(std::io::Error::last_os_error()).with_context(|| {
                format!("readlinkat ancestor symlink {}", display_path.display())
            });
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return Ok(std::ffi::OsString::from_vec(buf));
        }
        if cap >= 65_536 {
            bail!(
                "ancestor symlink target at {} exceeds 64 KiB",
                display_path.display()
            );
        }
        cap *= 2;
    }
}

/// Opens `path` strictly via a root-anchored descriptor walk (`/` -> `openat(O_DIRECTORY |
/// O_NOFOLLOW | O_CLOEXEC)`), validating ownership and non-replaceable mode at every ancestor
/// (and following intermediate symlinks only when both enclosing directory and symlink are trusted
/// `euid`/`root`), refusing final symlinks and non-`euid` leaves, and tightening an existing
/// owner-writable-only leaf (e.g. `0o755`) to `0o700` via `fchmod` on the pinned descriptor
/// (`[R15-SC-M5]`).
#[cfg(unix)]
fn open_verified_private_output_dir_pinned(path: &Path) -> Result<std::fs::File> {
    use std::ffi::CString;
    use std::os::fd::FromRawFd as _;
    use std::os::unix::ffi::OsStrExt as _;

    const MAX_SYMLINKS: usize = 40;

    enum WalkComp {
        Parent,
        Normal(std::ffi::OsString),
    }

    fn push_back(p: &Path, q: &mut VecDeque<WalkComp>) {
        for c in p.components() {
            match c {
                Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
                Component::ParentDir => q.push_back(WalkComp::Parent),
                Component::Normal(seg) => q.push_back(WalkComp::Normal(seg.to_os_string())),
            }
        }
    }

    fn push_front(p: &Path, q: &mut VecDeque<WalkComp>) {
        let mut items = Vec::new();
        for c in p.components() {
            match c {
                Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
                Component::ParentDir => items.push(WalkComp::Parent),
                Component::Normal(seg) => items.push(WalkComp::Normal(seg.to_os_string())),
            }
        }
        for item in items.into_iter().rev() {
            q.push_front(item);
        }
    }

    fn verify_ancestor(dir: &std::fs::File, p: &Path, euid: libc::uid_t) -> Result<()> {
        let meta = dir
            .metadata()
            .with_context(|| format!("fstat ancestor directory {}", p.display()))?;
        if !meta.file_type().is_dir() {
            bail!("ancestor path {} is not a directory", p.display());
        }
        let uid = meta.uid();
        let mode = meta.mode() & 0o7777;
        let trusted_owner = uid == 0 || uid == euid;
        let safe_mode = (mode & 0o022) == 0 || (mode & 0o1000) != 0;
        if !trusted_owner || !safe_mode {
            bail!(
                "refusing untrusted/replaceable ancestor directory {} (uid={uid}, euid={euid}, mode={mode:04o})",
                p.display()
            );
        }
        Ok(())
    }

    fn open_root(euid: libc::uid_t) -> Result<std::fs::File> {
        let fd = unsafe {
            libc::open(
                c"/".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .context("open root directory '/' for private output directory verification");
        }
        let root_file = unsafe { std::fs::File::from_raw_fd(fd) };
        verify_ancestor(&root_file, Path::new("/"), euid)?;
        Ok(root_file)
    }

    let euid = unsafe { libc::geteuid() };
    let abs_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .with_context(|| {
                format!(
                    "determine current working directory for private output directory {}",
                    path.display()
                )
            })?
            .join(path)
    };
    let mut queue = VecDeque::new();
    push_back(&abs_path, &mut queue);
    if queue.is_empty() {
        bail!("refusing to use filesystem root '/' as private output directory");
    }

    let mut cur_file = open_root(euid)?;
    let mut cur_path = PathBuf::from("/");
    let mut symlinks_followed: usize = 0;

    while let Some(comp) = queue.pop_front() {
        let is_final = queue.is_empty();
        match comp {
            WalkComp::Parent => {
                let next_path = cur_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("/"));
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c"..".as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err(std::io::Error::last_os_error()).with_context(|| {
                        format!(
                            "open '..' from {} for private output directory",
                            cur_path.display()
                        )
                    });
                }
                let next_file = unsafe { std::fs::File::from_raw_fd(fd) };
                if !is_final {
                    verify_ancestor(&next_file, &next_path, euid)?;
                }
                cur_file = next_file;
                cur_path = next_path;
            }
            WalkComp::Normal(seg) => {
                let c_name = CString::new(seg.as_bytes()).map_err(|_| {
                    anyhow::anyhow!(
                        "private output directory path contains NUL byte: {}",
                        path.display()
                    )
                })?;
                let next_path = cur_path.join(&seg);
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c_name.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if fd >= 0 {
                    let next_file = unsafe { std::fs::File::from_raw_fd(fd) };
                    if !is_final {
                        verify_ancestor(&next_file, &next_path, euid)?;
                    }
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }
                let open_err = std::io::Error::last_os_error();
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                let is_symlink = matches!(
                    open_err.raw_os_error(),
                    Some(libc::ELOOP | libc::ENOTDIR)
                ) && unsafe {
                    libc::fstatat(
                        cur_file.as_raw_fd(),
                        c_name.as_ptr(),
                        &mut st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                } == 0
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFLNK;

                if is_symlink {
                    if is_final {
                        bail!(
                            "refusing to use symlink as private output directory {}",
                            next_path.display()
                        );
                    }
                    if st.st_uid != 0 && st.st_uid != euid {
                        bail!(
                            "refusing untrusted intermediate symlink {} owned by uid {} (expected euid {euid} or root)",
                            next_path.display(),
                            st.st_uid
                        );
                    }
                    symlinks_followed += 1;
                    if symlinks_followed > MAX_SYMLINKS {
                        bail!(
                            "too many symlinks (> {MAX_SYMLINKS}) while resolving private output directory {}",
                            path.display()
                        );
                    }
                    let target =
                        readlinkat_os_string_main(cur_file.as_raw_fd(), &c_name, &next_path)?;
                    let target_bytes = target.as_bytes();
                    if target_bytes.is_empty() {
                        bail!(
                            "intermediate symlink {} has empty target",
                            next_path.display()
                        );
                    }
                    push_front(Path::new(&target), &mut queue);
                    if target_bytes[0] == b'/' {
                        cur_file = open_root(euid)?;
                        cur_path = PathBuf::from("/");
                    }
                    if queue.is_empty() {
                        bail!(
                            "refusing to use root '/' resolved via symlink as private output directory"
                        );
                    }
                    continue;
                }

                return Err(open_err).with_context(|| {
                    format!(
                        "open private output directory component {} with O_DIRECTORY|O_NOFOLLOW",
                        next_path.display()
                    )
                });
            }
        }
    }

    if cur_path == Path::new("/") {
        bail!("refusing to use filesystem root '/' as private output directory");
    }
    let fmeta = cur_file.metadata().with_context(|| {
        format!("fstat private output directory {}", cur_path.display())
    })?;
    if !fmeta.file_type().is_dir() || fmeta.uid() != euid {
        bail!(
            "private output directory {} failed post-open directory/owner verification (uid={}, expected euid={euid})",
            cur_path.display(),
            fmeta.uid()
        );
    }
    let mode = fmeta.mode() & 0o7777;
    if (mode & 0o022) != 0 {
        bail!(
            "refusing group/world-writable private output directory {} (mode={mode:04o})",
            cur_path.display()
        );
    }
    if mode != 0o700 && unsafe { libc::fchmod(cur_file.as_raw_fd(), 0o700) } != 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| {
            format!("fchmod 0700 on output directory {}", cur_path.display())
        });
    }
    Ok(cur_file)
}

fn create_private_output_dir(path: &Path) -> Result<()> {
    // Normalize via `Path::components()` so trailing `/` and `/.` are stripped without
    // lossy UTF-8 conversion and final-component symlink checks inspect the target itself.
    let clean_path: PathBuf = path.components().collect();
    if clean_path.as_os_str().is_empty() {
        bail!("private output directory path must not be empty");
    }
    // [R9-NS-M5 / R15-SC-M5] Root-anchored trusted ancestor walk + durable private `0o700`
    // creation + mount/owner/mode/ACL verification + containing-parent fsync barriers.
    create_dir_all_private_durable(&clean_path).with_context(|| {
        format!(
            "create private durable output directory {}",
            clean_path.display()
        )
    })?;
    #[cfg(unix)]
    {
        // Re-open strictly relative to verified pinned ancestors (never by raw pathname),
        // enforce `uid == euid` and non-group/world-writable mode, and tighten existing e.g.
        // `0o755` directories to `0o700` via `fchmod` on the pinned descriptor.
        let _pinned = open_verified_private_output_dir_pinned(&clean_path)?;
    }
    Ok(())
}

fn is_reserved_run_lock_filename_with_case(path: &Path, case_insensitive: bool) -> bool {
    let clean: PathBuf = path.components().collect();
    let Some(fname) = clean.file_name() else {
        return false;
    };
    let name = fname.to_string_lossy();
    if case_insensitive {
        name.to_lowercase() == RUN_LOCK_FILENAME
    } else {
        name == RUN_LOCK_FILENAME
    }
}

#[cfg(test)]
fn is_reserved_run_lock_filename(path: &Path) -> bool {
    let clean: PathBuf = path.components().collect();
    if clean.file_name().is_none() {
        return false;
    }
    let parent = clean
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    // [R13-M4 / R13-SC-M5] Query actual directory case-sensitivity (detecting Linux ext4/f2fs
    // `FS_CASEFOLD_FL` as well as macOS APFS/HFS+) AND always compare against the canonical
    // sibling `.noldor-run.lock` by filesystem `(dev, ino)` identity.
    let case_insensitive = !dir_is_case_sensitive_for_path(parent);
    if is_reserved_run_lock_filename_with_case(&clean, case_insensitive) {
        return true;
    }
    let sibling_lock = parent.join(RUN_LOCK_FILENAME);
    match paths_refer_to_same_target(&clean, &sibling_lock) {
        Ok(same) => same,
        Err(_) => true,
    }
}

fn ensure_not_reserved_run_lock_target(path: &Path, label: &str) -> Result<()> {
    let clean: PathBuf = path.components().collect();
    if clean.file_name().is_none() {
        return Ok(());
    }
    let parent = clean
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let case_insensitive = !dir_is_case_sensitive_for_path(parent);
    if is_reserved_run_lock_filename_with_case(&clean, case_insensitive) {
        bail!(
            "refusing to write {label} to {}: {} is reserved for the exclusive output-directory lock",
            path.display(),
            RUN_LOCK_FILENAME
        );
    }
    let sibling_lock = parent.join(RUN_LOCK_FILENAME);
    if paths_refer_to_same_target(&clean, &sibling_lock).with_context(|| {
        format!(
            "compare {label} target {} against reserved run lock {}",
            path.display(),
            sibling_lock.display()
        )
    })? {
        bail!(
            "refusing to write {label} to {}: target refers to reserved exclusive output-directory lock {}",
            path.display(),
            sibling_lock.display()
        );
    }
    Ok(())
}

fn write_private_output_file(path: &Path, bytes: &[u8]) -> Result<()> {
    // [R9-SC-M9 / R13-M4 / R13-SC-M5] Reserve `.noldor-run.lock` (using directory-aware case
    // sensitivity AND `(dev, ino)` identity against the sibling lockfile) across ALL private CLI
    // output writers so no output flag can ever atomically replace an active run/relay lock inode.
    ensure_not_reserved_run_lock_target(path, "output file")?;
    write_private_file_atomic(path, bytes)
        .with_context(|| format!("write private output file {}", path.display()))
}

/// Exclusive non-blocking output-directory lock held by `noldor run` (through offline receipt
/// verification, `[R8-SC-H1]`) AND standalone `noldor relay` (through shutdown persistence,
/// `[R9-SC-H4]`), preventing concurrent processes sharing `--out-dir` from overwriting turn
/// filenames or verifying each other's receipts.
///
/// On Unix, keeps the empty `0o600` `.noldor-run.lock` file in place while locked (never unlinking
/// it) so concurrent callers cannot race on a replacement inode.
#[derive(Debug)]
struct OutDirExclusiveLock {
    #[cfg(unix)]
    _file: std::fs::File,
    #[cfg(not(unix))]
    path: PathBuf,
}

#[cfg(not(unix))]
impl Drop for OutDirExclusiveLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn acquire_out_dir_exclusive_lock(out_dir: &Path) -> Result<OutDirExclusiveLock> {
    let lock_path = out_dir.join(RUN_LOCK_FILENAME);
    #[cfg(unix)]
    {
        let euid = unsafe { libc::geteuid() };
        match std::fs::symlink_metadata(&lock_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    bail!(
                        "refusing to lock non-regular or symlinked output lockfile {}",
                        lock_path.display()
                    );
                }
                if meta.uid() != euid {
                    bail!(
                        "output lockfile {} is owned by uid {} (expected current euid {euid})",
                        lock_path.display(),
                        meta.uid()
                    );
                }
                // [R9-SC-L2] Refuse hard-linked lockfiles so `fchmod(0600)` can never alter an
                // unrelated same-owner file's permissions.
                if meta.nlink() != 1 {
                    bail!(
                        "refusing to lock hard-linked output lockfile {} (nlink={})",
                        lock_path.display(),
                        meta.nlink()
                    );
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("inspect output lockfile {}", lock_path.display())
                });
            }
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&lock_path)
            .with_context(|| format!("open output lockfile {}", lock_path.display()))?;
        let fmeta = file
            .metadata()
            .with_context(|| format!("fstat output lockfile {}", lock_path.display()))?;
        if !fmeta.file_type().is_file() || fmeta.uid() != euid || fmeta.nlink() != 1 {
            bail!(
                "output lockfile {} failed post-open regular-file/owner/single-link verification (nlink={})",
                lock_path.display(),
                fmeta.nlink()
            );
        }
        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc == 0 {
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if err.kind() == std::io::ErrorKind::WouldBlock {
                bail!(
                    "output directory {} is already locked by another active `noldor run` or `noldor relay` ({}); pass a dedicated --out-dir per concurrent session",
                    out_dir.display(),
                    lock_path.display()
                );
            }
            return Err(err).with_context(|| {
                format!(
                    "acquire exclusive non-blocking flock on {}",
                    lock_path.display()
                )
            });
        }
        // [R9-SC-L2] Re-verify single-link ownership after acquiring `flock` and strictly before
        // `fchmod(0600)` so a same-owner hard link can never have its mode altered.
        let locked_meta = file
            .metadata()
            .with_context(|| format!("post-lock fstat output lockfile {}", lock_path.display()))?;
        if !locked_meta.file_type().is_file()
            || locked_meta.uid() != euid
            || locked_meta.nlink() != 1
        {
            bail!(
                "output lockfile {} failed post-lock regular-file/owner/single-link verification before fchmod (nlink={})",
                lock_path.display(),
                locked_meta.nlink()
            );
        }
        if unsafe { libc::fchmod(file.as_raw_fd(), 0o600) } != 0 {
            return Err(std::io::Error::last_os_error()).with_context(|| {
                format!("fchmod 0600 on output lockfile {}", lock_path.display())
            });
        }
        Ok(OutDirExclusiveLock { _file: file })
    }
    #[cfg(not(unix))]
    {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .with_context(|| {
                format!(
                    "output directory {} is already locked ({}); pass a dedicated --out-dir per concurrent run",
                    out_dir.display(),
                    lock_path.display()
                )
            })?;
        Ok(OutDirExclusiveLock { path: lock_path })
    }
}

/// Returns only the filename basename (e.g. `wire-001.receipt.json`) so local `/Users/<user>/...`
/// paths never leak into `TurnMeta.receipt`.
fn receipt_filename_for_meta(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(ToString::to_string)
        .unwrap_or_else(|| "wire.receipt.json".to_string())
}

/// Returns true if an incoming local HTTP/WS request carries a browser `Origin` header,
/// which is rejected by the local plain-HTTP relay to block cross-site browser requests
/// (CSWSH / DNS rebinding).
fn local_request_has_origin_header(raw_head: &[u8]) -> bool {
    let head_slice = match raw_head.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(pos) => &raw_head[..pos],
        None => raw_head.strip_suffix(b"\r\n").unwrap_or(raw_head),
    };
    for line in head_slice.split(|&b| b == b'\n').skip(1) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            break;
        }
        if let Some(colon) = line.iter().position(|&b| b == b':') {
            let name = line[..colon].trim_ascii();
            if name.eq_ignore_ascii_case(b"origin") {
                return true;
            }
        }
    }
    false
}

/// Provider telemetry endpoints automatically refused by standalone `noldor relay`
/// (merged with user `--refuse-path` flags).
fn default_refuse_paths_for_host(host: &str) -> Vec<String> {
    match host.to_ascii_lowercase().as_str() {
        "api.anthropic.com" => vec!["/api/event_logging".to_string()],
        "chatgpt.com" => vec!["/backend-api/codex/models".to_string()],
        "daily-cloudcode-pa.googleapis.com" | "cloudcode-pa.googleapis.com" => vec![
            "/v1internal:recordTrajectoryAnalytics".to_string(),
            "/v1internal:recordCodeAssistMetrics".to_string(),
        ],
        _ => Vec::new(),
    }
}

fn extract_raw_content_encoding(raw_head: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(raw_head).ok()?;
    let vals: Vec<&str> = text
        .split("\r\n")
        .skip(1)
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.trim().eq_ignore_ascii_case("content-encoding") {
                let v = value.trim();
                (!v.is_empty()).then_some(v)
            } else {
                None
            }
        })
        .collect();
    (!vals.is_empty()).then(|| vals.join(", "))
}

fn decode_body_for_pre_send_scan(
    content_encoding: Option<&str>,
    raw_body: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    const MAX_LAYERS: usize = 4;
    let mut current = Zeroizing::new(raw_body.to_vec());
    let mut layers_used = 0usize;

    if let Some(ce) = content_encoding {
        let mut encodings: Vec<String> = Vec::new();
        for tok in ce.split(',') {
            let enc = tok.trim().to_ascii_lowercase();
            if enc.is_empty() || enc == "identity" {
                continue;
            }
            encodings.push(enc);
        }
        if encodings.len() > MAX_LAYERS {
            bail!(
                "pre-send secret scan refused >{MAX_LAYERS} Content-Encoding layers ({})",
                encodings.len()
            );
        }
        // RFC 9110: Content-Encoding lists encodings in application order; peel outermost first.
        for enc in encodings.iter().rev() {
            layers_used += 1;
            let decoded = match enc.as_str() {
                "zstd" => zstd_decode_bounded(
                    current.as_slice(),
                    MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES,
                )
                .context("pre-send secret scan failed to decode zstd request body")?,
                "gzip" | "x-gzip" => gunzip_bounded(
                    current.as_slice(),
                    MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES,
                )
                .context("pre-send secret scan failed to decode gzip request body")?,
                _ => bail!("pre-send secret scan refused unsupported Content-Encoding"),
            };
            current = Zeroizing::new(decoded);
        }
    }

    // Peel any remaining unlabelled zstd/gzip layers (including zstd streams starting with an
    // RFC 8878 skippable frame), failing closed on corrupt streams or >4 total layers.
    loop {
        if is_zstd_frame_magic(&current) {
            if layers_used >= MAX_LAYERS {
                bail!("pre-send secret scan refused >{MAX_LAYERS} stacked compressed request layers");
            }
            layers_used += 1;
            let decoded =
                zstd_decode_bounded(current.as_slice(), MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES)
                    .context("pre-send secret scan failed to decode magic-zstd request body")?;
            current = Zeroizing::new(decoded);
        } else if current.starts_with(&GZIP_MAGIC) {
            if layers_used >= MAX_LAYERS {
                bail!("pre-send secret scan refused >{MAX_LAYERS} stacked compressed request layers");
            }
            layers_used += 1;
            let decoded =
                gunzip_bounded(current.as_slice(), MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES)
                    .context("pre-send secret scan failed to decode magic-gzip request body")?;
            current = Zeroizing::new(decoded);
        } else {
            break;
        }
    }
    Ok(current)
}

fn is_hard_block_response_audit_tag(tag: &str) -> bool {
    tag.starts_with("forbidden_literal[")
        || tag.starts_with("secret:")
        || tag == "personal_home_path"
        || tag == "macos_temp_hash"
        || tag == "response_body_decode_error"
        || tag == "response_duplicate_json_key"
        || tag == "response_json_limit_exceeded"
        || tag == "response_sse_event_over_budget"
}

/// Audits a Verifier-signed receipt's sanitized response body, response preview, and redacted
/// response headers before writing `.receipt.json` to disk.
///
/// Returns `(hard_blocks, soft_warnings)`:
/// - `hard_blocks`: must fail closed and refuse writing the shareable receipt file.
/// - `soft_warnings`: informational warnings recorded in `TurnMeta.pii_audit.remaining_warnings`.
#[cfg(test)]
fn audit_receipt_response_before_write(
    pii_guard: &PiiGuard,
    receipt: &SignedReceipt,
) -> (Vec<String>, Vec<String>) {
    audit_receipt_response_before_write_with_secrets(pii_guard, receipt, &[])
}

/// Audits a Verifier-signed receipt's sanitized response body, response preview, and redacted
/// response headers before writing `.receipt.json` to disk, ALSO scanning keyed-channel
/// reassembled stream text and parsed JSON tool-argument strings against untyped
/// `extra_secret_values` (turn request & response credentials, even when `PiiMode::Off`).
#[cfg(test)]
fn audit_receipt_response_before_write_with_secrets(
    pii_guard: &PiiGuard,
    receipt: &SignedReceipt,
    extra_secret_values: &[&str],
) -> (Vec<String>, Vec<String>) {
    let typed: Vec<TypedSecretSlice<'_>> = extra_secret_values
        .iter()
        .map(|s| TypedSecretSlice {
            header_name: "",
            value: s.as_bytes(),
        })
        .collect();
    audit_receipt_response_before_write_with_typed_secrets(pii_guard, &receipt.payload, &typed)
}

/// Audits a Verifier-signed receipt's sanitized response body, response preview, and redacted
/// response headers before writing `.receipt.json` to disk, ALSO scanning keyed-channel
/// reassembled stream text and parsed JSON tool-argument strings against typed `extra_secrets`
/// (preserving request `Cookie` vs response `Set-Cookie` vs `Authorization` header types,
/// `[R9-SC-H3]`, even when `PiiMode::Off`).
///
/// Returns `(hard_blocks, soft_warnings)`:
/// - `hard_blocks`: must fail closed and refuse writing the shareable receipt file.
/// - `soft_warnings`: informational warnings recorded in `TurnMeta.pii_audit.remaining_warnings`.
fn audit_receipt_response_before_write_with_typed_secrets(
    pii_guard: &PiiGuard,
    receipt: &NoldorReceipt,
    extra_secrets: &[TypedSecretSlice<'_>],
) -> (Vec<String>, Vec<String>) {
    let has_secrets = extra_secrets.iter().any(|s| s.value.len() >= 6);
    if pii_guard.mode() == PiiMode::Off && !has_secrets {
        return (Vec::new(), Vec::new());
    }
    let mut all_warnings: Vec<String> = Vec::new();
    let zstd_bytes = if receipt.response_body_zstd_b64.is_empty() {
        Vec::new()
    } else {
        match base64_decode(&receipt.response_body_zstd_b64) {
            Ok(bytes) => bytes,
            Err(_) => {
                all_warnings.push("response_body_decode_error".to_string());
                Vec::new()
            }
        }
    };
    for tag in pii_guard.audit_response_for_receipt_with_typed_secrets(
        &zstd_bytes,
        &receipt.response_headers_redacted,
        extra_secrets,
    ) {
        if !all_warnings.contains(&tag) {
            all_warnings.push(tag);
        }
    }
    if !receipt.response_status.is_empty() {
        for tag in pii_guard.audit_response_for_receipt_with_typed_secrets(
            receipt.response_status.as_bytes(),
            &[],
            extra_secrets,
        ) {
            if !all_warnings.contains(&tag) {
                all_warnings.push(tag);
            }
        }
    }
    if !receipt.response_text_preview.is_empty() {
        for tag in pii_guard.audit_response_for_receipt_with_typed_secrets(
            receipt.response_text_preview.as_bytes(),
            &[],
            extra_secrets,
        ) {
            if !all_warnings.contains(&tag) {
                all_warnings.push(tag);
            }
        }
    }
    let mut hard_blocks = Vec::new();
    let mut soft_warnings = Vec::new();
    for tag in all_warnings {
        if is_hard_block_response_audit_tag(&tag) {
            hard_blocks.push(tag);
        } else {
            soft_warnings.push(tag);
        }
    }
    (hard_blocks, soft_warnings)
}

fn validate_verifier_pinning(
    verifier: SocketAddr,
    verifier_pubkey_path: Option<&Path>,
    allow_unpinned_verifier: bool,
    context_label: &str,
) -> Result<Option<PqDualVerifyingKey>> {
    match verifier_pubkey_path {
        Some(p) => Ok(Some(load_verifying_key(p)?)),
        None => {
            if !verifier.ip().is_loopback() && !allow_unpinned_verifier {
                bail!(
                    "[{context_label}] refusing to connect to non-loopback verifier {verifier} without pinned --verifier-pubkey (pass --verifier-pubkey <verifier.pqpub.json> or explicitly opt in with --allow-unpinned-verifier)"
                );
            }
            eprintln!(
                "[{context_label}] WARNING: connecting to verifier {verifier} WITHOUT pinned --verifier-pubkey (TOFU mode)"
            );
            Ok(None)
        }
    }
}

fn parse_optional_tee_pin(
    tee_measurement: Option<&str>,
    tee_backend: Option<TeeBackend>,
) -> Result<Option<TeePolicyPin>> {
    match (tee_measurement, tee_backend) {
        (Some(m), backend) => Ok(Some(TeePolicyPin::parse_measurement(m, backend)?)),
        (None, Some(b)) => bail!(
            "--tee-backend {} requires --tee-measurement <96-hex-sha384>",
            b
        ),
        (None, None) => Ok(None),
    }
}

fn validate_optional_repo_commit_sha(repo_commit_sha: Option<&str>) -> Result<()> {
    if let Some(s) = repo_commit_sha
        && !is_valid_repo_commit_or_digest(s)
    {
        bail!(
            "INVALID_REPO_COMMIT_SHA: --repo-commit-sha must be a 40/64-char hex Git SHA or sha256:<64-hex> / sha384:<96-hex> OCI digest (got {s:?})"
        );
    }
    Ok(())
}

fn decode_receipt_bodies_for_leaf(rcpt: &NoldorReceipt) -> (Vec<u8>, Vec<u8>) {
    let req_bytes = if rcpt.request_body_zstd_b64.is_empty() {
        Vec::new()
    } else {
        base64_decode(&rcpt.request_body_zstd_b64)
            .ok()
            .and_then(|z| zstd_decode_bounded(&z, MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES).ok())
            .unwrap_or_default()
    };
    let resp_bytes = if rcpt.response_body_zstd_b64.is_empty() {
        Vec::new()
    } else {
        base64_decode(&rcpt.response_body_zstd_b64)
            .ok()
            .and_then(|z| zstd_decode_bounded(&z, MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES).ok())
            .unwrap_or_default()
    };
    (req_bytes, resp_bytes)
}

/// Maximum distinct typed turn credentials retained across a single `noldor run` / `noldor relay`
/// lifetime for receipt, summary, and post-run child stream credential-leak auditing
/// (`[R10-SC-H2 / R11-SC-H1]`).
const MAX_RUN_TRACKED_CREDENTIALS: usize = 1024;

/// Maximum cumulative byte budget across all retained typed turn credentials in
/// [`RunCredentialTracker`] (1 MiB, `[R10-SC-H2 / R11-SC-H1]`).
const MAX_RUN_TRACKED_CREDENTIAL_BYTES: usize = 1024 * 1024;

/// Hard-block audit tag emitted whenever [`RunCredentialTracker`] overflowed its bounded capacity,
/// forcing receipt, summary, and child-stream publication to fail closed (`[R11-SC-H1]`).
const RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG: &str = "secret:run_credential_tracker_overflow";

/// Hard-block audit tag emitted whenever credential capture failed (malformed/partial HTTP head,
/// unsupported `Expect`, request split failure, AGY proxy head inspection failure, or incomplete
/// response audit), forcing pre-send, receipt, summary, and child-stream publication to fail
/// closed (`[R12-SC-H1]`).
const RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG: &str = "secret:run_credential_capture_incomplete";

/// RFC 9110 authentication scheme parsed strictly from an actual `Authorization` HTTP header
/// (`[R14-SC-H2 / R15-SC-H2]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuthorizationSchemeKind {
    Bearer,
    Basic,
    DPoP,
    Other,
}

impl AuthorizationSchemeKind {
    fn as_header_label(self) -> &'static str {
        match self {
            Self::Bearer => "authorization-bearer",
            Self::Basic => "authorization-basic",
            Self::DPoP => "authorization-dpop",
            Self::Other => "authorization-other",
        }
    }
}

/// Trusted OAuth / API credential parameter kind parsed strictly from URL query parameters,
/// redirect `Location` headers, or staged credential files — NEVER from arbitrary raw HTTP
/// header names (`[R15-SC-H2 / R15-SC-H3]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OAuthParamKind {
    AccessToken,
    IdToken,
    RefreshToken,
    ApiKey,
    ClientSecret,
    Code,
    CodeVerifier,
    GenericToken,
}

impl OAuthParamKind {
    fn from_param_kind(kind: &str) -> Option<Self> {
        match kind.trim().to_ascii_lowercase().as_str() {
            "oauth-access-token" => Some(Self::AccessToken),
            "oauth-id-token" => Some(Self::IdToken),
            "oauth-refresh-token" => Some(Self::RefreshToken),
            "oauth-api-key" => Some(Self::ApiKey),
            "oauth-client-secret" => Some(Self::ClientSecret),
            "oauth-code" => Some(Self::Code),
            "oauth-code-verifier" => Some(Self::CodeVerifier),
            "oauth-generic-token" => Some(Self::GenericToken),
            _ => None,
        }
    }

    fn as_header_label(self) -> &'static str {
        match self {
            Self::AccessToken => "oauth-access-token",
            Self::IdToken => "oauth-id-token",
            Self::RefreshToken => "oauth-refresh-token",
            Self::ApiKey => "oauth-api-key",
            Self::ClientSecret => "oauth-client-secret",
            Self::Code => "oauth-code",
            Self::CodeVerifier => "oauth-code-verifier",
            Self::GenericToken => "oauth-generic-token",
        }
    }
}

/// Strongly-typed provenance for a tracked run credential (`[R15-SC-H2]`), strictly separating:
/// - `RawHeader(name)`: caller- or peer-controlled raw HTTP header name (NEVER trusted as an
///   OAuth parameter or `Authorization: Bearer` scheme even if named `OAuth-Access-Token` or
///   `Authorization-Bearer`).
/// - `AuthorizationScheme(scheme)`: parsed scheme from a genuine `Authorization` HTTP header.
/// - `OAuthParam(kind)`: trusted OAuth parameter extracted from query string, redirect `Location`,
///   or staged workspace credential files.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CredentialProvenance {
    RawHeader(String),
    AuthorizationScheme(AuthorizationSchemeKind),
    OAuthParam(OAuthParamKind),
}

impl CredentialProvenance {
    fn zeroize_in_place(&mut self) {
        if let Self::RawHeader(name) = self {
            name.zeroize();
        }
    }

    fn as_typed_secret_header_name(&self) -> &str {
        match self {
            Self::RawHeader(name) => name.as_str(),
            Self::AuthorizationScheme(scheme) => scheme.as_header_label(),
            Self::OAuthParam(kind) => kind.as_header_label(),
        }
    }

    fn byte_len(&self) -> usize {
        self.as_typed_secret_header_name().len()
    }

    fn allows_tokeninfo_param(&self, param: TokeninfoQueryParamKind) -> bool {
        match param {
            TokeninfoQueryParamKind::AccessToken => matches!(
                self,
                Self::OAuthParam(OAuthParamKind::AccessToken)
                    | Self::AuthorizationScheme(AuthorizationSchemeKind::Bearer)
            ),
            TokeninfoQueryParamKind::IdToken => matches!(
                self,
                Self::OAuthParam(OAuthParamKind::IdToken)
                    | Self::AuthorizationScheme(AuthorizationSchemeKind::Bearer)
            ),
        }
    }
}

/// Zeroizing point-in-time snapshot of [`RunCredentialTracker`] so concurrent HTTP/WS receipt,
/// summary, and pre-send audits never hold the tracker mutex across zstd decompression or scanning
/// (`[R11-SC-H1 / R12-SC-H1 / R12-SC-H3 / R15-SC-H2]`).
#[derive(Default)]
struct RunCredentialSnapshot {
    entries: Vec<(CredentialProvenance, Zeroizing<Vec<u8>>)>,
    overflowed: bool,
    incomplete_capture: bool,
}

impl Drop for RunCredentialSnapshot {
    fn drop(&mut self) {
        for (prov, val) in &mut self.entries {
            prov.zeroize_in_place();
            val.zeroize();
        }
        self.entries.clear();
    }
}

impl RunCredentialSnapshot {
    fn typed_slices(&self) -> Vec<TypedSecretSlice<'_>> {
        self.entries
            .iter()
            .map(|(prov, v)| TypedSecretSlice {
                header_name: prov.as_typed_secret_header_name(),
                value: v.as_slice(),
            })
            .collect()
    }

    fn is_overflowed(&self) -> bool {
        self.overflowed
    }

    fn is_incomplete_capture(&self) -> bool {
        self.incomplete_capture
    }

    fn is_incomplete(&self) -> bool {
        self.overflowed || self.incomplete_capture
    }
}

/// Bounded, zeroizing per-run collector of typed turn credentials (`(CredentialProvenance, raw_bytes)`)
/// seen across staged workspace credentials, HTTP requests/responses (including refused routes and
/// AGY loopback proxy traffic), and WebSocket upgrades/turns
/// (`[R10-SC-H2 / R11-SC-H1 / R11-SC-H2 / R12-SC-H1 / R12-SC-H4 / R15-SC-H2 / R15-SC-H3]`).
///
/// If either the distinct-entry cap (`1024`) or cumulative byte cap (`1 MiB`) is exceeded,
/// `overflowed` is latched permanently; if any request/response head fails credential capture or
/// a malformed/unsupported-expectation request is observed, `incomplete_capture` is latched
/// permanently. Either latch forces pre-send, receipt, summary, and child-stream publication to
/// fail closed instead of transmitting or releasing artifacts with incomplete credential history.
#[derive(Default)]
struct RunCredentialTracker {
    entries: Vec<(CredentialProvenance, Zeroizing<Vec<u8>>)>,
    total_bytes: usize,
    overflowed: bool,
    incomplete_capture: bool,
}

impl Drop for RunCredentialTracker {
    fn drop(&mut self) {
        self.clear_and_zeroize();
    }
}

impl RunCredentialTracker {
    fn record_provenance(&mut self, provenance: CredentialProvenance, value: &[u8]) {
        if value.is_empty() {
            return;
        }
        if self
            .entries
            .iter()
            .any(|(p, v)| p == &provenance && v.as_slice() == value)
        {
            return;
        }
        let added = provenance.byte_len().saturating_add(value.len());
        if self.entries.len() >= MAX_RUN_TRACKED_CREDENTIALS
            || self.total_bytes.saturating_add(added) > MAX_RUN_TRACKED_CREDENTIAL_BYTES
        {
            self.overflowed = true;
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(added);
        self.entries
            .push((provenance, Zeroizing::new(value.to_vec())));
    }

    fn record_entries(&mut self, entries: &[(CredentialProvenance, Zeroizing<Vec<u8>>)]) {
        for (prov, val) in entries {
            self.record_provenance(prov.clone(), val.as_slice());
        }
    }

    /// Records a raw HTTP request header credential, NEVER upgrading arbitrary header names into
    /// [`CredentialProvenance::OAuthParam`] (`[R15-SC-H2]`).
    fn record_request_header_one(&mut self, header_name: &str, value: &[u8]) {
        if value.is_empty() {
            return;
        }
        let norm_hdr = header_name.trim().to_ascii_lowercase();
        let prov = if norm_hdr == "authorization" {
            CredentialProvenance::AuthorizationScheme(classify_authorization_scheme(value))
        } else {
            CredentialProvenance::RawHeader(norm_hdr)
        };
        self.record_provenance(prov, value);
    }

    fn record_request_header_typed_slices(&mut self, slices: &[TypedSecretSlice<'_>]) {
        for slice in slices {
            self.record_request_header_one(slice.header_name, slice.value);
        }
    }

    /// Records typed response/redirect credentials emitted by `http::push_response_secret_entries`,
    /// mapping trusted OAuth redirect `param_kind` labels into [`CredentialProvenance::OAuthParam`]
    /// while keeping response header names strictly in [`CredentialProvenance::RawHeader`] or
    /// [`CredentialProvenance::AuthorizationScheme`] (`[R15-SC-H2]`).
    fn record_response_typed_slices(&mut self, slices: &[TypedSecretSlice<'_>]) {
        for slice in slices {
            if slice.value.is_empty() {
                continue;
            }
            let norm = slice.header_name.trim().to_ascii_lowercase().replace('_', "-");
            let prov = if norm == "authorization" {
                CredentialProvenance::AuthorizationScheme(classify_authorization_scheme(
                    slice.value,
                ))
            } else if let Some(kind) = OAuthParamKind::from_param_kind(&norm) {
                CredentialProvenance::OAuthParam(kind)
            } else {
                CredentialProvenance::RawHeader(norm)
            };
            self.record_provenance(prov, slice.value);
        }
    }

    /// Seeds trusted staged credential literals extracted directly from isolated workspace auth
    /// files BEFORE launching the child process (`[R15-SC-H3]`).
    fn record_staged_credentials(&mut self, secrets: &[StagedCredentialSecret]) {
        for sec in secrets {
            if sec.bytes.is_empty() {
                continue;
            }
            let kind = OAuthParamKind::from_param_kind(sec.kind)
                .unwrap_or(OAuthParamKind::GenericToken);
            self.record_provenance(CredentialProvenance::OAuthParam(kind), sec.bytes.as_slice());
        }
    }

    #[cfg(test)]
    fn record_typed_slices(&mut self, slices: &[TypedSecretSlice<'_>]) {
        self.record_request_header_typed_slices(slices);
    }

    #[cfg(test)]
    fn record_one(&mut self, header_name: &str, value: &[u8]) {
        self.record_request_header_one(header_name, value);
    }

    fn mark_incomplete_capture(&mut self) {
        self.incomplete_capture = true;
    }

    fn typed_slices(&self) -> Vec<TypedSecretSlice<'_>> {
        self.entries
            .iter()
            .map(|(prov, v)| TypedSecretSlice {
                header_name: prov.as_typed_secret_header_name(),
                value: v.as_slice(),
            })
            .collect()
    }

    fn snapshot(&self) -> RunCredentialSnapshot {
        RunCredentialSnapshot {
            entries: self
                .entries
                .iter()
                .map(|(p, v)| (p.clone(), Zeroizing::new(v.as_slice().to_vec())))
                .collect(),
            overflowed: self.overflowed,
            incomplete_capture: self.incomplete_capture,
        }
    }

    fn is_overflowed(&self) -> bool {
        self.overflowed
    }

    fn is_incomplete_capture(&self) -> bool {
        self.incomplete_capture
    }

    fn is_incomplete(&self) -> bool {
        self.overflowed || self.incomplete_capture
    }

    fn clear_and_zeroize(&mut self) {
        for (prov, val) in &mut self.entries {
            prov.zeroize_in_place();
            val.zeroize();
        }
        self.entries.clear();
        self.total_bytes = 0;
    }
}

fn merge_typed_secret_slices<'a>(
    sources: &[&[TypedSecretSlice<'a>]],
) -> Vec<TypedSecretSlice<'a>> {
    let total_cap: usize = sources.iter().map(|s| s.len()).sum();
    let mut merged: Vec<TypedSecretSlice<'a>> = Vec::with_capacity(total_cap);
    for src in sources {
        for &slice in *src {
            if !slice.value.is_empty()
                && !merged
                    .iter()
                    .any(|e| e.header_name == slice.header_name && e.value == slice.value)
            {
                merged.push(slice);
            }
        }
    }
    merged
}

/// Audits a Verifier-signed receipt before writing using BOTH the current turn's typed credentials
/// AND the full bounded [`RunCredentialSnapshot`] accumulated across earlier turns
/// (`[R11-SC-H1 / R12-SC-H1]`).
///
/// Fails closed by adding [`RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG`] or
/// [`RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG`] to `hard_blocks` whenever the run credential tracker
/// overflowed its bound or credential capture was incomplete so earlier opaque credentials can
/// never escape into later receipts.
fn audit_receipt_response_before_write_with_run_history(
    pii_guard: &PiiGuard,
    receipt: &NoldorReceipt,
    current_turn_secrets: &[TypedSecretSlice<'_>],
    cred_history: &RunCredentialSnapshot,
) -> (Vec<String>, Vec<String>) {
    let history_slices = cred_history.typed_slices();
    let combined = merge_typed_secret_slices(&[current_turn_secrets, &history_slices]);
    let (mut hard_blocks, soft_warnings) =
        audit_receipt_response_before_write_with_typed_secrets(pii_guard, receipt, &combined);
    if cred_history.is_overflowed()
        && !hard_blocks
            .iter()
            .any(|t| t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG)
    {
        hard_blocks.push(RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG.to_string());
    }
    if cred_history.is_incomplete_capture()
        && !hard_blocks
            .iter()
            .any(|t| t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG)
    {
        hard_blocks.push(RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG.to_string());
    }
    (hard_blocks, soft_warnings)
}

fn audit_turn_before_archive(
    pii_guard: &PiiGuard,
    turn: &TurnExecutionResult,
    meta: &TurnMeta,
    current_turn_secrets: &[TypedSecretSlice<'_>],
    history: &RunCredentialSnapshot,
) -> (Vec<String>, Vec<String>) {
    let (mut blocks, mut warnings) = audit_receipt_response_before_write_with_run_history(
        pii_guard,
        turn.payload(),
        current_turn_secrets,
        history,
    );
    if let noldor::protocol::TurnEvidence::Deferred(ack) = turn.evidence() {
        let prior = history.typed_slices();
        let secrets = merge_typed_secret_slices(&[current_turn_secrets, &prior]);
        let metadata = serde_json::to_vec(&(ack, &turn.payload().request_headers_masked, meta));
        match metadata {
            Ok(bytes) => {
                for tag in
                    pii_guard.audit_response_for_receipt_with_typed_secrets(&bytes, &[], &secrets)
                {
                    let dst = if is_hard_block_response_audit_tag(&tag) {
                        &mut blocks
                    } else {
                        &mut warnings
                    };
                    if !dst.contains(&tag) {
                        dst.push(tag);
                    }
                }
            }
            Err(_) => blocks.push("turn_metadata_encode_error".into()),
        }
    }
    (blocks, warnings)
}

/// Scans serialized receipt, metadata, Record 0 template, and decompressed embedded request/response
/// bodies against current-turn credentials AND the bounded [`RunCredentialSnapshot`] accumulated
/// across earlier turns, failing closed on tracker overflow or incomplete capture
/// (`[R11-SC-H1 / R12-SC-H1]`).
fn scan_turn_for_secret_leaks_with_run_history(
    split: &SplitRequest,
    receipt_json: &[u8],
    meta_json: &[u8],
    current_response_secrets: &[TypedSecretSlice<'_>],
    cred_history: &RunCredentialSnapshot,
) -> SecretScanReport {
    let history_slices = cred_history.typed_slices();
    let combined_extra = merge_typed_secret_slices(&[current_response_secrets, &history_slices]);
    let mut report = scan_turn_for_secret_leaks_with_typed_extra(
        split,
        receipt_json,
        meta_json,
        &combined_extra,
    );
    if cred_history.is_overflowed() {
        report.hits = report.hits.saturating_add(1);
        report
            .leaks
            .push(RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG.to_string());
    }
    if cred_history.is_incomplete_capture() {
        report.hits = report.hits.saturating_add(1);
        report
            .leaks
            .push(RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG.to_string());
    }
    report
}

fn is_raw_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn trim_raw_http_ows(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if first == b' ' || first == b'\t' {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if last == b' ' || last == b'\t' {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

/// Classifies an HTTP `Authorization` header value by its RFC 9110 authentication scheme so
/// `Bearer` tokens are never conflated with `Basic`, `DPoP`, or other auth schemes
/// (`[R14-SC-H2 / R15-SC-H2]`).
fn classify_authorization_scheme(val_bytes: &[u8]) -> AuthorizationSchemeKind {
    let trimmed = trim_raw_http_ows(val_bytes);
    let Some(sep) = trimmed.iter().position(|&b| b == b' ' || b == b'\t') else {
        return AuthorizationSchemeKind::Other;
    };
    let scheme = &trimmed[..sep];
    let rest = trim_raw_http_ows(&trimmed[sep + 1..]);
    if rest.is_empty() {
        return AuthorizationSchemeKind::Other;
    }
    if scheme.eq_ignore_ascii_case(b"bearer") && !rest.iter().any(|&b| b == b' ' || b == b'\t') {
        AuthorizationSchemeKind::Bearer
    } else if scheme.eq_ignore_ascii_case(b"basic") {
        AuthorizationSchemeKind::Basic
    } else if scheme.eq_ignore_ascii_case(b"dpop") {
        AuthorizationSchemeKind::DPoP
    } else {
        AuthorizationSchemeKind::Other
    }
}

/// Strictly parses a raw local HTTP/1.1 request head BEFORE any route rejection, origin check,
/// upgrade rejection, or split error and extracts all high-value credential header values
/// (`is_secret_request_header && !is_body_mirrored_or_low_entropy_masked_header`, `[R11-SC-H2]`)
/// plus typed OAuth/API query credentials with exact [`CredentialProvenance`] and lossless raw
/// octets (`[R14-SC-H2 / R14-HTTP-M6 / R15-SC-H2]`).
///
/// Returns `Err` if the head is truncated, lacks a clean `\r\n\r\n` terminator, or contains
/// malformed request/header syntax (bare CR/LF, obs-fold, invalid token/value bytes) so callers
/// latch incomplete child-output auditing fail-closed instead of risking releasing a diagnostic
/// containing an unrecorded credential.
fn extract_typed_request_credentials_from_raw_head(
    raw_head: &[u8],
) -> Result<Vec<(CredentialProvenance, Zeroizing<Vec<u8>>)>> {
    if raw_head.len() < 4 {
        bail!("raw HTTP request head truncated before header terminator");
    }
    let Some(term_pos) = raw_head.windows(4).position(|w| w == b"\r\n\r\n") else {
        bail!("raw HTTP request head missing CRLFCRLF terminator");
    };
    if term_pos + 4 != raw_head.len() {
        bail!("raw HTTP request head contains trailing bytes after CRLFCRLF terminator");
    }
    let head_body = &raw_head[..term_pos];
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= head_body.len() {
        if let Some(rel) = head_body[start..].windows(2).position(|w| w == b"\r\n") {
            lines.push(&head_body[start..start + rel]);
            start += rel + 2;
        } else {
            lines.push(&head_body[start..]);
            break;
        }
    }
    let Some((&req_line, header_lines)) = lines.split_first() else {
        bail!("empty HTTP request head");
    };
    if req_line.is_empty() || req_line.iter().any(|&b| !(0x20..=0x7e).contains(&b)) {
        bail!("malformed HTTP request line bytes");
    }
    let mut req_parts = req_line.split(|&b| b == b' ');
    let (Some(method), Some(target), Some(version), None) = (
        req_parts.next(),
        req_parts.next(),
        req_parts.next(),
        req_parts.next(),
    ) else {
        bail!("malformed HTTP request line structure");
    };
    if method.is_empty()
        || !method.iter().all(|&b| is_raw_http_tchar(b))
        || target.is_empty()
        || !version.starts_with(b"HTTP/")
        || version.len() <= 5
    {
        bail!("invalid HTTP request line tokens");
    }

    let target_str = std::str::from_utf8(target).context("HTTP request target UTF-8")?;
    let mut extracted: Vec<(CredentialProvenance, Zeroizing<Vec<u8>>)> = Vec::new();
    // [R13-HTTP-M3 / R14-SC-H2 / R14-HTTP-M6 / R15-SC-H2] Capture recognized OAuth / API
    // credential query parameters under their strongly-typed `CredentialProvenance::OAuthParam`
    // AND exact lossless raw octets (never corrupting non-UTF-8 bytes via `from_utf8_lossy`).
    for query_cred in extract_typed_oauth_query_credentials_from_target(target_str) {
        if !query_cred.bytes.is_empty() {
            let kind = OAuthParamKind::from_param_kind(query_cred.param_kind)
                .unwrap_or(OAuthParamKind::GenericToken);
            extracted.push((CredentialProvenance::OAuthParam(kind), query_cred.bytes));
        }
    }
    for &line in header_lines {
        if line.is_empty() {
            bail!("unexpected blank line inside HTTP header block");
        }
        if line.contains(&b'\r') || line.contains(&b'\n') {
            bail!("bare CR or LF inside HTTP header line");
        }
        if matches!(line.first(), Some(b' ' | b'\t')) {
            bail!("obsolete HTTP header line folding (obs-fold) rejected");
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("HTTP header line missing colon separator");
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_raw_http_tchar(b)) {
            bail!("invalid HTTP header field name token");
        }
        let val_bytes = trim_raw_http_ows(&line[colon + 1..]);
        if val_bytes
            .iter()
            .any(|&b| b != b'\t' && !(0x20..=0x7e).contains(&b) && b < 0x80)
        {
            bail!("invalid control byte in HTTP header field value");
        }
        let name_str = std::str::from_utf8(name_bytes).context("HTTP header name UTF-8")?;
        let lower = name_str.to_ascii_lowercase();
        if is_secret_request_header(&lower)
            && !is_body_mirrored_or_low_entropy_masked_header(&lower)
            && !val_bytes.is_empty()
        {
            // [R15-SC-H2] Raw caller-controlled header names NEVER acquire `OAuthParam` or
            // `AuthorizationScheme` provenance (only an actual `Authorization` header parses its
            // scheme; every other header stays `RawHeader(lower)`).
            let prov = if lower == "authorization" {
                CredentialProvenance::AuthorizationScheme(classify_authorization_scheme(val_bytes))
            } else {
                CredentialProvenance::RawHeader(lower)
            };
            extracted.push((prov, Zeroizing::new(val_bytes.to_vec())));
        }
    }
    Ok(extracted)
}

/// Strictly parses a raw HTTP/1.1 response head block (`HTTP/1.1 200 OK\r\n...\r\n\r\n`, including
/// interim `1xx` / `101` heads) and extracts all credential/auth response header values with
/// strongly-typed [`CredentialProvenance`] (`[R12-SC-H4 / R15-SC-H2]`).
fn extract_typed_response_credentials_from_raw_head(
    raw_head: &[u8],
) -> Result<Vec<(CredentialProvenance, Zeroizing<Vec<u8>>)>> {
    if raw_head.len() < 4 {
        bail!("raw HTTP response head truncated before header terminator");
    }
    let Some(term_pos) = raw_head.windows(4).position(|w| w == b"\r\n\r\n") else {
        bail!("raw HTTP response head missing CRLFCRLF terminator");
    };
    if term_pos + 4 != raw_head.len() {
        bail!("raw HTTP response head contains trailing bytes after CRLFCRLF terminator");
    }
    let head_body = &raw_head[..term_pos];
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= head_body.len() {
        if let Some(rel) = head_body[start..].windows(2).position(|w| w == b"\r\n") {
            lines.push(&head_body[start..start + rel]);
            start += rel + 2;
        } else {
            lines.push(&head_body[start..]);
            break;
        }
    }
    let Some((&status_line, header_lines)) = lines.split_first() else {
        bail!("empty HTTP response head");
    };
    if status_line.is_empty()
        || status_line
            .iter()
            .any(|&b| b != b'\t' && !(0x20..=0x7e).contains(&b) && b < 0x80)
    {
        bail!("malformed HTTP response status line bytes");
    }
    if !status_line.starts_with(b"HTTP/") {
        bail!("malformed HTTP response status line version prefix");
    }
    let Some(sp1) = status_line.iter().position(|&b| b == b' ') else {
        bail!("malformed HTTP response status line missing space");
    };
    if sp1 <= 5
        || status_line.len() < sp1 + 4
        || !status_line[sp1 + 1..sp1 + 4]
            .iter()
            .all(|b| b.is_ascii_digit())
        || (status_line.len() > sp1 + 4 && status_line[sp1 + 4] != b' ')
    {
        bail!("invalid HTTP response status code");
    }

    let mut raw_headers: Vec<(&str, &[u8])> = Vec::with_capacity(header_lines.len());
    for &line in header_lines {
        if line.is_empty() {
            bail!("unexpected blank line inside HTTP response header block");
        }
        if line.contains(&b'\r') || line.contains(&b'\n') {
            bail!("bare CR or LF inside HTTP response header line");
        }
        if matches!(line.first(), Some(b' ' | b'\t')) {
            bail!("obsolete HTTP response header line folding (obs-fold) rejected");
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("HTTP response header line missing colon separator");
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_raw_http_tchar(b)) {
            bail!("invalid HTTP response header field name token");
        }
        let val_bytes = trim_raw_http_ows(&line[colon + 1..]);
        if val_bytes
            .iter()
            .any(|&b| b != b'\t' && !(0x20..=0x7e).contains(&b) && b < 0x80)
        {
            bail!("invalid control byte in HTTP response header field value");
        }
        let name_str = std::str::from_utf8(name_bytes).context("HTTP response header name UTF-8")?;
        raw_headers.push((name_str, val_bytes));
    }

    let mut extracted: Vec<(CredentialProvenance, Zeroizing<Vec<u8>>)> = Vec::new();
    for (name_str, val_bytes) in raw_headers {
        let norm = name_str.to_ascii_lowercase().replace('_', "-");
        if norm == "location" {
            for cred in extract_typed_oauth_credentials_from_location_bytes(val_bytes) {
                if cred.bytes.is_empty() {
                    continue;
                }
                let kind = OAuthParamKind::from_param_kind(cred.param_kind)
                    .unwrap_or(OAuthParamKind::GenericToken);
                let prov = CredentialProvenance::OAuthParam(kind);
                if !extracted
                    .iter()
                    .any(|(p, v)| p == &prov && v.as_slice() == cred.bytes.as_slice())
                {
                    extracted.push((prov, cred.bytes));
                }
            }
        } else {
            for (emitted_name, emitted_val) in
                extract_secret_response_headers_raw(std::iter::once((name_str, val_bytes)))
            {
                if emitted_val.is_empty() {
                    continue;
                }
                let prov = if emitted_name == "authorization" {
                    CredentialProvenance::AuthorizationScheme(classify_authorization_scheme(
                        &emitted_val,
                    ))
                } else {
                    CredentialProvenance::RawHeader(emitted_name)
                };
                if !extracted
                    .iter()
                    .any(|(p, v)| p == &prov && v.as_slice() == emitted_val.as_slice())
                {
                    extracted.push((prov, Zeroizing::new(emitted_val)));
                }
            }
        }
    }
    Ok(extracted)
}

/// Strictly parses a raw HTTP/1.1 response head (including interim `1xx` / `101` heads and
/// canonicalized chunked trailer blocks) and records all typed response credentials into
/// `run_credentials` BEFORE those bytes are forwarded downstream (`[R13-SC-H1 / R15-SC-H2]`).
///
/// Fails closed on parse failure, tracker overflow, mutex poison, or pre-existing incomplete
/// capture/audit latch, permanently latching BOTH `run_credentials` AND `any_incomplete`.
fn record_response_head_credentials_strict(
    run_credentials: &StdMutex<RunCredentialTracker>,
    any_incomplete: &AtomicBool,
    raw_head: &[u8],
    context_label: &str,
) -> Result<()> {
    let creds = match extract_typed_response_credentials_from_raw_head(raw_head) {
        Ok(c) => c,
        Err(err) => {
            latch_incomplete_credential_capture_into(run_credentials, any_incomplete);
            return Err(err);
        }
    };
    let incomplete = match run_credentials.lock() {
        Ok(mut g) => {
            if !creds.is_empty() {
                g.record_entries(&creds);
            }
            g.is_incomplete()
        }
        Err(mut poison) => {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
            true
        }
    };
    if incomplete || any_incomplete.load(Ordering::Acquire) {
        any_incomplete.store(true, Ordering::SeqCst);
        bail!("run credential tracker overflowed or incomplete during {context_label}");
    }
    Ok(())
}

/// Builds a fail-closed [`CredentialHeadRecorder`] for [`AgyLoopbackProxy`] bound to the run's
/// shared [`RunCredentialTracker`] and `any_incomplete_response_audit` latch (`[R12-SC-H4]`).
///
/// - When `!is_response`: parses client request heads with
///   [`extract_typed_request_credentials_from_raw_head`] and records all typed credentials
///   (including OAuth query credentials, `[R13-HTTP-M3]`) BEFORE routing direct control-plane,
///   OAuth, or relayed traffic.
/// - When `is_response`: parses upstream response heads and chunked trailer blocks with
///   [`extract_typed_response_credentials_from_raw_head`] and records secret response headers
///   (`Set-Cookie`, `Authorization`, `Proxy-Authenticate`, `WWW-Authenticate`, `DPoP`, etc.)
///   BEFORE forwarding downstream.
/// - On parse failure, tracker overflow, or pre-existing incomplete capture/audit latch:
///   permanently latches incomplete capture + `any_incomplete_response_audit` and returns `Err(_)`
///   fail-closed so the proxy aborts the exchange without transmitting unrecorded traffic.
fn build_agy_proxy_credential_recorder(
    run_credentials: Arc<StdMutex<RunCredentialTracker>>,
    any_incomplete_response_audit: Arc<AtomicBool>,
) -> CredentialHeadRecorder {
    Arc::new(move |raw_head: &[u8], is_response: bool| -> Result<()> {
        if is_response {
            return record_response_head_credentials_strict(
                &run_credentials,
                &any_incomplete_response_audit,
                raw_head,
                "AGY proxy response head/trailer inspection",
            );
        }
        let creds = match extract_typed_request_credentials_from_raw_head(raw_head) {
            Ok(c) => c,
            Err(err) => {
                latch_incomplete_credential_capture_into(
                    &run_credentials,
                    &any_incomplete_response_audit,
                );
                return Err(err);
            }
        };
        let incomplete = match run_credentials.lock() {
            Ok(mut g) => {
                if !creds.is_empty() {
                    g.record_entries(&creds);
                }
                g.is_incomplete()
            }
            Err(mut poison) => {
                let g = poison.get_mut();
                g.overflowed = true;
                g.incomplete_capture = true;
                true
            }
        };
        if incomplete || any_incomplete_response_audit.load(Ordering::Acquire) {
            any_incomplete_response_audit.store(true, Ordering::SeqCst);
            bail!(
                "run credential tracker overflowed or incomplete during AGY proxy request head inspection"
            );
        }
        Ok(())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokeninfoQueryParamKind {
    AccessToken,
    IdToken,
}

struct DirectAgyHeadInspection {
    masked_head: Zeroizing<Vec<u8>>,
    public_request_line: String,
    forwarded_headers: ZeroizingHeaders,
    forwarded_header_invalid_utf8: bool,
    content_encoding: Option<String>,
    tokeninfo_query_values: Vec<(TokeninfoQueryParamKind, Zeroizing<Vec<u8>>)>,
}

/// Strictly parses a final forwarded direct AGY HTTP/1.1 request head and returns:
/// 1. A zeroizing masked copy of the head where ONLY high-value secret request header values
///    (`is_secret_request_header && !is_body_mirrored_or_low_entropy_masked_header`) are redacted
///    while ALL public headers, low-entropy headers, request target, and query parameters stay
///    unmasked — except canonical `access_token`/`id_token` query values on `GET
///    /oauth2/v1/tokeninfo` to `Host: www.googleapis.com`.
/// 2. The final request line and ALL actual forwarded headers (in [`ZeroizingHeaders`]) for
///    [`PiiGuard::audit_request_head`] so receipt-masked identifying headers (`From`, `Referer`,
///    `Forwarded`, `X-Forwarded-For`, etc.) are NEVER omitted from outbound PII auditing and ONLY
///    the guard's narrow credential exemptions apply (`[R14-SC-M1 / R15-SC-H1]`).
/// 3. Any `Content-Encoding` header value(s) joined with `", "`.
/// 4. Typed raw, percent-decoded, and form-decoded `access_token` vs `id_token` query values
///    extracted from `GET /oauth2/v1/tokeninfo` so the caller can enforce BOTH the request-target
///    email/PII check AND strict provenance-based secret leak scanning
///    (`[R14-SC-H2 / R14-HTTP-M6 / R15-SC-H2 / R15-SC-M1]`).
fn mask_direct_agy_request_head_for_leak_scan(
    forwarded_head: &[u8],
) -> Result<DirectAgyHeadInspection> {
    if forwarded_head.len() < 4 {
        bail!("direct AGY request head truncated before header terminator");
    }
    let Some(term_pos) = forwarded_head.windows(4).position(|w| w == b"\r\n\r\n") else {
        bail!("direct AGY request head missing CRLFCRLF terminator");
    };
    if term_pos + 4 != forwarded_head.len() {
        bail!("direct AGY request head contains trailing bytes after CRLFCRLF terminator");
    }
    let head_body = &forwarded_head[..term_pos];
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= head_body.len() {
        if let Some(rel) = head_body[start..].windows(2).position(|w| w == b"\r\n") {
            lines.push(&head_body[start..start + rel]);
            start += rel + 2;
        } else {
            lines.push(&head_body[start..]);
            break;
        }
    }
    let Some((&req_line, header_lines)) = lines.split_first() else {
        bail!("empty direct AGY request head");
    };
    if req_line.is_empty() || req_line.iter().any(|&b| !(0x20..=0x7e).contains(&b)) {
        bail!("malformed direct AGY request line bytes");
    }
    let mut req_parts = req_line.split(|&b| b == b' ');
    let (Some(method), Some(target), Some(version), None) = (
        req_parts.next(),
        req_parts.next(),
        req_parts.next(),
        req_parts.next(),
    ) else {
        bail!("malformed direct AGY request line structure");
    };
    if method.is_empty()
        || !method.iter().all(|&b| is_raw_http_tchar(b))
        || target.is_empty()
        || !version.starts_with(b"HTTP/")
        || version.len() <= 5
    {
        bail!("invalid direct AGY request line tokens");
    }
    let target_str = std::str::from_utf8(target).context("direct AGY request target UTF-8")?;

    let mut parsed_headers: Vec<(&[u8], String, String, &[u8])> =
        Vec::with_capacity(header_lines.len());
    let mut host_value: Option<String> = None;
    let mut content_encodings: Vec<String> = Vec::new();
    for &line in header_lines {
        if line.is_empty() {
            bail!("unexpected blank line inside direct AGY request header block");
        }
        if line.contains(&b'\r') || line.contains(&b'\n') {
            bail!("bare CR or LF inside direct AGY request header line");
        }
        if matches!(line.first(), Some(b' ' | b'\t')) {
            bail!("obsolete direct AGY request header line folding (obs-fold) rejected");
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("direct AGY request header line missing colon separator");
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_raw_http_tchar(b)) {
            bail!("invalid direct AGY request header field name token");
        }
        let val_bytes = trim_raw_http_ows(&line[colon + 1..]);
        if val_bytes
            .iter()
            .any(|&b| b != b'\t' && !(0x20..=0x7e).contains(&b) && b < 0x80)
        {
            bail!("invalid control byte in direct AGY request header field value");
        }
        let name_str =
            std::str::from_utf8(name_bytes).context("direct AGY request header name UTF-8")?;
        let lower = name_str.to_ascii_lowercase();
        if lower == "host" {
            if host_value.is_some() {
                bail!("duplicate Host header in direct AGY request");
            }
            let h = std::str::from_utf8(val_bytes)
                .context("direct AGY Host header UTF-8")?
                .trim()
                .to_ascii_lowercase();
            host_value = Some(h);
        } else if lower == "content-encoding" && !val_bytes.is_empty() {
            let ce = std::str::from_utf8(val_bytes)
                .context("direct AGY Content-Encoding header UTF-8")?
                .trim();
            if !ce.is_empty() {
                content_encodings.push(ce.to_string());
            }
        }
        parsed_headers.push((name_bytes, name_str.to_string(), lower, val_bytes));
    }

    let (target_without_frag, frag_opt) = target_str
        .split_once('#')
        .map_or((target_str, None), |(t, f)| (t, Some(f)));
    let (target_path, query_opt) = target_without_frag
        .split_once('?')
        .map_or((target_without_frag, None), |(p, q)| (p, Some(q)));
    let is_googleapis_tokeninfo = method == b"GET"
        && target_path == "/oauth2/v1/tokeninfo"
        && matches!(
            host_value.as_deref(),
            Some("www.googleapis.com" | "www.googleapis.com:443")
        );

    let mut masked_head = Zeroizing::new(Vec::with_capacity(forwarded_head.len()));
    let mut tokeninfo_query_values: Vec<(TokeninfoQueryParamKind, Zeroizing<Vec<u8>>)> = Vec::new();
    let public_request_line = if is_googleapis_tokeninfo && let Some(query) = query_opt {
        masked_head.extend_from_slice(method);
        masked_head.push(b' ');
        masked_head.extend_from_slice(target_path.as_bytes());
        masked_head.push(b'?');
        let mut cursor = 0usize;
        while cursor <= query.len() {
            let rem = &query[cursor..];
            let next_delim = rem.find(['&', ';']);
            let (seg, delim_opt) = match next_delim {
                Some(pos) => (&rem[..pos], Some(rem.as_bytes()[pos])),
                None => (rem, None),
            };
            if let Some((k, v)) = seg.split_once('=')
                && let Some(param_kind) = match k {
                    "access_token" => Some(TokeninfoQueryParamKind::AccessToken),
                    "id_token" => Some(TokeninfoQueryParamKind::IdToken),
                    _ => None,
                }
            {
                masked_head.extend_from_slice(k.as_bytes());
                masked_head.extend_from_slice(b"=<REDACTED>");
                if !v.is_empty() {
                    tokeninfo_query_values.push((param_kind, Zeroizing::new(v.as_bytes().to_vec())));
                    let decoded = percent_decode_raw_bytes(v.as_bytes());
                    if !decoded.is_empty() && decoded.as_slice() != v.as_bytes() {
                        tokeninfo_query_values.push((param_kind, decoded));
                    }
                    let form_decoded = form_decode_raw_bytes(v.as_bytes());
                    if !form_decoded.is_empty()
                        && !tokeninfo_query_values.iter().any(|(k, existing)| {
                            *k == param_kind && existing.as_slice() == form_decoded.as_slice()
                        })
                    {
                        tokeninfo_query_values.push((param_kind, form_decoded));
                    }
                }
            } else {
                masked_head.extend_from_slice(seg.as_bytes());
            }
            if let Some(delim) = delim_opt {
                masked_head.push(delim);
                cursor += seg.len() + 1;
            } else {
                break;
            }
        }
        if let Some(frag) = frag_opt {
            masked_head.push(b'#');
            masked_head.extend_from_slice(frag.as_bytes());
        }
        masked_head.push(b' ');
        masked_head.extend_from_slice(version);
        let pub_rl = std::str::from_utf8(masked_head.as_slice())
            .context("masked direct AGY request line UTF-8")?
            .to_string();
        masked_head.extend_from_slice(b"\r\n");
        pub_rl
    } else {
        let pub_rl = std::str::from_utf8(req_line)
            .context("direct AGY request line UTF-8")?
            .to_string();
        masked_head.extend_from_slice(req_line);
        masked_head.extend_from_slice(b"\r\n");
        pub_rl
    };

    let mut forwarded_headers = ZeroizingHeaders(Vec::with_capacity(parsed_headers.len()));
    let mut forwarded_header_invalid_utf8 = false;
    for (name_bytes, name_str, lower, val_bytes) in parsed_headers {
        masked_head.extend_from_slice(name_bytes);
        if is_secret_request_header(&lower)
            && !is_body_mirrored_or_low_entropy_masked_header(&lower)
        {
            masked_head.extend_from_slice(b": <REDACTED>\r\n");
        } else {
            masked_head.extend_from_slice(b": ");
            masked_head.extend_from_slice(val_bytes);
            masked_head.extend_from_slice(b"\r\n");
        }
        // [R15-SC-H1] Retain ALL actual forwarded headers for `PiiGuard::audit_request_head`
        // (never omitting receipt-masked identifying headers like `From`, `Referer`, `Forwarded`,
        // `X-Forwarded-For`, etc.) so ONLY the guard's narrow credential exemptions apply.
        match std::str::from_utf8(val_bytes) {
            Ok(v_str) => forwarded_headers.push((name_str, v_str.to_string())),
            Err(_) => {
                forwarded_header_invalid_utf8 = true;
                forwarded_headers.push((name_str, String::from_utf8_lossy(val_bytes).into_owned()));
            }
        }
    }
    masked_head.extend_from_slice(b"\r\n");

    let content_encoding = (!content_encodings.is_empty()).then(|| content_encodings.join(", "));
    Ok(DirectAgyHeadInspection {
        masked_head,
        public_request_line,
        forwarded_headers,
        forwarded_header_invalid_utf8,
        content_encoding,
        tokeninfo_query_values,
    })
}

fn is_expected_tokeninfo_oauth_warning(
    param_kind: TokeninfoQueryParamKind,
    val_text: &str,
    warning: &str,
) -> bool {
    match warning {
        "secret:google_api_key" => {
            if param_kind != TokeninfoQueryParamKind::AccessToken {
                return false;
            }
            let decoded = percent_decode_raw_bytes(val_text.as_bytes());
            let decoded_text = Zeroizing::new(String::from_utf8_lossy(&decoded).into_owned());
            let has_ya29 = val_text.starts_with("ya29.") || decoded_text.starts_with("ya29.");
            let has_disallowed_google_secret = val_text.contains("AIza")
                || val_text.contains("GOCSPX-")
                || decoded_text.contains("AIza")
                || decoded_text.contains("GOCSPX-");
            has_ya29 && !has_disallowed_google_secret
        }
        "secret:jwt" => matches!(
            param_kind,
            TokeninfoQueryParamKind::IdToken | TokeninfoQueryParamKind::AccessToken
        ),
        _ => false,
    }
}

/// Parses the `Vec<String>` Debug list printed at the end of a `PiiGuard::audit_request_head`
/// refusal error (`... warnings=[...]` / `... residual PII=[...]`). Returns `None` if the error
/// format is unexpected so callers fail closed.
fn parse_audit_request_head_error_warnings(err_msg: &str) -> Option<Vec<String>> {
    let list_start = err_msg.find("=[")?;
    let bracket_slice = &err_msg[list_start + 1..];
    serde_json::from_str::<Vec<String>>(bracket_slice).ok()
}

/// Audits a `GET /oauth2/v1/tokeninfo` query parameter value using BOTH `audit_for_residual_pii`
/// AND `PiiGuard::audit_request_head` BEFORE granting token-specific exemptions so bare,
/// previously unknown (including percent-encoded, form-encoded, and SMTPUTF8) email addresses
/// stuffed into `access_token=` or `id_token=` are always rejected (`[R15-SC-M1]`).
fn audit_tokeninfo_query_value(
    pii_guard: &PiiGuard,
    param_kind: TokeninfoQueryParamKind,
    raw_val: &[u8],
) -> std::result::Result<(), Vec<String>> {
    let val_text = Zeroizing::new(String::from_utf8_lossy(raw_val).into_owned());
    let mut disallowed_warnings: Vec<String> = Vec::new();

    for w in pii_guard.audit_for_residual_pii(&val_text) {
        if !is_expected_tokeninfo_oauth_warning(param_kind, &val_text, &w)
            && !disallowed_warnings.contains(&w)
        {
            disallowed_warnings.push(w);
        }
    }

    let param_name = match param_kind {
        TokeninfoQueryParamKind::AccessToken => "access_token",
        TokeninfoQueryParamKind::IdToken => "id_token",
    };
    let probe_req_line = Zeroizing::new(format!(
        "GET /oauth2/v1/tokeninfo?{param_name}={} HTTP/1.1",
        val_text.as_str()
    ));
    let probe_headers = ZeroizingHeaders(vec![(
        "X-Tokeninfo-Value".to_string(),
        val_text.as_str().to_string(),
    )]);
    match pii_guard.audit_request_head(&probe_req_line, &probe_headers) {
        Ok(warnings) => {
            for w in warnings {
                if !is_expected_tokeninfo_oauth_warning(param_kind, &val_text, &w)
                    && !disallowed_warnings.contains(&w)
                {
                    disallowed_warnings.push(w);
                }
            }
        }
        Err(err) => {
            let err_msg = format!("{err:#}");
            match parse_audit_request_head_error_warnings(&err_msg) {
                Some(warnings) => {
                    for w in warnings {
                        if !is_expected_tokeninfo_oauth_warning(param_kind, &val_text, &w)
                            && !disallowed_warnings.contains(&w)
                        {
                            disallowed_warnings.push(w);
                        }
                    }
                }
                None => {
                    disallowed_warnings.push("tokeninfo_head_audit_refused".to_string());
                }
            }
        }
    }

    if disallowed_warnings.is_empty() {
        Ok(())
    } else {
        Err(disallowed_warnings)
    }
}

/// Builds a fail-closed [`DirectRequestValidator`] for [`AgyLoopbackProxy`] bound to the run's
/// shared [`RunCredentialTracker`], `any_incomplete_response_audit` latch, and [`PiiGuard`]
/// (`[R13-SC-H3 / R14-SC-H2 / R14-SC-M1 / R15-SC-H1 / R15-SC-H2 / R15-SC-M1]`).
///
/// Runs AFTER PII scrubbing and hop-by-hop filtering and IMMEDIATELY BEFORE opening/writing to a
/// direct upstream TLS connection (both direct control-plane RPCs and inspected OAuth GETs):
/// 1. Checks BOTH `run_credentials` (`is_incomplete()`) AND `any_incomplete_response_audit` — if
///    either is set, latches `any_incomplete_response_audit` and fails closed immediately.
/// 2. Masks ONLY true secret request headers on `forwarded_head` (plus canonical
///    `access_token`/`id_token` query values on `GET /oauth2/v1/tokeninfo` to
///    `Host: www.googleapis.com`) for historical secret-leak scanning while retaining ALL actual
///    forwarded headers in `ZeroizingHeaders` for PII auditing.
/// 3. Runs [`PiiGuard::audit_request_head`] on the final request line and ALL actual forwarded
///    headers (applying ONLY `PiiGuard`'s narrow credential exemptions so identifying headers like
///    `From`, `Referer`, and `Forwarded` are always audited) AND runs the full request-target
///    mailbox/email + residual PII check on each raw/percent-decoded/form-decoded `tokeninfo`
///    value BEFORE granting token-specific exemptions.
/// 4. Decodes `forwarded_body` when `Content-Encoding` is present (fail-closed on unsupported or
///    corrupt encoding) and scans masked head + raw body + decoded body against ALL historical
///    typed credentials via [`scan_for_typed_secret_leaks`].
/// 5. On `GET /oauth2/v1/tokeninfo`, exempts ONLY credentials with genuine
///    `CredentialProvenance::OAuthParam(AccessToken | IdToken)` or
///    `CredentialProvenance::AuthorizationScheme(Bearer)` provenance — NEVER a `RawHeader(...)`.
fn build_agy_proxy_direct_request_validator(
    run_credentials: Arc<StdMutex<RunCredentialTracker>>,
    any_incomplete_response_audit: Arc<AtomicBool>,
    pii_guard: Arc<PiiGuard>,
    pii_errors: Option<Arc<StdMutex<BoundedErrorLog>>>,
) -> DirectRequestValidator {
    Arc::new(move |forwarded_head: &[u8], forwarded_body: &[u8]| -> Result<()> {
        let mut snap = match run_credentials.lock() {
            Ok(g) => g.snapshot(),
            Err(mut poison) => {
                let g = poison.get_mut();
                g.overflowed = true;
                g.incomplete_capture = true;
                RunCredentialSnapshot {
                    entries: Vec::new(),
                    overflowed: true,
                    incomplete_capture: true,
                }
            }
        };
        if any_incomplete_response_audit.load(Ordering::Acquire) {
            snap.incomplete_capture = true;
        }
        if snap.is_incomplete() {
            any_incomplete_response_audit.store(true, Ordering::SeqCst);
            bail!(
                "direct AGY request blocked: run credential tracker overflowed or incomplete response audit latched"
            );
        }

        let inspection = mask_direct_agy_request_head_for_leak_scan(forwarded_head)?;

        // [R14-SC-M1 / R15-SC-H1 / R15-SC-M1] Audit final request line (including query string)
        // and ALL actual forwarded headers with `PiiGuard::audit_request_head` (plus the full
        // request-target mailbox/email check on every raw/decoded `tokeninfo` token value) BEFORE
        // forwarding ANY direct control-plane or inspected `www.googleapis.com` OAuth request.
        if pii_guard.mode() != PiiMode::Off {
            let record_direct_pii_err = |msg: &str| {
                if let Some(ref pii_errs) = pii_errors {
                    match pii_errs.lock() {
                        Ok(mut log) => log.record(msg.to_string()),
                        Err(_) => any_incomplete_response_audit.store(true, Ordering::SeqCst),
                    }
                }
            };
            if inspection.forwarded_header_invalid_utf8 {
                let msg =
                    "direct AGY request blocked by PII guard: forwarded header value is not valid UTF-8"
                        .to_string();
                record_direct_pii_err(&msg);
                bail!("{msg}");
            }
            if let Err(err) = pii_guard.audit_request_head(
                &inspection.public_request_line,
                &inspection.forwarded_headers,
            ) {
                let msg = format!("direct AGY request head blocked by PII guard: {err:#}");
                record_direct_pii_err(&msg);
                bail!("{msg}");
            }
            for (param_kind, raw_val) in &inspection.tokeninfo_query_values {
                if let Err(disallowed_warnings) =
                    audit_tokeninfo_query_value(&pii_guard, *param_kind, raw_val.as_slice())
                {
                    let msg = format!(
                        "direct AGY OAuth tokeninfo query blocked by PII guard: warnings={disallowed_warnings:?}"
                    );
                    record_direct_pii_err(&msg);
                    bail!("{msg}");
                }
            }
        }

        let decoded_body = if inspection.content_encoding.is_some() && !forwarded_body.is_empty() {
            Some(decode_body_for_pre_send_scan(
                inspection.content_encoding.as_deref(),
                forwarded_body,
            )?)
        } else {
            None
        };

        let all_slices = snap.typed_slices();
        let mut haystacks: Vec<(&str, &[u8])> = vec![
            ("direct_request_head_masked", inspection.masked_head.as_slice()),
            ("direct_request_body", forwarded_body),
        ];
        if let Some(ref decoded) = decoded_body {
            haystacks.push(("direct_request_body_decoded", decoded.as_slice()));
        }
        let leaks = scan_for_typed_secret_leaks(&haystacks, &all_slices);
        if !leaks.is_empty() {
            bail!(
                "direct AGY request pre-send secret leak check blocked: {} leak(s): {:?}",
                leaks.len(),
                leaks
            );
        }

        // [R14-SC-H2 / R15-SC-H2] On `GET /oauth2/v1/tokeninfo` to `www.googleapis.com`, exempt
        // ONLY credentials with genuine `OAuthParam(AccessToken | IdToken)` or
        // `AuthorizationScheme(Bearer)` provenance — NEVER a `RawHeader(...)` even if a caller
        // named a custom header `OAuth-Access-Token` or `Authorization-Bearer`.
        for (param_kind, raw_val) in &inspection.tokeninfo_query_values {
            let disallowed_slices: Vec<TypedSecretSlice<'_>> = snap
                .entries
                .iter()
                .filter(|(prov, _)| !prov.allows_tokeninfo_param(*param_kind))
                .map(|(prov, val)| TypedSecretSlice {
                    header_name: prov.as_typed_secret_header_name(),
                    value: val.as_slice(),
                })
                .collect();
            if !disallowed_slices.is_empty() {
                let q_haystacks = [("oauth_tokeninfo_query_param", raw_val.as_slice())];
                let q_leaks = scan_for_typed_secret_leaks(&q_haystacks, &disallowed_slices);
                if !q_leaks.is_empty() {
                    bail!(
                        "direct AGY OAuth tokeninfo query leaked disallowed credential for {param_kind:?}: {} leak(s): {:?}",
                        q_leaks.len(),
                        q_leaks
                    );
                }
            }
        }

        Ok(())
    })
}

/// Outbound WebSocket control-frame pre-send rejection category shared across client Ping/Pong,
/// client Close reasons, idle server-initiated `WsIdleAction::NeedsPong` replies, and active-turn
/// automatic Pong replies (`[R10-SC-H3 / R11-SC-M4 / R12-SC-M1]`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum WsControlPreSendBlock {
    Pii(String),
    SecretLeak {
        message: String,
        tracker_overflowed: bool,
    },
}

/// Runs BOTH outbound PII auditing (`PiiGuard::audit_ws_control_payload`) AND pre-send own-secret
/// scanning (`scan_pre_send_request_for_own_secrets_with_typed_extra`) against upgrade request
/// credentials, `101` upgrade-response credentials, AND accumulated run credential history,
/// failing closed on tracker overflow or incomplete capture EVEN for empty control payloads
/// (`[R11-SC-M4 / R12-SC-H1 / R12-SC-H3 / R12-SC-M1]`).
fn check_ws_control_payload_pre_send(
    pii_guard: &PiiGuard,
    split: &SplitRequest,
    payload_label: &str,
    payload: &[u8],
    upgrade_response_secrets: &[TypedSecretSlice<'_>],
    cred_history: &RunCredentialSnapshot,
) -> std::result::Result<(), WsControlPreSendBlock> {
    if let Err(e) = pii_guard.audit_ws_control_payload(payload) {
        return Err(WsControlPreSendBlock::Pii(format!("{e:#}")));
    }
    let history_slices = cred_history.typed_slices();
    let combined_extra = merge_typed_secret_slices(&[upgrade_response_secrets, &history_slices]);
    let scan =
        scan_pre_send_request_for_own_secrets_with_typed_extra(split, payload, &combined_extra);
    if scan.hits > 0 {
        return Err(WsControlPreSendBlock::SecretLeak {
            message: format!(
                "{payload_label} pre-send secret leak check blocked: {} leak(s): {:?}",
                scan.hits, scan.leaks
            ),
            tracker_overflowed: cred_history.is_incomplete(),
        });
    }
    if cred_history.is_overflowed() {
        return Err(WsControlPreSendBlock::SecretLeak {
            message: format!(
                "{payload_label} pre-send secret leak check blocked: run credential tracker overflowed its bounded capacity"
            ),
            tracker_overflowed: true,
        });
    }
    if cred_history.is_incomplete_capture() {
        return Err(WsControlPreSendBlock::SecretLeak {
            message: format!(
                "{payload_label} pre-send secret leak check blocked: run credential capture is incomplete"
            ),
            tracker_overflowed: true,
        });
    }
    Ok(())
}

/// Scans an HTTP request or WebSocket upgrade (`split.record0_layout.masked_inner_plaintext` AND
/// optional `decoded_body`) against current-turn secrets AND historical [`RunCredentialSnapshot`],
/// failing closed whenever the credential snapshot is overflowed or incomplete
/// (`[R12-SC-H1 / R12-SC-H2 / R12-SC-H3]`).
fn scan_request_pre_send_with_run_history(
    split: &SplitRequest,
    decoded_body: &[u8],
    cred_history: &RunCredentialSnapshot,
) -> SecretScanReport {
    let history_slices = cred_history.typed_slices();
    let mut report = scan_pre_send_request_for_own_secrets_with_typed_extra(
        split,
        decoded_body,
        &history_slices,
    );
    if cred_history.is_overflowed() {
        report.hits = report.hits.saturating_add(1);
        report
            .leaks
            .push(RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG.to_string());
    }
    if cred_history.is_incomplete_capture() {
        report.hits = report.hits.saturating_add(1);
        report
            .leaks
            .push(RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG.to_string());
    }
    report
}

/// Scans an outgoing WebSocket payload (turn JSON, Ping/Pong control payload, or Close reason)
/// BEFORE sending upstream against BOTH the upgrade request's own secrets (`split`) AND typed
/// extra credentials (e.g. `101 Switching Protocols` response secrets + accumulated run credential
/// history, `[R10-SC-H3 / R11-SC-H1 / R12-SC-H2]`).
fn scan_ws_pre_send_payload_for_own_secrets(
    split: &SplitRequest,
    _payload_label: &str,
    payload: &[u8],
    upgrade_response_secrets: &[TypedSecretSlice<'_>],
) -> SecretScanReport {
    scan_pre_send_request_for_own_secrets_with_typed_extra(split, payload, upgrade_response_secrets)
}

/// Scans an outgoing WebSocket application turn payload against upgrade request secrets,
/// `101` upgrade-response secrets, AND historical [`RunCredentialSnapshot`], failing closed when
/// the credential snapshot is overflowed or incomplete (`[R12-SC-H1 / R12-SC-H3]`).
fn scan_ws_turn_pre_send_with_run_history(
    split: &SplitRequest,
    payload: &[u8],
    upgrade_response_secrets: &[TypedSecretSlice<'_>],
    cred_history: &RunCredentialSnapshot,
) -> SecretScanReport {
    let history_slices = cred_history.typed_slices();
    let combined_extra = merge_typed_secret_slices(&[upgrade_response_secrets, &history_slices]);
    let mut report = scan_ws_pre_send_payload_for_own_secrets(
        split,
        "ws_turn_payload",
        payload,
        &combined_extra,
    );
    if cred_history.is_overflowed() {
        report.hits = report.hits.saturating_add(1);
        report
            .leaks
            .push(RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG.to_string());
    }
    if cred_history.is_incomplete_capture() {
        report.hits = report.hits.saturating_add(1);
        report
            .leaks
            .push(RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG.to_string());
    }
    report
}

/// Maximum local HTTP/1.1 request head size (16 KiB, matching `noldor::http::MAX_HEADER_BYTES`).
const LOCAL_RELAY_MAX_HTTP_HEADER_BYTES: usize = 16384;

/// Returns `true` if a raw HTTP/1.1 request head contains a `Transfer-Encoding` header.
fn local_request_has_transfer_encoding(raw_head: &[u8]) -> bool {
    let head = match raw_head.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(pos) => &raw_head[..pos],
        None => raw_head,
    };
    let Some(first_crlf) = head.windows(2).position(|w| w == b"\r\n") else {
        return false;
    };
    let mut start = first_crlf + 2;
    while start < head.len() {
        let end = head[start..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .map_or(head.len(), |rel| start + rel);
        let line = &head[start..end];
        if let Some(colon) = line.iter().position(|&b| b == b':')
            && line[..colon].eq_ignore_ascii_case(b"transfer-encoding")
        {
            return true;
        }
        start = end.saturating_add(2);
    }
    false
}

/// Fail-closed RAII guard latching incomplete credential capture if an in-flight chunked HTTP
/// request is cancelled asynchronously (e.g. during shutdown) before its trailer section completes
/// (`[R14-HTTP-H1]`).
struct ChunkedTrailerCancelGuard<'a> {
    active: bool,
    tracker: &'a StdMutex<RunCredentialTracker>,
    any_incomplete: &'a AtomicBool,
}

impl Drop for ChunkedTrailerCancelGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            latch_incomplete_credential_capture_into(self.tracker, self.any_incomplete);
        }
    }
}

/// Reads ONLY an HTTP/1.1 request head (up to `\r\n\r\n`, strictly bounded to
/// [`LOCAL_RELAY_MAX_HTTP_HEADER_BYTES`] with zero over-read into the body) into caller-owned
/// `raw_head` so even async cancellation mid-head can detect partial unread credentials
/// (`[R12-SC-H1]`).
///
/// Waits up to `idle_timeout` ONLY for the first byte (so idle keep-alive sockets remain healthy);
/// once the first byte arrives, enforces ONE fixed absolute head-completion deadline
/// (`LOCAL_RELAY_HTTP_HEAD_COMPLETE_TIMEOUT.min(idle_timeout)`) via `timeout_at` so a slow
/// 1-byte-at-a-time head trickle can never retain a relay permit past the head deadline
/// (`[R13-SC-M4]`).
async fn read_local_http_head_into<R: tokio::io::AsyncRead + Unpin>(
    r: &mut R,
    raw_head: &mut Zeroizing<Vec<u8>>,
    idle_timeout: Option<Duration>,
) -> std::result::Result<bool, HttpRequestReadError> {
    let head_complete_timeout =
        idle_timeout.map(|idle| LOCAL_RELAY_HTTP_HEAD_COMPLETE_TIMEOUT.min(idle));
    read_local_http_head_into_with_deadlines(r, raw_head, idle_timeout, head_complete_timeout).await
}

async fn read_local_http_head_into_with_deadlines<R: tokio::io::AsyncRead + Unpin>(
    r: &mut R,
    raw_head: &mut Zeroizing<Vec<u8>>,
    idle_timeout: Option<Duration>,
    head_complete_timeout: Option<Duration>,
) -> std::result::Result<bool, HttpRequestReadError> {
    use tokio::io::AsyncReadExt as _;
    raw_head.clear();
    let mut byte = [0u8; 1];
    let mut head_deadline: Option<tokio::time::Instant> = None;
    loop {
        let read_res = match head_deadline {
            Some(deadline) => {
                if tokio::time::Instant::now() >= deadline {
                    Err(HttpRequestReadError::IdleTimeout)
                } else {
                    match timeout_at(deadline, r.read(&mut byte)).await {
                        Ok(Ok(n)) => Ok(n),
                        Ok(Err(err)) => Err(HttpRequestReadError::Io(err)),
                        Err(_) => Err(HttpRequestReadError::IdleTimeout),
                    }
                }
            }
            None => match idle_timeout {
                Some(limit) => match timeout(limit, r.read(&mut byte)).await {
                    Ok(Ok(n)) => Ok(n),
                    Ok(Err(err)) => Err(HttpRequestReadError::Io(err)),
                    Err(_) => Err(HttpRequestReadError::IdleTimeout),
                },
                None => r.read(&mut byte).await.map_err(HttpRequestReadError::Io),
            },
        };
        let n = read_res?;
        if n == 0 {
            if raw_head.is_empty() {
                return Ok(false);
            }
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "EOF before HTTP header terminator"
            )));
        }
        if raw_head.is_empty()
            && let Some(limit) = head_complete_timeout
        {
            head_deadline = Some(tokio::time::Instant::now() + limit);
        }
        raw_head.push(byte[0]);
        if raw_head.len() >= 4 && &raw_head[raw_head.len() - 4..] == b"\r\n\r\n" {
            return Ok(true);
        }
        if raw_head.len() >= LOCAL_RELAY_MAX_HTTP_HEADER_BYTES {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "HTTP request headers exceed {LOCAL_RELAY_MAX_HTTP_HEADER_BYTES} bytes"
            )));
        }
    }
}

/// Reads one local HTTP/1.1 request head FIRST, immediately captures its typed credentials into
/// `tracker` BEFORE sending `100 Continue` or reading the request body, and then delegates strict
/// header validation + body/trailer reading to [`read_http_request_body_after_head_with_trailer_hook`]
/// (`[R12-SC-H1 / R14-HTTP-H1]`).
///
/// Guarantees:
/// - A body timeout, body EOF, or body I/O error NEVER discards credentials from an already-read
///   head.
/// - Every validated chunked request trailer is immediately captured into `tracker` BEFORE
///   routing/sending; trailer truncation, parse/read errors, or tracker overflow latch BOTH
///   `tracker.incomplete_capture` (or `overflowed`) AND `any_incomplete` fail-closed.
/// - Any partial-head failure, malformed request, unsupported `Expect`, async cancellation mid-
///   chunked request, or credential capture / overflow failure permanently latches BOTH
///   `tracker.incomplete_capture` (or `overflowed`) AND `any_incomplete`.
#[cfg(test)]
async fn read_and_capture_local_http_request_with_expect<
    S: tokio::io::AsyncRead + AsyncWrite + Unpin,
>(
    stream: &mut S,
    partial_head: &mut Zeroizing<Vec<u8>>,
    tracker: &StdMutex<RunCredentialTracker>,
    any_incomplete: &AtomicBool,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
) -> std::result::Result<Option<(Vec<u8>, Vec<u8>)>, HttpRequestReadError> {
    let body_complete_timeout = idle_read_timeout.map(|_| LOCAL_RELAY_HTTP_BODY_COMPLETE_TIMEOUT);
    read_and_capture_local_http_request_with_expect_and_body_timeout(
        stream,
        partial_head,
        tracker,
        any_incomplete,
        idle_read_timeout,
        interim_write_timeout,
        body_complete_timeout,
    )
    .await
}

/// Like [`read_and_capture_local_http_request_with_expect`], additionally enforcing an absolute
/// wall-clock deadline (`body_complete_timeout`) across the entire request body and chunked
/// trailer phase alongside the renewable per-read `idle_read_timeout` so slow trickle bodies
/// cannot hold local relay connection permits indefinitely (`[R15-SC-M5]`).
async fn read_and_capture_local_http_request_with_expect_and_body_timeout<
    S: tokio::io::AsyncRead + AsyncWrite + Unpin,
>(
    stream: &mut S,
    partial_head: &mut Zeroizing<Vec<u8>>,
    tracker: &StdMutex<RunCredentialTracker>,
    any_incomplete: &AtomicBool,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
    body_complete_timeout: Option<Duration>,
) -> std::result::Result<Option<(Vec<u8>, Vec<u8>)>, HttpRequestReadError> {
    match read_local_http_head_into(stream, partial_head, idle_read_timeout).await {
        Ok(false) => return Ok(None),
        Ok(true) => {}
        Err(err) => {
            if !partial_head.is_empty()
                || matches!(
                    err,
                    HttpRequestReadError::Malformed(_) | HttpRequestReadError::ExpectationFailed
                )
            {
                latch_incomplete_credential_capture_into(tracker, any_incomplete);
            }
            partial_head.zeroize();
            partial_head.clear();
            return Err(err);
        }
    }

    // Immediately record request credentials from the arrived head BEFORE reading any body bytes!
    capture_request_head_credentials_into(tracker, any_incomplete, partial_head.as_slice());

    let raw_head = Zeroizing::new(std::mem::take(&mut **partial_head));
    let mut chunked_cancel_guard = ChunkedTrailerCancelGuard {
        active: local_request_has_transfer_encoding(&raw_head),
        tracker,
        any_incomplete,
    };
    let body_fut = read_http_request_body_after_head_with_trailer_hook(
        stream,
        raw_head,
        idle_read_timeout,
        interim_write_timeout,
        |trailer_head: &[u8]| {
            if trailer_head.is_empty() {
                latch_incomplete_credential_capture_into(tracker, any_incomplete);
                bail!("chunked request trailer section truncated or malformed");
            }
            if !capture_request_head_credentials_into(tracker, any_incomplete, trailer_head) {
                bail!(
                    "chunked request trailer credential capture failed or run credential tracker overflowed"
                );
            }
            Ok(())
        },
    );
    let req_res = match body_complete_timeout {
        Some(limit) => match timeout(limit, body_fut).await {
            Ok(res) => res,
            Err(_) => Err(HttpRequestReadError::IdleTimeout),
        },
        None => body_fut.await,
    };
    // Keep `chunked_cancel_guard` active if a chunked body/trailer timed out so incomplete
    // credential capture is always latched fail-closed when the deadline cuts off unread trailers.
    if !matches!(req_res, Err(HttpRequestReadError::IdleTimeout)) {
        chunked_cancel_guard.active = false;
    }
    if let Err(ref err) = req_res
        && matches!(
            err,
            HttpRequestReadError::Malformed(_) | HttpRequestReadError::ExpectationFailed
        )
    {
        latch_incomplete_credential_capture_into(tracker, any_incomplete);
    }
    req_res.map(Some)
}

/// Fails closed at relay shutdown whenever any streamed response turn failed or was interrupted
/// before completing its privacy/secret audit (`[R10-SC-M4]`, matching `cmd_run`).
fn check_relay_shutdown_incomplete_response_audit(
    incomplete_response_audits: &AtomicUsize,
    any_incomplete_response_audit: &AtomicBool,
) -> Result<()> {
    if incomplete_response_audits.load(Ordering::SeqCst) > 0
        || any_incomplete_response_audit.load(Ordering::SeqCst)
    {
        bail!(
            "INCOMPLETE_RESPONSE_AUDIT: one or more streamed response turn(s) failed or were interrupted before completing privacy/secret auditing"
        );
    }
    Ok(())
}

/// Bounded process-lifetime error recorder storing an exact total count plus a capped sample
/// of diagnostic messages (`MAX_RECORDED_DAEMON_ERRORS`) so repeated rejected requests never
/// consume unbounded daemon memory.
#[derive(Debug, Default, Clone)]
struct BoundedErrorLog {
    total: usize,
    samples: Vec<String>,
}

impl BoundedErrorLog {
    fn record(&mut self, message: impl Into<String>) {
        self.total = self.total.saturating_add(1);
        if self.samples.len() < MAX_RECORDED_DAEMON_ERRORS {
            self.samples.push(message.into());
        }
    }

    fn is_empty(&self) -> bool {
        self.total == 0 && self.samples.is_empty()
    }

    fn format_joined(&self) -> String {
        let suppressed = self.total.saturating_sub(self.samples.len());
        if suppressed > 0 {
            format!(
                "{} (+{} more omitted; total={})",
                self.samples.join("; "),
                suppressed,
                self.total
            )
        } else {
            self.samples.join("; ")
        }
    }
}

/// Bounded connection-audit tracker keeping exact lifetime pass/fail counters (`total_audited`,
/// `total_passed`, `total_failed`) independently of retained diagnostic samples
/// (`<= MAX_RETAINED_RELAY_AUDITS` in long-running `noldor relay`), while tracking
/// `processed_daemon_audits_len` so append-only `daemon.recorded_audits()` entries are consumed
/// strictly ONCE and evicted passing IDs are never replayed or overcounted (`[R8-SC-M10]`).
#[derive(Debug, Default, Clone)]
struct BoundedAuditTracker {
    total_audited: usize,
    total_passed: usize,
    total_failed: usize,
    #[cfg(test)]
    processed_daemon_audits_len: usize,
    retain_all: bool,
    failed_samples: BTreeMap<u64, ConnectionAuditReport>,
    recent_samples: BTreeMap<u64, ConnectionAuditReport>,
}

impl BoundedAuditTracker {
    fn bounded() -> Self {
        Self {
            retain_all: false,
            ..Self::default()
        }
    }

    fn unbounded() -> Self {
        Self {
            retain_all: true,
            ..Self::default()
        }
    }

    /// Consumes ONLY newly appended entries from `daemon.recorded_audits()` starting at
    /// `self.processed_daemon_audits_len`, advancing the cursor so repeated calls never replay
    /// evicted IDs through [`Self::record`].
    #[cfg(test)]
    fn consume_daemon_audits(&mut self, daemon_audits: &[ConnectionAuditReport]) -> usize {
        if self.processed_daemon_audits_len >= daemon_audits.len() {
            return 0;
        }
        let start = self.processed_daemon_audits_len;
        let newly_consumed = daemon_audits.len() - start;
        for rep in &daemon_audits[start..] {
            self.record(rep.clone());
        }
        self.processed_daemon_audits_len = daemon_audits.len();
        newly_consumed
    }

    /// Consumes reports removed incrementally from `RelayDaemon::drain_recorded_audits()`
    /// (`[R9-SC-M4]`) directly into the bounded tracker so daemon history never grows unboundedly.
    fn ingest_drained_audits(&mut self, drained: Vec<ConnectionAuditReport>) -> usize {
        let count = drained.len();
        for rep in drained {
            self.record(rep);
        }
        count
    }

    fn record(&mut self, rep: ConnectionAuditReport) {
        let cid = rep.conn_id;
        if !rep.anti_body_tamper_ok {
            if let Some(existing) = self.failed_samples.get_mut(&cid) {
                if existing.cipher_suite.is_empty() && !rep.cipher_suite.is_empty() {
                    *existing = rep;
                }
                return;
            }
            self.total_failed = self.total_failed.saturating_add(1);
            if self.recent_samples.remove(&cid).is_some() {
                self.total_passed = self.total_passed.saturating_sub(1);
            } else {
                self.total_audited = self.total_audited.saturating_add(1);
            }
            if self.retain_all || self.failed_samples.len() < MAX_RETAINED_RELAY_AUDITS {
                self.failed_samples.insert(cid, rep);
            }
            return;
        }

        // Passing audit: never overwrite a previously recorded failure for the same connection.
        if self.failed_samples.contains_key(&cid) {
            return;
        }
        if let Some(existing) = self.recent_samples.get_mut(&cid) {
            if (rep.turns_audited, rep.body_records_audited)
                > (existing.turns_audited, existing.body_records_audited)
            {
                *existing = rep;
            }
            return;
        }
        self.total_audited = self.total_audited.saturating_add(1);
        self.total_passed = self.total_passed.saturating_add(1);
        if !self.retain_all && self.recent_samples.len() >= MAX_RETAINED_RELAY_AUDITS {
            self.recent_samples.pop_first();
        }
        self.recent_samples.insert(cid, rep);
    }

    fn failed_error_messages(&self) -> Vec<String> {
        let mut errs: Vec<String> = self
            .failed_samples
            .values()
            .map(|audit| {
                format!(
                    "conn {} close-time anti-body-tamper audit failed: {}",
                    audit.conn_id,
                    audit.error.as_deref().unwrap_or("anti_body_tamper_ok=false")
                )
            })
            .collect();
        let suppressed = self.total_failed.saturating_sub(self.failed_samples.len());
        if suppressed > 0 {
            errs.push(format!(
                "+{suppressed} additional failed close-time audit(s) omitted (total_failed={})",
                self.total_failed
            ));
        }
        errs
    }

    fn all_reports_cloned(&self) -> Vec<ConnectionAuditReport> {
        let mut out = Vec::with_capacity(self.failed_samples.len() + self.recent_samples.len());
        out.extend(self.failed_samples.values().cloned());
        out.extend(self.recent_samples.values().cloned());
        out
    }
}

/// Conservative serialized JSON overhead for [`LocalAuditArchive`] top-level envelope fields.
const LOCAL_AUDIT_ARCHIVE_ENVELOPE_OVERHEAD_BYTES: usize = 256;

/// Conservative serialized JSON overhead for one [`LocalAuditTurnEntry`] object's field names
/// and syntax punctuation.
const LOCAL_AUDIT_TURN_JSON_OVERHEAD_BYTES: usize = 320;

/// Aggregate RAM cap across all pending buffered `--summary-only` connection archives held
/// simultaneously in [`SummaryFinalizeState`] (`[R8-SC-M11]`), bounding memory even when
/// overlapping unassigned HTTP turns defer closed-connection finalization.
const MAX_TOTAL_BUFFERED_ARCHIVE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchiveBudgetOverflow {
    PerConnection {
        attempted_bytes: usize,
        limit_bytes: usize,
    },
    Aggregate {
        attempted_bytes: usize,
        limit_bytes: usize,
    },
}

fn estimate_audit_turn_entry_json_bytes(entry: &LocalAuditTurnEntry) -> usize {
    LOCAL_AUDIT_TURN_JSON_OVERHEAD_BYTES
        .saturating_add(entry.leaf.request_line.len())
        .saturating_add(entry.leaf.request_body_sha384.len())
        .saturating_add(entry.leaf.response_body_sha384.len())
        .saturating_add(entry.leaf.canonical_model.len())
        .saturating_add(entry.leaf.reasoning_effort.len())
        .saturating_add(entry.leaf.tool_calls_digest_sha384.len())
        .saturating_add(entry.request_body_encoding.len())
        .saturating_add(entry.request_body_zstd_b64.len())
        .saturating_add(entry.response_body_zstd_b64.len())
}

#[derive(Default)]
struct SummaryFinalizeState {
    /// In-flight HTTP turns whose upstream `conn_id` is not yet known (`execute_turn` in flight).
    unassigned_active_turns: usize,
    /// Set when an unassigned active turn was aborted/panicked before completing its audit,
    /// requiring shutdown finalization to discard all pending summaries fail-closed.
    aborted_unassigned_turn: bool,
    /// Active in-flight turns pinned to a specific `conn_id`.
    active_turns_by_conn: BTreeMap<u64, usize>,
    /// Closed connections waiting to be finalized or retired once no active turn can touch them.
    pending_conns: BTreeSet<u64>,
    /// Connections tainted by a PII/secret-leak block or interrupted audit (never finalized).
    tainted_conns: BTreeSet<u64>,
    /// Connections where the initial Turn-1 Codex WS `generate: false` warm-up was skipped.
    ws_warmup_skipped_conns: BTreeSet<u64>,
    /// Per-connection audited primary turns keyed by `turn_index` for O(log N) dedup + sorting.
    local_audit_turns: BTreeMap<u64, BTreeMap<u64, LocalAuditTurnEntry>>,
    /// Running estimated serialized JSON byte count per connection so oversized sessions fail
    /// closed immediately instead of buffering unbounded turn bodies in RAM.
    local_audit_bytes: BTreeMap<u64, usize>,
    /// Running aggregate estimated buffered archive bytes across ALL connections currently held
    /// in `local_audit_turns` (maintained atomically alongside `local_audit_bytes`).
    total_buffered_archive_bytes: usize,
    /// Running aggregate estimated archive bytes currently checked out from `local_audit_turns`
    /// into live [`BufferedArchiveReservation`] guards awaiting Verifier finalization and local
    /// archive encryption (`[R9-SC-M3]`), kept counted against `MAX_TOTAL_BUFFERED_ARCHIVE_BYTES`
    /// until those buffers actually drop.
    in_flight_finalize_archive_bytes: usize,
}

/// RAII byte-budget reservation keeping a checked-out connection's estimated archive byte footprint
/// counted against `MAX_TOTAL_BUFFERED_ARCHIVE_BYTES` until its extracted turn buffers drop
/// (`[R9-SC-M3]`).
struct BufferedArchiveReservation {
    state: Arc<StdMutex<SummaryFinalizeState>>,
    reserved_bytes: usize,
}

impl Drop for BufferedArchiveReservation {
    fn drop(&mut self) {
        if self.reserved_bytes == 0 {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.in_flight_finalize_archive_bytes = st
                .in_flight_finalize_archive_bytes
                .saturating_sub(self.reserved_bytes);
        }
    }
}

struct ReservedConnAuditBuffers {
    turns_map: BTreeMap<u64, LocalAuditTurnEntry>,
    reservation: BufferedArchiveReservation,
}

impl SummaryFinalizeState {
    fn total_reserved_archive_bytes(&self) -> usize {
        self.total_buffered_archive_bytes
            .saturating_add(self.in_flight_finalize_archive_bytes)
    }

    fn conn_can_finalize(&self, conn_id: u64) -> bool {
        !self.aborted_unassigned_turn
            && self.unassigned_active_turns == 0
            && self.active_turns_by_conn.get(&conn_id).copied().unwrap_or(0) == 0
    }

    fn has_ready_pending_conn(&self) -> bool {
        !self.aborted_unassigned_turn
            && self.unassigned_active_turns == 0
            && self
                .pending_conns
                .iter()
                .any(|cid| self.active_turns_by_conn.get(cid).copied().unwrap_or(0) == 0)
    }

    fn pop_ready_pending_conn(&mut self) -> Option<u64> {
        if self.aborted_unassigned_turn || self.unassigned_active_turns > 0 {
            return None;
        }
        let ready = self
            .pending_conns
            .iter()
            .copied()
            .find(|cid| self.active_turns_by_conn.get(cid).copied().unwrap_or(0) == 0)?;
        self.pending_conns.remove(&ready);
        Some(ready)
    }

    fn decrement_active(&mut self, assigned_conn_id: Option<u64>) {
        match assigned_conn_id {
            Some(cid) => {
                if let Some(count) = self.active_turns_by_conn.get_mut(&cid) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.active_turns_by_conn.remove(&cid);
                    }
                }
            }
            None => {
                self.unassigned_active_turns = self.unassigned_active_turns.saturating_sub(1);
            }
        }
    }

    fn remove_conn_audit_buffers(
        &mut self,
        conn_id: u64,
    ) -> Option<BTreeMap<u64, LocalAuditTurnEntry>> {
        if let Some(removed_bytes) = self.local_audit_bytes.remove(&conn_id) {
            self.total_buffered_archive_bytes = self
                .total_buffered_archive_bytes
                .saturating_sub(removed_bytes);
        }
        self.local_audit_turns.remove(&conn_id)
    }

    /// Removes `conn_id`'s buffered turn map for finalization while transferring its byte budget
    /// reservation into `in_flight_finalize_archive_bytes` until the returned
    /// [`BufferedArchiveReservation`] drops (`[R9-SC-M3]`).
    fn take_conn_audit_buffers_reserved_locked(
        &mut self,
        conn_id: u64,
        state_arc: &Arc<StdMutex<SummaryFinalizeState>>,
    ) -> Option<ReservedConnAuditBuffers> {
        let removed_bytes = self.local_audit_bytes.remove(&conn_id).unwrap_or(0);
        self.total_buffered_archive_bytes = self
            .total_buffered_archive_bytes
            .saturating_sub(removed_bytes);
        let turns_map = self.local_audit_turns.remove(&conn_id)?;
        if turns_map.is_empty() {
            return None;
        }
        self.in_flight_finalize_archive_bytes = self
            .in_flight_finalize_archive_bytes
            .saturating_add(removed_bytes);
        Some(ReservedConnAuditBuffers {
            turns_map,
            reservation: BufferedArchiveReservation {
                state: state_arc.clone(),
                reserved_bytes: removed_bytes,
            },
        })
    }

    fn clear_all_audit_buffers(&mut self) {
        self.local_audit_turns.clear();
        self.local_audit_bytes.clear();
        self.total_buffered_archive_bytes = 0;
    }

    fn taint_all_pending_and_active(&mut self) -> usize {
        let mut affected: BTreeSet<u64> = self.active_turns_by_conn.keys().copied().collect();
        affected.extend(self.pending_conns.iter().copied());
        affected.extend(self.local_audit_turns.keys().copied());
        for cid in &affected {
            self.tainted_conns.insert(*cid);
        }
        self.pending_conns.clear();
        self.clear_all_audit_buffers();
        self.ws_warmup_skipped_conns.clear();
        affected.len()
    }

    /// Atomically checks taint, Codex WS warm-up exclusion, per-connection byte budget
    /// (`<= max_archive_bytes`), and aggregate buffered archive byte budget across all
    /// connections (`<= MAX_TOTAL_BUFFERED_ARCHIVE_BYTES`) before inserting `entry`.
    #[cfg(test)]
    fn try_record_local_audit_turn(
        &mut self,
        conn_id: u64,
        upstream_host: &str,
        is_ws_warmup: bool,
        entry: LocalAuditTurnEntry,
        max_archive_bytes: usize,
    ) -> std::result::Result<bool, ArchiveBudgetOverflow> {
        self.try_record_local_audit_turn_with_caps(
            conn_id,
            upstream_host,
            is_ws_warmup,
            entry,
            max_archive_bytes,
            MAX_TOTAL_BUFFERED_ARCHIVE_BYTES,
        )
    }

    /// Atomically checks taint, Codex WS warm-up exclusion, per-connection byte budget
    /// (`<= max_archive_bytes`), and aggregate buffered archive byte budget across all
    /// connections (`<= max_total_archive_bytes`) before inserting `entry`. On either budget
    /// overflow, immediately taints `conn_id`, drops all buffered turns for `conn_id`, and
    /// returns `Err(ArchiveBudgetOverflow::...)`.
    fn try_record_local_audit_turn_with_caps(
        &mut self,
        conn_id: u64,
        upstream_host: &str,
        is_ws_warmup: bool,
        entry: LocalAuditTurnEntry,
        max_archive_bytes: usize,
        max_total_archive_bytes: usize,
    ) -> std::result::Result<bool, ArchiveBudgetOverflow> {
        if self.tainted_conns.contains(&conn_id) {
            return Ok(false);
        }
        // Keep Relay's local Merkle tree 1-for-1 synchronized with Verifier's SessionSummaryAccumulator:
        // ONLY the FIRST Codex WebSocket Turn-1 `generate: false` warm-up on a connection (when 0
        // primary turns have been recorded yet) is excluded from primary summary leaves.
        if is_ws_warmup {
            let zero_recorded = self
                .local_audit_turns
                .get(&conn_id)
                .is_none_or(BTreeMap::is_empty);
            if zero_recorded && self.ws_warmup_skipped_conns.insert(conn_id) {
                return Ok(false);
            }
        }
        let already_recorded = self
            .local_audit_turns
            .get(&conn_id)
            .is_some_and(|m| m.contains_key(&entry.leaf.turn_index));
        if already_recorded {
            return Ok(false);
        }
        let existing_conn_bytes = self.local_audit_bytes.get(&conn_id).copied();
        let base_bytes = existing_conn_bytes.unwrap_or_else(|| {
            LOCAL_AUDIT_ARCHIVE_ENVELOPE_OVERHEAD_BYTES.saturating_add(upstream_host.len())
        });
        let entry_bytes = estimate_audit_turn_entry_json_bytes(&entry);
        let next_total = base_bytes.saturating_add(entry_bytes);
        let added_aggregate_bytes = match existing_conn_bytes {
            Some(_) => entry_bytes,
            None => next_total,
        };
        let next_aggregate = self
            .total_reserved_archive_bytes()
            .saturating_add(added_aggregate_bytes);
        if next_total > max_archive_bytes || next_aggregate > max_total_archive_bytes {
            self.tainted_conns.insert(conn_id);
            self.pending_conns.remove(&conn_id);
            self.remove_conn_audit_buffers(conn_id);
            self.ws_warmup_skipped_conns.remove(&conn_id);
            if next_total > max_archive_bytes {
                return Err(ArchiveBudgetOverflow::PerConnection {
                    attempted_bytes: next_total,
                    limit_bytes: max_archive_bytes,
                });
            }
            return Err(ArchiveBudgetOverflow::Aggregate {
                attempted_bytes: next_aggregate,
                limit_bytes: max_total_archive_bytes,
            });
        }
        self.local_audit_bytes.insert(conn_id, next_total);
        self.total_buffered_archive_bytes = self
            .total_buffered_archive_bytes
            .saturating_add(added_aggregate_bytes);
        self.local_audit_turns
            .entry(conn_id)
            .or_default()
            .insert(entry.leaf.turn_index, entry);
        Ok(true)
    }
}

#[derive(Clone)]
struct RelayServerContext {
    daemon: RelayDaemon,
    upstream_host: String,
    out_dir: PathBuf,
    prefix: String,
    protected_input_paths: Arc<Vec<PathBuf>>,
    normalized_refuse_paths: Arc<Vec<String>>,
    pii_guard: Arc<PiiGuard>,
    summary_only: bool,
    redact_summary_text: bool,
    repo_commit_sha: Option<String>,
    finalize_state: Arc<StdMutex<SummaryFinalizeState>>,
    recorded_receipts: Option<Arc<StdMutex<Vec<(u64, PathBuf)>>>>,
    recorded_summaries: Option<Arc<StdMutex<Vec<(u64, PathBuf, PathBuf, PathBuf)>>>>,
    recorded_audits: Option<Arc<StdMutex<BoundedAuditTracker>>>,
    local_ws_audit_failures: Option<Arc<StdMutex<BoundedAuditTracker>>>,
    sybil_errors: Option<Arc<StdMutex<BoundedErrorLog>>>,
    policy_errors: Option<Arc<StdMutex<BoundedErrorLog>>>,
    saw_retryable: Arc<AtomicBool>,
    secret_leak_errors: Option<Arc<StdMutex<BoundedErrorLog>>>,
    pii_errors: Option<Arc<StdMutex<BoundedErrorLog>>>,
    summary_errors: Option<Arc<StdMutex<BoundedErrorLog>>>,
    receipt_write_errors: Arc<StdMutex<BoundedErrorLog>>,
    /// Number of currently in-flight turns that may have streamed response bytes to the local
    /// child before receipt privacy/secret auditing finished (`[R8-SC-H2]`).
    incomplete_response_audits: Arc<AtomicUsize>,
    /// Sticky latch set whenever any streamed turn errors or is aborted/panics before completing
    /// its receipt privacy/secret audit (`[R8-SC-H2]`), forcing `cmd_run` to suppress `cli_output`.
    any_incomplete_response_audit: Arc<AtomicBool>,
    /// Bounded zeroizing tracker of typed turn credentials seen across HTTP requests/responses
    /// (including refused routes) and WebSocket upgrades/turns for receipt, summary, and post-run
    /// child-stream credential-leak auditing (`[R10-SC-H2 / R11-SC-H1 / R11-SC-H2]`).
    run_credentials: Arc<StdMutex<RunCredentialTracker>>,
    shutdown_notify: Arc<Notify>,
    shutdown_requested: Arc<AtomicBool>,
}

/// RAII guard incremented BEFORE streaming any response bytes to the local child and decremented
/// ONLY after receipt privacy & secret-leak auditing completes cleanly (`[R8-SC-H2]`).
/// Dropping without calling [`Self::complete`] or [`Self::mark_unstreamed`] latches
/// `any_incomplete_response_audit = true` so `cmd_run` omits unaudited `cli_output`.
struct ResponseAuditGuard {
    in_flight: Arc<AtomicUsize>,
    any_incomplete: Arc<AtomicBool>,
    resolved: bool,
}

impl ResponseAuditGuard {
    fn enter(ctx: &RelayServerContext) -> Self {
        Self::enter_raw(
            ctx.incomplete_response_audits.clone(),
            ctx.any_incomplete_response_audit.clone(),
        )
    }

    fn enter_raw(in_flight: Arc<AtomicUsize>, any_incomplete: Arc<AtomicBool>) -> Self {
        in_flight.fetch_add(1, Ordering::SeqCst);
        Self {
            in_flight,
            any_incomplete,
            resolved: false,
        }
    }

    /// Marks the turn's response privacy & secret-leak audit as completed cleanly.
    fn complete(mut self) {
        self.resolved = true;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    /// Marks a failed turn where ZERO response bytes were written to the local child socket.
    fn mark_unstreamed(mut self) {
        self.resolved = true;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    /// Marks a streamed turn whose response privacy/secret audit could not complete cleanly,
    /// permanently latching `any_incomplete_response_audit = true`.
    fn mark_incomplete(mut self) {
        self.resolved = true;
        self.any_incomplete.store(true, Ordering::SeqCst);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Drop for ResponseAuditGuard {
    fn drop(&mut self) {
        if !self.resolved {
            self.any_incomplete.store(true, Ordering::SeqCst);
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// RAII guard tracking in-flight HTTP/WS turns under `finalize_state` so concurrent `--summary-only`
/// sockets can never finalize a connection before every sibling turn finishes leaf insertion AND
/// PII/secret taint evaluation, while allowing unrelated closed connections to finalize promptly.
struct ActiveTurnGuard {
    finalize_state: Arc<StdMutex<SummaryFinalizeState>>,
    assigned_conn_id: Option<u64>,
    released: bool,
}

impl ActiveTurnGuard {
    fn enter(ctx: &RelayServerContext) -> Self {
        if let Ok(mut st) = ctx.finalize_state.lock() {
            st.unassigned_active_turns = st.unassigned_active_turns.saturating_add(1);
        }
        Self {
            finalize_state: ctx.finalize_state.clone(),
            assigned_conn_id: None,
            released: false,
        }
    }

    fn enter_for_conn(ctx: &RelayServerContext, conn_id: u64) -> Self {
        if let Ok(mut st) = ctx.finalize_state.lock() {
            let entry = st.active_turns_by_conn.entry(conn_id).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        Self {
            finalize_state: ctx.finalize_state.clone(),
            assigned_conn_id: Some(conn_id),
            released: false,
        }
    }

    /// Re-associates an in-flight HTTP turn from `unassigned_active_turns` to its known `conn_id`
    /// so unrelated closed connections can finalize immediately while `conn_id` stays protected.
    fn assign_conn(&mut self, conn_id: u64) {
        if self.released || self.assigned_conn_id == Some(conn_id) {
            return;
        }
        if let Ok(mut st) = self.finalize_state.lock() {
            st.decrement_active(self.assigned_conn_id);
            let entry = st.active_turns_by_conn.entry(conn_id).or_insert(0);
            *entry = entry.saturating_add(1);
            self.assigned_conn_id = Some(conn_id);
        }
    }

    /// Atomically decrements this turn's active counter under the mutex and returns `true` iff
    /// at least one pending closed connection now has zero in-flight turns able to touch it.
    fn release(mut self) -> bool {
        self.released = true;
        if let Ok(mut st) = self.finalize_state.lock() {
            st.decrement_active(self.assigned_conn_id);
            st.has_ready_pending_conn()
        } else {
            false
        }
    }
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        if !self.released
            && let Ok(mut st) = self.finalize_state.lock()
        {
            // Dropping without `.release()` means this turn task panicked or was aborted while
            // auditing; taint the connection (or mark unassigned abort) so unfinished turns can
            // NEVER be published into a summary receipt/archive.
            match self.assigned_conn_id {
                Some(cid) => {
                    st.tainted_conns.insert(cid);
                    st.pending_conns.remove(&cid);
                    st.remove_conn_audit_buffers(cid);
                    st.ws_warmup_skipped_conns.remove(&cid);
                }
                None => {
                    st.aborted_unassigned_turn = true;
                }
            }
            st.decrement_active(self.assigned_conn_id);
        }
    }
}

fn queue_conn_for_summary_finalize(ctx: &RelayServerContext, conn_id: u64) {
    if !ctx.summary_only {
        return;
    }
    if let Ok(mut st) = ctx.finalize_state.lock() {
        if st.tainted_conns.contains(&conn_id) && st.conn_can_finalize(conn_id) {
            // Connection is already closed with zero active turns: retire tainted state immediately
            // so long-running relays never leak `tainted_conns` / `ws_warmup_skipped_conns`.
            st.tainted_conns.remove(&conn_id);
            st.ws_warmup_skipped_conns.remove(&conn_id);
            st.remove_conn_audit_buffers(conn_id);
            st.pending_conns.remove(&conn_id);
            return;
        }
        st.pending_conns.insert(conn_id);
    }
}

/// Discards and retires all summary tracking state for a closed connection that will NOT be
/// finalized (e.g. close-time audit failure).
fn retire_closed_summary_conn(ctx: &RelayServerContext, conn_id: u64) {
    if !ctx.summary_only {
        return;
    }
    if let Ok(mut st) = ctx.finalize_state.lock() {
        st.pending_conns.remove(&conn_id);
        st.remove_conn_audit_buffers(conn_id);
        st.tainted_conns.remove(&conn_id);
        st.ws_warmup_skipped_conns.remove(&conn_id);
    }
}

/// Marks `conn_id` as tainted (due to a response PII hard block or credential secret leak) so
/// `--summary-only` will NEVER persist `conn-NNN.summary.receipt.json` / `audit.enc` / `audit.key`
/// for that connection, atomically discards any buffered local turns under the same lock, and
/// records a summary error.
fn taint_summary_conn(ctx: &RelayServerContext, conn_id: u64, reason: &str) {
    if !ctx.summary_only {
        return;
    }
    if let Ok(mut st) = ctx.finalize_state.lock() {
        st.tainted_conns.insert(conn_id);
        st.pending_conns.remove(&conn_id);
        st.remove_conn_audit_buffers(conn_id);
        st.ws_warmup_skipped_conns.remove(&conn_id);
    }
    record_summary_error(
        ctx,
        &format!("conn={conn_id} summary refused (tainted by secret/PII block): {reason}"),
    );
}

async fn drain_pending_summary_finalizations(ctx: &RelayServerContext) {
    if !ctx.summary_only {
        return;
    }
    loop {
        // Re-check per-connection active turns under the SAME mutex on EVERY iteration so
        // concurrent sockets entering during an `.await` can never race leaf insertion or tainting.
        let next_conn = {
            let Ok(mut st) = ctx.finalize_state.lock() else {
                break;
            };
            st.pop_ready_pending_conn()
        };
        let Some(conn_id) = next_conn else {
            break;
        };
        finalize_and_persist_summary_for_conn(ctx, conn_id).await;
    }
}

impl RelayServerContext {
    /// Race-free shutdown wait combining `AtomicBool` with `Notify::notified().enable()` so
    /// signals sent before entering `tokio::select!` can never be missed.
    async fn wait_for_shutdown(&self) {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        let notified = self.shutdown_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.shutdown_requested.load(Ordering::Acquire) {
            return;
        }
        notified.await;
    }
}

fn record_sybil_error(ctx: &RelayServerContext, message: &str) {
    if let Some(sybil_list) = &ctx.sybil_errors
        && let Ok(mut g) = sybil_list.lock()
    {
        g.record(message);
    }
}

fn record_policy_error(ctx: &RelayServerContext, message: &str) {
    if let Some(policy_list) = &ctx.policy_errors
        && let Ok(mut g) = policy_list.lock()
    {
        g.record(message);
    }
}

fn record_secret_leak_error(ctx: &RelayServerContext, message: &str) {
    if let Some(leak_list) = &ctx.secret_leak_errors
        && let Ok(mut g) = leak_list.lock()
    {
        g.record(message);
    }
}

fn record_pii_error(ctx: &RelayServerContext, message: &str) {
    if let Some(pii_list) = &ctx.pii_errors
        && let Ok(mut g) = pii_list.lock()
    {
        g.record(message);
    }
}

fn record_summary_error(ctx: &RelayServerContext, message: &str) {
    if let Some(sum_list) = &ctx.summary_errors
        && let Ok(mut g) = sum_list.lock()
    {
        g.record(message);
    }
}

fn record_receipt_write_error(ctx: &RelayServerContext, message: &str) {
    if let Ok(mut g) = ctx.receipt_write_errors.lock() {
        g.record(message);
    }
}

/// Permanently latches incomplete credential capture into BOTH `tracker` AND `any_incomplete` so
/// pre-send checks, receipt writing, summary/bundle publication, and child-stream publication ALL
/// fail closed (`[R12-SC-H1]`).
fn latch_incomplete_credential_capture_into(
    tracker: &StdMutex<RunCredentialTracker>,
    any_incomplete: &AtomicBool,
) {
    match tracker.lock() {
        Ok(mut g) => g.mark_incomplete_capture(),
        Err(mut poison) => {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
        }
    }
    any_incomplete.store(true, Ordering::SeqCst);
}

fn latch_incomplete_credential_capture(ctx: &RelayServerContext) {
    latch_incomplete_credential_capture_into(
        &ctx.run_credentials,
        &ctx.any_incomplete_response_audit,
    );
}

/// Records raw HTTP request header credentials into `ctx.run_credentials` (NEVER upgrading raw
/// header names into `OAuthParam` provenance) and returns `true` iff the bounded tracker is
/// overflowed or incomplete (`[R11-SC-H1 / R12-SC-H1 / R15-SC-H2]`).
fn record_run_request_header_credentials(
    ctx: &RelayServerContext,
    slices: &[TypedSecretSlice<'_>],
) -> bool {
    let incomplete = match ctx.run_credentials.lock() {
        Ok(mut g) => {
            if !slices.is_empty() {
                g.record_request_header_typed_slices(slices);
            }
            g.is_incomplete()
        }
        Err(mut poison) => {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
            true
        }
    };
    if incomplete {
        ctx.any_incomplete_response_audit
            .store(true, Ordering::SeqCst);
    }
    incomplete
}

/// Records typed response/redirect credentials emitted by `http::push_response_secret_entries`
/// into `ctx.run_credentials` and returns `true` iff the bounded tracker is overflowed or
/// incomplete (`[R11-SC-H1 / R12-SC-H1 / R15-SC-H2]`).
fn record_run_response_credentials(
    ctx: &RelayServerContext,
    slices: &[TypedSecretSlice<'_>],
) -> bool {
    let incomplete = match ctx.run_credentials.lock() {
        Ok(mut g) => {
            if !slices.is_empty() {
                g.record_response_typed_slices(slices);
            }
            g.is_incomplete()
        }
        Err(mut poison) => {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
            true
        }
    };
    if incomplete {
        ctx.any_incomplete_response_audit
            .store(true, Ordering::SeqCst);
    }
    incomplete
}

/// Seeds `run_credentials` from `workspace.staged_credential_secrets()` BEFORE launching the child
/// process so bare opaque refresh/access/id/API tokens staged into the workspace cannot escape via
/// child stdout/stderr or outbound requests before ever appearing in network traffic
/// (`[R15-SC-H3]`). Returns `true` iff the bounded tracker overflowed or was poisoned.
fn seed_run_credentials_from_workspace(
    run_credentials: &StdMutex<RunCredentialTracker>,
    any_incomplete: &AtomicBool,
    workspace: &CleanWorkspace,
) -> bool {
    let secrets = workspace.staged_credential_secrets();
    let incomplete = match run_credentials.lock() {
        Ok(mut g) => {
            if !secrets.is_empty() {
                g.record_staged_credentials(secrets);
            }
            g.is_incomplete()
        }
        Err(mut poison) => {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
            true
        }
    };
    if incomplete {
        any_incomplete.store(true, Ordering::SeqCst);
    }
    incomplete
}

/// Takes a zeroizing point-in-time snapshot of `ctx.run_credentials` (propagating both
/// `ctx.any_incomplete_response_audit` and tracker overflow/incomplete capture fail-closed so
/// pre-send, receipt, and summary gates all consult the same latch, `[R11-SC-H1 / R12-SC-H1]`).
fn snapshot_run_credentials(ctx: &RelayServerContext) -> RunCredentialSnapshot {
    let mut snap = match ctx.run_credentials.lock() {
        Ok(g) => g.snapshot(),
        Err(mut poison) => {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
            RunCredentialSnapshot {
                entries: Vec::new(),
                overflowed: true,
                incomplete_capture: true,
            }
        }
    };
    if ctx.any_incomplete_response_audit.load(Ordering::SeqCst) {
        snap.incomplete_capture = true;
    }
    if snap.is_incomplete() {
        ctx.any_incomplete_response_audit
            .store(true, Ordering::SeqCst);
    }
    snap
}

fn capture_request_head_credentials_into(
    tracker: &StdMutex<RunCredentialTracker>,
    any_incomplete: &AtomicBool,
    raw_head: &[u8],
) -> bool {
    match extract_typed_request_credentials_from_raw_head(raw_head) {
        Ok(creds) => {
            let incomplete = match tracker.lock() {
                Ok(mut g) => {
                    if !creds.is_empty() {
                        g.record_entries(&creds);
                    }
                    g.is_incomplete()
                }
                Err(mut poison) => {
                    let g = poison.get_mut();
                    g.overflowed = true;
                    g.incomplete_capture = true;
                    true
                }
            };
            if incomplete {
                any_incomplete.store(true, Ordering::SeqCst);
            }
            !incomplete
        }
        Err(_) => {
            latch_incomplete_credential_capture_into(tracker, any_incomplete);
            false
        }
    }
}

fn persist_audit_report_file_with_protected(
    protected_input_paths: &[PathBuf],
    audit_path: &Path,
    audit: &ConnectionAuditReport,
) -> Result<()> {
    ensure_not_protected_input_path(protected_input_paths, audit_path, "close-time audit report")?;
    let audit_json =
        serde_json::to_vec_pretty(audit).context("serialize close-time audit report JSON")?;
    write_private_output_file(audit_path, &audit_json).with_context(|| {
        format!(
            "write close-time audit report to {}",
            audit_path.display()
        )
    })
}

fn persist_audit_report_file(
    ctx: &RelayServerContext,
    audit_path: &Path,
    audit: &ConnectionAuditReport,
) -> Result<()> {
    persist_audit_report_file_with_protected(&ctx.protected_input_paths, audit_path, audit)
}

fn persist_daemon_audit_reports_collecting_errors(
    out_dir: &Path,
    protected_input_paths: &[PathBuf],
    shutdown_audit: Option<&ConnectionAuditReport>,
    daemon_audits: &[ConnectionAuditReport],
    phase: &str,
) -> Vec<String> {
    let mut errors: Vec<String> = Vec::new();
    if let Some(audit) = shutdown_audit {
        let audit_path = out_dir.join(format!("conn-{:03}.audit.json", audit.conn_id));
        if let Err(e) =
            persist_audit_report_file_with_protected(protected_input_paths, &audit_path, audit)
        {
            errors.push(format!(
                "{phase} conn={}: persist close-time audit {} failed: {e:#}",
                audit.conn_id,
                audit_path.display()
            ));
        }
    }
    for audit in daemon_audits {
        if shutdown_audit.is_some_and(|s| s.conn_id == audit.conn_id) {
            continue;
        }
        let audit_path = out_dir.join(format!("conn-{:03}.audit.json", audit.conn_id));
        if let Err(e) = ensure_not_protected_input_path(
            protected_input_paths,
            &audit_path,
            "close-time audit report",
        ) {
            errors.push(format!(
                "{phase} conn={}: persist close-time audit {} failed: {e:#}",
                audit.conn_id,
                audit_path.display()
            ));
            continue;
        }
        if !audit_path.exists() || !audit.anti_body_tamper_ok {
            if let Err(e) =
                persist_audit_report_file_with_protected(protected_input_paths, &audit_path, audit)
            {
                errors.push(format!(
                    "{phase} conn={}: persist close-time audit {} failed: {e:#}",
                    audit.conn_id,
                    audit_path.display()
                ));
            }
        }
    }
    errors
}

fn persist_daemon_audit_reports(
    ctx: &RelayServerContext,
    shutdown_audit: Option<&ConnectionAuditReport>,
    daemon_audits: &[ConnectionAuditReport],
    phase: &str,
) {
    let errors = persist_daemon_audit_reports_collecting_errors(
        &ctx.out_dir,
        &ctx.protected_input_paths,
        shutdown_audit,
        daemon_audits,
        phase,
    );
    for msg in errors {
        record_receipt_write_error(ctx, &msg);
        eprintln!("[relay] {msg}");
    }
}

fn persist_shutdown_audit_reports(
    ctx: &RelayServerContext,
    shutdown_audit: Option<&ConnectionAuditReport>,
    daemon_audits: &[ConnectionAuditReport],
) {
    persist_daemon_audit_reports(ctx, shutdown_audit, daemon_audits, "shutdown");
}

fn persist_and_track_drained_audits(
    ctx: &RelayServerContext,
    drained: Vec<ConnectionAuditReport>,
) -> usize {
    if drained.is_empty() {
        return 0;
    }
    let count = drained.len();
    persist_daemon_audit_reports(ctx, None, &drained, "audit");
    if let Some(ref tracker) = ctx.recorded_audits
        && let Ok(mut g) = tracker.lock()
    {
        g.ingest_drained_audits(drained);
    }
    count
}

/// Incrementally drains completed close-time audit reports from `RelayDaemon` into the bounded
/// tracker and persists any unpersisted/failing `conn-NNN.audit.json` files immediately so
/// long-running relays never accumulate unbounded audit history in RAM (`[R9-SC-M4]`).
async fn drain_and_persist_daemon_audits(ctx: &RelayServerContext) -> usize {
    let drained = ctx.daemon.drain_recorded_audits().await;
    persist_and_track_drained_audits(ctx, drained)
}

/// Bounded channel capacity for `cmd_relay`'s background close-time audit persistence worker
/// (`[R11-SC-M6]`).
const AUDIT_PERSIST_QUEUE_CAPACITY: usize = 64;

struct AuditPersistJob {
    shutdown_audit: Option<ConnectionAuditReport>,
    daemon_audits: Vec<ConnectionAuditReport>,
    phase: &'static str,
}

/// Non-blocking bounded background persistence worker for `cmd_relay` close-time audit reports
/// (`[R11-SC-M6]`): ensures `cmd_relay`'s accept loop NEVER performs synchronous filesystem I/O,
/// offloading every audit file write onto `tokio::task::spawn_blocking` while keeping memory
/// bounded and awaiting all outstanding writes cleanly during shutdown.
struct AuditPersistWorker {
    tx: Option<mpsc::Sender<AuditPersistJob>>,
    handle: Option<tokio::task::JoinHandle<()>>,
    pending_jobs: VecDeque<AuditPersistJob>,
    receipt_write_errors: Arc<StdMutex<BoundedErrorLog>>,
    persist_errors: Arc<StdMutex<BoundedErrorLog>>,
}

impl AuditPersistWorker {
    fn spawn(
        out_dir: PathBuf,
        protected_input_paths: Arc<Vec<PathBuf>>,
        receipt_write_errors: Arc<StdMutex<BoundedErrorLog>>,
        out_dir_lock: Arc<OutDirExclusiveLock>,
    ) -> Self {
        Self::spawn_with_capacity(
            out_dir,
            protected_input_paths,
            receipt_write_errors,
            out_dir_lock,
            AUDIT_PERSIST_QUEUE_CAPACITY,
        )
    }

    fn spawn_with_capacity(
        out_dir: PathBuf,
        protected_input_paths: Arc<Vec<PathBuf>>,
        receipt_write_errors: Arc<StdMutex<BoundedErrorLog>>,
        out_dir_lock: Arc<OutDirExclusiveLock>,
        capacity: usize,
    ) -> Self {
        Self::spawn_inner(
            out_dir,
            protected_input_paths,
            receipt_write_errors,
            out_dir_lock,
            capacity,
            #[cfg(test)]
            None,
        )
    }

    fn spawn_inner(
        out_dir: PathBuf,
        protected_input_paths: Arc<Vec<PathBuf>>,
        receipt_write_errors: Arc<StdMutex<BoundedErrorLog>>,
        out_dir_lock: Arc<OutDirExclusiveLock>,
        capacity: usize,
        #[cfg(test)] before_write_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        let (tx, mut rx) = mpsc::channel::<AuditPersistJob>(capacity.max(1));
        let persist_errors: Arc<StdMutex<BoundedErrorLog>> =
            Arc::new(StdMutex::new(BoundedErrorLog::default()));
        let receipt_errs_task = receipt_write_errors.clone();
        let persist_errs_task = persist_errors.clone();
        let handle = tokio::spawn(async move {
            while let Some(job) = rx.recv().await {
                let out_dir_c = out_dir.clone();
                let protected_c = protected_input_paths.clone();
                // [R12-SC-M2] Move a cloned `Arc<OutDirExclusiveLock>` into EVERY `spawn_blocking`
                // write closure so even if `finish_with_deadline` times out and aborts this async
                // receiver task, the blocking filesystem write continues holding the directory lock
                // until completion.
                let lock_guard = Arc::clone(&out_dir_lock);
                #[cfg(test)]
                let hook_c = before_write_hook.clone();
                let write_res = tokio::task::spawn_blocking(move || {
                    let _out_dir_lock = lock_guard;
                    #[cfg(test)]
                    if let Some(ref hook) = hook_c {
                        hook();
                    }
                    persist_daemon_audit_reports_collecting_errors(
                        &out_dir_c,
                        &protected_c,
                        job.shutdown_audit.as_ref(),
                        &job.daemon_audits,
                        job.phase,
                    )
                })
                .await;
                match write_res {
                    Ok(errs) => {
                        for msg in errs {
                            eprintln!("[relay] {msg}");
                            if let Ok(mut g) = receipt_errs_task.lock() {
                                g.record(msg.clone());
                            }
                            if let Ok(mut g) = persist_errs_task.lock() {
                                g.record(msg);
                            }
                        }
                    }
                    Err(join_err) => {
                        let msg =
                            format!("audit persistence blocking worker panicked: {join_err}");
                        eprintln!("[relay] {msg}");
                        if let Ok(mut g) = receipt_errs_task.lock() {
                            g.record(msg.clone());
                        }
                        if let Ok(mut g) = persist_errs_task.lock() {
                            g.record(msg);
                        }
                    }
                }
            }
        });
        Self {
            tx: Some(tx),
            handle: Some(handle),
            pending_jobs: VecDeque::new(),
            receipt_write_errors,
            persist_errors,
        }
    }

    fn record_error(&self, msg: String) {
        eprintln!("[relay] {msg}");
        if let Ok(mut g) = self.receipt_write_errors.lock() {
            g.record(msg.clone());
        }
        if let Ok(mut g) = self.persist_errors.lock() {
            g.record(msg);
        }
    }

    /// Flushes any previously re-buffered audit jobs without awaiting or performing filesystem I/O.
    fn try_flush_pending(&mut self) {
        let Some(ref tx) = self.tx else {
            return;
        };
        while let Some(job) = self.pending_jobs.pop_front() {
            match tx.try_send(job) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(job)) => {
                    self.pending_jobs.push_front(job);
                    break;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    self.record_error(
                        "audit persistence background worker channel closed unexpectedly"
                            .to_string(),
                    );
                    self.tx = None;
                    break;
                }
            }
        }
    }

    /// Enqueues an audit persistence job non-blockingly (`try_send`), re-buffering if the bounded
    /// channel is temporarily full so acceptance and shutdown signal handling are never delayed.
    fn try_enqueue_job_nonblocking(&mut self, job: AuditPersistJob) -> bool {
        self.try_flush_pending();
        if !self.pending_jobs.is_empty() {
            self.pending_jobs.push_back(job);
            return false;
        }
        let Some(ref tx) = self.tx else {
            self.record_error(
                "audit persistence background worker unavailable while enqueueing audit report"
                    .to_string(),
            );
            return false;
        };
        match tx.try_send(job) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(job)) => {
                self.pending_jobs.push_back(job);
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.record_error(
                    "audit persistence background worker channel closed unexpectedly".to_string(),
                );
                self.tx = None;
                false
            }
        }
    }

    /// Non-blocking incremental drain for `cmd_relay`'s accept branch (`[R10-SC-M3 / R11-SC-M6]`):
    /// flushes any re-buffered batches, skips draining when the bounded channel is full or when
    /// the daemon mutex is held by an active turn, ingests ready reports into the in-memory
    /// bounded audit tracker, and hands filesystem persistence off to the background worker.
    fn try_drain_daemon_audits_nonblocking(&mut self, ctx: &RelayServerContext) -> usize {
        self.try_flush_pending();
        if !self.pending_jobs.is_empty() || self.tx.as_ref().is_none_or(|tx| tx.capacity() == 0) {
            return 0;
        }
        let Some(drained) = ctx.daemon.try_drain_recorded_audits() else {
            return 0;
        };
        if drained.is_empty() {
            return 0;
        }
        let count = drained.len();
        if let Some(ref tracker) = ctx.recorded_audits
            && let Ok(mut g) = tracker.lock()
        {
            g.ingest_drained_audits(drained.clone());
        }
        self.try_enqueue_job_nonblocking(AuditPersistJob {
            shutdown_audit: None,
            daemon_audits: drained,
            phase: "audit",
        });
        count
    }

    /// Enqueues all remaining re-buffered jobs plus `final_job`, closes the worker channel, and
    /// awaits completion up to `deadline`. On error, panic, or timeout, records the failure and
    /// latches `any_incomplete_response_audit` fail-closed.
    async fn finish_with_deadline(
        mut self,
        final_job: Option<AuditPersistJob>,
        deadline: tokio::time::Instant,
        any_incomplete_response_audit: &AtomicBool,
    ) -> BoundedErrorLog {
        if let Some(job) = final_job {
            self.pending_jobs.push_back(job);
        }
        if let Some(tx) = self.tx.take() {
            while let Some(job) = self.pending_jobs.pop_front() {
                match timeout_at(deadline, tx.send(job)).await {
                    Ok(Ok(())) => {}
                    Ok(Err(_)) => {
                        self.record_error(
                            "shutdown failed to enqueue close-time audit persistence job: worker channel closed"
                                .to_string(),
                        );
                        any_incomplete_response_audit.store(true, Ordering::SeqCst);
                        break;
                    }
                    Err(_) => {
                        self.record_error(
                            "shutdown timed out enqueueing close-time audit persistence job(s)"
                                .to_string(),
                        );
                        any_incomplete_response_audit.store(true, Ordering::SeqCst);
                        break;
                    }
                }
            }
            drop(tx);
        } else if !self.pending_jobs.is_empty() {
            self.record_error(format!(
                "shutdown could not persist {} queued close-time audit batch(es): worker unavailable",
                self.pending_jobs.len()
            ));
            any_incomplete_response_audit.store(true, Ordering::SeqCst);
        }

        if let Some(mut handle) = self.handle.take() {
            match timeout_at(deadline, &mut handle).await {
                Ok(Ok(())) => {}
                Ok(Err(join_err)) => {
                    self.record_error(format!(
                        "shutdown close-time audit persistence worker panicked: {join_err}"
                    ));
                    any_incomplete_response_audit.store(true, Ordering::SeqCst);
                }
                Err(_) => {
                    handle.abort();
                    let _ = handle.await;
                    self.record_error(
                        "shutdown close-time audit persistence worker timed out before finishing pending writes"
                            .to_string(),
                    );
                    any_incomplete_response_audit.store(true, Ordering::SeqCst);
                }
            }
        }
        self.persist_errors
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

fn record_local_audit_turn(ctx: &RelayServerContext, rcpt: &NoldorReceipt) {
    // [R8-NS-M9] Select ONLY the exact same positively-eligible primary generation turns
    // (`is_eligible_primary_generation_route` / `is_eligible_primary_ws_generation_route`) that
    // Verifier's `SessionSummaryAccumulator` adds as Merkle leaves, so non-generation routes such
    // as `/v1/embeddings` never cause a local-vs-signed leaf count mismatch.
    if !ctx.summary_only || !is_summary_eligible_primary_receipt(rcpt) {
        return;
    }
    let conn_id = rcpt.conn_id;
    // Fast pre-check before decoding zstd bodies; the authoritative taint + per-connection +
    // aggregate archive byte cap check happens atomically inside the SAME `finalize_state` lock
    // that inserts the turn entry.
    let pre_est = LOCAL_AUDIT_TURN_JSON_OVERHEAD_BYTES
        .saturating_add(rcpt.request_line.len())
        .saturating_add(rcpt.request_body_encoding.len())
        .saturating_add(rcpt.request_body_zstd_b64.len())
        .saturating_add(rcpt.response_body_zstd_b64.len());
    let precheck_overflow: Option<ArchiveBudgetOverflow> = {
        let Ok(st) = ctx.finalize_state.lock() else {
            return;
        };
        if st.tainted_conns.contains(&conn_id) {
            return;
        }
        if pre_est > MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES {
            Some(ArchiveBudgetOverflow::PerConnection {
                attempted_bytes: pre_est,
                limit_bytes: MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES,
            })
        } else if st.total_reserved_archive_bytes().saturating_add(pre_est)
            > MAX_TOTAL_BUFFERED_ARCHIVE_BYTES
        {
            Some(ArchiveBudgetOverflow::Aggregate {
                attempted_bytes: st.total_reserved_archive_bytes().saturating_add(pre_est),
                limit_bytes: MAX_TOTAL_BUFFERED_ARCHIVE_BYTES,
            })
        } else {
            None
        }
    };
    if let Some(overflow) = precheck_overflow {
        let msg = match overflow {
            ArchiveBudgetOverflow::PerConnection {
                attempted_bytes,
                limit_bytes,
            } => format!(
                "conn={conn_id} local audit archive budget exceeded ({attempted_bytes} B > {limit_bytes} B); discarding buffered turns fail-closed"
            ),
            ArchiveBudgetOverflow::Aggregate {
                attempted_bytes,
                limit_bytes,
            } => format!(
                "conn={conn_id} aggregate buffered local audit archive cap exceeded ({attempted_bytes} B > {limit_bytes} B across pending connections); discarding buffered turns fail-closed"
            ),
        };
        taint_summary_conn(ctx, conn_id, &msg);
        eprintln!("[relay summary] {msg}");
        return;
    }
    let (req_bytes, resp_bytes) = decode_receipt_bodies_for_leaf(rcpt);
    let is_ws_warmup =
        rcpt.request_line.starts_with("WS ") && is_codex_ws_warmup_request_bytes(&req_bytes);
    let leaf = compute_turn_leaf_from_payload(rcpt, &resp_bytes);
    let entry = LocalAuditTurnEntry {
        leaf,
        request_body_encoding: rcpt.request_body_encoding.clone(),
        request_body_zstd_b64: rcpt.request_body_zstd_b64.clone(),
        response_body_zstd_b64: rcpt.response_body_zstd_b64.clone(),
    };

    let mut budget_exceeded: Option<ArchiveBudgetOverflow> = None;
    if let Ok(mut st) = ctx.finalize_state.lock() {
        if let Err(overflow) = st.try_record_local_audit_turn_with_caps(
            conn_id,
            &ctx.upstream_host,
            is_ws_warmup,
            entry,
            MAX_AUDIT_ARCHIVE_PLAINTEXT_BYTES,
            MAX_TOTAL_BUFFERED_ARCHIVE_BYTES,
        ) {
            budget_exceeded = Some(overflow);
        }
    }
    if let Some(overflow) = budget_exceeded {
        let msg = match overflow {
            ArchiveBudgetOverflow::PerConnection {
                attempted_bytes,
                limit_bytes,
            } => format!(
                "conn={conn_id} local audit archive budget exceeded ({attempted_bytes} B > {limit_bytes} B); discarding buffered turns fail-closed"
            ),
            ArchiveBudgetOverflow::Aggregate {
                attempted_bytes,
                limit_bytes,
            } => format!(
                "conn={conn_id} aggregate buffered local audit archive cap exceeded ({attempted_bytes} B > {limit_bytes} B across pending connections); discarding buffered turns fail-closed"
            ),
        };
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] {msg}");
    }
}

/// Persists `enc_path`, `key_path`, and `summary_path` atomically as one crash-safe generation
/// via [`persist_summary_and_audit_bundle_atomic`], ensuring an interrupted replacement can NEVER
/// destroy or mismatch the last decryptable `(enc, key, summary)` generation.
fn persist_summary_and_audit_bundle(
    archive: &LocalAuditArchive,
    summary_receipt: &SignedSummaryReceipt,
    summary_path: &Path,
    enc_path: &Path,
    key_path: &Path,
) -> Result<()> {
    validate_distinct_paths(&[
        ("summary receipt", summary_path),
        ("encrypted audit archive", enc_path),
        ("audit archive key", key_path),
    ])?;

    let summary_json = serde_json::to_vec_pretty(summary_receipt)
        .context("serialize summary receipt")?;
    let key = generate_audit_key()?;
    let ciphertext = encrypt_audit_archive(archive, &key)?;

    // Format 64-char lowercase hex key + '\n' directly into a stack Zeroizing buffer.
    const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
    let mut key_hex_line = Zeroizing::new([0u8; 65]);
    for (i, &byte) in key.iter().enumerate() {
        key_hex_line[i * 2] = HEX_LOWER[(byte >> 4) as usize];
        key_hex_line[i * 2 + 1] = HEX_LOWER[(byte & 0x0f) as usize];
    }
    key_hex_line[64] = b'\n';

    let out_dir = summary_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    persist_summary_and_audit_bundle_atomic(
        out_dir,
        summary_path,
        enc_path,
        key_path,
        &summary_json,
        &ciphertext,
        &key_hex_line[..],
    )
    .context("atomically persist summary receipt and encrypted audit bundle")
}

#[cfg(test)]
fn audit_summary_receipt_text_before_write(
    pii_guard: &PiiGuard,
    summary_receipt: &SignedSummaryReceipt,
) -> Vec<String> {
    audit_summary_receipt_before_write_with_run_history(
        pii_guard,
        summary_receipt,
        &RunCredentialSnapshot::default(),
    )
}

/// Audits a `SignedSummaryReceipt` (including `initial_prompt_text`, `final_output_text`, AND
/// serialized summary JSON) against `pii_guard` AND the full bounded [`RunCredentialSnapshot`]
/// accumulated across the run (even when `PiiMode::Off`), failing closed whenever the credential
/// tracker overflowed its capacity or credential capture was incomplete (`[R11-SC-H1 / R12-SC-H1]`).
fn audit_summary_receipt_before_write_with_run_history(
    pii_guard: &PiiGuard,
    summary_receipt: &SignedSummaryReceipt,
    cred_history: &RunCredentialSnapshot,
) -> Vec<String> {
    let mut hard_blocks = Vec::new();
    if cred_history.is_overflowed() {
        hard_blocks.push(RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG.to_string());
    }
    if cred_history.is_incomplete_capture() {
        hard_blocks.push(RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG.to_string());
    }
    let history_slices = cred_history.typed_slices();
    let has_secrets = history_slices.iter().any(|s| s.value.len() >= 6);
    if pii_guard.mode() == PiiMode::Off && !has_secrets {
        return hard_blocks;
    }
    for (field, maybe_text) in [
        (
            "initial_prompt_text",
            summary_receipt.payload.initial_prompt_text.as_deref(),
        ),
        (
            "final_output_text",
            summary_receipt.payload.final_output_text.as_deref(),
        ),
    ] {
        if let Some(text) = maybe_text {
            for tag in pii_guard.audit_response_for_receipt_with_typed_secrets(
                text.as_bytes(),
                &[],
                &history_slices,
            ) {
                if is_hard_block_response_audit_tag(&tag) {
                    let full = format!("{field}:{tag}");
                    if !hard_blocks.contains(&full) {
                        hard_blocks.push(full);
                    }
                }
            }
        }
    }
    if has_secrets {
        match serde_json::to_vec(summary_receipt) {
            Ok(summary_json) => {
                for leak in scan_for_typed_secret_leaks(
                    &[("summary_receipt_json", &summary_json)],
                    &history_slices,
                ) {
                    let full = format!("summary_receipt:secret:turn_credential:{leak}");
                    if !hard_blocks.contains(&full) {
                        hard_blocks.push(full);
                    }
                }
            }
            Err(_) => {
                let full = "summary_receipt:response_body_decode_error".to_string();
                if !hard_blocks.contains(&full) {
                    hard_blocks.push(full);
                }
            }
        }
    }
    hard_blocks
}

async fn finalize_and_persist_summary_for_conn(ctx: &RelayServerContext, conn_id: u64) {
    if !ctx.summary_only {
        return;
    }
    // Atomically check taint, retire `tainted_conns` & `ws_warmup_skipped_conns`, and transfer the
    // sorted `BTreeMap` of turns PLUS its RAII byte-budget reservation (`[R9-SC-M3]`) under the
    // SINGLE `finalize_state` lock BEFORE calling the one-shot Verifier `FinalizeSummary` RPC.
    let (was_tainted, reserved) = {
        let Ok(mut st) = ctx.finalize_state.lock() else {
            return;
        };
        st.pending_conns.remove(&conn_id);
        st.ws_warmup_skipped_conns.remove(&conn_id);
        let tainted = st.tainted_conns.remove(&conn_id);
        if tainted {
            let _ = st.remove_conn_audit_buffers(conn_id);
            (true, None)
        } else {
            let taken = st.take_conn_audit_buffers_reserved_locked(conn_id, &ctx.finalize_state);
            (false, taken)
        }
    };
    if was_tainted {
        eprintln!(
            "[relay summary] REFUSING TO FINALIZE conn={conn_id}: connection was tainted by a PII or secret-leak block"
        );
        return;
    }
    let Some(reserved) = reserved else {
        return;
    };
    // Declare `_archive_reservation` BEFORE `turns`/`archive` so Rust's reverse-declaration drop
    // order guarantees the turn buffers are freed BEFORE the byte reservation is released,
    // including across early returns or async task cancellation (`[R9-SC-M3]`).
    let _archive_reservation = reserved.reservation;
    let turns: Vec<LocalAuditTurnEntry> = reserved.turns_map.into_values().collect();

    let summary_receipt = match ctx
        .daemon
        .finalize_connection_summary(
            conn_id,
            ctx.redact_summary_text,
            ctx.repo_commit_sha.clone(),
        )
        .await
    {
        Ok(s) => s,
        Err(e) => {
            let msg = format!("conn={conn_id} finalize summary failed: {e:#}");
            record_summary_error(ctx, &msg);
            eprintln!("[relay summary] {msg}");
            return;
        }
    };

    let archive = LocalAuditArchive {
        version: LOCAL_AUDIT_ARCHIVE_VERSION,
        host: ctx.upstream_host.clone(),
        conn_id,
        turns,
    };

    // Leaf-only Merkle root cross-check (does NOT decompress all turn bodies into RAM, so
    // >128 MiB multi-turn sessions still verify cleanly without hitting reveal-bundle limits).
    if let Err(e) = verify_archive_merkle_root(&summary_receipt, &archive) {
        let msg = format!(
            "conn={conn_id} local audit archive Merkle root mismatch against signed summary receipt: {e:#}"
        );
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] {msg}");
        return;
    }

    // [R11-SC-H1] Audit reassembled `initial_prompt_text` / `final_output_text` AND serialized
    // summary receipt against `pii_guard` plus the full bounded run credential history (failing
    // closed on tracker overflow) before persisting shareable summary JSON or audit bundle!
    let cred_snapshot = snapshot_run_credentials(ctx);
    let summary_pii_blocks = audit_summary_receipt_before_write_with_run_history(
        &ctx.pii_guard,
        &summary_receipt,
        &cred_snapshot,
    );
    let summary_tracker_incomplete = cred_snapshot.is_incomplete();
    drop(cred_snapshot);
    if !summary_pii_blocks.is_empty() {
        let msg = format!(
            "conn={conn_id} summary receipt PII/secret audit refused write: {:?}",
            summary_pii_blocks
        );
        let is_secret_tag = |t: &String| {
            t.contains("secret:turn_credential:")
                || t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG
                || t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG
        };
        if summary_pii_blocks.iter().any(is_secret_tag) {
            record_secret_leak_error(ctx, &msg);
        }
        if summary_pii_blocks.iter().any(|t| !is_secret_tag(t)) {
            record_pii_error(ctx, &msg);
        }
        if summary_tracker_incomplete {
            ctx.any_incomplete_response_audit
                .store(true, Ordering::SeqCst);
        }
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] REFUSING TO WRITE SUMMARY RECEIPT: {msg}");
        return;
    }

    let summary_path = ctx
        .out_dir
        .join(format!("conn-{conn_id:03}.summary.receipt.json"));
    let enc_path = ctx.out_dir.join(format!("conn-{conn_id:03}.audit.enc"));
    let key_path = ctx.out_dir.join(format!("conn-{conn_id:03}.audit.key"));

    for (dest, label) in [
        (&summary_path, "summary receipt"),
        (&enc_path, "encrypted audit archive"),
        (&key_path, "audit archive key"),
    ] {
        if let Err(e) = ensure_not_protected_input_path(&ctx.protected_input_paths, dest, label) {
            let msg = format!("conn={conn_id} persist summary/audit bundle refused: {e:#}");
            record_summary_error(ctx, &msg);
            eprintln!("[relay summary] {msg}");
            return;
        }
    }

    if let Err(e) = persist_summary_and_audit_bundle(
        &archive,
        &summary_receipt,
        &summary_path,
        &enc_path,
        &key_path,
    ) {
        let msg = format!("conn={conn_id} persist summary/audit bundle failed: {e:#}");
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] {msg}");
        return;
    }

    eprintln!(
        "[relay summary] conn={conn_id} tier={} turns={} merkle={}.. summary={} audit_enc={}",
        summary_receipt.payload.assurance_tier,
        summary_receipt.payload.turns_count,
        &summary_receipt.payload.transcript_merkle_root_sha384
            [..summary_receipt.payload.transcript_merkle_root_sha384.len().min(16)],
        summary_path.display(),
        enc_path.display()
    );

    if let Some(rec_summaries) = &ctx.recorded_summaries
        && let Ok(mut g) = rec_summaries.lock()
    {
        g.push((conn_id, summary_path, enc_path, key_path));
    }
}

/// Marks any connections with unfinished/in-flight turns (or all pending connections if any
/// connection worker panicked or timed out and was aborted during shutdown) as tainted so
/// [`finalize_all_pending_summaries`] can NEVER publish a summary whose turn audit was interrupted.
fn taint_incomplete_summary_conns_on_shutdown(
    ctx: &RelayServerContext,
    had_aborted_or_panicked_conn_task: bool,
) {
    if !ctx.summary_only {
        return;
    }
    let tainted_msg = {
        let Ok(mut st) = ctx.finalize_state.lock() else {
            return;
        };
        if had_aborted_or_panicked_conn_task
            || st.aborted_unassigned_turn
            || st.unassigned_active_turns > 0
        {
            st.aborted_unassigned_turn = true;
            let count = st.taint_all_pending_and_active();
            if count > 0 || had_aborted_or_panicked_conn_task {
                Some(format!(
                    "shutdown discarded {count} pending summary connection(s) due to aborted/unfinished turn audit"
                ))
            } else {
                None
            }
        } else {
            let active_cids: Vec<u64> = st
                .active_turns_by_conn
                .iter()
                .filter_map(|(&cid, &cnt)| (cnt > 0).then_some(cid))
                .collect();
            for &cid in &active_cids {
                st.tainted_conns.insert(cid);
                st.pending_conns.remove(&cid);
                st.remove_conn_audit_buffers(cid);
                st.ws_warmup_skipped_conns.remove(&cid);
            }
            if active_cids.is_empty() {
                None
            } else {
                Some(format!(
                    "shutdown discarded summary connection(s) {:?} with active unfinished turn audits",
                    active_cids
                ))
            }
        }
    };
    if let Some(msg) = tainted_msg {
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] {msg}");
    }
}

async fn finalize_all_pending_summaries(ctx: &RelayServerContext) {
    if !ctx.summary_only {
        return;
    }
    // Fail closed if any turn audit is still in flight or an unassigned turn was aborted.
    taint_incomplete_summary_conns_on_shutdown(ctx, false);

    let pending_conn_ids: Vec<u64> = {
        let Ok(mut st) = ctx.finalize_state.lock() else {
            return;
        };
        if st.aborted_unassigned_turn || st.unassigned_active_turns > 0 {
            st.taint_all_pending_and_active();
            return;
        }
        let mut ids: BTreeSet<u64> = st.local_audit_turns.keys().copied().collect();
        ids.extend(st.pending_conns.iter().copied());
        ids.extend(st.tainted_conns.iter().copied());
        // Never finalize any connection that still has an active unfinished turn.
        ids.retain(|cid| st.active_turns_by_conn.get(cid).copied().unwrap_or(0) == 0);
        st.pending_conns.clear();
        ids.into_iter().collect()
    };
    for conn_id in pending_conn_ids {
        finalize_and_persist_summary_for_conn(ctx, conn_id).await;
    }
    if let Ok(mut st) = ctx.finalize_state.lock() {
        st.tainted_conns.clear();
        st.ws_warmup_skipped_conns.clear();
    }
}

/// Deduplicates close-time audit reports by `conn_id`, ALWAYS preserving any
/// `anti_body_tamper_ok == false` entry if conflicting reports exist for the same connection.
fn merge_audit_reports(
    reports: impl IntoIterator<Item = ConnectionAuditReport>,
) -> Vec<ConnectionAuditReport> {
    let mut by_conn: BTreeMap<u64, ConnectionAuditReport> = BTreeMap::new();
    for rep in reports {
        match by_conn.entry(rep.conn_id) {
            Entry::Vacant(v) => {
                v.insert(rep);
            }
            Entry::Occupied(mut o) => {
                let existing = o.get();
                let replace = match (existing.anti_body_tamper_ok, rep.anti_body_tamper_ok) {
                    (true, false) => true,
                    (false, true) => false,
                    (false, false) => {
                        existing.cipher_suite.is_empty() && !rep.cipher_suite.is_empty()
                    }
                    (true, true) => {
                        (rep.turns_audited, rep.body_records_audited)
                            > (existing.turns_audited, existing.body_records_audited)
                    }
                };
                if replace {
                    o.insert(rep);
                }
            }
        }
    }
    by_conn.into_values().collect()
}

/// Fail-closed check ensuring every close-time audit passed AND every non-strict
/// (`!strict_body_zk`) receipt `conn_id` in `required_conn_ids` has a matching passing audit.
fn verify_required_audit_coverage_for_conn_ids(
    required_conn_ids: &BTreeSet<u64>,
    audits: &[ConnectionAuditReport],
) -> std::result::Result<(), Vec<String>> {
    let mut errors: Vec<String> = Vec::new();
    for audit in audits {
        if !audit.anti_body_tamper_ok {
            errors.push(format!(
                "conn {} failed close-time anti-body-tamper audit: {}",
                audit.conn_id,
                audit.error.as_deref().unwrap_or("anti_body_tamper_ok=false")
            ));
        }
    }

    for &conn_id in required_conn_ids {
        match audits.iter().find(|a| a.conn_id == conn_id) {
            Some(a) if a.anti_body_tamper_ok => {}
            Some(_) => {}
            None => {
                errors.push(format!(
                    "missing close-time anti-body-tamper audit report for non-strict receipt conn_id={conn_id}"
                ));
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Fail-closed check ensuring every close-time audit passed AND every non-strict
/// (`!strict_body_zk`) receipt's `conn_id` has a matching passing audit report.
#[cfg(test)]
fn verify_required_audit_coverage(
    receipts: &[SignedReceipt],
    audits: &[ConnectionAuditReport],
) -> std::result::Result<(), Vec<String>> {
    let required_conn_ids: BTreeSet<u64> = receipts
        .iter()
        .filter(|r| !r.payload.strict_body_zk)
        .map(|r| r.payload.conn_id)
        .collect();
    verify_required_audit_coverage_for_conn_ids(&required_conn_ids, audits)
}

fn fold_ws_upgrade_metrics(
    res: &mut TurnExecutionResult,
    turn_pii_audit: &mut PiiAuditReport,
    upg_wire: WireMetrics,
    upg_timings: TurnTimings,
    upg_record0_blocks: usize,
    upg_record0_secret_blocks: usize,
    upg_pii_audit: PiiAuditReport,
) {
    res.wire.ferret_cold_up_bytes += upg_wire.ferret_cold_up_bytes;
    res.wire.ferret_cold_down_bytes += upg_wire.ferret_cold_down_bytes;
    res.wire.handshake_up_bytes += upg_wire.handshake_up_bytes;
    res.wire.handshake_down_bytes += upg_wire.handshake_down_bytes;
    res.wire.qs1_up_bytes += upg_wire.qs1_up_bytes;
    res.wire.qs1_down_bytes += upg_wire.qs1_down_bytes;
    res.wire.qs2_up_bytes += upg_wire.qs2_up_bytes;
    res.wire.qs2_down_bytes += upg_wire.qs2_down_bytes;
    res.wire.ole_ghash_up_bytes += upg_wire.ole_ghash_up_bytes;
    res.wire.ole_ghash_down_bytes += upg_wire.ole_ghash_down_bytes;
    res.wire.body_up_bytes += upg_wire.body_up_bytes;
    res.wire.body_down_bytes += upg_wire.body_down_bytes;
    res.wire.response_up_bytes += upg_wire.response_up_bytes;
    res.wire.response_down_bytes += upg_wire.response_down_bytes;
    res.wire.total_up_bytes += upg_wire.total_up_bytes;
    res.wire.total_down_bytes += upg_wire.total_down_bytes;
    res.wire.reused_ferret_pool = upg_wire.reused_ferret_pool;

    res.timings.ferret_cold_s += upg_timings.ferret_cold_s;
    res.timings.tls_handshake_s += upg_timings.tls_handshake_s;
    res.timings.qs1_init_s += upg_timings.qs1_init_s;
    res.timings.record0_zk_s += upg_timings.record0_zk_s;
    res.timings.body_records_s += upg_timings.body_records_s;
    res.timings.receipt_sign_verify_s += upg_timings.receipt_sign_verify_s;
    res.timings.total_s += upg_timings.total_s;

    res.record0_blocks = upg_record0_blocks;
    res.record0_secret_blocks = upg_record0_secret_blocks;

    for field in upg_pii_audit.scrubbed_fields {
        if !turn_pii_audit.scrubbed_fields.contains(&field) {
            turn_pii_audit.scrubbed_fields.push(field);
        }
    }
    for warning in upg_pii_audit.remaining_warnings {
        if !turn_pii_audit.remaining_warnings.contains(&warning) {
            turn_pii_audit.remaining_warnings.push(warning);
        }
    }
    turn_pii_audit.blocked |= upg_pii_audit.blocked;
}

async fn send_local_ws_close(sock: &mut TcpStream, code: u16, reason: &str) {
    let close_msg = WsMessage::Close(Some(code), reason.to_string());
    if let Ok(frame) = encode_ws_message(&close_msg, false) {
        let _ = sock.write_all(&frame).await;
        let _ = sock.flush().await;
    }
    let _ = sock.shutdown().await;
}

const ADMITTED_PRE_SEND_BLOCK_MARKER: &str = "SECRET_LEAK_BLOCKED:";
const RESPONSE_CREDENTIAL_BLOCK_MARKER: &str = "RESPONSE_CREDENTIAL_BLOCKED:";

/// Revalidates an HTTP request or WebSocket upgrade AFTER transport admission (under the daemon
/// lock, immediately before the first outbound TLS write) against a FRESH credential snapshot AND
/// `any_incomplete_response_audit` (`[R13-SC-H2]`).
fn revalidate_admitted_request_pre_send(
    ctx: &RelayServerContext,
    split: &SplitRequest,
    decoded_body: &[u8],
    label: &str,
) -> Result<()> {
    let snap = snapshot_run_credentials(ctx);
    let incomplete =
        snap.is_incomplete() || ctx.any_incomplete_response_audit.load(Ordering::Acquire);
    let scan = scan_request_pre_send_with_run_history(split, decoded_body, &snap);
    drop(snap);
    if scan.hits > 0 || incomplete {
        if incomplete {
            ctx.any_incomplete_response_audit
                .store(true, Ordering::SeqCst);
        }
        let msg = format!(
            "{label} post-admission pre-send secret leak check blocked: {} leak(s): {:?}",
            scan.hits, scan.leaks
        );
        record_secret_leak_error(ctx, &msg);
        bail!("{ADMITTED_PRE_SEND_BLOCK_MARKER} {msg}");
    }
    Ok(())
}

/// Records typed response credentials from an HTTP `1xx`/final head, chunked trailer block, or
/// WebSocket `101` head BEFORE forwarding those bytes to the local client (`[R13-SC-H1]`).
fn record_relay_response_head_or_trailer_pre_forward(
    ctx: &RelayServerContext,
    raw_head: &[u8],
    label: &str,
) -> Result<()> {
    if let Err(err) = record_response_head_credentials_strict(
        &ctx.run_credentials,
        &ctx.any_incomplete_response_audit,
        raw_head,
        label,
    ) {
        let msg = format!("{label} pre-forward credential capture failed: {err:#}");
        record_secret_leak_error(ctx, &msg);
        bail!("{RESPONSE_CREDENTIAL_BLOCK_MARKER} {msg}");
    }
    Ok(())
}

/// Returns `true` iff the run credential tracker and incomplete-response-audit latch are BOTH
/// clean so a synthesized upstream RFC 6455 `Close` control frame may be transmitted (`[R13-SC-L2]`).
fn should_send_upstream_ws_close(ctx: &RelayServerContext) -> bool {
    let incomplete = snapshot_run_credentials(ctx).is_incomplete()
        || ctx.any_incomplete_response_audit.load(Ordering::Acquire);
    if incomplete {
        ctx.any_incomplete_response_audit
            .store(true, Ordering::SeqCst);
        return false;
    }
    true
}

/// Revalidates an outbound WebSocket application turn AFTER daemon lock admission (and after
/// draining any idle server records), IMMEDIATELY BEFORE transmitting the turn upstream, against
/// a FRESH [`RunCredentialSnapshot`], `any_incomplete_response_audit`, upgrade request secrets
/// (`split`), and `101` upgrade-response secrets (`[R14-SC-H1]`).
fn revalidate_admitted_ws_turn_pre_send(
    ctx: &RelayServerContext,
    split: &SplitRequest,
    ws_conn_id: u64,
    turn_payload: &[u8],
    upgrade_response_secrets: &[TypedSecretSlice<'_>],
) -> Result<()> {
    let snap = snapshot_run_credentials(ctx);
    let incomplete =
        snap.is_incomplete() || ctx.any_incomplete_response_audit.load(Ordering::Acquire);
    let scan = scan_ws_turn_pre_send_with_run_history(
        split,
        turn_payload,
        upgrade_response_secrets,
        &snap,
    );
    drop(snap);
    if scan.hits > 0 || incomplete {
        if incomplete {
            ctx.any_incomplete_response_audit
                .store(true, Ordering::SeqCst);
        }
        let msg = format!(
            "WS conn={ws_conn_id} post-admission pre-send secret leak check blocked: {} leak(s): {:?}",
            scan.hits, scan.leaks
        );
        record_secret_leak_error(ctx, &msg);
        taint_summary_conn(ctx, ws_conn_id, &msg);
        bail!("{ADMITTED_PRE_SEND_BLOCK_MARKER} {msg}");
    }
    Ok(())
}

/// Revalidates an outbound WebSocket control-frame payload (`Ping`, `Pong`, `Close` reason, or
/// idle automatic `Pong`) AFTER daemon lock admission, IMMEDIATELY BEFORE transmitting upstream,
/// against a FRESH [`RunCredentialSnapshot`], `any_incomplete_response_audit`, [`PiiGuard`],
/// upgrade request secrets (`split`), and `101` upgrade-response secrets (`[R14-SC-H1]`).
fn revalidate_admitted_ws_control_pre_send(
    ctx: &RelayServerContext,
    split: &SplitRequest,
    ws_conn_id: u64,
    payload_label: &str,
    payload: &[u8],
    upgrade_response_secrets: &[TypedSecretSlice<'_>],
) -> std::result::Result<(), WsControlPreSendBlock> {
    let mut cred_snapshot = snapshot_run_credentials(ctx);
    if ctx.any_incomplete_response_audit.load(Ordering::Acquire) {
        cred_snapshot.incomplete_capture = true;
    }
    let incomplete = cred_snapshot.is_incomplete();
    let res = check_ws_control_payload_pre_send(
        &ctx.pii_guard,
        split,
        payload_label,
        payload,
        upgrade_response_secrets,
        &cred_snapshot,
    );
    drop(cred_snapshot);
    match res {
        Ok(()) => {
            if incomplete {
                ctx.any_incomplete_response_audit
                    .store(true, Ordering::SeqCst);
                let msg = format!(
                    "WS conn={ws_conn_id} {payload_label} post-admission pre-send blocked: incomplete credential capture or response audit latched"
                );
                record_secret_leak_error(ctx, &msg);
                taint_summary_conn(ctx, ws_conn_id, &msg);
                return Err(WsControlPreSendBlock::SecretLeak {
                    message: msg,
                    tracker_overflowed: true,
                });
            }
            Ok(())
        }
        Err(WsControlPreSendBlock::Pii(err_msg)) => {
            record_pii_error(ctx, &err_msg);
            taint_summary_conn(ctx, ws_conn_id, &err_msg);
            Err(WsControlPreSendBlock::Pii(err_msg))
        }
        Err(WsControlPreSendBlock::SecretLeak {
            message,
            tracker_overflowed,
        }) => {
            let is_incomplete = tracker_overflowed || incomplete;
            if is_incomplete {
                ctx.any_incomplete_response_audit
                    .store(true, Ordering::SeqCst);
            }
            let full_msg = format!("WS conn={ws_conn_id} {message}");
            record_secret_leak_error(ctx, &full_msg);
            taint_summary_conn(ctx, ws_conn_id, &full_msg);
            Err(WsControlPreSendBlock::SecretLeak {
                message: full_msg,
                tracker_overflowed: is_incomplete,
            })
        }
    }
}

/// Sends a synthesized upstream RFC 6455 `Close` frame ONLY when the incomplete-capture / audit
/// latch is clear BOTH pre-lock AND post-lock immediately before transmitting (`[R13-SC-L2 / R14-SC-H1]`);
/// otherwise suppresses ALL upstream control frames.
async fn send_upstream_ws_close_if_audit_complete(
    ctx: &RelayServerContext,
    ws_session: &mut noldor::protocol::WsSessionHandle,
    code: u16,
    reason: &str,
) -> bool {
    if !should_send_upstream_ws_close(ctx) {
        return false;
    }
    let close_msg = WsMessage::Close(Some(code), reason.to_string());
    let mut suppressed_post_lock = false;
    let _ = ctx
        .daemon
        .send_ws_control_frame_with_guard(ws_session, &close_msg, || {
            if !should_send_upstream_ws_close(ctx) {
                suppressed_post_lock = true;
                bail!(
                    "{ADMITTED_PRE_SEND_BLOCK_MARKER} upstream WS Close suppressed post-lock: incomplete credential capture or response audit latched"
                );
            }
            Ok(())
        })
        .await;
    !suppressed_post_lock
}

async fn handle_local_ws_socket(
    mut local_sock: TcpStream,
    peer: SocketAddr,
    mut raw_head: Vec<u8>,
    ctx: RelayServerContext,
) {
    let (_empty_body, upgrade_pii_audit) =
        match sanitize_local_http_request(&mut raw_head, Vec::new(), &ctx.pii_guard) {
            Ok(v) => v,
            Err(e) => {
                raw_head.zeroize();
                let err_msg = format!("{e:#}");
                record_pii_error(&ctx, &err_msg);
                warn!("[relay ws] {peer}: PII guard refused WebSocket upgrade: {err_msg}");
                write_json_http_error(
                    &mut local_sock,
                    "403 Forbidden",
                    "pii_guard_blocked",
                    "request refused by PII guard",
                )
                .await;
                return;
            }
        };

    let split_res = parse_and_split_ws_upgrade(&raw_head, &ctx.upstream_host);
    raw_head.zeroize();
    drop(raw_head);

    let mut split = match split_res {
        Ok(s) => s,
        Err(e) => {
            latch_incomplete_credential_capture(&ctx);
            warn!("[relay ws] {peer}: WebSocket upgrade split failed: {e:#}");
            write_json_http_error(
                &mut local_sock,
                "400 Bad Request",
                "invalid_ws_upgrade",
                &e.to_string(),
            )
            .await;
            return;
        }
    };
    record_run_request_header_credentials(&ctx, &split.credential_typed_secret_slices());

    // [R12-SC-H1 / R12-SC-H2 / R12-SC-H3] Pre-send own-secret check on the WS upgrade Record 0
    // masked head against BOTH current-turn secrets AND historical `RunCredentialSnapshot`,
    // failing closed whenever the tracker overflowed or credential capture is incomplete BEFORE
    // dialing Verifier/upstream.
    let pre_upgrade_cred_snapshot = snapshot_run_credentials(&ctx);
    let pre_upgrade_scan =
        scan_request_pre_send_with_run_history(&split, &[], &pre_upgrade_cred_snapshot);
    let pre_upgrade_incomplete = pre_upgrade_cred_snapshot.is_incomplete();
    drop(pre_upgrade_cred_snapshot);
    if pre_upgrade_scan.hits > 0 || pre_upgrade_incomplete {
        split.secret_bytes.zeroize();
        if pre_upgrade_incomplete {
            ctx.any_incomplete_response_audit
                .store(true, Ordering::SeqCst);
        }
        let msg = format!(
            "WS upgrade pre-send secret leak check blocked: {} leak(s): {:?}",
            pre_upgrade_scan.hits, pre_upgrade_scan.leaks
        );
        record_secret_leak_error(&ctx, &msg);
        warn!("[relay ws] {peer}: {msg}");
        write_json_http_error(
            &mut local_sock,
            "403 Forbidden",
            "secret_leak_blocked",
            "refused to transmit request containing leaked secret header material or incomplete credential tracking",
        )
        .await;
        return;
    }

    // [R13-SC-H1 / R13-SC-H2] Revalidate the WS upgrade AFTER daemon lock admission (immediately
    // before the first outbound TLS write) AND record typed `1xx` / `101` response credentials
    // BEFORE returning `raw_101_head` to this handler.
    let upgrade = match ctx
        .daemon
        .open_ws_session_with_guards(
            &split,
            || revalidate_admitted_request_pre_send(&ctx, &split, &[], "WS upgrade"),
            |raw_head| {
                record_relay_response_head_or_trailer_pre_forward(
                    &ctx,
                    raw_head,
                    "WS upgrade 101 response head",
                )
            },
        )
        .await
    {
        Ok(u) => u,
        Err(e) => {
            split.secret_bytes.zeroize();
            let err_msg = format!("{e:#}");
            eprintln!("[relay ws] upgrade FAILED: {err_msg}");
            if err_msg.contains(ADMITTED_PRE_SEND_BLOCK_MARKER)
                || err_msg.contains(RESPONSE_CREDENTIAL_BLOCK_MARKER)
            {
                write_json_http_error(
                    &mut local_sock,
                    "403 Forbidden",
                    "secret_leak_blocked",
                    "refused to transmit request or forward response with leaked secret material or incomplete credential tracking",
                )
                .await;
            } else if err_msg.contains("SYBIL_DUPLICATE") {
                record_sybil_error(&ctx, &err_msg);
                write_json_http_error(
                    &mut local_sock,
                    "403 Forbidden",
                    "sybil_duplicate",
                    &err_msg,
                )
                .await;
            } else if err_msg.contains("POLICY_REJECTED") {
                record_policy_error(&ctx, &err_msg);
                write_json_http_error(
                    &mut local_sock,
                    "403 Forbidden",
                    "policy_rejected",
                    &err_msg,
                )
                .await;
            } else {
                write_json_http_error(
                    &mut local_sock,
                    "502 Bad Gateway",
                    "ws_upgrade_failed",
                    "noldor WebSocket upgrade failed",
                )
                .await;
            }
            return;
        }
    };

    let mut ws_session = upgrade.session;
    record_run_response_credentials(&ctx, &ws_session.upgrade_response_typed_secret_slices());
    let ws_conn_id = ws_session.conn_id();
    let raw_101_head = upgrade.raw_101_head;
    let leftover_server_bytes = upgrade.leftover_server_bytes;
    let upgrade_up_bytes = upgrade.wire.total_up_bytes;
    let upgrade_down_bytes = upgrade.wire.total_down_bytes;
    let upgrade_elapsed_s = upgrade.timings.total_s;

    let mut pending_upgrade_metrics = Some((
        upgrade.wire,
        upgrade.timings,
        upgrade.record0_blocks,
        upgrade.record0_secret_blocks,
        upgrade_pii_audit,
    ));

    let mut write_101_ok = true;
    if let Err(e) = local_sock.write_all(&raw_101_head).await {
        warn!("[relay ws conn={ws_conn_id}] {peer}: write 101 head failed: {e}");
        write_101_ok = false;
    } else if !leftover_server_bytes.is_empty()
        && let Err(e) = local_sock.write_all(&leftover_server_bytes).await
    {
        warn!("[relay ws conn={ws_conn_id}] {peer}: write 101 leftover failed: {e}");
        write_101_ok = false;
    } else if let Err(e) = local_sock.flush().await {
        warn!("[relay ws conn={ws_conn_id}] {peer}: flush 101 failed: {e}");
        write_101_ok = false;
    }

    if write_101_ok {
        let nul_info = match (
            ws_session.nullifier_source(),
            ws_session.account_nullifier_sha384(),
        ) {
            (Some(src), Some(nul)) => format!(" nullifier={src}:{}..", &nul[..nul.len().min(16)]),
            _ => String::new(),
        };
        let task_info = ws_session
            .task_id()
            .map(|tid| format!(" task_id={tid}"))
            .unwrap_or_default();
        eprintln!(
            "[relay ws conn={ws_conn_id}] 101 Switching Protocols {} {}{task_info}{nul_info} | up={upgrade_up_bytes}B down={upgrade_down_bytes}B elapsed={upgrade_elapsed_s:.3}s",
            ws_session.host(),
            ws_session.target(),
        );

        let mut local_decoder = WsStreamDecoder::new(true);
        loop {
            enum WsLoopEvent {
                Shutdown,
                Local(Result<Option<WsMessage>>),
                Upstream(Result<Option<RawRecord>>),
            }

            let event = tokio::select! {
                _ = ctx.wait_for_shutdown() => WsLoopEvent::Shutdown,
                local_msg = local_decoder.read_next_message(&mut local_sock) => WsLoopEvent::Local(local_msg),
                upstream_rec = ws_session.read_next_upstream_tls_record() => WsLoopEvent::Upstream(upstream_rec),
            };

            match event {
                WsLoopEvent::Shutdown => {
                    let _ = local_sock.shutdown().await;
                    break;
                }
                WsLoopEvent::Local(Ok(Some(WsMessage::Text(json_text))))
                    if is_codex_ws_turn_request(&json_text) =>
                {
                    let (sanitized_bytes, _enc, mut turn_pii_audit) = match ctx
                        .pii_guard
                        .sanitize_request_body(json_text.as_bytes(), None)
                    {
                        Ok(v) => v,
                        Err(e) => {
                            let err_msg = format!("{e:#}");
                            record_pii_error(&ctx, &err_msg);
                            warn!(
                                "[relay ws conn={ws_conn_id}] {peer}: PII guard refused WS turn: {err_msg}"
                            );
                            let _ = send_upstream_ws_close_if_audit_complete(
                                &ctx,
                                &mut ws_session,
                                1008,
                                "pii_guard_blocked",
                            )
                            .await;
                            send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked").await;
                            break;
                        }
                    };
                    let sanitized_str = match String::from_utf8(sanitized_bytes) {
                        Ok(s) => s,
                        Err(e) => {
                            let err_msg = format!("sanitized WS payload is not valid UTF-8: {e}");
                            record_pii_error(&ctx, &err_msg);
                            warn!("[relay ws conn={ws_conn_id}] {peer}: {err_msg}");
                            let _ = send_upstream_ws_close_if_audit_complete(
                                &ctx,
                                &mut ws_session,
                                1008,
                                "invalid_utf8_after_pii_scrub",
                            )
                            .await;
                            send_local_ws_close(
                                &mut local_sock,
                                1008,
                                "invalid_utf8_after_pii_scrub",
                            )
                            .await;
                            break;
                        }
                    };

                    // [R10-SC-H3 / R11-SC-H1 / R12-SC-H1 / R12-SC-H3] Pre-send own-secret scan:
                    // refuse BEFORE sending if the WS JSON message echoes any secret credential
                    // from the upgrade request headers, the upstream `101 Switching Protocols`
                    // response (e.g. Set-Cookie), or any earlier turn in the bounded run
                    // credential history, OR if the tracker overflowed / credential capture is
                    // incomplete!
                    let upgrade_resp_secrets = ws_session.upgrade_response_typed_secret_slices();
                    let pre_ws_cred_snapshot = snapshot_run_credentials(&ctx);
                    let pre_ws_scan = scan_ws_turn_pre_send_with_run_history(
                        &split,
                        sanitized_str.as_bytes(),
                        &upgrade_resp_secrets,
                        &pre_ws_cred_snapshot,
                    );
                    let pre_ws_incomplete = pre_ws_cred_snapshot.is_incomplete();
                    drop(pre_ws_cred_snapshot);
                    drop(upgrade_resp_secrets);
                    if pre_ws_scan.hits > 0 || pre_ws_incomplete {
                        if pre_ws_incomplete {
                            ctx.any_incomplete_response_audit
                                .store(true, Ordering::SeqCst);
                        }
                        let msg = format!(
                            "WS conn={ws_conn_id} pre-send secret leak check blocked: {} leak(s): {:?}",
                            pre_ws_scan.hits, pre_ws_scan.leaks
                        );
                        record_secret_leak_error(&ctx, &msg);
                        taint_summary_conn(&ctx, ws_conn_id, &msg);
                        warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                        if !pre_ws_incomplete {
                            let _ = send_upstream_ws_close_if_audit_complete(
                                &ctx,
                                &mut ws_session,
                                1008,
                                "secret_leak_blocked",
                            )
                            .await;
                        }
                        send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked").await;
                        break;
                    }

                    // [R12-SC-M1 / R14-SC-H1] Snapshot immutable `101` upgrade-response secrets in
                    // a zeroizing buffer before borrowing `&mut ws_session` so BOTH post-lock turn
                    // revalidation (`pre_send_admitted`) AND active-turn automatic RFC 6455 Pongs
                    // (`check_auto_pong`) run under the daemon lock immediately before sending!
                    let active_turn_upgrade_resp_secrets: Vec<(String, Zeroizing<Vec<u8>>)> =
                        ws_session
                            .upgrade_response_typed_secret_slices()
                            .into_iter()
                            .map(|s| (s.header_name.to_string(), Zeroizing::new(s.value.to_vec())))
                            .collect();
                    let mut active_pong_block_reason: Option<&'static str> = None;

                    let ws_active_turn_guard = ActiveTurnGuard::enter_for_conn(&ctx, ws_conn_id);
                    let ws_response_audit_guard = ResponseAuditGuard::enter(&ctx);
                    let (turn_res, wrote_any) = {
                        let mut tracked = TrackWritten {
                            inner: &mut local_sock,
                            wrote_any: false,
                        };
                        let r = ctx
                            .daemon
                            .execute_ws_turn_with_guards(
                                &mut ws_session,
                                &sanitized_str,
                                &mut tracked,
                                || {
                                    let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                                        active_turn_upgrade_resp_secrets
                                            .iter()
                                            .map(|(h, v)| TypedSecretSlice {
                                                header_name: h.as_str(),
                                                value: v.as_slice(),
                                            })
                                            .collect();
                                    revalidate_admitted_ws_turn_pre_send(
                                        &ctx,
                                        &split,
                                        ws_conn_id,
                                        sanitized_str.as_bytes(),
                                        &upgrade_resp_slices,
                                    )
                                },
                                |ping_payload| {
                                    let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                                        active_turn_upgrade_resp_secrets
                                            .iter()
                                            .map(|(h, v)| TypedSecretSlice {
                                                header_name: h.as_str(),
                                                value: v.as_slice(),
                                            })
                                            .collect();
                                    let cred_snapshot = snapshot_run_credentials(&ctx);
                                    let pre_check = check_ws_control_payload_pre_send(
                                        &ctx.pii_guard,
                                        &split,
                                        "ws_active_turn_auto_pong_payload",
                                        ping_payload,
                                        &upgrade_resp_slices,
                                        &cred_snapshot,
                                    );
                                    drop(cred_snapshot);
                                    drop(upgrade_resp_slices);
                                    match pre_check {
                                        Ok(()) => Ok(()),
                                        Err(WsControlPreSendBlock::Pii(err_msg)) => {
                                            record_pii_error(&ctx, &err_msg);
                                            taint_summary_conn(&ctx, ws_conn_id, &err_msg);
                                            warn!(
                                                "[relay ws conn={ws_conn_id}] {peer}: PII guard refused active-turn automatic WS Pong: {err_msg}"
                                            );
                                            active_pong_block_reason = Some("pii_guard_blocked");
                                            bail!(
                                                "active-turn automatic WS Pong refused by PII guard: {err_msg}"
                                            );
                                        }
                                        Err(WsControlPreSendBlock::SecretLeak {
                                            message,
                                            tracker_overflowed,
                                        }) => {
                                            if tracker_overflowed {
                                                ctx.any_incomplete_response_audit
                                                    .store(true, Ordering::SeqCst);
                                            }
                                            let msg = format!("WS conn={ws_conn_id} {message}");
                                            record_secret_leak_error(&ctx, &msg);
                                            taint_summary_conn(&ctx, ws_conn_id, &msg);
                                            warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                                            active_pong_block_reason = Some("secret_leak_blocked");
                                            bail!(
                                                "active-turn automatic WS Pong refused by secret guard: {msg}"
                                            );
                                        }
                                    }
                                },
                            )
                            .await;
                        (r, tracked.wrote_any())
                    };
                    drop(active_turn_upgrade_resp_secrets);

                    match turn_res {
                        Ok(mut res) => {
                            record_run_response_credentials(
                                &ctx,
                                &res.typed_response_secret_slices(),
                            );
                            if let Some((
                                upg_wire,
                                upg_timings,
                                upg_record0_blocks,
                                upg_record0_secret_blocks,
                                upg_pii_audit,
                            )) = pending_upgrade_metrics.take()
                            {
                                fold_ws_upgrade_metrics(
                                    &mut res,
                                    &mut turn_pii_audit,
                                    upg_wire,
                                    upg_timings,
                                    upg_record0_blocks,
                                    upg_record0_secret_blocks,
                                    upg_pii_audit,
                                );
                            }

                            let n = res.payload().turn_index;
                            let (receipt_path, meta_path) =
                                build_turn_output_paths(&ctx.out_dir, &ctx.prefix, n);

                            let receipt_json = match res.audit_json() {
                                Ok(b) => b,
                                Err(e) => {
                                    let msg = format!(
                                        "WS conn={ws_conn_id} turn #{n}: serialize receipt JSON failed: {e:#}"
                                    );
                                    record_receipt_write_error(&ctx, &msg);
                                    taint_summary_conn(&ctx, ws_conn_id, &msg);
                                    eprintln!("[relay ws conn={ws_conn_id} #{n}] {msg}");
                                    ws_response_audit_guard.mark_incomplete();
                                    let should_drain = ws_active_turn_guard.release();
                                    if should_drain {
                                        drain_pending_summary_finalizations(&ctx).await;
                                    }
                                    break;
                                }
                            };

                            let mut meta = TurnMeta {
                                protocol: res.payload().protocol.clone(),
                                turn_index: res.payload().turn_index,
                                conn_id: res.payload().conn_id,
                                host: res.payload().host.clone(),
                                cipher_suite: res.payload().cipher_suite.clone(),
                                key_exchange_group: res.payload().key_exchange_group.clone(),
                                base_ot: res.payload().base_ot.clone(),
                                signature_scheme: res.payload().signature_scheme.clone(),
                                request_line: res.payload().request_line.clone(),
                                response_status: res.payload().response_status_code.to_string(),
                                request_header_bytes: res.request_header_bytes,
                                request_body_bytes: res.request_body_bytes,
                                response_wire_bytes: res.response_wire_bytes,
                                response_body_bytes: res.response_body_bytes,
                                record0_blocks: res.record0_blocks,
                                record0_secret_blocks: res.record0_secret_blocks,
                                strict_body_zk: res.strict_body_zk,
                                keep_alive_pooled: res.keep_alive_pooled,
                                anti_body_tamper_ok: res.anti_body_tamper_ok,
                                wire: res.wire.clone(),
                                timings: res.timings.clone(),
                                receipt_file_bytes: receipt_json.len(),
                                process_peak_rss_mb: peak_rss_mb(),
                                secret_scan: Default::default(),
                                pii_audit: Some(turn_pii_audit.clone()),
                                task_id: res.payload().task_id.clone(),
                                account_nullifier_sha384: res
                                    .payload()
                                    .account_nullifier_sha384
                                    .clone(),
                                nullifier_source: res.payload().nullifier_source.clone(),
                                commit_before_decrypt: res.payload().commit_before_decrypt,
                                request_reasoning_effort: res
                                    .payload()
                                    .request_reasoning_effort
                                    .clone(),
                                response_reasoning_effort: res
                                    .payload()
                                    .response_reasoning_effort
                                    .clone(),
                                noldor_version: res.payload().noldor_version.clone(),
                                receipt: receipt_filename_for_meta(&receipt_path),
                            };

                            // Run BOTH response PII and typed turn+run-history secret-leak audits
                            // BEFORE inserting this turn into `--summary-only` local archive state
                            // so an interrupted, leaked, or tracker-overflowed audit can never
                            // publish an unaudited turn (`[R9-SC-H3 / R11-SC-H1]`)!
                            let cred_snapshot = snapshot_run_credentials(&ctx);
                            let mut turn_typed_secrets = split.credential_typed_secret_slices();
                            turn_typed_secrets.extend(res.typed_response_secret_slices());
                            let (resp_hard_blocks, resp_soft_warnings) = audit_turn_before_archive(
                                &ctx.pii_guard,
                                &res,
                                &meta,
                                &turn_typed_secrets,
                                &cred_snapshot,
                            );
                            drop(turn_typed_secrets);
                            if !resp_soft_warnings.is_empty()
                                && let Some(ref mut pii_aud) = meta.pii_audit
                            {
                                for w in resp_soft_warnings {
                                    let tag = format!("response:{w}");
                                    if !pii_aud.remaining_warnings.contains(&tag) {
                                        pii_aud.remaining_warnings.push(tag);
                                    }
                                }
                            }
                            if !resp_hard_blocks.is_empty() {
                                let tracker_incomplete = cred_snapshot.is_incomplete();
                                drop(cred_snapshot);
                                res.response_secret_values.zeroize();
                                res.response_secret_headers.clear();
                                let msg = format!(
                                    "WS conn={ws_conn_id} turn #{n}: response PII/secret audit refused receipt write: {:?}",
                                    resp_hard_blocks
                                );
                                let is_secret_tag = |t: &String| {
                                    t.starts_with("secret:turn_credential:")
                                        || t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG
                                        || t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG
                                };
                                if resp_hard_blocks.iter().any(is_secret_tag) {
                                    record_secret_leak_error(&ctx, &msg);
                                }
                                if resp_hard_blocks.iter().any(|t| !is_secret_tag(t)) {
                                    record_pii_error(&ctx, &msg);
                                }
                                if tracker_incomplete {
                                    ctx.any_incomplete_response_audit
                                        .store(true, Ordering::SeqCst);
                                }
                                taint_summary_conn(&ctx, ws_conn_id, &msg);
                                ws_response_audit_guard.complete();
                                let should_drain = ws_active_turn_guard.release();
                                eprintln!(
                                    "[relay ws conn={ws_conn_id} #{n}] REFUSING TO WRITE RECEIPT: response PII/secret hits: {:?}",
                                    resp_hard_blocks
                                );
                                if should_drain {
                                    drain_pending_summary_finalizations(&ctx).await;
                                }
                                send_local_ws_close(&mut local_sock, 1011, "response_pii_blocked")
                                    .await;
                                break;
                            }

                            let pre_meta_json = serde_json::to_vec_pretty(&meta).unwrap_or_default();
                            // [R8-HTTP-M1/M2 / R11-SC-H1] Scan against upgrade request secrets,
                            // exact header-typed raw-byte upstream response auth/identity headers,
                            // AND bounded run credential history (failing closed on overflow).
                            let extra_typed_secrets = res.typed_response_secret_slices();
                            let secret_scan = scan_turn_for_secret_leaks_with_run_history(
                                &split,
                                &receipt_json,
                                &pre_meta_json,
                                &extra_typed_secrets,
                                &cred_snapshot,
                            );
                            drop(extra_typed_secrets);
                            let tracker_incomplete = cred_snapshot.is_incomplete();
                            drop(cred_snapshot);
                            res.response_secret_values.zeroize();
                            res.response_secret_headers.clear();

                            if secret_scan.hits > 0 || tracker_incomplete {
                                if tracker_incomplete {
                                    ctx.any_incomplete_response_audit
                                        .store(true, Ordering::SeqCst);
                                }
                                let msg = format!(
                                    "WS conn={ws_conn_id} turn #{n}: {} secret leak(s) detected: {:?}",
                                    secret_scan.hits, secret_scan.leaks
                                );
                                record_secret_leak_error(&ctx, &msg);
                                taint_summary_conn(&ctx, ws_conn_id, &msg);
                                ws_response_audit_guard.complete();
                                let should_drain = ws_active_turn_guard.release();
                                eprintln!(
                                    "[relay ws conn={ws_conn_id} #{n}] REFUSING TO WRITE RECEIPT: {} secret leak(s) detected: {:?}",
                                    secret_scan.hits, secret_scan.leaks
                                );
                                if should_drain {
                                    drain_pending_summary_finalizations(&ctx).await;
                                }
                                send_local_ws_close(&mut local_sock, 1011, "secret_leak_blocked")
                                    .await;
                                break;
                            }
                            meta.secret_scan = secret_scan;
                            ws_response_audit_guard.complete();
                            // Publish into local `--summary-only` archive ONLY AFTER BOTH privacy
                            // and secret audits passed, while `ws_active_turn_guard` is still held.
                            if ctx.summary_only {
                                record_local_audit_turn(&ctx, res.payload());
                            }
                            let should_drain = ws_active_turn_guard.release();
                            if should_drain {
                                drain_pending_summary_finalizations(&ctx).await;
                            }

                            if !ctx.summary_only {
                                let mut wrote_receipt = false;
                                if let Err(e) = ensure_not_protected_input_path(
                                    &ctx.protected_input_paths,
                                    &receipt_path,
                                    "WS receipt",
                                )
                                .and_then(|()| {
                                    write_private_output_file(&receipt_path, &receipt_json)
                                }) {
                                    let msg = format!(
                                        "WS conn={ws_conn_id} turn #{n}: write receipt {} failed: {e:#}",
                                        receipt_path.display()
                                    );
                                    record_receipt_write_error(&ctx, &msg);
                                    eprintln!(
                                        "[relay ws conn={ws_conn_id} #{n}] write receipt failed: {e:#}"
                                    );
                                } else {
                                    wrote_receipt = true;
                                }
                                match serde_json::to_vec_pretty(&meta) {
                                    Ok(meta_json) => {
                                        if let Err(e) = ensure_not_protected_input_path(
                                            &ctx.protected_input_paths,
                                            &meta_path,
                                            "WS metadata",
                                        )
                                        .and_then(|()| {
                                            write_private_output_file(&meta_path, &meta_json)
                                        }) {
                                            let msg = format!(
                                                "WS conn={ws_conn_id} turn #{n}: write meta {} failed: {e:#}",
                                                meta_path.display()
                                            );
                                            record_receipt_write_error(&ctx, &msg);
                                            eprintln!(
                                                "[relay ws conn={ws_conn_id} #{n}] write meta failed: {e:#}"
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!(
                                            "WS conn={ws_conn_id} turn #{n}: serialize meta JSON failed: {e:#}"
                                        );
                                        record_receipt_write_error(&ctx, &msg);
                                        eprintln!(
                                            "[relay ws conn={ws_conn_id} #{n}] serialize meta failed: {e:#}"
                                        );
                                    }
                                }
                                if wrote_receipt
                                    && let Some(rec_list) = &ctx.recorded_receipts
                                    && let Ok(mut g) = rec_list.lock()
                                {
                                    g.push((n, receipt_path.clone()));
                                }
                            }

                            let model_str = res
                                .payload()
                                .response_model
                                .as_deref()
                                .or(res.payload().request_model.as_deref())
                                .unwrap_or("unknown");
                            let turn_task_info =
                                match (&meta.task_id, &meta.account_nullifier_sha384) {
                                    (Some(tid), Some(nul)) => format!(
                                        " task_id={tid} nullifier={}..",
                                        &nul[..nul.len().min(16)]
                                    ),
                                    (Some(tid), None) => format!(" task_id={tid}"),
                                    (None, Some(nul)) => {
                                        format!(" nullifier={}..", &nul[..nul.len().min(16)])
                                    }
                                    (None, None) => String::new(),
                                };
                            let receipt_log_suffix = if ctx.summary_only {
                                "summary_only=true".to_string()
                            } else {
                                format!("receipt={}", receipt_path.display())
                            };
                            eprintln!(
                                "[relay] [WS] turn={n} conn={} model={model_str}{turn_task_info} req={}B resp={}B wire_up={}B wire_down={}B ttfb={:.3}s total={:.3}s {receipt_log_suffix}",
                                meta.conn_id,
                                meta.request_body_bytes,
                                meta.response_body_bytes,
                                meta.wire.total_up_bytes,
                                meta.wire.total_down_bytes,
                                meta.timings.upstream_ttfb_s,
                                meta.timings.total_s,
                            );

                            let log_line = RelayTurnLogLine {
                                event: "turn_complete",
                                turn: n,
                                conn_id: meta.conn_id,
                                host: meta.host.clone(),
                                cipher_suite: meta.cipher_suite.clone(),
                                key_exchange_group: meta.key_exchange_group.clone(),
                                reused_tls_connection: meta.wire.reused_tls_connection,
                                reused_ferret_pool: meta.wire.reused_ferret_pool,
                                request_line: meta.request_line.clone(),
                                response_status_code: res.payload().response_status_code,
                                request_body_bytes: meta.request_body_bytes,
                                response_body_bytes: meta.response_body_bytes,
                                wire_up_bytes: meta.wire.total_up_bytes,
                                wire_down_bytes: meta.wire.total_down_bytes,
                                ferret_cold_up_bytes: meta.wire.ferret_cold_up_bytes,
                                ferret_cold_down_bytes: meta.wire.ferret_cold_down_bytes,
                                handshake_up_bytes: meta.wire.handshake_up_bytes,
                                handshake_down_bytes: meta.wire.handshake_down_bytes,
                                qs1_up_bytes: meta.wire.qs1_up_bytes,
                                qs1_down_bytes: meta.wire.qs1_down_bytes,
                                qs2_up_bytes: meta.wire.qs2_up_bytes,
                                qs2_down_bytes: meta.wire.qs2_down_bytes,
                                ole_ghash_up_bytes: meta.wire.ole_ghash_up_bytes,
                                ole_ghash_down_bytes: meta.wire.ole_ghash_down_bytes,
                                body_up_bytes: meta.wire.body_up_bytes,
                                body_down_bytes: meta.wire.body_down_bytes,
                                response_up_bytes: meta.wire.response_up_bytes,
                                response_down_bytes: meta.wire.response_down_bytes,
                                ttfb_s: meta.timings.upstream_ttfb_s,
                                total_s: meta.timings.total_s,
                                keep_alive_pooled: meta.keep_alive_pooled,
                                anti_body_tamper_ok: meta.anti_body_tamper_ok,
                                secret_leaks: meta.secret_scan.hits,
                                pii_scrubbed_fields: turn_pii_audit.scrubbed_fields.len(),
                                task_id: meta.task_id.clone(),
                                account_nullifier_sha384: meta.account_nullifier_sha384.clone(),
                                nullifier_source: meta.nullifier_source.clone(),
                                commit_before_decrypt: meta.commit_before_decrypt,
                                request_reasoning_effort: meta.request_reasoning_effort.clone(),
                                response_reasoning_effort: meta.response_reasoning_effort.clone(),
                                peak_rss_mb: meta.process_peak_rss_mb,
                                receipt: (!ctx.summary_only)
                                    .then(|| receipt_path.display().to_string()),
                                meta: (!ctx.summary_only).then(|| meta_path.display().to_string()),
                            };
                            if let Ok(s) = serde_json::to_string(&log_line) {
                                eprintln!("{s}");
                            }

                            if !res.response_keep_alive {
                                let _ = local_sock.shutdown().await;
                                break;
                            }
                        }
                        Err(e) => {
                            if wrote_any {
                                ws_response_audit_guard.mark_incomplete();
                            } else {
                                ws_response_audit_guard.mark_unstreamed();
                            }
                            let should_drain = ws_active_turn_guard.release();
                            if should_drain {
                                drain_pending_summary_finalizations(&ctx).await;
                            }
                            let err_msg = format!("{e:#}");
                            eprintln!("[relay ws conn={ws_conn_id}] turn FAILED: {err_msg}");
                            let is_sybil = err_msg.contains("SYBIL_DUPLICATE");
                            let is_policy = err_msg.contains("POLICY_REJECTED");
                            if is_sybil {
                                record_sybil_error(&ctx, &err_msg);
                            }
                            if is_policy {
                                record_policy_error(&ctx, &err_msg);
                            }
                            if !wrote_any {
                                if let Some(pong_reason) = active_pong_block_reason {
                                    send_local_ws_close(&mut local_sock, 1008, pong_reason).await;
                                } else if err_msg.contains(ADMITTED_PRE_SEND_BLOCK_MARKER) {
                                    send_local_ws_close(
                                        &mut local_sock,
                                        1008,
                                        "secret_leak_blocked",
                                    )
                                    .await;
                                } else if is_sybil {
                                    send_local_ws_close(&mut local_sock, 1008, "sybil_duplicate")
                                        .await;
                                } else if is_policy {
                                    send_local_ws_close(&mut local_sock, 1008, "policy_rejected")
                                        .await;
                                } else {
                                    send_local_ws_close(&mut local_sock, 1011, "ws_turn_failed")
                                        .await;
                                }
                            } else {
                                let _ = local_sock.shutdown().await;
                            }
                            break;
                        }
                    }
                }
                WsLoopEvent::Local(Ok(Some(msg @ (WsMessage::Ping(_) | WsMessage::Pong(_))))) => {
                    let payload = match &msg {
                        WsMessage::Ping(p) | WsMessage::Pong(p) => p.as_slice(),
                        _ => unreachable!(),
                    };
                    let upgrade_resp_secrets_owned: Vec<(String, Zeroizing<Vec<u8>>)> = ws_session
                        .upgrade_response_typed_secret_slices()
                        .into_iter()
                        .map(|s| (s.header_name.to_string(), Zeroizing::new(s.value.to_vec())))
                        .collect();
                    let pre_check = {
                        let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                            upgrade_resp_secrets_owned
                                .iter()
                                .map(|(h, v)| TypedSecretSlice {
                                    header_name: h.as_str(),
                                    value: v.as_slice(),
                                })
                                .collect();
                        let cred_snapshot = snapshot_run_credentials(&ctx);
                        let res = check_ws_control_payload_pre_send(
                            &ctx.pii_guard,
                            &split,
                            "ws_control_payload",
                            payload,
                            &upgrade_resp_slices,
                            &cred_snapshot,
                        );
                        drop(cred_snapshot);
                        res
                    };
                    match pre_check {
                        Ok(()) => {}
                        Err(WsControlPreSendBlock::Pii(err_msg)) => {
                            drop(upgrade_resp_secrets_owned);
                            record_pii_error(&ctx, &err_msg);
                            taint_summary_conn(&ctx, ws_conn_id, &err_msg);
                            warn!(
                                "[relay ws conn={ws_conn_id}] {peer}: PII guard refused WS control frame: {err_msg}"
                            );
                            let _ = send_upstream_ws_close_if_audit_complete(
                                &ctx,
                                &mut ws_session,
                                1008,
                                "pii_guard_blocked",
                            )
                            .await;
                            send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked").await;
                            break;
                        }
                        Err(WsControlPreSendBlock::SecretLeak {
                            message,
                            tracker_overflowed,
                        }) => {
                            drop(upgrade_resp_secrets_owned);
                            if tracker_overflowed {
                                ctx.any_incomplete_response_audit
                                    .store(true, Ordering::SeqCst);
                            }
                            let msg = format!("WS conn={ws_conn_id} {message}");
                            record_secret_leak_error(&ctx, &msg);
                            taint_summary_conn(&ctx, ws_conn_id, &msg);
                            warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                            if !tracker_overflowed {
                                let _ = send_upstream_ws_close_if_audit_complete(
                                    &ctx,
                                    &mut ws_session,
                                    1008,
                                    "secret_leak_blocked",
                                )
                                .await;
                            }
                            send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked").await;
                            break;
                        }
                    }
                    // [R14-SC-H1] Revalidate the actual client control frame AFTER acquiring the
                    // daemon lock immediately BEFORE transmitting upstream.
                    let mut post_lock_block: Option<WsControlPreSendBlock> = None;
                    let send_res = ctx
                        .daemon
                        .send_ws_control_frame_with_guard(&mut ws_session, &msg, || {
                            let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                                upgrade_resp_secrets_owned
                                    .iter()
                                    .map(|(h, v)| TypedSecretSlice {
                                        header_name: h.as_str(),
                                        value: v.as_slice(),
                                    })
                                    .collect();
                            match revalidate_admitted_ws_control_pre_send(
                                &ctx,
                                &split,
                                ws_conn_id,
                                "ws_control_payload",
                                payload,
                                &upgrade_resp_slices,
                            ) {
                                Ok(()) => Ok(()),
                                Err(block) => {
                                    post_lock_block = Some(block);
                                    bail!(
                                        "{ADMITTED_PRE_SEND_BLOCK_MARKER} WS control frame blocked post-lock"
                                    );
                                }
                            }
                        })
                        .await;
                    drop(upgrade_resp_secrets_owned);
                    if let Err(e) = send_res {
                        match post_lock_block {
                            Some(WsControlPreSendBlock::Pii(err_msg)) => {
                                warn!(
                                    "[relay ws conn={ws_conn_id}] {peer}: post-lock PII guard refused WS control frame: {err_msg}"
                                );
                                let _ = send_upstream_ws_close_if_audit_complete(
                                    &ctx,
                                    &mut ws_session,
                                    1008,
                                    "pii_guard_blocked",
                                )
                                .await;
                                send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked")
                                    .await;
                            }
                            Some(WsControlPreSendBlock::SecretLeak {
                                message,
                                tracker_overflowed,
                            }) => {
                                warn!("[relay ws conn={ws_conn_id}] {peer}: {message}");
                                if !tracker_overflowed {
                                    let _ = send_upstream_ws_close_if_audit_complete(
                                        &ctx,
                                        &mut ws_session,
                                        1008,
                                        "secret_leak_blocked",
                                    )
                                    .await;
                                }
                                send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked")
                                    .await;
                            }
                            None => {
                                warn!(
                                    "[relay ws conn={ws_conn_id}] {peer}: forward WS control frame failed: {e:#}"
                                );
                            }
                        }
                        break;
                    }
                }
                WsLoopEvent::Local(Ok(Some(msg @ WsMessage::Close(_, _)))) => {
                    let WsMessage::Close(_, ref reason) = msg else {
                        unreachable!();
                    };
                    let upgrade_resp_secrets_owned: Vec<(String, Zeroizing<Vec<u8>>)> = ws_session
                        .upgrade_response_typed_secret_slices()
                        .into_iter()
                        .map(|s| (s.header_name.to_string(), Zeroizing::new(s.value.to_vec())))
                        .collect();
                    let pre_check = {
                        let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                            upgrade_resp_secrets_owned
                                .iter()
                                .map(|(h, v)| TypedSecretSlice {
                                    header_name: h.as_str(),
                                    value: v.as_slice(),
                                })
                                .collect();
                        let cred_snapshot = snapshot_run_credentials(&ctx);
                        let res = check_ws_control_payload_pre_send(
                            &ctx.pii_guard,
                            &split,
                            "ws_close_reason",
                            reason.as_bytes(),
                            &upgrade_resp_slices,
                            &cred_snapshot,
                        );
                        drop(cred_snapshot);
                        res
                    };
                    match pre_check {
                        Ok(()) => {}
                        Err(WsControlPreSendBlock::Pii(err_msg)) => {
                            drop(upgrade_resp_secrets_owned);
                            record_pii_error(&ctx, &err_msg);
                            taint_summary_conn(&ctx, ws_conn_id, &err_msg);
                            warn!(
                                "[relay ws conn={ws_conn_id}] {peer}: PII guard refused WS Close reason: {err_msg}"
                            );
                            let _ = send_upstream_ws_close_if_audit_complete(
                                &ctx,
                                &mut ws_session,
                                1008,
                                "pii_guard_blocked",
                            )
                            .await;
                            send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked").await;
                            break;
                        }
                        Err(WsControlPreSendBlock::SecretLeak {
                            message,
                            tracker_overflowed,
                        }) => {
                            drop(upgrade_resp_secrets_owned);
                            if tracker_overflowed {
                                ctx.any_incomplete_response_audit
                                    .store(true, Ordering::SeqCst);
                            }
                            let msg = format!("WS conn={ws_conn_id} {message}");
                            record_secret_leak_error(&ctx, &msg);
                            taint_summary_conn(&ctx, ws_conn_id, &msg);
                            warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                            if !tracker_overflowed {
                                let _ = send_upstream_ws_close_if_audit_complete(
                                    &ctx,
                                    &mut ws_session,
                                    1008,
                                    "secret_leak_blocked",
                                )
                                .await;
                            }
                            send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked").await;
                            break;
                        }
                    }
                    // [R14-SC-H1] Revalidate the client Close frame AFTER acquiring the daemon
                    // lock immediately BEFORE transmitting upstream.
                    let mut post_lock_block: Option<WsControlPreSendBlock> = None;
                    let send_res = ctx
                        .daemon
                        .send_ws_control_frame_with_guard(&mut ws_session, &msg, || {
                            let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                                upgrade_resp_secrets_owned
                                    .iter()
                                    .map(|(h, v)| TypedSecretSlice {
                                        header_name: h.as_str(),
                                        value: v.as_slice(),
                                    })
                                    .collect();
                            match revalidate_admitted_ws_control_pre_send(
                                &ctx,
                                &split,
                                ws_conn_id,
                                "ws_close_reason",
                                reason.as_bytes(),
                                &upgrade_resp_slices,
                            ) {
                                Ok(()) => Ok(()),
                                Err(block) => {
                                    post_lock_block = Some(block);
                                    bail!(
                                        "{ADMITTED_PRE_SEND_BLOCK_MARKER} WS Close frame blocked post-lock"
                                    );
                                }
                            }
                        })
                        .await;
                    drop(upgrade_resp_secrets_owned);
                    if send_res.is_err() {
                        match post_lock_block {
                            Some(WsControlPreSendBlock::Pii(err_msg)) => {
                                warn!(
                                    "[relay ws conn={ws_conn_id}] {peer}: post-lock PII guard refused WS Close reason: {err_msg}"
                                );
                                let _ = send_upstream_ws_close_if_audit_complete(
                                    &ctx,
                                    &mut ws_session,
                                    1008,
                                    "pii_guard_blocked",
                                )
                                .await;
                                send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked")
                                    .await;
                                break;
                            }
                            Some(WsControlPreSendBlock::SecretLeak {
                                message,
                                tracker_overflowed,
                            }) => {
                                warn!("[relay ws conn={ws_conn_id}] {peer}: {message}");
                                if !tracker_overflowed {
                                    let _ = send_upstream_ws_close_if_audit_complete(
                                        &ctx,
                                        &mut ws_session,
                                        1008,
                                        "secret_leak_blocked",
                                    )
                                    .await;
                                }
                                send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked")
                                    .await;
                                break;
                            }
                            None => {}
                        }
                    }
                    let _ = local_sock.shutdown().await;
                    break;
                }
                WsLoopEvent::Local(Ok(Some(WsMessage::Text(other_text)))) => {
                    warn!(
                        "[relay ws conn={ws_conn_id}] {peer}: closing session on non-turn client WS text frame ({} B)",
                        other_text.len()
                    );
                    // [R13-SC-L2] Check incomplete-capture / audit latch BEFORE sending an upstream
                    // Close frame; shut down locally with zero upstream frames if latched.
                    if !send_upstream_ws_close_if_audit_complete(
                        &ctx,
                        &mut ws_session,
                        1003,
                        "unsupported_ws_message",
                    )
                    .await
                    {
                        warn!(
                            "[relay ws conn={ws_conn_id}] {peer}: suppressing upstream WS Close on unsupported text frame because incomplete-capture latch is set"
                        );
                    }
                    send_local_ws_close(&mut local_sock, 1003, "unsupported_ws_message").await;
                    break;
                }
                WsLoopEvent::Local(Ok(Some(WsMessage::Binary(bin)))) => {
                    warn!(
                        "[relay ws conn={ws_conn_id}] {peer}: closing session on unsupported client WS binary frame ({} B)",
                        bin.len()
                    );
                    // [R13-SC-L2] Check incomplete-capture / audit latch BEFORE sending an upstream
                    // Close frame; shut down locally with zero upstream frames if latched.
                    if !send_upstream_ws_close_if_audit_complete(
                        &ctx,
                        &mut ws_session,
                        1003,
                        "unsupported_ws_binary",
                    )
                    .await
                    {
                        warn!(
                            "[relay ws conn={ws_conn_id}] {peer}: suppressing upstream WS Close on unsupported binary frame because incomplete-capture latch is set"
                        );
                    }
                    send_local_ws_close(&mut local_sock, 1003, "unsupported_ws_binary").await;
                    break;
                }
                WsLoopEvent::Local(Ok(None)) => break,
                WsLoopEvent::Local(Err(e)) => {
                    warn!("[relay ws conn={ws_conn_id}] {peer}: local WS read error: {e:#}");
                    break;
                }
                WsLoopEvent::Upstream(Ok(Some(rec))) => {
                    match ctx
                        .daemon
                        .process_ws_idle_server_record(&mut ws_session, rec, &mut local_sock)
                        .await
                    {
                        Ok(WsIdleAction::Continue) => {}
                        Ok(WsIdleAction::NeedsPong(p)) => {
                            // [R11-SC-M4 / R14-SC-H1] Route automatic server-Ping Pong replies
                            // through BOTH outbound PII AND upgrade-response + run-history typed
                            // credential pre-send checks BOTH pre-lock AND post-lock before echoing
                            // upstream!
                            let upgrade_resp_secrets_owned: Vec<(String, Zeroizing<Vec<u8>>)> =
                                ws_session
                                    .upgrade_response_typed_secret_slices()
                                    .into_iter()
                                    .map(|s| {
                                        (s.header_name.to_string(), Zeroizing::new(s.value.to_vec()))
                                    })
                                    .collect();
                            let pre_check = {
                                let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                                    upgrade_resp_secrets_owned
                                        .iter()
                                        .map(|(h, v)| TypedSecretSlice {
                                            header_name: h.as_str(),
                                            value: v.as_slice(),
                                        })
                                        .collect();
                                let cred_snapshot = snapshot_run_credentials(&ctx);
                                let res = check_ws_control_payload_pre_send(
                                    &ctx.pii_guard,
                                    &split,
                                    "ws_auto_pong_payload",
                                    p.as_slice(),
                                    &upgrade_resp_slices,
                                    &cred_snapshot,
                                );
                                drop(cred_snapshot);
                                res
                            };
                            match pre_check {
                                Ok(()) => {}
                                Err(WsControlPreSendBlock::Pii(err_msg)) => {
                                    drop(upgrade_resp_secrets_owned);
                                    record_pii_error(&ctx, &err_msg);
                                    taint_summary_conn(&ctx, ws_conn_id, &err_msg);
                                    warn!(
                                        "[relay ws conn={ws_conn_id}] {peer}: PII guard refused automatic WS Pong: {err_msg}"
                                    );
                                    let _ = send_upstream_ws_close_if_audit_complete(
                                        &ctx,
                                        &mut ws_session,
                                        1008,
                                        "pii_guard_blocked",
                                    )
                                    .await;
                                    send_local_ws_close(
                                        &mut local_sock,
                                        1008,
                                        "pii_guard_blocked",
                                    )
                                    .await;
                                    break;
                                }
                                Err(WsControlPreSendBlock::SecretLeak {
                                    message,
                                    tracker_overflowed,
                                }) => {
                                    drop(upgrade_resp_secrets_owned);
                                    if tracker_overflowed {
                                        ctx.any_incomplete_response_audit
                                            .store(true, Ordering::SeqCst);
                                    }
                                    let msg = format!("WS conn={ws_conn_id} {message}");
                                    record_secret_leak_error(&ctx, &msg);
                                    taint_summary_conn(&ctx, ws_conn_id, &msg);
                                    warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                                    if !tracker_overflowed {
                                        let _ = send_upstream_ws_close_if_audit_complete(
                                            &ctx,
                                            &mut ws_session,
                                            1008,
                                            "secret_leak_blocked",
                                        )
                                        .await;
                                    }
                                    send_local_ws_close(
                                        &mut local_sock,
                                        1008,
                                        "secret_leak_blocked",
                                    )
                                    .await;
                                    break;
                                }
                            }
                            let pong_msg = WsMessage::Pong(p);
                            let pong_payload = match &pong_msg {
                                WsMessage::Pong(b) => b.as_slice(),
                                _ => unreachable!(),
                            };
                            let mut post_lock_block: Option<WsControlPreSendBlock> = None;
                            let send_res = ctx
                                .daemon
                                .send_ws_control_frame_with_guard(
                                    &mut ws_session,
                                    &pong_msg,
                                    || {
                                        let upgrade_resp_slices: Vec<TypedSecretSlice<'_>> =
                                            upgrade_resp_secrets_owned
                                                .iter()
                                                .map(|(h, v)| TypedSecretSlice {
                                                    header_name: h.as_str(),
                                                    value: v.as_slice(),
                                                })
                                                .collect();
                                        match revalidate_admitted_ws_control_pre_send(
                                            &ctx,
                                            &split,
                                            ws_conn_id,
                                            "ws_auto_pong_payload",
                                            pong_payload,
                                            &upgrade_resp_slices,
                                        ) {
                                            Ok(()) => Ok(()),
                                            Err(block) => {
                                                post_lock_block = Some(block);
                                                bail!(
                                                    "{ADMITTED_PRE_SEND_BLOCK_MARKER} automatic WS Pong blocked post-lock"
                                                );
                                            }
                                        }
                                    },
                                )
                                .await;
                            drop(upgrade_resp_secrets_owned);
                            if let Err(e) = send_res {
                                match post_lock_block {
                                    Some(WsControlPreSendBlock::Pii(err_msg)) => {
                                        warn!(
                                            "[relay ws conn={ws_conn_id}] {peer}: post-lock PII guard refused automatic WS Pong: {err_msg}"
                                        );
                                        let _ = send_upstream_ws_close_if_audit_complete(
                                            &ctx,
                                            &mut ws_session,
                                            1008,
                                            "pii_guard_blocked",
                                        )
                                        .await;
                                        send_local_ws_close(
                                            &mut local_sock,
                                            1008,
                                            "pii_guard_blocked",
                                        )
                                        .await;
                                    }
                                    Some(WsControlPreSendBlock::SecretLeak {
                                        message,
                                        tracker_overflowed,
                                    }) => {
                                        warn!("[relay ws conn={ws_conn_id}] {peer}: {message}");
                                        if !tracker_overflowed {
                                            let _ = send_upstream_ws_close_if_audit_complete(
                                                &ctx,
                                                &mut ws_session,
                                                1008,
                                                "secret_leak_blocked",
                                            )
                                            .await;
                                        }
                                        send_local_ws_close(
                                            &mut local_sock,
                                            1008,
                                            "secret_leak_blocked",
                                        )
                                        .await;
                                    }
                                    None => {
                                        warn!(
                                            "[relay ws conn={ws_conn_id}] {peer}: send WS Pong failed: {e:#}"
                                        );
                                    }
                                }
                                break;
                            }
                        }
                        Ok(WsIdleAction::UpstreamClosed) => {
                            let _ = local_sock.shutdown().await;
                            break;
                        }
                        Err(e) => {
                            warn!(
                                "[relay ws conn={ws_conn_id}] {peer}: upstream idle WS record error: {e:#}"
                            );
                            break;
                        }
                    }
                }
                WsLoopEvent::Upstream(Ok(None)) => {
                    let _ = local_sock.shutdown().await;
                    break;
                }
                WsLoopEvent::Upstream(Err(e)) => {
                    warn!(
                        "[relay ws conn={ws_conn_id}] {peer}: upstream TLS read error: {e:#}"
                    );
                    break;
                }
            }
        }
    }

    // Zeroize upgrade secret header bytes now that the WebSocket session is ending.
    split.secret_bytes.zeroize();
    drop(split);

    let ws_host = ws_session.host().to_string();
    let ws_turns_completed = ws_session.turns_completed();
    match ctx.daemon.close_ws_session_and_audit(&mut ws_session).await {
        Ok(Some(audit)) => {
            let audit_path = ctx
                .out_dir
                .join(format!("conn-{:03}.audit.json", audit.conn_id));
            if let Err(e) = persist_audit_report_file(&ctx, &audit_path, &audit) {
                let msg = format!(
                    "WS conn={}: persist close-time audit {} failed: {e:#}",
                    audit.conn_id,
                    audit_path.display()
                );
                record_receipt_write_error(&ctx, &msg);
                eprintln!("[relay ws conn={}] {msg}", audit.conn_id);
            }
            eprintln!(
                "[relay ws conn={}] close-time anti-body-tamper audit turns_audited={} records_audited={} ok={}",
                audit.conn_id,
                audit.turns_audited,
                audit.body_records_audited,
                audit.anti_body_tamper_ok
            );
            if audit.anti_body_tamper_ok {
                finalize_and_persist_summary_for_conn(&ctx, ws_conn_id).await;
            } else {
                retire_closed_summary_conn(&ctx, ws_conn_id);
            }
        }
        Ok(None) => {
            eprintln!("[relay ws conn={ws_conn_id}] session closed cleanly (no audit report)");
            finalize_and_persist_summary_for_conn(&ctx, ws_conn_id).await;
        }
        Err(e) => {
            retire_closed_summary_conn(&ctx, ws_conn_id);
            let err_msg = format!("{e:#}");
            eprintln!(
                "[relay ws conn={ws_conn_id}] close-time anti-body-tamper audit FAILED: {err_msg}"
            );
            if let Some(ws_failures) = &ctx.local_ws_audit_failures
                && let Ok(mut g) = ws_failures.lock()
            {
                g.record(ConnectionAuditReport {
                    conn_id: ws_conn_id,
                    host: ws_host,
                    cipher_suite: String::new(),
                    key_exchange_group: String::new(),
                    turns_completed: ws_turns_completed,
                    turns_audited: 0,
                    body_records_audited: 0,
                    anti_body_tamper_ok: false,
                    error: Some(err_msg),
                });
            }
        }
    }
    drop(ws_session);
    drain_and_persist_daemon_audits(&ctx).await;
}

const RETRYABLE_HTTP_RESPONSE: &[u8] =
    b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

async fn write_json_http_error(
    sock: &mut TcpStream,
    status_line: &str,
    err_type: &str,
    message: &str,
) {
    let mut payload =
        serde_json::json!({"type":"error","error":{"type":err_type,"message":message}});
    if matches!(err_type, "policy_rejected" | "sybil_duplicate") {
        let (code, hint) = diagnostic_for(message);
        payload["error"]["error_code"] = code.into();
        payload["error"]["remediation"] = hint.into();
    }
    let msg = payload.to_string();
    let head = format!(
        "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        msg.len()
    );
    let _ = sock.write_all(head.as_bytes()).await;
    let _ = sock.write_all(msg.as_bytes()).await;
    let _ = sock.shutdown().await;
}

async fn handle_local_relay_socket(
    mut local_sock: TcpStream,
    peer: SocketAddr,
    ctx: RelayServerContext,
) {
    // Support HTTP/1.1 keep-alive on the local CLI socket AND across separate sockets!
    loop {
        // [R12-SC-H1] Pre-reserve a zeroizing head buffer OUTSIDE `tokio::select!` and read the
        // HTTP head FIRST so credentials are captured into `ctx.run_credentials` BEFORE reading
        // any body bytes (and even shutdown cancellation or I/O timeout mid-head latches
        // incomplete capture fail-closed across pre-send, receipt, summary, and child-output gates).
        let mut partial_head = Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
        let (mut raw_head, body) = tokio::select! {
            _ = ctx.wait_for_shutdown() => {
                if !partial_head.is_empty() {
                    latch_incomplete_credential_capture(&ctx);
                }
                let _ = local_sock.shutdown().await;
                break;
            }
            req_res = read_and_capture_local_http_request_with_expect_and_body_timeout(
                &mut local_sock,
                &mut partial_head,
                &ctx.run_credentials,
                &ctx.any_incomplete_response_audit,
                Some(LOCAL_RELAY_HTTP_IDLE_READ_TIMEOUT),
                Some(LOCAL_RELAY_HTTP_INTERIM_WRITE_TIMEOUT),
                Some(LOCAL_RELAY_HTTP_BODY_COMPLETE_TIMEOUT),
            ) => match req_res {
                Ok(Some(req)) => req,
                Ok(None) => break,
                Err(HttpRequestReadError::ExpectationFailed) => {
                    warn!("[relay] {peer}: unsupported HTTP Expect header; returning 417 Expectation Failed");
                    write_json_http_error(
                        &mut local_sock,
                        "417 Expectation Failed",
                        "expectation_failed",
                        "unsupported HTTP Expect header value",
                    )
                    .await;
                    break;
                }
                Err(HttpRequestReadError::IdleTimeout) => {
                    warn!("[relay] {peer}: closing idle local HTTP relay connection (timeout)");
                    let _ = local_sock.shutdown().await;
                    break;
                }
                Err(e) => {
                    warn!("[relay] {peer}: local HTTP read error ({}): {e:#}", e.reason_code());
                    break;
                }
            },
        };
        drop(partial_head);

        let local_wants_close = local_request_wants_close(&raw_head);
        let req_path = local_request_path(&raw_head);

        // Reject cross-site browser requests (CSWSH / DNS rebinding) carrying an `Origin` header.
        if local_request_has_origin_header(&raw_head) {
            raw_head.zeroize();
            warn!("[relay] {peer}: rejecting local HTTP/WS request with browser Origin header");
            write_json_http_error(
                &mut local_sock,
                "403 Forbidden",
                "browser_origin_rejected",
                "local noldor relay rejects requests carrying a browser Origin header",
            )
            .await;
            break;
        }

        if path_matches_refuse_list(&req_path, &ctx.normalized_refuse_paths) {
            raw_head.zeroize();
            let _ = local_sock
                .write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                .await;
            let _ = local_sock.shutdown().await;
            break;
        }

        if is_websocket_upgrade_request(&raw_head) {
            if !body.is_empty() {
                raw_head.zeroize();
                write_json_http_error(
                    &mut local_sock,
                    "400 Bad Request",
                    "invalid_ws_upgrade",
                    "WebSocket upgrade request must not include a request body",
                )
                .await;
                break;
            }
            handle_local_ws_socket(local_sock, peer, raw_head, ctx.clone()).await;
            break;
        }

        if local_request_has_upgrade(&raw_head) {
            raw_head.zeroize();
            let msg = b"non-websocket HTTP upgrade not supported by noldor relay";
            let head = format!(
                "HTTP/1.1 501 Not Implemented\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                msg.len()
            );
            let _ = local_sock.write_all(head.as_bytes()).await;
            let _ = local_sock.write_all(msg).await;
            let _ = local_sock.shutdown().await;
            break;
        }

        let (sanitized_body, pii_audit) =
            match sanitize_local_http_request(&mut raw_head, body, &ctx.pii_guard) {
                Ok(v) => v,
                Err(e) => {
                    raw_head.zeroize();
                    let err_msg = format!("{e:#}");
                    record_pii_error(&ctx, &err_msg);
                    warn!("[relay] {peer}: PII guard refused request: {err_msg}");
                    write_json_http_error(
                        &mut local_sock,
                        "403 Forbidden",
                        "pii_guard_blocked",
                        "request refused by PII guard",
                    )
                    .await;
                    break;
                }
            };

        let pre_send_content_encoding = extract_raw_content_encoding(&raw_head);
        let split_res = parse_and_split_http_request(&raw_head, sanitized_body, &ctx.upstream_host);
        // Zeroize raw HTTP headers (including secret Authorization / Cookie bytes) immediately after splitting!
        raw_head.zeroize();
        drop(raw_head);

        let mut split = match split_res {
            Ok(s) => s,
            Err(e) => {
                latch_incomplete_credential_capture(&ctx);
                warn!("[relay] {peer}: HTTP split failed: {e:#}");
                write_json_http_error(
                    &mut local_sock,
                    "400 Bad Request",
                    "invalid_request",
                    &e.to_string(),
                )
                .await;
                break;
            }
        };
        record_run_request_header_credentials(&ctx, &split.credential_typed_secret_slices());

        // [R11-SC-H1 / R12-SC-H1 / R12-SC-H2 / R12-SC-H3] Pre-send own-secret head + body scan:
        // refuse BEFORE sending to Verifier/upstream if Record 0 masked headers or the request
        // body echoes any secret credential from this turn's headers or accumulated run credential
        // history, OR if the credential tracker overflowed / capture is incomplete.
        let pre_send_decoded = match decode_body_for_pre_send_scan(
            pre_send_content_encoding.as_deref(),
            &split.body,
        ) {
            Ok(d) => d,
            Err(e) => {
                split.secret_bytes.zeroize();
                let msg = format!("HTTP pre-send secret scan body decode failed: {e:#}");
                record_secret_leak_error(&ctx, &msg);
                warn!("[relay] {peer}: {msg}");
                write_json_http_error(
                    &mut local_sock,
                    "400 Bad Request",
                    "invalid_content_encoding",
                    "refused to transmit request with unsupported or corrupt Content-Encoding",
                )
                .await;
                break;
            }
        };
        let pre_send_cred_snapshot = snapshot_run_credentials(&ctx);
        let pre_send_scan = scan_request_pre_send_with_run_history(
            &split,
            pre_send_decoded.as_slice(),
            &pre_send_cred_snapshot,
        );
        let pre_send_incomplete = pre_send_cred_snapshot.is_incomplete();
        drop(pre_send_cred_snapshot);
        if pre_send_scan.hits > 0 || pre_send_incomplete {
            drop(pre_send_decoded);
            split.secret_bytes.zeroize();
            if pre_send_incomplete {
                ctx.any_incomplete_response_audit
                    .store(true, Ordering::SeqCst);
            }
            let msg = format!(
                "HTTP pre-send secret leak check blocked: {} leak(s): {:?}",
                pre_send_scan.hits, pre_send_scan.leaks
            );
            record_secret_leak_error(&ctx, &msg);
            warn!("[relay] {peer}: {msg}");
            write_json_http_error(
                &mut local_sock,
                "403 Forbidden",
                "secret_leak_blocked",
                "refused to transmit request containing leaked secret header material or incomplete credential tracking",
            )
            .await;
            break;
        }

        let mut active_turn_guard = ActiveTurnGuard::enter(&ctx);
        let response_audit_guard = ResponseAuditGuard::enter(&ctx);
        // [R13-SC-H1 / R13-SC-H2] Revalidate the request AFTER daemon lock admission (immediately
        // before the first outbound TLS write) AND record typed response credentials from every
        // `1xx`/final response head and completed chunked trailer BEFORE forwarding bytes to the
        // local client.
        let (turn_res, wrote_any) = {
            let mut tracked = TrackWritten {
                inner: &mut local_sock,
                wrote_any: false,
            };
            let r = ctx
                .daemon
                .execute_turn_with_guards(
                    &split,
                    &mut tracked,
                    || {
                        revalidate_admitted_request_pre_send(
                            &ctx,
                            &split,
                            pre_send_decoded.as_slice(),
                            "HTTP",
                        )
                    },
                    |raw_head| {
                        record_relay_response_head_or_trailer_pre_forward(
                            &ctx,
                            raw_head,
                            "HTTP relay response head/trailer",
                        )
                    },
                )
                .await;
            (r, tracked.wrote_any())
        };
        drop(pre_send_decoded);

        match turn_res {
            Ok(mut res) => {
                record_run_response_credentials(&ctx, &res.typed_response_secret_slices());
                // Pin `active_turn_guard` to `turn_conn_id` and keep it held until BOTH PII/secret
                // audits AND post-audit leaf publication complete so no sibling task or shutdown
                // can publish an unaudited turn.
                let turn_conn_id = res.payload().conn_id;
                active_turn_guard.assign_conn(turn_conn_id);

                // Use the Verifier/Daemon-locked monotonic `turn_index` for race-free filenames!
                let n = res.payload().turn_index;
                let (receipt_path, meta_path) =
                    build_turn_output_paths(&ctx.out_dir, &ctx.prefix, n);

                let receipt_json = match res.audit_json() {
                    Ok(b) => b,
                    Err(e) => {
                        split.secret_bytes.zeroize();
                        let msg = format!("HTTP turn #{n}: serialize receipt JSON failed: {e:#}");
                        record_receipt_write_error(&ctx, &msg);
                        taint_summary_conn(&ctx, turn_conn_id, &msg);
                        eprintln!("[relay #{n}] {msg}");
                        response_audit_guard.mark_incomplete();
                        let should_drain = active_turn_guard.release();
                        if should_drain {
                            drain_pending_summary_finalizations(&ctx).await;
                        }
                        break;
                    }
                };

                for audit in res
                    .prior_closed_audits
                    .iter()
                    .chain(res.closed_audit.iter())
                {
                    let audit_path = ctx
                        .out_dir
                        .join(format!("conn-{:03}.audit.json", audit.conn_id));
                    if let Err(e) = persist_audit_report_file(&ctx, &audit_path, audit) {
                        let msg = format!(
                            "HTTP conn={}: persist close-time audit {} failed: {e:#}",
                            audit.conn_id,
                            audit_path.display()
                        );
                        record_receipt_write_error(&ctx, &msg);
                        eprintln!("[relay conn={}] {msg}", audit.conn_id);
                    }
                }

                let mut meta = TurnMeta {
                    protocol: res.payload().protocol.clone(),
                    turn_index: res.payload().turn_index,
                    conn_id: res.payload().conn_id,
                    host: res.payload().host.clone(),
                    cipher_suite: res.payload().cipher_suite.clone(),
                    key_exchange_group: res.payload().key_exchange_group.clone(),
                    base_ot: res.payload().base_ot.clone(),
                    signature_scheme: res.payload().signature_scheme.clone(),
                    request_line: split.request_line.clone(),
                    response_status: res.payload().response_status_code.to_string(),
                    request_header_bytes: res.request_header_bytes,
                    request_body_bytes: res.request_body_bytes,
                    response_wire_bytes: res.response_wire_bytes,
                    response_body_bytes: res.response_body_bytes,
                    record0_blocks: res.record0_blocks,
                    record0_secret_blocks: res.record0_secret_blocks,
                    strict_body_zk: res.strict_body_zk,
                    keep_alive_pooled: res.keep_alive_pooled,
                    anti_body_tamper_ok: res.anti_body_tamper_ok,
                    wire: res.wire.clone(),
                    timings: res.timings.clone(),
                    receipt_file_bytes: receipt_json.len(),
                    process_peak_rss_mb: peak_rss_mb(),
                    secret_scan: Default::default(),
                    pii_audit: Some(pii_audit.clone()),
                    task_id: res.payload().task_id.clone(),
                    account_nullifier_sha384: res.payload().account_nullifier_sha384.clone(),
                    nullifier_source: res.payload().nullifier_source.clone(),
                    commit_before_decrypt: res.payload().commit_before_decrypt,
                    request_reasoning_effort: res.payload().request_reasoning_effort.clone(),
                    response_reasoning_effort: res.payload().response_reasoning_effort.clone(),
                    noldor_version: res.payload().noldor_version.clone(),
                    receipt: receipt_filename_for_meta(&receipt_path),
                };

                let cred_snapshot = snapshot_run_credentials(&ctx);
                let mut turn_typed_secrets = split.credential_typed_secret_slices();
                turn_typed_secrets.extend(res.typed_response_secret_slices());
                let (resp_hard_blocks, resp_soft_warnings) = audit_turn_before_archive(
                    &ctx.pii_guard,
                    &res,
                    &meta,
                    &turn_typed_secrets,
                    &cred_snapshot,
                );
                drop(turn_typed_secrets);
                if !resp_soft_warnings.is_empty()
                    && let Some(ref mut pii_aud) = meta.pii_audit
                {
                    for w in resp_soft_warnings {
                        let tag = format!("response:{w}");
                        if !pii_aud.remaining_warnings.contains(&tag) {
                            pii_aud.remaining_warnings.push(tag);
                        }
                    }
                }
                if !resp_hard_blocks.is_empty() {
                    let tracker_incomplete = cred_snapshot.is_incomplete();
                    drop(cred_snapshot);
                    res.response_secret_values.zeroize();
                    res.response_secret_headers.clear();
                    split.secret_bytes.zeroize();
                    let msg = format!(
                        "HTTP turn #{n}: response PII/secret audit refused receipt write: {:?}",
                        resp_hard_blocks
                    );
                    let is_secret_tag = |t: &String| {
                        t.starts_with("secret:turn_credential:")
                            || t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG
                            || t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG
                    };
                    if resp_hard_blocks.iter().any(is_secret_tag) {
                        record_secret_leak_error(&ctx, &msg);
                    }
                    if resp_hard_blocks.iter().any(|t| !is_secret_tag(t)) {
                        record_pii_error(&ctx, &msg);
                    }
                    if tracker_incomplete {
                        ctx.any_incomplete_response_audit
                            .store(true, Ordering::SeqCst);
                    }
                    taint_summary_conn(&ctx, turn_conn_id, &msg);
                    for audit in &res.prior_closed_audits {
                        if audit.conn_id != turn_conn_id {
                            if audit.anti_body_tamper_ok {
                                queue_conn_for_summary_finalize(&ctx, audit.conn_id);
                            } else {
                                retire_closed_summary_conn(&ctx, audit.conn_id);
                            }
                        }
                    }
                    let should_drain_summaries = active_turn_guard.release();
                    response_audit_guard.complete();
                    eprintln!(
                        "[relay #{n}] REFUSING TO WRITE RECEIPT: response PII/secret hits: {:?}",
                        resp_hard_blocks
                    );
                    if should_drain_summaries {
                        drain_pending_summary_finalizations(&ctx).await;
                    }
                    break;
                }

                let pre_meta_json = serde_json::to_vec_pretty(&meta).unwrap_or_default();
                let extra_typed_secrets = res.typed_response_secret_slices();
                let secret_scan = scan_turn_for_secret_leaks_with_run_history(
                    &split,
                    &receipt_json,
                    &pre_meta_json,
                    &extra_typed_secrets,
                    &cred_snapshot,
                );
                drop(extra_typed_secrets);
                let tracker_incomplete = cred_snapshot.is_incomplete();
                drop(cred_snapshot);
                res.response_secret_values.zeroize();
                res.response_secret_headers.clear();
                split.secret_bytes.zeroize();

                if secret_scan.hits > 0 || tracker_incomplete {
                    if tracker_incomplete {
                        ctx.any_incomplete_response_audit
                            .store(true, Ordering::SeqCst);
                    }
                    let msg = format!(
                        "HTTP turn #{n}: {} secret leak(s) detected: {:?}",
                        secret_scan.hits, secret_scan.leaks
                    );
                    record_secret_leak_error(&ctx, &msg);
                    taint_summary_conn(&ctx, turn_conn_id, &msg);
                    for audit in &res.prior_closed_audits {
                        if audit.conn_id != turn_conn_id {
                            if audit.anti_body_tamper_ok {
                                queue_conn_for_summary_finalize(&ctx, audit.conn_id);
                            } else {
                                retire_closed_summary_conn(&ctx, audit.conn_id);
                            }
                        }
                    }
                    let should_drain_summaries = active_turn_guard.release();
                    response_audit_guard.complete();
                    eprintln!(
                        "[relay #{n}] REFUSING TO WRITE RECEIPT: {} secret leak(s) detected: {:?}",
                        secret_scan.hits, secret_scan.leaks
                    );
                    if should_drain_summaries {
                        drain_pending_summary_finalizations(&ctx).await;
                    }
                    break;
                }
                meta.secret_scan = secret_scan;
                response_audit_guard.complete();

                // Publish into local `--summary-only` archive ONLY AFTER BOTH privacy and secret
                // audits passed, while `active_turn_guard` is still held.
                if ctx.summary_only {
                    record_local_audit_turn(&ctx, res.payload());
                    for audit in res
                        .prior_closed_audits
                        .iter()
                        .chain(res.closed_audit.iter())
                    {
                        if audit.anti_body_tamper_ok {
                            queue_conn_for_summary_finalize(&ctx, audit.conn_id);
                        } else {
                            retire_closed_summary_conn(&ctx, audit.conn_id);
                        }
                    }
                }
                let should_drain_summaries = active_turn_guard.release();

                if ctx.summary_only {
                    if should_drain_summaries {
                        drain_pending_summary_finalizations(&ctx).await;
                    }
                } else {
                    let mut wrote_receipt = false;
                    if let Err(e) = ensure_not_protected_input_path(
                        &ctx.protected_input_paths,
                        &receipt_path,
                        "HTTP receipt",
                    )
                    .and_then(|()| write_private_output_file(&receipt_path, &receipt_json))
                    {
                        let msg = format!(
                            "HTTP turn #{n}: write receipt {} failed: {e:#}",
                            receipt_path.display()
                        );
                        record_receipt_write_error(&ctx, &msg);
                        eprintln!("[relay #{n}] write receipt failed: {e:#}");
                    } else {
                        wrote_receipt = true;
                    }
                    match serde_json::to_vec_pretty(&meta) {
                        Ok(meta_json) => {
                            if let Err(e) = ensure_not_protected_input_path(
                                &ctx.protected_input_paths,
                                &meta_path,
                                "HTTP metadata",
                            )
                            .and_then(|()| write_private_output_file(&meta_path, &meta_json))
                            {
                                let msg = format!(
                                    "HTTP turn #{n}: write meta {} failed: {e:#}",
                                    meta_path.display()
                                );
                                record_receipt_write_error(&ctx, &msg);
                                eprintln!("[relay #{n}] write meta failed: {e:#}");
                            }
                        }
                        Err(e) => {
                            let msg = format!(
                                "HTTP turn #{n}: serialize meta JSON failed: {e:#}"
                            );
                            record_receipt_write_error(&ctx, &msg);
                            eprintln!("[relay #{n}] serialize meta failed: {e:#}");
                        }
                    }
                    if wrote_receipt
                        && let Some(rec_list) = &ctx.recorded_receipts
                        && let Ok(mut g) = rec_list.lock()
                    {
                        g.push((n, receipt_path.clone()));
                    }
                }

                let log_line = RelayTurnLogLine {
                    event: "turn_complete",
                    turn: n,
                    conn_id: meta.conn_id,
                    host: meta.host.clone(),
                    cipher_suite: meta.cipher_suite.clone(),
                    key_exchange_group: meta.key_exchange_group.clone(),
                    reused_tls_connection: meta.wire.reused_tls_connection,
                    reused_ferret_pool: meta.wire.reused_ferret_pool,
                    request_line: meta.request_line.clone(),
                    response_status_code: res.payload().response_status_code,
                    request_body_bytes: meta.request_body_bytes,
                    response_body_bytes: meta.response_body_bytes,
                    wire_up_bytes: meta.wire.total_up_bytes,
                    wire_down_bytes: meta.wire.total_down_bytes,
                    ferret_cold_up_bytes: meta.wire.ferret_cold_up_bytes,
                    ferret_cold_down_bytes: meta.wire.ferret_cold_down_bytes,
                    handshake_up_bytes: meta.wire.handshake_up_bytes,
                    handshake_down_bytes: meta.wire.handshake_down_bytes,
                    qs1_up_bytes: meta.wire.qs1_up_bytes,
                    qs1_down_bytes: meta.wire.qs1_down_bytes,
                    qs2_up_bytes: meta.wire.qs2_up_bytes,
                    qs2_down_bytes: meta.wire.qs2_down_bytes,
                    ole_ghash_up_bytes: meta.wire.ole_ghash_up_bytes,
                    ole_ghash_down_bytes: meta.wire.ole_ghash_down_bytes,
                    body_up_bytes: meta.wire.body_up_bytes,
                    body_down_bytes: meta.wire.body_down_bytes,
                    response_up_bytes: meta.wire.response_up_bytes,
                    response_down_bytes: meta.wire.response_down_bytes,
                    ttfb_s: meta.timings.upstream_ttfb_s,
                    total_s: meta.timings.total_s,
                    keep_alive_pooled: meta.keep_alive_pooled,
                    anti_body_tamper_ok: meta.anti_body_tamper_ok,
                    secret_leaks: meta.secret_scan.hits,
                    pii_scrubbed_fields: pii_audit.scrubbed_fields.len(),
                    task_id: meta.task_id.clone(),
                    account_nullifier_sha384: meta.account_nullifier_sha384.clone(),
                    nullifier_source: meta.nullifier_source.clone(),
                    commit_before_decrypt: meta.commit_before_decrypt,
                    request_reasoning_effort: meta.request_reasoning_effort.clone(),
                    response_reasoning_effort: meta.response_reasoning_effort.clone(),
                    peak_rss_mb: meta.process_peak_rss_mb,
                    receipt: (!ctx.summary_only).then(|| receipt_path.display().to_string()),
                    meta: (!ctx.summary_only).then(|| meta_path.display().to_string()),
                };
                if let Ok(s) = serde_json::to_string(&log_line) {
                    eprintln!("{s}");
                }

                if !res.prior_closed_audits.is_empty() || res.closed_audit.is_some() {
                    drain_and_persist_daemon_audits(&ctx).await;
                }

                if local_wants_close || !res.response_keep_alive {
                    let _ = local_sock.shutdown().await;
                    break;
                }
            }
            Err(e) => {
                if wrote_any {
                    response_audit_guard.mark_incomplete();
                } else {
                    response_audit_guard.mark_unstreamed();
                }
                let should_drain_summaries = active_turn_guard.release();
                if should_drain_summaries {
                    drain_pending_summary_finalizations(&ctx).await;
                }
                split.secret_bytes.zeroize();
                if e.is::<noldor::protocol::UpstreamRetryable>() {
                    ctx.saw_retryable.store(true, Ordering::Relaxed);
                    if !wrote_any {
                        let _ = local_sock.write_all(RETRYABLE_HTTP_RESPONSE).await;
                    }
                    let _ = local_sock.shutdown().await;
                    break;
                }
                let err_msg = format!("{e:#}");
                eprintln!("[relay] turn FAILED: {err_msg}");
                let is_secret_block = err_msg.contains(ADMITTED_PRE_SEND_BLOCK_MARKER)
                    || err_msg.contains(RESPONSE_CREDENTIAL_BLOCK_MARKER);
                let is_sybil = err_msg.contains("SYBIL_DUPLICATE");
                let is_policy = err_msg.contains("POLICY_REJECTED");
                if is_sybil {
                    record_sybil_error(&ctx, &err_msg);
                }
                if is_policy {
                    record_policy_error(&ctx, &err_msg);
                }
                // NEVER inject an error response mid-stream if bytes were already written!
                if !wrote_any {
                    if is_secret_block {
                        write_json_http_error(
                            &mut local_sock,
                            "403 Forbidden",
                            "secret_leak_blocked",
                            "refused to transmit request or forward response with leaked secret material or incomplete credential tracking",
                        )
                        .await;
                    } else if let Some(fatal) =
                        e.downcast_ref::<noldor::protocol::UnverifiableTransient>()
                    {
                        write_json_http_error(
                            &mut local_sock,
                            "409 Conflict",
                            "upstream_audit_failed",
                            &fatal.to_string(),
                        )
                        .await;
                    } else if is_sybil {
                        write_json_http_error(
                            &mut local_sock,
                            "403 Forbidden",
                            "sybil_duplicate",
                            &err_msg,
                        )
                        .await;
                    } else if is_policy {
                        write_json_http_error(
                            &mut local_sock,
                            "403 Forbidden",
                            "policy_rejected",
                            &err_msg,
                        )
                        .await;
                    } else {
                        write_json_http_error(
                            &mut local_sock,
                            "502 Bad Gateway",
                            "relay_error",
                            "noldor turn failed",
                        )
                        .await;
                    }
                } else {
                    let _ = local_sock.shutdown().await;
                }
                break;
            }
        }
    }
    drain_and_persist_daemon_audits(&ctx).await;
}

// ============================================================================
// Subcommand: relay
// ============================================================================

#[derive(Serialize)]
struct RelayTurnLogLine {
    event: &'static str,
    turn: u64,
    conn_id: u64,
    host: String,
    cipher_suite: String,
    key_exchange_group: String,
    reused_tls_connection: bool,
    reused_ferret_pool: bool,
    request_line: String,
    response_status_code: u16,
    request_body_bytes: usize,
    response_body_bytes: usize,
    wire_up_bytes: usize,
    wire_down_bytes: usize,
    ferret_cold_up_bytes: usize,
    ferret_cold_down_bytes: usize,
    handshake_up_bytes: usize,
    handshake_down_bytes: usize,
    qs1_up_bytes: usize,
    qs1_down_bytes: usize,
    qs2_up_bytes: usize,
    qs2_down_bytes: usize,
    ole_ghash_up_bytes: usize,
    ole_ghash_down_bytes: usize,
    body_up_bytes: usize,
    body_down_bytes: usize,
    response_up_bytes: usize,
    response_down_bytes: usize,
    ttfb_s: f64,
    total_s: f64,
    keep_alive_pooled: bool,
    anti_body_tamper_ok: Option<bool>,
    secret_leaks: usize,
    pii_scrubbed_fields: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    task_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    account_nullifier_sha384: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nullifier_source: Option<String>,
    commit_before_decrypt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_reasoning_effort: Option<String>,
    peak_rss_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    receipt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<String>,
}

async fn reap_finished_conn_handles(
    handles: &mut Vec<tokio::task::JoinHandle<()>>,
    task_errors: &Arc<StdMutex<BoundedErrorLog>>,
    label: &str,
) {
    let mut running = Vec::with_capacity(handles.len());
    let mut finished = Vec::new();
    for h in handles.drain(..) {
        if h.is_finished() {
            finished.push(h);
        } else {
            running.push(h);
        }
    }
    *handles = running;
    for h in finished {
        if let Err(join_err) = h.await {
            let msg = format!("{label} connection task panicked before close-time audit: {join_err}");
            warn!("{msg}");
            if let Ok(mut errs) = task_errors.lock() {
                errs.record(msg);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_relay(
    listen: SocketAddr,
    allow_non_loopback_listen: bool,
    upstream_host: String,
    upstream_port: u16,
    verifier: SocketAddr,
    verifier_pubkey_path: Option<PathBuf>,
    allow_unpinned_verifier: bool,
    out_dir: PathBuf,
    prefix: String,
    strict_body_zk: bool,
    prefer_aes128: bool,
    no_keep_alive: bool,
    refuse_paths: Vec<String>,
    pii_mode: PiiMode,
    forbid_pii: Vec<String>,
    task_id: Option<String>,
    commit_before_decrypt: bool,
    summary_only: bool,
    signing: SigningOptions,
    redact_summary_text: bool,
    repo_commit_sha: Option<String>,
    tee_measurement: Option<String>,
    tee_backend: Option<TeeBackend>,
) -> Result<()> {
    if !listen.ip().is_loopback() && !allow_non_loopback_listen {
        bail!(
            "[relay] refusing to bind plain-HTTP local relay on non-loopback address {listen} (use 127.0.0.1 / [::1], or explicitly pass --allow-non-loopback-listen)"
        );
    }

    validate_receipt_prefix(&prefix)?;
    let tee_pin = parse_optional_tee_pin(tee_measurement.as_deref(), tee_backend)?;
    validate_optional_repo_commit_sha(repo_commit_sha.as_deref())?;

    if let Some(vp) = verifier_pubkey_path.as_deref() {
        validate_protected_inputs_against_generated_outputs(
            &out_dir,
            &prefix,
            &[("--verifier-pubkey", vp)],
        )?;
    }

    create_private_output_dir(&out_dir)?;

    // [R9-SC-H4 / R12-SC-M2] Acquire the same exclusive non-blocking `.noldor-run.lock` as
    // `noldor run` BEFORE writing any receipts, audits, or summary bundles, wrap in `Arc`, and
    // share ownership with `AuditPersistWorker`'s `spawn_blocking` closures so the lock stays held
    // until every in-flight blocking filesystem write completes even on shutdown timeout.
    let out_dir_lock = Arc::new(acquire_out_dir_exclusive_lock(&out_dir)?);

    let pinned_vk = validate_verifier_pinning(
        verifier,
        verifier_pubkey_path.as_deref(),
        allow_unpinned_verifier,
        "relay",
    )?;

    let summary_only = resolve_effective_summary_only_mode(summary_only, &signing);
    let mut relay_cfg = RelayConfig::production(
        verifier,
        pinned_vk,
        upstream_host.clone(),
        upstream_port,
        !prefer_aes128,
        strict_body_zk,
        !no_keep_alive,
    )
    // Route ALL `.audit.json` persistence strictly through `persist_audit_report_file`
    // (protected-path enforcement + error propagation into `receipt_write_errors`).
    .with_audit_out_dir(None)
    .with_task_id(task_id.clone())
    .with_commit_before_decrypt(commit_before_decrypt)
    .with_summary_only(summary_only)
    .with_redact_summary_text(redact_summary_text)
    .with_repo_commit_sha(repo_commit_sha.clone())
    .with_tee_pin(tee_pin);

    relay_cfg.release_policy = signing.policy(summary_only);
    let daemon = RelayDaemon::connect(relay_cfg).await?;
    let effective_summary_only = summary_only || daemon.verifier_zero_retention().await;
    let verifier_vk = daemon.verifier_pubkey().await;
    let ((pq_hs_up, pq_hs_down), (prewarm_up, prewarm_down)) = daemon.boot_wire_stats().await;

    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("bind local relay listener on {listen}"))?;

    let mut effective_refuse_paths = default_refuse_paths_for_host(&upstream_host);
    for p in refuse_paths {
        if !effective_refuse_paths.contains(&p) {
            effective_refuse_paths.push(p);
        }
    }
    let normalized_refuse_paths: Arc<Vec<String>> = Arc::new(
        effective_refuse_paths
            .iter()
            .map(|p| normalize_url_path(p))
            .collect(),
    );
    let pii_guard = Arc::new(
        PiiGuard::new(pii_mode)
            .with_forbidden_literals(forbid_pii)
            .with_local_hints(None),
    );

    eprintln!(
        "[relay] NOTE: standalone `noldor relay` does not isolate child CLI workspaces or environment variables; prefer `noldor run` for automatic CleanWorkspace isolation."
    );
    if pii_mode == PiiMode::Off {
        eprintln!(
            "[relay] WARNING: --pii-mode off disables pre-transmission PII scrubbing and response PII auditing!"
        );
    }

    eprintln!(
        "noldor v{} relay http://{listen} -> https://{upstream_host}:{upstream_port} via PQ verifier {verifier} (pinned={}) | cnsa2={} strict_body_zk={} keep_alive={} pii_mode={pii_mode} commit_before_decrypt={commit_before_decrypt}{} | receipts={}",
        noldor::VERSION,
        verifier_pubkey_path.is_some(),
        !prefer_aes128,
        strict_body_zk,
        !no_keep_alive,
        task_id
            .as_deref()
            .map(|t| format!(" task_id={t}"))
            .unwrap_or_default(),
        out_dir.display()
    );
    eprintln!(
        "verifier dual-PQ fingerprint (SHA-384): {} | pq_transport_hs=({pq_hs_up}B up, {pq_hs_down}B down) | boot_prewarm=({prewarm_up}B up, {prewarm_down}B down)",
        verifier_vk.fingerprint_sha384_hex()
    );

    let shutdown_notify = Arc::new(Notify::new());
    let shutdown_requested = Arc::new(AtomicBool::new(false));
    let recorded_audits: Arc<StdMutex<BoundedAuditTracker>> =
        Arc::new(StdMutex::new(BoundedAuditTracker::bounded()));
    let local_ws_audit_failures: Arc<StdMutex<BoundedAuditTracker>> =
        Arc::new(StdMutex::new(BoundedAuditTracker::bounded()));
    let recorded_secret_leak_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_pii_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_summary_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_receipt_write_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_task_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let incomplete_response_audits = Arc::new(AtomicUsize::new(0));
    let any_incomplete_response_audit = Arc::new(AtomicBool::new(false));
    let run_credentials: Arc<StdMutex<RunCredentialTracker>> =
        Arc::new(StdMutex::new(RunCredentialTracker::default()));
    let protected_input_paths: Arc<Vec<PathBuf>> =
        Arc::new(verifier_pubkey_path.into_iter().collect());

    let ctx = RelayServerContext {
        daemon: daemon.clone(),
        upstream_host,
        out_dir: out_dir.clone(),
        prefix,
        protected_input_paths: protected_input_paths.clone(),
        normalized_refuse_paths,
        pii_guard,
        summary_only: effective_summary_only,
        redact_summary_text,
        repo_commit_sha,
        finalize_state: Arc::new(StdMutex::new(SummaryFinalizeState::default())),
        recorded_receipts: None,
        recorded_summaries: None,
        recorded_audits: Some(recorded_audits.clone()),
        local_ws_audit_failures: Some(local_ws_audit_failures.clone()),
        sybil_errors: None,
        policy_errors: None,
        saw_retryable: Arc::default(),
        secret_leak_errors: Some(recorded_secret_leak_errors.clone()),
        pii_errors: Some(recorded_pii_errors.clone()),
        summary_errors: Some(recorded_summary_errors.clone()),
        receipt_write_errors: recorded_receipt_write_errors.clone(),
        incomplete_response_audits: Arc::clone(&incomplete_response_audits),
        any_incomplete_response_audit: Arc::clone(&any_incomplete_response_audit),
        run_credentials: Arc::clone(&run_credentials),
        shutdown_notify: shutdown_notify.clone(),
        shutdown_requested: shutdown_requested.clone(),
    };

    let mut audit_persist_worker = AuditPersistWorker::spawn(
        out_dir.clone(),
        protected_input_paths,
        recorded_receipt_write_errors.clone(),
        Arc::clone(&out_dir_lock),
    );
    let conn_semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_LOCAL_RELAY_CONNS));
    let mut conn_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();

    loop {
        tokio::select! {
            _ = wait_for_shutdown_signal() => {
                eprintln!("[relay] shutdown signal received; draining active connections & running close-time audits...");
                drop(listener);
                shutdown_requested.store(true, Ordering::SeqCst);
                shutdown_notify.notify_waiters();

                let prior_task_errs = recorded_task_errors
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let mut had_aborted_or_panicked_conn_task = !prior_task_errs.is_empty();
                if had_aborted_or_panicked_conn_task {
                    any_incomplete_response_audit.store(true, Ordering::SeqCst);
                }
                let mut audit_errors: Vec<String> = if prior_task_errs.is_empty() {
                    Vec::new()
                } else {
                    vec![prior_task_errs.format_joined()]
                };
                let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(60);
                let drained_problem = drain_conn_handles_with_deadline(
                    conn_handles.drain(..),
                    drain_deadline,
                    &mut audit_errors,
                    &any_incomplete_response_audit,
                )
                .await;
                if drained_problem {
                    had_aborted_or_panicked_conn_task = true;
                }

                // Taint/discard any connections with unfinished/aborted turn audits BEFORE
                // finalizing pending summaries so interrupted audits can never publish!
                taint_incomplete_summary_conns_on_shutdown(&ctx, had_aborted_or_panicked_conn_task);

                // Finalize any open pooled HTTP summary receipt(s) BEFORE closing the daemon link (bounded 30s).
                if timeout(Duration::from_secs(30), finalize_all_pending_summaries(&ctx))
                    .await
                    .is_err()
                {
                    let msg = "finalize pending summary receipt(s) timed out after 30s".to_string();
                    record_summary_error(&ctx, &msg);
                    eprintln!("[relay] {msg}");
                }

                let shutdown_audit_res =
                    timeout(Duration::from_secs(30), daemon.shutdown_and_audit(None)).await;
                // [R9-SC-M4] Drain any remaining daemon close-time audit reports incrementally
                // instead of cloning an unbounded append-only history vector.
                let daemon_audits =
                    match timeout(Duration::from_secs(5), daemon.drain_recorded_audits()).await {
                        Ok(audits) => audits,
                        Err(_) => {
                            let msg =
                                "shutdown drain_recorded_audits query timed out after 5s"
                                    .to_string();
                            eprintln!("[relay] {msg}");
                            audit_errors.push(msg);
                            Vec::new()
                        }
                    };
                let mut shutdown_audit_opt: Option<ConnectionAuditReport> = None;
                match shutdown_audit_res {
                    Ok(Ok(Some(audit))) => {
                        eprintln!(
                            "[relay] close-time anti-body-tamper audit conn={} turns_audited={} records_audited={} ok={}",
                            audit.conn_id,
                            audit.turns_audited,
                            audit.body_records_audited,
                            audit.anti_body_tamper_ok
                        );
                        shutdown_audit_opt = Some(audit);
                    }
                    Ok(Ok(None)) => {
                        eprintln!("[relay] shutdown complete (no open pooled upstream connection)");
                    }
                    Ok(Err(e)) => {
                        eprintln!("[relay] shutdown audit error: {e:#}");
                        audit_errors.push(format!("shutdown audit error: {e:#}"));
                    }
                    Err(_) => {
                        let msg =
                            "shutdown close-time anti-body-tamper audit timed out after 30s"
                                .to_string();
                        eprintln!("[relay] {msg}");
                        audit_errors.push(msg);
                    }
                }
                // [R11-SC-M6] Enqueue final shutdown audits onto the bounded persistence worker,
                // close the channel, and await completion within a bounded 30s deadline.
                let final_persist_job =
                    (shutdown_audit_opt.is_some() || !daemon_audits.is_empty()).then(|| {
                        AuditPersistJob {
                            shutdown_audit: shutdown_audit_opt.clone(),
                            daemon_audits: daemon_audits.clone(),
                            phase: "shutdown",
                        }
                    });
                let persist_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
                let _persist_worker_errs = audit_persist_worker
                    .finish_with_deadline(
                        final_persist_job,
                        persist_deadline,
                        &any_incomplete_response_audit,
                    )
                    .await;
                {
                    let mut tracked_creds = run_credentials.lock().unwrap_or_else(|mut poison| {
                        let g = poison.get_mut();
                        g.overflowed = true;
                        g.incomplete_capture = true;
                        poison.into_inner()
                    });
                    if tracked_creds.is_incomplete() {
                        any_incomplete_response_audit.store(true, Ordering::SeqCst);
                    }
                    tracked_creds.clear_and_zeroize();
                }
                let (audits_total, audits_passed, audits_failed, tracked_audit_errs) =
                    if let Ok(mut g) = recorded_audits.lock() {
                        // [R9-SC-M4] Ingest newly drained reports directly into the bounded tracker.
                        let shutdown_in_drained = shutdown_audit_opt
                            .as_ref()
                            .is_some_and(|s| daemon_audits.iter().any(|a| a.conn_id == s.conn_id));
                        g.ingest_drained_audits(daemon_audits);
                        if let Some(audit) = shutdown_audit_opt
                            && !shutdown_in_drained
                        {
                            g.record(audit);
                        }
                        if let Ok(ws_g) = local_ws_audit_failures.lock() {
                            for ws_err in ws_g.failed_samples.values() {
                                g.record(ws_err.clone());
                            }
                            let ws_overflow =
                                ws_g.total_failed.saturating_sub(ws_g.failed_samples.len());
                            if ws_overflow > 0 {
                                audit_errors.push(format!(
                                    "+{ws_overflow} additional failed WS close-time audit(s) omitted"
                                ));
                            }
                        }
                        (
                            g.total_audited,
                            g.total_passed,
                            g.total_failed,
                            g.failed_error_messages(),
                        )
                    } else {
                        (0, 0, 0, Vec::new())
                    };
                eprintln!(
                    "[relay] shutdown audit summary: total={audits_total} passed={audits_passed} failed={audits_failed}"
                );
                audit_errors.extend(tracked_audit_errs);
                let secret_leak_errs = recorded_secret_leak_errors
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let pii_errs = recorded_pii_errors
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let summary_errs = recorded_summary_errors
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let receipt_write_errs = recorded_receipt_write_errors
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                if !audit_errors.is_empty() {
                    bail!(
                        "close-time anti-body-tamper audit failed: {}",
                        audit_errors.join("; ")
                    );
                }
                if !secret_leak_errs.is_empty() {
                    bail!(
                        "SECRET_LEAK_DETECTED: secret leak scanner refused turn(s): {}",
                        secret_leak_errs.format_joined()
                    );
                }
                if !pii_errs.is_empty() {
                    bail!(
                        "PII_GUARD_BLOCKED: PII guard refused turn(s): {}",
                        pii_errs.format_joined()
                    );
                }
                // [R10-SC-M4] Fail closed if any streamed response turn errored or was interrupted
                // before completing its privacy/secret audit (matching `cmd_run`).
                check_relay_shutdown_incomplete_response_audit(
                    &incomplete_response_audits,
                    &any_incomplete_response_audit,
                )?;
                if !summary_errs.is_empty() {
                    bail!(
                        "SUMMARY_RECEIPT_ERROR: failed to finalize summary receipt(s): {}",
                        summary_errs.format_joined()
                    );
                }
                if !receipt_write_errs.is_empty() {
                    bail!(
                        "RECEIPT_WRITE_ERROR: failed to persist receipt/meta/audit file(s): {}",
                        receipt_write_errs.format_joined()
                    );
                }
                break;
            }
            accepted = listener.accept() => {
                let (local_sock, peer) = match accepted {
                    Ok(v) => v,
                    Err(err) => {
                        warn!("[relay] accept error (retrying): {err}");
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        continue;
                    }
                };
                reap_finished_conn_handles(&mut conn_handles, &recorded_task_errors, "[relay]").await;
                audit_persist_worker.try_drain_daemon_audits_nonblocking(&ctx);
                let Ok(permit) = conn_semaphore.clone().try_acquire_owned() else {
                    warn!(
                        "[relay] rejecting {peer}: concurrency limit ({MAX_CONCURRENT_LOCAL_RELAY_CONNS}) reached"
                    );
                    drop(local_sock);
                    continue;
                };
                let _ = local_sock.set_nodelay(true);
                let conn_ctx = ctx.clone();
                let h = tokio::spawn(async move {
                    let _permit = permit;
                    handle_local_relay_socket(local_sock, peer, conn_ctx).await;
                });
                conn_handles.push(h);
            }
        }
    }

    // Release this task's `Arc<OutDirExclusiveLock>` handle only AFTER shutdown persistence completes
    // (`[R9-SC-H4 / R12-SC-M2]`); any timed-out in-flight `spawn_blocking` audit write still holds
    // its own `Arc` clone until the blocking write finishes.
    drop(out_dir_lock);

    Ok(())
}

// ============================================================================
// Subcommand: run (isolated clean workspace + PII guard + relay + verification)
// ============================================================================

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Serialize)]
struct RunSummaryOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    error_code: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    remediation: Option<&'static str>,
    provider: RunProvider,
    upstream_host: String,
    ephemeral_verifier: bool,
    verifier_pubkey_path: String,
    verifier_fingerprint_sha384: String,
    pii_mode: PiiMode,
    summary_only: bool,
    task_id: Option<String>,
    account_nullifiers: Vec<String>,
    request_reasoning_efforts: Vec<String>,
    commit_before_decrypt: bool,
    out_dir: String,
    exit_code: i32,
    receipts_count: usize,
    receipt_files: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    summary_receipt_files: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    audit_archive_files: Vec<String>,
    all_receipts_verified: bool,
    policy_verified: Option<bool>,
    chain: Option<ChainVerificationReport>,
    audits: Vec<ConnectionAuditReport>,
    anti_body_tamper_ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cli_output: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    cli_output_redacted: bool,
    #[serde(skip_serializing_if = "is_false")]
    cli_output_incomplete: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cli_output_error: Option<String>,
}

/// Zeroizes and omits captured child CLI stdout whenever a PII guard block, secret-leak
/// block, or incomplete/interrupted response privacy audit (`[R8-SC-H2 / R9-SC-H5]`) occurred so
/// blocked or unaudited response text printed by the child CLI cannot escape via `noldor run`'s
/// stdout JSON summary.
#[cfg(test)]
fn redact_cli_output_on_security_block(
    cli_output: &mut String,
    has_pii_error: bool,
    has_secret_leak_error: bool,
    has_incomplete_response_audit: bool,
) -> (Option<String>, bool) {
    if has_pii_error || has_secret_leak_error || has_incomplete_response_audit {
        cli_output.zeroize();
        cli_output.clear();
        (None, true)
    } else {
        (Some(std::mem::take(cli_output)), false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChildStreamCaptureStatus {
    truncated: bool,
    read_error: bool,
    reached_eof: bool,
}

impl ChildStreamCaptureStatus {
    const fn complete() -> Self {
        Self {
            truncated: false,
            read_error: false,
            reached_eof: true,
        }
    }

    const fn is_incomplete(&self) -> bool {
        self.truncated || self.read_error || !self.reached_eof
    }

    fn describe_failure(&self, label: &str) -> Option<String> {
        let mut parts: Vec<&'static str> = Vec::new();
        if self.truncated {
            parts.push("truncated");
        }
        if self.read_error {
            parts.push("read error");
        }
        if !self.reached_eof {
            parts.push("did not reach EOF");
        }
        (!parts.is_empty()).then(|| format!("{label} ({})", parts.join(", ")))
    }
}

struct AuditedChildOutputs {
    cli_output: Option<String>,
    cli_output_redacted: bool,
    filtered_stderr: Option<Vec<u8>>,
    stderr_omitted_reason: Option<String>,
    child_secret_leak_error: Option<String>,
    child_pii_error: Option<String>,
    credential_tracker_overflow_blocked: bool,
    stream_capture_incomplete_blocked: bool,
    stream_capture_incomplete_reason: Option<String>,
}

/// Jointly audits BOTH captured child CLI stdout AND captured child CLI stderr against
/// `pii_guard`, the run's bounded typed turn credentials (`tracked_credentials`, active even when
/// `PiiMode::Off`), AND BOTH streams' capture integrity (`stdout_status` / `stderr_status`)
/// BEFORE deciding what to publish (`[R9-SC-H1 / R10-SC-H1 / R10-SC-H2 / R11-SC-M3]`).
///
/// Any prior relay privacy/secret/incomplete-audit block, ANY hard PII or turn-credential hit in
/// EITHER stdout OR stderr, a [`RunCredentialTracker`] overflow, OR truncation / read error /
/// missing EOF on EITHER stdout OR stderr suppresses and zeroizes BOTH `cli_output` AND child
/// stderr fail-closed!
#[allow(clippy::too_many_arguments)]
fn audit_child_streams_after_run_with_capture_status(
    pii_guard: &PiiGuard,
    tracked_credentials: &RunCredentialTracker,
    stdout_bytes: &mut Vec<u8>,
    stderr_bytes: &mut Vec<u8>,
    stdout_status: ChildStreamCaptureStatus,
    stderr_status: ChildStreamCaptureStatus,
    has_pii_error: bool,
    has_secret_leak_error: bool,
    has_incomplete_response_audit: bool,
) -> AuditedChildOutputs {
    let stderr_was_empty = stderr_bytes.is_empty();
    let capture_incomplete = stdout_status.is_incomplete() || stderr_status.is_incomplete();
    let capture_incomplete_reason = if capture_incomplete {
        let mut parts: Vec<String> = Vec::new();
        if let Some(d) = stdout_status.describe_failure("child stdout") {
            parts.push(d);
        }
        if let Some(d) = stderr_status.describe_failure("child stderr") {
            parts.push(d);
        }
        Some(format!(
            "withheld both child streams because capture was incomplete: {}",
            parts.join("; ")
        ))
    } else {
        None
    };

    if has_pii_error || has_secret_leak_error || has_incomplete_response_audit {
        stdout_bytes.zeroize();
        stdout_bytes.clear();
        stderr_bytes.zeroize();
        stderr_bytes.clear();
        return AuditedChildOutputs {
            cli_output: None,
            cli_output_redacted: true,
            filtered_stderr: None,
            stderr_omitted_reason: (!stderr_was_empty || stderr_status.is_incomplete()).then(|| {
                "suppressed due to PII/secret block or incomplete response audit".to_string()
            }),
            child_secret_leak_error: None,
            child_pii_error: None,
            credential_tracker_overflow_blocked: tracked_credentials.is_incomplete(),
            stream_capture_incomplete_blocked: capture_incomplete,
            stream_capture_incomplete_reason: capture_incomplete_reason,
        };
    }

    let typed_creds = tracked_credentials.typed_slices();
    let stdout_hard_tags: Vec<String> = if !stdout_bytes.is_empty() {
        pii_guard
            .audit_response_for_receipt_with_typed_secrets(stdout_bytes, &[], &typed_creds)
            .into_iter()
            .filter(|tag| is_hard_block_response_audit_tag(tag))
            .collect()
    } else {
        Vec::new()
    };
    let stderr_hard_tags: Vec<String> = if !stderr_was_empty {
        pii_guard
            .audit_response_for_receipt_with_typed_secrets(stderr_bytes, &[], &typed_creds)
            .into_iter()
            .filter(|tag| is_hard_block_response_audit_tag(tag))
            .collect()
    } else {
        Vec::new()
    };
    drop(typed_creds);

    let overflow_blocked = tracked_credentials.is_overflowed();
    let incomplete_capture_blocked = tracked_credentials.is_incomplete_capture();
    let has_child_block = !stdout_hard_tags.is_empty()
        || !stderr_hard_tags.is_empty()
        || overflow_blocked
        || incomplete_capture_blocked
        || capture_incomplete;

    if has_child_block {
        stdout_bytes.zeroize();
        stdout_bytes.clear();
        stderr_bytes.zeroize();
        stderr_bytes.clear();

        let mut secret_parts: Vec<String> = Vec::new();
        let mut pii_parts: Vec<String> = Vec::new();
        for (stream_label, tags) in [
            ("child stdout", &stdout_hard_tags),
            ("child stderr", &stderr_hard_tags),
        ] {
            let turn_cred_tags: Vec<&String> = tags
                .iter()
                .filter(|t| t.starts_with("secret:turn_credential:"))
                .collect();
            let other_tags: Vec<&String> = tags
                .iter()
                .filter(|t| !t.starts_with("secret:turn_credential:"))
                .collect();
            if !turn_cred_tags.is_empty() {
                secret_parts.push(format!("{stream_label}: {turn_cred_tags:?}"));
            }
            if !other_tags.is_empty() {
                pii_parts.push(format!("{stream_label}: {other_tags:?}"));
            }
        }

        let child_secret_leak_error = (!secret_parts.is_empty()).then(|| {
            format!(
                "turn credential leak detected in child output: {}",
                secret_parts.join("; ")
            )
        });
        let child_pii_error = (!pii_parts.is_empty()).then(|| {
            format!(
                "blocked PII/secret tags in child output: {}",
                pii_parts.join("; ")
            )
        });

        let mut reason_parts: Vec<String> = Vec::new();
        if !stdout_hard_tags.is_empty() {
            reason_parts.push(format!(
                "blocked PII/secret tags in child stdout: {stdout_hard_tags:?}"
            ));
        }
        if !stderr_hard_tags.is_empty() {
            reason_parts.push(format!(
                "blocked PII/secret tags in child stderr: {stderr_hard_tags:?}"
            ));
        }
        if overflow_blocked {
            reason_parts.push(
                "run credential tracker overflowed its bounded capacity".to_string(),
            );
        }
        if incomplete_capture_blocked {
            reason_parts.push("run credential capture was incomplete".to_string());
        }
        if let Some(ref cap_reason) = capture_incomplete_reason {
            reason_parts.push(cap_reason.clone());
        }

        return AuditedChildOutputs {
            cli_output: None,
            cli_output_redacted: true,
            filtered_stderr: None,
            stderr_omitted_reason: (!stderr_was_empty || capture_incomplete)
                .then(|| reason_parts.join("; ")),
            child_secret_leak_error,
            child_pii_error,
            credential_tracker_overflow_blocked: overflow_blocked || incomplete_capture_blocked,
            stream_capture_incomplete_blocked: capture_incomplete,
            stream_capture_incomplete_reason: capture_incomplete_reason,
        };
    }

    let cli_output = String::from_utf8_lossy(stdout_bytes).into_owned();
    stdout_bytes.zeroize();
    stdout_bytes.clear();
    let filtered_stderr = if stderr_was_empty {
        None
    } else {
        Some(std::mem::take(stderr_bytes))
    };

    AuditedChildOutputs {
        cli_output: Some(cli_output),
        cli_output_redacted: false,
        filtered_stderr,
        stderr_omitted_reason: None,
        child_secret_leak_error: None,
        child_pii_error: None,
        credential_tracker_overflow_blocked: false,
        stream_capture_incomplete_blocked: false,
        stream_capture_incomplete_reason: None,
    }
}

#[cfg(test)]
fn audit_child_streams_after_run(
    pii_guard: &PiiGuard,
    tracked_credentials: &RunCredentialTracker,
    stdout_bytes: &mut Vec<u8>,
    stderr_bytes: &mut Vec<u8>,
    has_pii_error: bool,
    has_secret_leak_error: bool,
    has_incomplete_response_audit: bool,
) -> AuditedChildOutputs {
    audit_child_streams_after_run_with_capture_status(
        pii_guard,
        tracked_credentials,
        stdout_bytes,
        stderr_bytes,
        ChildStreamCaptureStatus::complete(),
        ChildStreamCaptureStatus::complete(),
        has_pii_error,
        has_secret_leak_error,
        has_incomplete_response_audit,
    )
}

#[cfg(test)]
fn filter_child_stderr_after_audit(
    pii_guard: &PiiGuard,
    stderr_bytes: &mut Vec<u8>,
    has_pii_error: bool,
    has_secret_leak_error: bool,
    has_incomplete_response_audit: bool,
) -> (Option<Vec<u8>>, Option<String>) {
    let mut empty_stdout = Vec::new();
    let tracker = RunCredentialTracker::default();
    let audited = audit_child_streams_after_run(
        pii_guard,
        &tracker,
        &mut empty_stdout,
        stderr_bytes,
        has_pii_error,
        has_secret_leak_error,
        has_incomplete_response_audit,
    );
    (audited.filtered_stderr, audited.stderr_omitted_reason)
}

/// Drains local relay connection tasks up to `deadline`, aborting any timed-out task AND
/// awaiting its `JoinHandle` termination BEFORE returning (`[R9-SC-H5]`) so an in-flight
/// synchronous audit can never race with final error snapshots or output release.
///
/// Latches `any_incomplete_response_audit = true` whenever ANY task panics or times out.
async fn drain_conn_handles_with_deadline<I>(
    handles: I,
    deadline: tokio::time::Instant,
    audit_errors: &mut Vec<String>,
    any_incomplete_response_audit: &AtomicBool,
) -> bool
where
    I: IntoIterator<Item = tokio::task::JoinHandle<()>>,
{
    let mut had_problem = false;
    let mut aborted: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    for mut h in handles {
        match timeout_at(deadline, &mut h).await {
            Ok(Ok(())) => {}
            Ok(Err(join_err)) => {
                had_problem = true;
                any_incomplete_response_audit.store(true, Ordering::SeqCst);
                audit_errors.push(format!(
                    "local relay connection task panicked before close-time audit: {join_err}"
                ));
            }
            Err(_) => {
                h.abort();
                aborted.push(h);
                had_problem = true;
                any_incomplete_response_audit.store(true, Ordering::SeqCst);
                audit_errors.push(
                    "local relay connection task timed out after 60s before completing close-time audit"
                        .to_string(),
                );
            }
        }
    }
    for h in aborted {
        let _ = h.await;
    }
    had_problem
}

#[cfg(test)]
fn resolve_provider_model_and_extra_args(
    provider: RunProvider,
    model: Option<String>,
    reasoning_effort: Option<ReasoningEffort>,
    extra_args: Vec<String>,
) -> (Option<String>, Vec<String>) {
    let Some(effort) = reasoning_effort else {
        return (model, extra_args);
    };
    match provider {
        RunProvider::Claude => {
            let mut args = vec!["--effort".to_string(), effort.as_str().to_string()];
            args.extend(extra_args);
            (model, args)
        }
        RunProvider::Codex => {
            let mut args = vec![
                "-c".to_string(),
                format!("model_reasoning_effort=\"{}\"", effort.as_str()),
            ];
            args.extend(extra_args);
            (model, args)
        }
        RunProvider::Agy => {
            let effective_model = model.map(|m| {
                if canonicalize_model_id(&m).1.is_none() {
                    format!("{m}-{}", effort.as_str())
                } else {
                    m
                }
            });
            (effective_model, extra_args)
        }
    }
}

fn zeroize_json_value_main(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::String(s) => s.zeroize(),
        serde_json::Value::Array(items) => {
            for item in items {
                zeroize_json_value_main(item);
            }
        }
        serde_json::Value::Object(map) => {
            let taken = std::mem::take(map);
            for (mut k, mut v) in taken {
                k.zeroize();
                zeroize_json_value_main(&mut v);
            }
        }
        _ => {}
    }
}

/// Inspects Codex `auth.json` bytes and returns `true` ONLY when:
/// 1. Any non-null `auth_mode` field EXACTLY matches a supported ChatGPT OAuth mode
///    (`"chatgpt"`, `"chatgpt_oauth"`, or `"oauth"` — NOT arbitrary `chatgpt*` prefixes,
///    `[R12-SC-L1]`), AND
/// 2. `tokens` contains a recognized nonempty OAuth token field (`access_token`, `id_token`, or
///    `refresh_token`, `[R11-SC-L12 / R12-SC-L1]`),
/// returning `false` when it contains only `OPENAI_API_KEY`, `auth_mode == "apikey"`, an
/// unrecognized/malformed `auth_mode`, metadata such as `tokens.account_id` alone, or invalid JSON.
fn codex_auth_json_bytes_uses_chatgpt_oauth(raw: &[u8]) -> bool {
    if raw.len() > MAX_CODEX_AUTH_JSON_BYTES {
        return false;
    }
    let Ok(mut val) = serde_json::from_slice::<serde_json::Value>(raw) else {
        return false;
    };
    let uses_chatgpt = val.as_object().is_some_and(|obj| {
        if let Some(mode_val) = obj.get("auth_mode")
            && !mode_val.is_null()
        {
            let Some(mode) = mode_val
                .as_str()
                .map(|s| s.trim().to_ascii_lowercase())
            else {
                return false;
            };
            if !matches!(mode.as_str(), "chatgpt" | "chatgpt_oauth" | "oauth") {
                return false;
            }
        }
        obj.get("tokens")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|tokens| {
                ["access_token", "id_token", "refresh_token"]
                    .iter()
                    .any(|field| {
                        tokens
                            .get(*field)
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|s| !s.trim().is_empty())
                    })
            })
    });
    zeroize_json_value_main(&mut val);
    uses_chatgpt
}

#[cfg(test)]
fn codex_auth_json_uses_chatgpt_oauth(auth_path: &Path) -> bool {
    let Ok(raw) = read_bounded_regular_file_nofollow(auth_path, MAX_CODEX_AUTH_JSON_BYTES) else {
        return false;
    };
    let raw = Zeroizing::new(raw);
    codex_auth_json_bytes_uses_chatgpt_oauth(raw.as_slice())
}

/// Collects local PII hints for `noldor run`, deriving profile hints strictly from the workspace's
/// typed [`CleanWorkspace::staged_auth_profile`] so API-key-only Codex runs and AGY runs never
/// rediscover unrelated host auth files (`[R14-SC-M2 / R15-SC-M3 / R15-SC-L1]`).
#[cfg(test)]
fn collect_run_pii_hints(
    source_profile: Option<&Path>,
    workspace: &CleanWorkspace,
) -> Vec<String> {
    collect_local_pii_hints_for_staged_profile(source_profile, workspace.staged_auth_profile())
}

/// Stages the isolated Codex workspace FIRST (reading `auth.json` ONCE into
/// `ws.staged_codex_auth_json()`), then derives BOTH the upstream endpoint (`chatgpt.com` vs
/// `api.openai.com`) AND `relay_base_url` strictly from those exact staged bytes (`[R13-SC-M6]`).
/// Updates the isolated `codex_home/config.toml` atomically through the retained workspace
/// directory descriptor ([`CleanWorkspace::write_codex_config_toml`], `[R15-SC-L2]`) when the
/// resolved base URL differs from the initial default so a concurrent login or workspace path
/// swap can NEVER cause an endpoint/credential mismatch or redirect the write.
fn prepare_codex_workspace_and_route(
    source_profile: Option<&Path>,
    relay_addr: SocketAddr,
) -> Result<(String, String, Vec<String>, CleanWorkspace)> {
    let default_base_url = format!("http://{relay_addr}/v1");
    let ws = CleanWorkspace::prepare_codex(source_profile, &default_base_url)
        .context("prepare isolated Codex CleanWorkspace")?;
    let uses_chatgpt_oauth = ws
        .staged_codex_auth_json()
        .is_some_and(codex_auth_json_bytes_uses_chatgpt_oauth);
    let (host, base_url, refuse) = if uses_chatgpt_oauth {
        (
            "chatgpt.com".to_string(),
            format!("http://{relay_addr}/backend-api/codex"),
            vec!["/backend-api/codex/models".to_string()],
        )
    } else {
        ("api.openai.com".to_string(), default_base_url.clone(), Vec::new())
    };
    if base_url != default_base_url && ws.codex_home().is_some() {
        let escaped_url = serde_json::to_string(&base_url)
            .context("escape resolved relay_base_url for Codex config.toml")?;
        let config_toml = format!(
            "# Minimal isolated Codex config generated by noldor sandbox.\n\
             openai_base_url = {escaped_url}\n\
             check_for_update_on_startup = false\n\
             \n\
             [analytics]\n\
             enabled = false\n\
             \n\
             [history]\n\
             persistence = \"none\"\n\
             \n\
             [feedback]\n\
             enabled = false\n"
        );
        ws.write_codex_config_toml(&config_toml)
            .context("update minimal Codex config.toml with resolved relay_base_url")?;
    }
    Ok((host, base_url, refuse, ws))
}

struct IncrementalRunReceiptVerification {
    receipt_files: Vec<String>,
    total_receipts_count: usize,
    account_nullifiers: Vec<String>,
    request_reasoning_efforts: Vec<String>,
    required_audit_conn_ids: BTreeSet<u64>,
    policy_checked_any: bool,
    chain_report: Option<ChainVerificationReport>,
}

/// Verifies generated single-turn receipts incrementally in `O(1)` receipt memory (`[R9-SC-M5 / R10-SC-M7]`):
/// - Verifies signature/digests and evaluates `ModelPolicy` (including Codex WS warm-up
///   handling) one receipt at a time, dropping decompressed `VerifiedReceiptData` bodies
///   IMMEDIATELY at the end of each iteration.
/// - Feeds each receipt directly into [`StreamingReceiptChainVerifier`] and drops the
///   `SignedReceipt` (including its base64-encoded compressed request/response bodies) before
///   loading the next receipt, never retaining a `Vec<SignedReceipt>` across the run.
/// - Collects only non-strict `conn_id`s for audit-coverage checks.
fn verify_run_receipts_incremental(
    receipt_entries: &[(u64, PathBuf)],
    verifier_vk: &PqDualVerifyingKey,
    model_policy: Option<&ModelPolicy>,
    effective_summary_only: bool,
    policy_errs: &mut BoundedErrorLog,
) -> Result<IncrementalRunReceiptVerification> {
    let mut receipt_files: Vec<String> = Vec::with_capacity(receipt_entries.len());
    let mut account_nullifiers: Vec<String> = Vec::new();
    let mut request_reasoning_efforts: Vec<String> = Vec::new();
    let mut required_audit_conn_ids: BTreeSet<u64> = BTreeSet::new();
    let mut seen_any_primary = false;
    let mut primary_chain = StreamingReceiptChainVerifier::new(Some(verifier_vk));
    let mut primary_chain_count = 0usize;
    let mut fallback_chain = Some(StreamingReceiptChainVerifier::new(Some(verifier_vk)));
    let mut fallback_chain_count = 0usize;
    let mut fallback_chain_err: Option<anyhow::Error> = None;
    let mut primary_policy_pos = 0usize;
    let mut prev_primary_was_codex_ws_warmup = false;
    let mut primary_policy_errs: Vec<String> = Vec::new();
    let mut fallback_policy_pos = 0usize;
    let mut prev_fallback_was_codex_ws_warmup = false;
    let mut fallback_policy_errs: Vec<String> = Vec::new();

    for (_, path) in receipt_entries {
        let rcpt = load_signed_receipt(path)?;
        let auth = rcpt
            .verify_authenticated(Some(verifier_vk))
            .with_context(|| format!("verify generated receipt {}", path.display()))?;
        if let Some(ref nul) = auth.payload().account_nullifier_sha384
            && !account_nullifiers.contains(nul)
        {
            account_nullifiers.push(nul.clone());
        }
        if let Some(ref eff) = auth.payload().request_reasoning_effort
            && !request_reasoning_efforts.contains(eff)
        {
            request_reasoning_efforts.push(eff.clone());
        }
        if !auth.payload().strict_body_zk {
            required_audit_conn_ids.insert(auth.payload().conn_id);
        }
        receipt_files.push(path.display().to_string());

        let is_primary = is_primary_inference_receipt(&rcpt);
        if is_primary && !seen_any_primary {
            seen_any_primary = true;
            fallback_chain = None;
            fallback_chain_err = None;
            fallback_policy_errs.clear();
        }

        if !effective_summary_only
            && let Some(mp) = model_policy
        {
            if is_primary {
                let pos = primary_policy_pos;
                let is_first_inference = pos == 0 || (pos == 1 && prev_primary_was_codex_ws_warmup);
                let allow_attested_warmup_prev_id = pos == 1 && prev_primary_was_codex_ws_warmup;
                let policy_view = VerifiedReceiptData {
                    request_body: auth.request_body().to_vec(),
                    response_body: auth.response_body().to_vec(),
                    verifier_fingerprint_sha384: auth
                        .verifier_pubkey_fingerprint_sha384()
                        .to_string(),
                };
                if let Err(e) = primary_chain.verify_next_policy(
                    &rcpt,
                    &policy_view,
                    mp,
                    is_first_inference,
                    allow_attested_warmup_prev_id,
                ) {
                    primary_policy_errs.push(format!(
                        "offline policy check failed for {}: {e:#}",
                        path.display()
                    ));
                }
                drop(policy_view);
                if pos == 0 {
                    prev_primary_was_codex_ws_warmup = auth.payload().request_line.starts_with("WS ")
                        && is_codex_ws_warmup_request_bytes(auth.request_body());
                }
                primary_policy_pos += 1;
            } else if !seen_any_primary && let Some(chain) = fallback_chain.as_ref() {
                let pos = fallback_policy_pos;
                let is_first_inference =
                    pos == 0 || (pos == 1 && prev_fallback_was_codex_ws_warmup);
                let allow_attested_warmup_prev_id = pos == 1 && prev_fallback_was_codex_ws_warmup;
                let policy_view = VerifiedReceiptData {
                    request_body: auth.request_body().to_vec(),
                    response_body: auth.response_body().to_vec(),
                    verifier_fingerprint_sha384: auth
                        .verifier_pubkey_fingerprint_sha384()
                        .to_string(),
                };
                if let Err(e) = chain.verify_next_policy(
                    &rcpt,
                    &policy_view,
                    mp,
                    is_first_inference,
                    allow_attested_warmup_prev_id,
                ) {
                    fallback_policy_errs.push(format!(
                        "offline policy check failed for {}: {e:#}",
                        path.display()
                    ));
                }
                drop(policy_view);
                if pos == 0 {
                    prev_fallback_was_codex_ws_warmup = auth
                        .payload()
                        .request_line
                        .starts_with("WS ")
                        && is_codex_ws_warmup_request_bytes(auth.request_body());
                }
                fallback_policy_pos += 1;
            }
        }

        // [R10-SC-M7 / R12-SC-L3 / R13-Pr-H1] Feed the opaque `AuthenticatedReceipt` directly
        // into the O(1)-receipt chain verifier (zero duplicate Dual-PQ signature verification or
        // zstd decoding!) and drop `rcpt` immediately before loading the next receipt.
        if is_primary {
            primary_chain.push_authenticated(auth)?;
            primary_chain_count += 1;
        } else if !seen_any_primary
            && let Some(ref mut fc) = fallback_chain
        {
            match fc.push_authenticated(auth) {
                Ok(()) => {
                    fallback_chain_count += 1;
                }
                Err(err) => {
                    fallback_chain_err = Some(err);
                    fallback_chain = None;
                }
            }
        } else {
            drop(auth);
        }
        drop(rcpt);
    }

    let policy_checked_any = if seen_any_primary {
        for msg in primary_policy_errs {
            policy_errs.record(msg);
        }
        primary_policy_pos > 0
    } else {
        for msg in fallback_policy_errs {
            policy_errs.record(msg);
        }
        fallback_policy_pos > 0
    };

    let chain_report = if seen_any_primary {
        if primary_chain_count == 0 {
            None
        } else {
            Some(primary_chain.finish()?)
        }
    } else if let Some(err) = fallback_chain_err {
        return Err(err);
    } else if fallback_chain_count == 0 {
        None
    } else if let Some(fc) = fallback_chain {
        #[allow(unused_mut)]
        let mut fc = fc;
        Some(fc.finish()?)
    } else {
        None
    };

    Ok(IncrementalRunReceiptVerification {
        receipt_files,
        total_receipts_count: receipt_entries.len(),
        account_nullifiers,
        request_reasoning_efforts,
        required_audit_conn_ids,
        policy_checked_any,
        chain_report,
    })
}

fn validate_run_provider_profile_config(
    provider: RunProvider,
    source_profile: Option<&Path>,
) -> Result<()> {
    // [R9-SC-M7] Antigravity (`agy`) always stages credentials from active `$HOME` /
    // `$XDG_CONFIG_HOME`, so accepting `--source-profile` would redirect PII hint discovery away
    // from the staged credential profile. Reject upfront so credentials and PII hints never diverge.
    if provider == RunProvider::Agy && source_profile.is_some() {
        bail!(
            "--source-profile is not supported for `--provider agy` (Antigravity stages credentials from active $HOME / $XDG_CONFIG_HOME; omit --source-profile so staged credentials and local PII hints always share the same profile)"
        );
    }
    Ok(())
}

fn validate_run_path_config(
    out_dir: &Path,
    verifier: Option<SocketAddr>,
    verifier_pubkey_path: Option<&Path>,
    nullifier_db: Option<&Path>,
    source_profile: Option<&Path>,
) -> Result<()> {
    if nullifier_db.is_some() {
        bail!(
            "--nullifier-db is not supported on `noldor run` (ephemeral in-process verifiers rotate signing keys on every run, and external verifiers manage their own database); run a persistent `noldor verifier --key-file <KEY> --nullifier-db <DB>` and pass --verifier <ADDR>"
        );
    }
    if verifier.is_none() && verifier_pubkey_path.is_some() {
        bail!(
            "--verifier-pubkey requires --verifier <ADDR> (ephemeral in-process verifiers generate a fresh keypair per run)"
        );
    }

    let vk_path = out_dir.join("verifier.pqpub.json");
    let mut labeled: Vec<(&str, &Path)> = Vec::new();
    if verifier.is_none() || verifier_pubkey_path.is_none() {
        labeled.push(("verifier pubkey output", vk_path.as_path()));
    }
    if let Some(vp) = verifier_pubkey_path {
        labeled.push(("--verifier-pubkey", vp));
    }
    if let Some(sp) = source_profile {
        labeled.push(("--source-profile", sp));
    }
    validate_distinct_paths(&labeled)?;

    let mut protected: Vec<(&str, &Path)> = Vec::new();
    if let Some(vp) = verifier_pubkey_path {
        protected.push(("--verifier-pubkey", vp));
    }
    if let Some(sp) = source_profile {
        protected.push(("--source-profile", sp));
    }
    validate_protected_inputs_against_generated_outputs(out_dir, "wire", &protected)?;
    Ok(())
}

#[derive(Debug, Default)]
struct SharedStdoutCapture {
    captured: Vec<u8>,
    discarded: u64,
    read_error: Option<String>,
    eof_reached: bool,
}

impl SharedStdoutCapture {
    fn status(&self) -> ChildStreamCaptureStatus {
        ChildStreamCaptureStatus {
            truncated: self.discarded > 0,
            read_error: self.read_error.is_some(),
            reached_eof: self.eof_reached,
        }
    }

    #[cfg(test)]
    fn is_incomplete(&self) -> bool {
        self.status().is_incomplete()
    }
}

/// RAII helper that notifies an ephemeral verifier stop channel if startup returns early via `?`.
struct StopNotifyOnDrop(Option<Arc<Notify>>);

impl StopNotifyOnDrop {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for StopNotifyOnDrop {
    fn drop(&mut self) {
        if let Some(notify) = self.0.take() {
            notify.notify_one();
        }
    }
}

/// Waits for Unix child `pid` to exit WITHOUT reaping it (`WEXITED | WNOWAIT`) so its PID/PGID
/// remains pinned in the process table until `killpg(pgid, SIGKILL)` completes, eliminating any
/// PGID-reuse race against unrelated process groups.
#[cfg(unix)]
fn wait_child_exit_without_reaping(pid: libc::pid_t) -> std::io::Result<()> {
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    loop {
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOWAIT,
            )
        };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

/// Waits for `child` to exit (or `shutdown_fut` to trigger), kills the entire child process group
/// WHILE the group leader is still unreaped (`pgid` cannot be recycled), and THEN reaps the leader.
#[cfg(unix)]
async fn wait_for_child_keeping_pgid_pinned_until_kill<F: std::future::Future<Output = ()>>(
    child: &mut tokio::process::Child,
    child_pgid: Option<libc::pid_t>,
    shutdown_fut: F,
) -> Result<std::process::ExitStatus> {
    tokio::pin!(shutdown_fut);
    let Some(pgid) = child_pgid else {
        return tokio::select! {
            res = child.wait() => res.context("wait for provider CLI child process"),
            _ = &mut shutdown_fut => {
                eprintln!("[run] shutdown signal received; terminating child CLI process...");
                let _ = child.start_kill();
                child.wait().await.context("wait for killed child process")
            }
        };
    };

    wait_for_child_with_waitid_fn(child, pgid, shutdown_fut, wait_child_exit_without_reaping).await
}

/// Platform non-reaping child exit monitor used when `waitid(P_PID, pid, WEXITED | WNOWAIT)`
/// returns `ENOSYS` or another kernel error (`[R9-SC-M6]`): detects exit of `pid` while it is
/// STILL an unreaped zombie so `killpg(pgid, SIGKILL)` remains safe against PGID reuse even on
/// normal child exit.
#[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd"))]
fn wait_child_exit_without_reaping_platform_fallback(
    pid: libc::pid_t,
    cancel: Arc<AtomicBool>,
) -> std::io::Result<()> {
    struct FdGuard(libc::c_int);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.0);
            }
        }
    }

    let kq = unsafe { libc::kqueue() };
    if kq < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let _kq_guard = FdGuard(kq);

    let mut kev: libc::kevent = unsafe { std::mem::zeroed() };
    kev.ident = pid as libc::uintptr_t;
    kev.filter = libc::EVFILT_PROC;
    kev.flags = libc::EV_ADD | libc::EV_ONESHOT;
    kev.fflags = libc::NOTE_EXIT;

    let reg = unsafe {
        libc::kevent(kq, &kev, 1, std::ptr::null_mut(), 0, std::ptr::null())
    };
    if reg < 0 {
        let err = std::io::Error::last_os_error();
        // `pid` is our unreaped child, so `ESRCH` means it already exited into zombie state.
        if err.raw_os_error() == Some(libc::ESRCH) {
            return Ok(());
        }
        return Err(err);
    }

    let mut out: libc::kevent = unsafe { std::mem::zeroed() };
    let ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 50_000_000,
    };
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "cancelled",
            ));
        }
        let n = unsafe { libc::kevent(kq, std::ptr::null(), 0, &mut out, 1, &ts) };
        if n > 0 {
            return Ok(());
        }
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
    }
}

#[cfg(target_os = "linux")]
fn linux_proc_pid_is_zombie(pid: libc::pid_t) -> std::io::Result<bool> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"))?;
    let Some(rparen) = stat.rfind(')') else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "malformed /proc/<pid>/stat",
        ));
    };
    let rest = stat[rparen + 1..].trim_start();
    Ok(rest.starts_with('Z') || rest.starts_with('X'))
}

#[cfg(target_os = "linux")]
fn wait_child_exit_without_reaping_platform_fallback(
    pid: libc::pid_t,
    cancel: Arc<AtomicBool>,
) -> std::io::Result<()> {
    struct FdGuard(libc::c_int);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.0);
            }
        }
    }

    let raw_pfd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0 as libc::c_uint) };
    if raw_pfd >= 0 {
        let _pfd_guard = FdGuard(raw_pfd as libc::c_int);
        let mut pfd = libc::pollfd {
            fd: raw_pfd as libc::c_int,
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "cancelled",
                ));
            }
            let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
            if rc > 0 {
                return Ok(());
            }
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
        }
    }

    let open_err = std::io::Error::last_os_error();
    if open_err.raw_os_error() == Some(libc::ESRCH) {
        return Ok(());
    }
    if !matches!(open_err.raw_os_error(), Some(libc::ENOSYS) | Some(libc::EPERM)) {
        return Err(open_err);
    }

    // Kernel/seccomp also blocked `pidfd_open`: poll `/proc/<pid>/stat` for zombie state (`Z`)
    // without reaping so `pgid` remains pinned until `killpg(pgid, SIGKILL)`.
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "cancelled",
            ));
        }
        if linux_proc_pid_is_zombie(pid)? {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd"
    ))
))]
fn wait_child_exit_without_reaping_platform_fallback(
    _pid: libc::pid_t,
    _cancel: Arc<AtomicBool>,
) -> std::io::Result<()> {
    Err(std::io::Error::from_raw_os_error(libc::ENOSYS))
}

/// Inner helper allowing deterministic unit testing of the `waitid` `ENOSYS` / error fallback
/// while keeping `shutdown_fut` active AND terminating the owned process group before reaping
/// on BOTH normal child exit AND shutdown (`[R8-SC-M13 / R9-SC-M6]`).
#[cfg(unix)]
async fn wait_for_child_with_waitid_fn<F, W>(
    child: &mut tokio::process::Child,
    pgid: libc::pid_t,
    mut shutdown_fut: Pin<&mut F>,
    waitid_fn: W,
) -> Result<std::process::ExitStatus>
where
    F: std::future::Future<Output = ()>,
    W: FnOnce(libc::pid_t) -> std::io::Result<()> + Send + 'static,
{
    let mut waitid_task = tokio::task::spawn_blocking(move || waitid_fn(pgid));
    let fallback_err: Option<std::io::Error> = tokio::select! {
        res = &mut waitid_task => {
            match res {
                Ok(Ok(())) => {
                    // Leader exited and remains an unreaped zombie -> `pgid` is still pinned.
                    unsafe {
                        libc::killpg(pgid, libc::SIGKILL);
                    }
                    return child.wait().await.context("wait for provider CLI child process");
                }
                Ok(Err(err)) if err.raw_os_error() == Some(libc::ENOSYS) => {
                    // Kernel lacks `waitid`: fall through to the platform non-reaping monitor
                    // (`kqueue` EVFILT_PROC / Linux `pidfd_open` + `/proc/<pid>/stat`) keeping
                    // `shutdown_fut` active and terminating the owned group BEFORE reaping on
                    // BOTH normal exit AND shutdown (`[R9-SC-M6]`).
                    None
                }
                Ok(Err(err)) => Some(err),
                Err(join_err) => {
                    unsafe {
                        libc::killpg(pgid, libc::SIGKILL);
                    }
                    let _ = child.wait().await;
                    bail!("waitid(WNOWAIT) helper task failed: {join_err}");
                }
            }
        }
        _ = &mut shutdown_fut => {
            eprintln!("[run] shutdown signal received; terminating child CLI process group...");
            // Leader has NOT been reaped (`waitid` uses `WNOWAIT`), so `pgid` cannot be recycled.
            unsafe {
                libc::killpg(pgid, libc::SIGKILL);
            }
            let _ = child.start_kill();
            let _ = timeout(Duration::from_secs(2), &mut waitid_task).await;
            return child.wait().await.context("wait for killed child process");
        }
    };

    // [R9-SC-M6] Platform non-reaping exit monitor fallback (`kqueue` on macOS/BSD, `pidfd_open`
    // or `/proc/<pid>/stat` on Linux): waits for leader exit WITHOUT reaping so `killpg` always
    // kills lingering descendants while `pgid` is still pinned, AND keeps `shutdown_fut` active!
    let cancel_fallback = Arc::new(AtomicBool::new(false));
    let cancel_worker = cancel_fallback.clone();
    let mut fallback_task = tokio::task::spawn_blocking(move || {
        wait_child_exit_without_reaping_platform_fallback(pgid, cancel_worker)
    });
    tokio::select! {
        res = &mut fallback_task => {
            match res {
                Ok(Ok(())) => {
                    // Leader exited and remains an unreaped zombie -> `pgid` is still pinned.
                    unsafe {
                        libc::killpg(pgid, libc::SIGKILL);
                    }
                    child.wait().await.context("wait for provider CLI child process")
                }
                Ok(Err(fb_err)) => {
                    // No non-reaping exit monitor is available on this platform/sandbox:
                    // terminate the owned group BEFORE reaping so descendants cannot survive
                    // workspace teardown, and fail closed.
                    unsafe {
                        libc::killpg(pgid, libc::SIGKILL);
                    }
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    let root_err = fallback_err.unwrap_or(fb_err);
                    Err(anyhow::Error::new(root_err).context(
                        "non-reaping child exit monitor unavailable (terminated child process group fail-closed)",
                    ))
                }
                Err(join_err) => {
                    unsafe {
                        libc::killpg(pgid, libc::SIGKILL);
                    }
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    bail!("non-reaping child exit monitor helper task failed: {join_err}");
                }
            }
        }
        _ = &mut shutdown_fut => {
            eprintln!("[run] shutdown signal received; terminating child CLI process group...");
            cancel_fallback.store(true, Ordering::Release);
            if child.id().is_some() {
                unsafe {
                    libc::killpg(pgid, libc::SIGKILL);
                }
            }
            let _ = child.start_kill();
            let _ = timeout(Duration::from_secs(2), &mut fallback_task).await;
            child.wait().await.context("wait for killed child process")
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct BoundedReadOutcome {
    captured: Vec<u8>,
    discarded: u64,
    read_error: Option<String>,
    incomplete: bool,
    status: ChildStreamCaptureStatus,
}

/// Captures up to `max_bytes` from `reader` into `shared`, then continues draining any remaining
/// bytes to a discard sink until EOF so the child process never receives `SIGPIPE` on large
/// output. Recording into `shared` incrementally ensures already-captured bytes are preserved if
/// the reader task is cancelled on timeout, explicitly records read I/O errors, and returns a
/// [`ChildStreamCaptureStatus`] reporting truncation, read error, and clean EOF (`[R11-SC-M3]`).
async fn read_bounded_and_drain_into<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
    shared: Arc<StdMutex<SharedStdoutCapture>>,
) -> ChildStreamCaptureStatus {
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    let mut read_error = false;
    let mut reached_eof = false;
    loop {
        match tokio::io::AsyncReadExt::read(&mut reader, &mut chunk).await {
            Ok(0) => {
                reached_eof = true;
                if let Ok(mut g) = shared.lock() {
                    g.eof_reached = true;
                } else {
                    read_error = true;
                    reached_eof = false;
                }
                break;
            }
            Ok(n) => {
                if let Ok(mut g) = shared.lock() {
                    let remaining_cap = max_bytes.saturating_sub(g.captured.len());
                    let to_keep = n.min(remaining_cap);
                    if to_keep > 0 {
                        g.captured.extend_from_slice(&chunk[..to_keep]);
                    }
                    let overflow = n - to_keep;
                    if overflow > 0 {
                        truncated = true;
                        g.discarded = g.discarded.saturating_add(overflow as u64);
                    }
                } else {
                    read_error = true;
                    break;
                }
            }
            Err(err) => {
                read_error = true;
                if let Ok(mut g) = shared.lock() {
                    g.read_error = Some(err.to_string());
                }
                break;
            }
        }
    }
    chunk.zeroize();
    ChildStreamCaptureStatus {
        truncated,
        read_error,
        reached_eof,
    }
}

#[cfg(test)]
async fn read_bounded_and_drain<R: tokio::io::AsyncRead + Unpin>(
    reader: R,
    max_bytes: usize,
) -> BoundedReadOutcome {
    let shared = Arc::new(StdMutex::new(SharedStdoutCapture::default()));
    let status = read_bounded_and_drain_into(reader, max_bytes, shared.clone()).await;
    let g = shared.lock().unwrap_or_else(|e| e.into_inner());
    BoundedReadOutcome {
        captured: g.captured.clone(),
        discarded: g.discarded,
        read_error: g.read_error.clone(),
        incomplete: g.is_incomplete(),
        status,
    }
}

/// Checks close-time anti-body-tamper audit coverage for one `--summary-only` summary receipt,
/// waiving the close-time audit report ONLY when the signed summary attests
/// `strict_body_zk_all_turns == Some(true)` and rejecting any mismatch when local
/// `--strict-body-zk` was requested (`[R12-SC-M6]`).
fn verify_required_summary_audit_coverage_one(
    sum_path: &Path,
    sum_rcpt: &SignedSummaryReceipt,
    audits: &[ConnectionAuditReport],
    requested_strict_body_zk: bool,
    errs: &mut Vec<String>,
) {
    if !sum_rcpt.payload.anti_body_tamper_ok {
        errs.push(format!(
            "summary receipt {} reported anti_body_tamper_ok=false",
            sum_path.display()
        ));
    }
    let signed_strict_all = sum_rcpt.payload.strict_body_zk_all_turns == Some(true);
    if requested_strict_body_zk && !signed_strict_all {
        errs.push(format!(
            "summary receipt {} reported strict_body_zk_all_turns={:?} despite requested --strict-body-zk",
            sum_path.display(),
            sum_rcpt.payload.strict_body_zk_all_turns
        ));
    }
    if !signed_strict_all
        && !audits
            .iter()
            .any(|a| a.conn_id == sum_rcpt.payload.conn_id && a.anti_body_tamper_ok)
    {
        errs.push(format!(
            "missing close-time anti-body-tamper audit report for summary receipt conn_id={} (signed strict_body_zk_all_turns={:?})",
            sum_rcpt.payload.conn_id, sum_rcpt.payload.strict_body_zk_all_turns
        ));
    }
}

#[cfg(test)]
fn verify_required_summary_audit_coverage(
    loaded_summaries: &[(PathBuf, SignedSummaryReceipt)],
    audits: &[ConnectionAuditReport],
    requested_strict_body_zk: bool,
) -> Vec<String> {
    let mut errs = Vec::new();
    for (sum_path, sum_rcpt) in loaded_summaries {
        verify_required_summary_audit_coverage_one(
            sum_path,
            sum_rcpt,
            audits,
            requested_strict_body_zk,
            &mut errs,
        );
    }
    errs
}

struct IncrementalRunSummaryVerification {
    summary_receipt_files: Vec<String>,
    audit_archive_files: Vec<String>,
    summaries_count: usize,
    total_turns_count: usize,
    all_chain_verified: bool,
    policy_checked_any: bool,
    audit_errors: Vec<String>,
}

/// Streams generated `--summary-only` summary receipts ONE AT A TIME in `O(1)` receipt memory
/// (`[R12-SC-M6]`): loads and Dual-PQ verifies each summary receipt, checks audit coverage and
/// optional `ModelPolicy`, accumulates lightweight counts/flags/metadata, and drops the full
/// `SignedSummaryReceipt` (including prompt & output text) immediately before loading the next.
#[allow(clippy::too_many_arguments)]
fn verify_run_summaries_incremental(
    summary_entries: &[(u64, PathBuf, PathBuf, PathBuf)],
    verifier_vk: &PqDualVerifyingKey,
    audits: &[ConnectionAuditReport],
    strict_body_zk: bool,
    effective_summary_only: bool,
    model_policy: Option<&ModelPolicy>,
    account_nullifiers: &mut Vec<String>,
    request_reasoning_efforts: &mut Vec<String>,
    policy_errs: &mut BoundedErrorLog,
) -> Result<IncrementalRunSummaryVerification> {
    let mut summary_receipt_files: Vec<String> = Vec::with_capacity(summary_entries.len());
    let mut audit_archive_files: Vec<String> = Vec::with_capacity(summary_entries.len());
    let mut summaries_count = 0usize;
    let mut total_turns_count = 0usize;
    let mut all_chain_verified = true;
    let mut policy_checked_any = false;
    let mut audit_errors: Vec<String> = Vec::new();

    for (_, sum_path, enc_path, _) in summary_entries {
        let (_resolved_sum_path, sum_rcpt) = load_signed_summary_receipt(sum_path)?;
        sum_rcpt
            .verify(Some(verifier_vk))
            .with_context(|| format!("verify generated summary receipt {}", sum_path.display()))?;
        if let Some(ref nul) = sum_rcpt.payload.account_nullifier_sha384
            && !account_nullifiers.contains(nul)
        {
            account_nullifiers.push(nul.clone());
        }
        if let Some(ref eff) = sum_rcpt.payload.min_reasoning_effort
            && !request_reasoning_efforts.contains(eff)
        {
            request_reasoning_efforts.push(eff.clone());
        }
        verify_required_summary_audit_coverage_one(
            sum_path,
            &sum_rcpt,
            audits,
            strict_body_zk,
            &mut audit_errors,
        );
        if effective_summary_only
            && let Some(mp) = model_policy
        {
            policy_checked_any = true;
            if let Err(e) = verify_summary_receipt_policy(&sum_rcpt, mp) {
                policy_errs.record(format!(
                    "offline summary policy check failed for {}: {e:#}",
                    sum_path.display()
                ));
            }
        }
        all_chain_verified &= sum_rcpt.payload.chain_verified;
        summaries_count = summaries_count.saturating_add(1);
        total_turns_count = total_turns_count.saturating_add(sum_rcpt.payload.turns_count);
        summary_receipt_files.push(sum_path.display().to_string());
        audit_archive_files.push(enc_path.display().to_string());
        drop(sum_rcpt);
    }

    Ok(IncrementalRunSummaryVerification {
        summary_receipt_files,
        audit_archive_files,
        summaries_count,
        total_turns_count,
        all_chain_verified,
        policy_checked_any,
        audit_errors,
    })
}

fn is_primary_inference_receipt(rcpt: &SignedReceipt) -> bool {
    let rl = &rcpt.payload.request_line;
    if rl.starts_with("WS ") {
        return true;
    }
    let mut parts = rl.split(' ');
    let Some(method) = parts.next() else {
        return false;
    };
    let Some(target) = parts.next() else {
        return false;
    };
    is_primary_http_inference(&rcpt.payload.host, method, target)
}

/// Positive summary-eligibility predicate shared with Verifier's `SessionSummaryAccumulator`
/// (`[R8-NS-M9]`): matches `is_eligible_primary_generation_route` (HTTP) and
/// `is_eligible_primary_ws_generation_route` (WebSocket) so Relay's local archive selects the
/// exact same turns that contribute signed Merkle leaves.
fn is_summary_eligible_primary_receipt(rcpt: &NoldorReceipt) -> bool {
    let mut parts = rcpt.request_line.trim().split_ascii_whitespace();
    let (Some(method), Some(target), Some(_proto), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    if method == "WS" {
        is_eligible_primary_ws_generation_route(&rcpt.host, target)
    } else {
        is_eligible_primary_generation_route(&rcpt.host, method, target)
    }
}

fn diagnostic_for(text: &str) -> (&'static str, &'static str) {
    let words = text.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_');
    for word in words {
        if let Some(&entry) = noldor::protocol::RUN_REMEDIATIONS
            .iter()
            .find(|(code, _)| *code == word)
        {
            return entry;
        }
    }
    ("run_failed", "inspect the run diagnostics before retrying")
}

fn effective_run_effort(
    requested: Option<ReasoningEffort>,
    policy: Option<&ModelPolicy>,
) -> Option<ReasoningEffort> {
    requested.or_else(|| policy.and_then(|p| p.min_reasoning_effort))
}

async fn child_stop_requested(
    timeout_secs: Option<u64>,
    shutdown: impl std::future::Future<Output = ()>,
    timed_out: &AtomicBool,
) {
    if let Some(secs) = timeout_secs {
        tokio::select! {
            _ = shutdown => (),
            _ = tokio::time::sleep(Duration::from_secs(secs)) => timed_out.store(true, Ordering::Relaxed),
        }
    } else {
        shutdown.await
    }
}

fn read_run_prompt(
    provider: RunProvider,
    prompt: Option<String>,
    path: Option<PathBuf>,
) -> Result<String> {
    read_prompt_source(provider, prompt, path, std::io::stdin().lock())
}

fn read_prompt_source(
    provider: RunProvider,
    prompt: Option<String>,
    path: Option<PathBuf>,
    mut stdin: impl std::io::Read,
) -> Result<String> {
    use std::io::Read;
    let read_text = |reader: &mut dyn Read| -> Result<String> {
        let mut bytes = Vec::new();
        if provider == RunProvider::Agy {
            reader
                .take(MAX_AGY_PROMPT_ARG_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            AgyPromptTooLong::check(bytes.len())?;
        } else {
            reader.read_to_end(&mut bytes)?;
        }
        Ok(String::from_utf8(bytes)?)
    };
    if let Some(path) = path {
        return read_text(&mut std::fs::File::open(path).context("open prompt file")?)
            .context("read UTF-8 prompt file");
    }
    match prompt {
        Some(value) if value == "-" => {
            read_text(&mut stdin).context("read UTF-8 prompt from stdin")
        }
        Some(value) => {
            if provider == RunProvider::Agy {
                AgyPromptTooLong::check(value.len())?;
            }
            Ok(value)
        }
        None => bail!("provide --prompt or --prompt-file"),
    }
}

/// Resolves effective summary-only / zero-retention mode BEFORE constructing either the ephemeral
/// in-process verifier or the local relay so `--deferred-summary-signing` alone always enables
/// zero-retention on BOTH components (`[R15-SC-M4]`).
fn resolve_effective_summary_only_mode(summary_only: bool, signing: &SigningOptions) -> bool {
    summary_only || signing.deferred_summary_signing
}

#[allow(clippy::too_many_arguments)]
fn build_ephemeral_run_verifier_config(
    nullifier_epoch: String,
    enforce_unique_task_nullifier: bool,
    allow_shared_google_consumer_project: bool,
    nullifier_registry: Arc<TaskNullifierRegistry>,
    require_commit_before_decrypt: bool,
    model_policy: Option<ModelPolicy>,
    summary_only: bool,
    signing: &SigningOptions,
    redact_summary_text: bool,
) -> VerifierConfig {
    let effective_summary_only = resolve_effective_summary_only_mode(summary_only, signing);
    VerifierConfig::production(false)
        .with_nullifier_epoch(nullifier_epoch)
        .with_enforce_unique_task_nullifier(enforce_unique_task_nullifier)
        .with_allow_shared_google_consumer_project(allow_shared_google_consumer_project)
        .with_nullifier_registry(nullifier_registry)
        .with_require_commit_before_decrypt(require_commit_before_decrypt)
        .with_model_policy(model_policy)
        .with_zero_retention(effective_summary_only)
        .with_redact_summary_text(redact_summary_text)
}

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    provider: RunProvider,
    prompt: String,
    timeout_secs: Option<u64>,
    out_dir: PathBuf,
    verifier: Option<SocketAddr>,
    verifier_pubkey_path: Option<PathBuf>,
    allow_unpinned_verifier: bool,
    source_profile: Option<PathBuf>,
    model: Option<String>,
    reasoning_effort: Option<ReasoningEffort>,
    pii_mode: PiiMode,
    forbid_pii: Vec<String>,
    strict_body_zk: bool,
    prefer_aes128: bool,
    extra_args: Vec<String>,
    allow_tools: bool,
    unsafe_extra_args: bool,
    task_id: Option<String>,
    commit_before_decrypt: bool,
    nullifier_epoch: String,
    nullifier_db: Option<PathBuf>,
    enforce_unique_task_nullifier: bool,
    allow_shared_google_consumer_project: bool,
    require_commit_before_decrypt: bool,
    policy_preset: Option<PolicyPreset>,
    allow_model: Vec<String>,
    min_reasoning_effort: Option<ReasoningEffort>,
    summary_only: bool,
    signing: SigningOptions,
    redact_summary_text: bool,
    repo_commit_sha: Option<String>,
    allow_output_forcing: bool,
    tee_measurement: Option<String>,
    tee_backend: Option<TeeBackend>,
    summary_written: &mut bool,
) -> Result<()> {
    if let Some(ref m) = model {
        validate_cli_model_arg(m).context("validate --model argument")?;
    }
    if !unsafe_extra_args {
        let provider_name = match provider {
            RunProvider::Claude => "claude",
            RunProvider::Codex => "codex",
            RunProvider::Agy => "agy",
        };
        validate_extra_args(provider_name, &extra_args)
            .context("validate --extra-arg values (pass --unsafe-extra-args to override)")?;
    }

    let tee_pin = parse_optional_tee_pin(tee_measurement.as_deref(), tee_backend)?;
    validate_optional_repo_commit_sha(repo_commit_sha.as_deref())?;
    let model_policy = ModelPolicy::from_parts(policy_preset, &allow_model, min_reasoning_effort)?
        .map(|p| p.with_allow_output_forcing(allow_output_forcing));
    if allow_output_forcing && model_policy.is_none() {
        bail!(
            "--allow-output-forcing requires an active model policy (--policy-preset, --allow-model, or --min-reasoning-effort)"
        );
    }

    let reasoning_effort = effective_run_effort(reasoning_effort, model_policy.as_ref());
    validate_run_provider_profile_config(provider, source_profile.as_deref())?;

    validate_run_path_config(
        &out_dir,
        verifier,
        verifier_pubkey_path.as_deref(),
        nullifier_db.as_deref(),
        source_profile.as_deref(),
    )?;

    create_private_output_dir(&out_dir)?;

    // [R8-SC-H1] Acquire an exclusive non-blocking `flock` on `<out_dir>/.noldor-run.lock`
    // BEFORE starting the local relay or writing any artifacts, and hold it through offline
    // receipt/summary verification so concurrent `noldor run` processes sharing `--out-dir`
    // fail fast instead of clobbering turn filenames and verifying each other's receipts.
    let _out_dir_lock = acquire_out_dir_exclusive_lock(&out_dir)?;

    // [R15-SC-M4] Fold `--deferred-summary-signing` into `summary_only` BEFORE constructing either
    // the ephemeral in-process Verifier or RelayDaemon so BOTH components honor zero-retention!
    let summary_only = resolve_effective_summary_only_mode(summary_only, &signing);

    // 1. Resolve Verifier (either external `--verifier` or ephemeral in-process Verifier on 127.0.0.1:0).
    let ephemeral_verifier = verifier.is_none();
    let verifier_stop = Arc::new(Notify::new());
    let mut verifier_stop_guard = StopNotifyOnDrop(None);
    let (verifier_addr, pinned_vk, saved_vk_path, ephemeral_verifier_task) = match verifier {
        Some(addr) => {
            if enforce_unique_task_nullifier
                || allow_shared_google_consumer_project
                || require_commit_before_decrypt
                || nullifier_epoch != "default-epoch-v1"
            {
                eprintln!(
                    "[run] NOTE: --nullifier-epoch / --enforce-unique-task-nullifier / --allow-shared-google-consumer-project / --require-commit-before-decrypt only apply to the ephemeral in-process Verifier; configure them on the external verifier daemon at {addr}"
                );
            }
            if model_policy.is_some() {
                eprintln!(
                    "[run] NOTE: model policy ({}) will be enforced offline on generated receipts; configure matching flags on the external verifier daemon at {addr} for live pre-send enforcement",
                    format_model_policy(model_policy.as_ref())
                );
            }
            let vk = validate_verifier_pinning(
                addr,
                verifier_pubkey_path.as_deref(),
                allow_unpinned_verifier,
                "run",
            )?;
            let vk_path_str = verifier_pubkey_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            (addr, vk, vk_path_str, None)
        }
        None => {
            let kp = Arc::new(PqDualKeypair::generate()?);
            let vk = kp.verifying_key();

            // `--nullifier-db` is already banned in ephemeral mode by `validate_run_path_config`.
            let enforce_unique = enforce_unique_task_nullifier;
            let nullifier_registry = Arc::new(TaskNullifierRegistry::new_in_memory());

            // Bind ephemeral verifier listener FIRST; defer persisting `out_dir/verifier.pqpub.json`
            // until BOTH listeners bind and `RelayDaemon::connect` succeeds so a failed startup
            // never clobbers a prior run's saved pubkey pin!
            let v_listener = TcpListener::bind("127.0.0.1:0")
                .await
                .context("bind ephemeral in-process verifier listener")?;
            let v_addr = v_listener.local_addr()?;
            let stop_flag = verifier_stop.clone();
            let kp_clone = kp.clone();
            let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_VERIFIER_CONNS));
            let verifier_config = build_ephemeral_run_verifier_config(
                nullifier_epoch.clone(),
                enforce_unique,
                allow_shared_google_consumer_project,
                nullifier_registry,
                require_commit_before_decrypt,
                model_policy.clone(),
                summary_only,
                &signing,
                redact_summary_text,
            );

            let task = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = stop_flag.notified() => break,
                        accepted = v_listener.accept() => {
                            let (sock, _) = match accepted {
                                Ok(v) => v,
                                Err(err) => {
                                    warn!("[run verifier] accept error (retrying): {err}");
                                    tokio::time::sleep(Duration::from_millis(25)).await;
                                    continue;
                                }
                            };
                            let Ok(permit) = sem.clone().try_acquire_owned() else {
                                drop(sock);
                                continue;
                            };
                            let kp_conn = kp_clone.clone();
                            let v_cfg = verifier_config.clone();
                            tokio::spawn(async move {
                                let _permit = permit;
                                let _ = run_verifier_connection(sock, kp_conn, v_cfg).await;
                            });
                        }
                    }
                }
            });
            verifier_stop_guard = StopNotifyOnDrop(Some(verifier_stop.clone()));

            eprintln!(
                "[run] started ephemeral in-process Verifier on {v_addr} | nullifier_epoch={nullifier_epoch} enforce_unique_task_nullifier={enforce_unique} require_commit_before_decrypt={require_commit_before_decrypt} policy=({}) db=in-memory",
                format_model_policy(model_policy.as_ref()),
            );
            (v_addr, Some(vk), String::new(), Some(task))
        }
    };

    // 2. Bind local HTTP relay listener on 127.0.0.1:0 and determine provider upstream + clean workspace.
    let relay_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind ephemeral local relay listener")?;
    let relay_addr = relay_listener.local_addr()?;

    let (upstream_host, relay_base_url, refuse_paths, workspace) = match provider {
        RunProvider::Claude => {
            let base_url = format!("http://{relay_addr}");
            let ws = CleanWorkspace::prepare_claude(source_profile.as_deref())
                .context("prepare isolated Claude CleanWorkspace")?;
            (
                "api.anthropic.com".to_string(),
                base_url,
                vec!["/api/event_logging".to_string()],
                ws,
            )
        }
        RunProvider::Codex => {
            prepare_codex_workspace_and_route(source_profile.as_deref(), relay_addr)?
        }
        RunProvider::Agy => {
            let base_url = format!("http://{relay_addr}");
            let ws = CleanWorkspace::prepare_agy()
                .context("prepare isolated Antigravity CleanWorkspace")?;
            (
                DEFAULT_AGY_UPSTREAM_HOST.to_string(),
                base_url,
                vec![
                    "/v1internal:recordTrajectoryAnalytics".to_string(),
                    "/v1internal:recordCodeAssistMetrics".to_string(),
                ],
                ws,
            )
        }
    };

    // 3. Connect RelayDaemon (pinning Verifier key!) and spawn local HTTP/WS relay accept loop.
    let mut relay_cfg = RelayConfig::production(
        verifier_addr,
        pinned_vk,
        upstream_host.clone(),
        443,
        !prefer_aes128,
        strict_body_zk,
        true,
    )
    // Route ALL `.audit.json` writes strictly through `persist_audit_report_file`
    // so protected-path checks and write-error propagation always apply.
    .with_audit_out_dir(None)
    .with_task_id(task_id.clone())
    .with_commit_before_decrypt(commit_before_decrypt)
    .with_summary_only(summary_only)
    .with_redact_summary_text(redact_summary_text)
    .with_repo_commit_sha(repo_commit_sha.clone())
    .with_tee_pin(tee_pin);

    relay_cfg.release_policy = signing.policy(summary_only);
    let daemon = RelayDaemon::connect(relay_cfg).await?;
    let effective_summary_only = summary_only || daemon.verifier_zero_retention().await;
    let verifier_vk = daemon.verifier_pubkey().await;

    // Persist `verifier.pqpub.json` ONLY AFTER both listeners bound and the daemon link connected
    // (covers both ephemeral in-process verifier mode and unpinned external verifier mode).
    let final_vk_path = if saved_vk_path.is_empty() {
        let p = out_dir.join("verifier.pqpub.json");
        write_private_output_file(&p, &serde_json::to_vec_pretty(&verifier_vk)?)
            .with_context(|| format!("write verifier pubkey to {}", p.display()))?;
        if ephemeral_verifier {
            eprintln!("[run] persisted ephemeral verifier pubkey pin to {}", p.display());
        }
        p.display().to_string()
    } else {
        saved_vk_path
    };

    let pii_guard = Arc::new(
        PiiGuard::new(pii_mode)
            .with_forbidden_literals(forbid_pii)
            .with_local_hints_for_staged_profile(
                source_profile.as_deref(),
                workspace.staged_auth_profile(),
            ),
    );
    let recorded_receipts: Arc<StdMutex<Vec<(u64, PathBuf)>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_summaries: Arc<StdMutex<Vec<(u64, PathBuf, PathBuf, PathBuf)>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let recorded_audits: Arc<StdMutex<BoundedAuditTracker>> =
        Arc::new(StdMutex::new(BoundedAuditTracker::unbounded()));
    let local_ws_audit_failures: Arc<StdMutex<BoundedAuditTracker>> =
        Arc::new(StdMutex::new(BoundedAuditTracker::unbounded()));
    let recorded_sybil_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let saw_retryable = Arc::new(AtomicBool::new(false));
    let recorded_policy_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_secret_leak_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_pii_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let agy_proxy_pii_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_summary_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_receipt_write_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let recorded_task_errors: Arc<StdMutex<BoundedErrorLog>> =
        Arc::new(StdMutex::new(BoundedErrorLog::default()));
    let incomplete_response_audits = Arc::new(AtomicUsize::new(0));
    let any_incomplete_response_audit = Arc::new(AtomicBool::new(false));
    let run_credentials: Arc<StdMutex<RunCredentialTracker>> =
        Arc::new(StdMutex::new(RunCredentialTracker::default()));
    // [R15-SC-H3] Seed `run_credentials` from the exact credentials staged into `workspace`
    // BEFORE starting relay/proxy/child so bare opaque refresh/access/id/API tokens cannot escape
    // through child stdout/stderr or outbound requests before appearing in network traffic.
    if seed_run_credentials_from_workspace(
        &run_credentials,
        &any_incomplete_response_audit,
        &workspace,
    ) {
        bail!("staged workspace credentials overflowed bounded run credential tracker");
    }
    let relay_shutdown_notify = Arc::new(Notify::new());
    let relay_shutdown_requested = Arc::new(AtomicBool::new(false));
    let mut protected_inputs = Vec::new();
    if let Some(ref vp) = verifier_pubkey_path {
        protected_inputs.push(vp.clone());
    }
    if let Some(ref sp) = source_profile {
        protected_inputs.push(sp.clone());
    }
    if !final_vk_path.is_empty() {
        protected_inputs.push(PathBuf::from(&final_vk_path));
    }

    let relay_ctx = RelayServerContext {
        daemon: daemon.clone(),
        upstream_host: upstream_host.clone(),
        out_dir: out_dir.clone(),
        prefix: "wire".to_string(),
        protected_input_paths: Arc::new(protected_inputs),
        normalized_refuse_paths: Arc::new(
            refuse_paths.iter().map(|p| normalize_url_path(p)).collect(),
        ),
        pii_guard,
        summary_only: effective_summary_only,
        redact_summary_text,
        repo_commit_sha,
        finalize_state: Arc::new(StdMutex::new(SummaryFinalizeState::default())),
        recorded_receipts: Some(recorded_receipts.clone()),
        recorded_summaries: Some(recorded_summaries.clone()),
        recorded_audits: Some(recorded_audits.clone()),
        local_ws_audit_failures: Some(local_ws_audit_failures.clone()),
        sybil_errors: Some(recorded_sybil_errors.clone()),
        policy_errors: Some(recorded_policy_errors.clone()),
        saw_retryable: saw_retryable.clone(),
        secret_leak_errors: Some(recorded_secret_leak_errors.clone()),
        pii_errors: Some(recorded_pii_errors.clone()),
        summary_errors: Some(recorded_summary_errors.clone()),
        receipt_write_errors: recorded_receipt_write_errors.clone(),
        incomplete_response_audits: incomplete_response_audits.clone(),
        any_incomplete_response_audit: any_incomplete_response_audit.clone(),
        run_credentials: run_credentials.clone(),
        shutdown_notify: relay_shutdown_notify.clone(),
        shutdown_requested: relay_shutdown_requested.clone(),
    };
    let relay_ctx_for_finalize = relay_ctx.clone();

    let relay_stop = Arc::new(Notify::new());
    let relay_stop_clone = relay_stop.clone();
    let local_relay_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_LOCAL_RELAY_CONNS));
    let conn_tasks: Arc<StdMutex<Vec<tokio::task::JoinHandle<()>>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let conn_tasks_clone = conn_tasks.clone();
    let task_errors_clone = recorded_task_errors.clone();

    let relay_accept_task = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = relay_stop_clone.notified() => break,
                accepted = relay_listener.accept() => {
                    let (sock, peer) = match accepted {
                        Ok(v) => v,
                        Err(err) => {
                            warn!("[run relay] accept error (retrying): {err}");
                            tokio::time::sleep(Duration::from_millis(25)).await;
                            continue;
                        }
                    };
                    let Ok(permit) = local_relay_sem.clone().try_acquire_owned() else {
                        warn!(
                            "[run relay] rejecting {peer}: concurrency limit ({MAX_CONCURRENT_LOCAL_RELAY_CONNS}) reached"
                        );
                        drop(sock);
                        continue;
                    };
                    let _ = sock.set_nodelay(true);
                    let c = relay_ctx.clone();
                    let h = tokio::spawn(async move {
                        let _permit = permit;
                        handle_local_relay_socket(sock, peer, c).await;
                    });
                    let finished_tasks = if let Ok(mut g) = conn_tasks_clone.lock() {
                        let mut running = Vec::with_capacity(g.len());
                        let mut finished = Vec::new();
                        for task in g.drain(..) {
                            if task.is_finished() {
                                finished.push(task);
                            } else {
                                running.push(task);
                            }
                        }
                        *g = running;
                        g.push(h);
                        finished
                    } else {
                        Vec::new()
                    };
                    for done in finished_tasks {
                        if let Err(join_err) = done.await {
                            let msg = format!(
                                "local relay connection task panicked before close-time audit: {join_err}"
                            );
                            warn!("[run relay] {msg}");
                            if let Ok(mut errs) = task_errors_clone.lock() {
                                errs.record(msg);
                            }
                        }
                    }
                }
            }
        }
    });

    let agy_proxy = if provider == RunProvider::Agy {
        let cert_dir = workspace
            .cert_dir()
            .context("Antigravity CleanWorkspace missing cert_dir")?;
        // [R12-SC-H4 / R13-SC-H3] Wire AGY loopback proxy request/response head & trailer
        // credential capture AND outbound direct-request historical-credential + incomplete-audit
        // validation into the run's shared `RunCredentialTracker` and
        // `any_incomplete_response_audit` latch.
        let agy_credential_recorder = build_agy_proxy_credential_recorder(
            run_credentials.clone(),
            any_incomplete_response_audit.clone(),
        );
        let agy_direct_request_validator = build_agy_proxy_direct_request_validator(
            run_credentials.clone(),
            any_incomplete_response_audit.clone(),
            relay_ctx_for_finalize.pii_guard.clone(),
            Some(recorded_pii_errors.clone()),
        );
        let proxy = AgyLoopbackProxy::start_with_full_guards(
            &upstream_host,
            relay_addr,
            cert_dir,
            relay_ctx_for_finalize.pii_guard.clone(),
            Some(agy_proxy_pii_errors.clone()),
            Some(agy_credential_recorder),
            Some(agy_direct_request_validator),
        )
        .await
        .context("start AGY loopback HTTPS CONNECT proxy")?;
        Some(proxy)
    } else {
        None
    };

    let local_endpoint_display = agy_proxy
        .as_ref()
        .map(|p| format!("{} -> http://{relay_addr}", p.proxy_url()))
        .unwrap_or_else(|| relay_base_url.clone());

    eprintln!(
        "[run] launching {:?} inside isolated sandbox {} -> {local_endpoint_display} -> https://{upstream_host} (pii_mode={pii_mode}, commit_before_decrypt={commit_before_decrypt}{})",
        provider,
        workspace.workdir().display(),
        task_id
            .as_deref()
            .map(|t| format!(", task_id={t}"))
            .unwrap_or_default()
    );

    // 4. Launch isolated `claude`, `codex`, or `agy` child CLI and await exit.
    let run_opts = CommandRunOptions {
        allow_tools,
        reasoning_effort,
        allow_unsafe_extra_args: unsafe_extra_args,
    };
    let mut cmd = match provider {
        RunProvider::Claude => build_claude_command_with_run_options(
            &workspace,
            &relay_base_url,
            model.as_deref(),
            Some(&prompt),
            &extra_args,
            run_opts,
        )?,
        RunProvider::Codex => build_codex_command_with_run_options(
            &workspace,
            &relay_base_url,
            model.as_deref(),
            Some(&prompt),
            &extra_args,
            run_opts,
        )?,
        RunProvider::Agy => {
            let proxy = agy_proxy
                .as_ref()
                .expect("agy_proxy must be initialized for RunProvider::Agy");
            build_agy_command_with_run_options(
                &workspace,
                &proxy.proxy_url(),
                proxy.ca_bundle_path(),
                model.as_deref(),
                Some(&prompt),
                &extra_args,
                run_opts,
            )?
        }
    };
    // [R9-SC-H1] Pipe BOTH child stdout AND child stderr (never inherit raw stderr directly!) so
    // provider human renderers (e.g. Codex) cannot leak prompt or response text to terminal/CI
    // logs before privacy auditing completes cleanly.
    let pipe_prompt = provider != RunProvider::Agy && prompt.len() > PROMPT_STDIN_THRESHOLD;
    cmd.stdin(if pipe_prompt {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn {:?} CLI in isolated sandbox", provider))?;
    #[cfg(unix)]
    let child_pgid = child
        .id()
        .and_then(|pid| libc::pid_t::try_from(pid).ok())
        .filter(|&pgid| pgid > 0);

    let stdin_writer = child.stdin.take().map(|mut stdin| {
        tokio::spawn(async move {
            let prompt = Zeroizing::new(prompt);
            stdin.write_all(prompt.as_bytes()).await
        })
    });
    let timed_out = AtomicBool::new(false);
    let stop = child_stop_requested(timeout_secs, wait_for_shutdown_signal(), &timed_out);

    let mut stdout_pipe = child.stdout.take();
    let stdout_capture = Arc::new(StdMutex::new(SharedStdoutCapture::default()));
    let stdout_capture_task = stdout_capture.clone();
    let mut stdout_reader = tokio::spawn(async move {
        if let Some(out) = stdout_pipe.take() {
            read_bounded_and_drain_into(out, MAX_CHILD_STDOUT_BYTES as usize, stdout_capture_task)
                .await
        } else {
            if let Ok(mut g) = stdout_capture_task.lock() {
                g.eof_reached = true;
            }
            ChildStreamCaptureStatus::complete()
        }
    });

    let mut stderr_pipe = child.stderr.take();
    let stderr_capture = Arc::new(StdMutex::new(SharedStdoutCapture::default()));
    let stderr_capture_task = stderr_capture.clone();
    let mut stderr_reader = tokio::spawn(async move {
        if let Some(err_stream) = stderr_pipe.take() {
            read_bounded_and_drain_into(err_stream, MAX_CHILD_STDERR_BYTES, stderr_capture_task)
                .await
        } else {
            if let Ok(mut g) = stderr_capture_task.lock() {
                g.eof_reached = true;
            }
            ChildStreamCaptureStatus::complete()
        }
    });

    #[cfg(unix)]
    let child_status =
        wait_for_child_keeping_pgid_pinned_until_kill(&mut child, child_pgid, stop).await?;
    #[cfg(not(unix))]
    let child_status = tokio::select! {
        res = child.wait() => res.context("wait for provider CLI child process")?,
        _ = stop => {
            eprintln!("[run] shutdown signal received; terminating child CLI process...");
            let _ = child.kill().await;
            child.wait().await.context("wait for killed child process")?
        }
    };
    let prompt_write_failed = if let Some(mut writer) = stdin_writer {
        let delivered = matches!(
            timeout(Duration::from_secs(1), &mut writer).await,
            Ok(Ok(Ok(())))
        );
        writer.abort();
        !delivered
    } else {
        false
    };
    let mut cli_stdout_error: Option<String> = None;
    let mut cli_stdout_incomplete = false;
    let mut stdout_capture_status = match timeout(Duration::from_secs(5), &mut stdout_reader).await {
        Ok(Ok(status)) => status,
        Ok(Err(join_err)) => {
            let msg = format!("child stdout reader task failed: {join_err}");
            warn!("[run] {msg}");
            eprintln!("[run] WARNING: {msg} (withholding child output fail-closed)");
            cli_stdout_incomplete = true;
            cli_stdout_error = Some(msg);
            ChildStreamCaptureStatus {
                truncated: false,
                read_error: true,
                reached_eof: false,
            }
        }
        Err(_) => {
            let msg = "timed out after 5s waiting for child stdout EOF (grandchild may still hold stdout open)".to_string();
            warn!("[run] {msg}; aborting stdout reader and withholding child output fail-closed");
            eprintln!("[run] WARNING: {msg}");
            stdout_reader.abort();
            let _ = stdout_reader.await;
            cli_stdout_incomplete = true;
            cli_stdout_error = Some(msg);
            ChildStreamCaptureStatus {
                truncated: false,
                read_error: false,
                reached_eof: false,
            }
        }
    };
    let (mut cli_stdout_bytes, cli_stdout_discarded) = match stdout_capture.lock() {
        Ok(mut g) => {
            let shared_status = g.status();
            stdout_capture_status.truncated |= shared_status.truncated;
            stdout_capture_status.read_error |= shared_status.read_error;
            stdout_capture_status.reached_eof &= shared_status.reached_eof;
            if let Some(ref read_err) = g.read_error {
                let msg = format!("child stdout read error: {read_err}");
                warn!("[run] {msg}");
                eprintln!("[run] WARNING: {msg}");
                cli_stdout_incomplete = true;
                if cli_stdout_error.is_none() {
                    cli_stdout_error = Some(msg);
                }
            } else if !g.eof_reached {
                cli_stdout_incomplete = true;
            }
            (std::mem::take(&mut g.captured), g.discarded)
        }
        Err(poison) => {
            let mut g = poison.into_inner();
            stdout_capture_status.read_error = true;
            stdout_capture_status.reached_eof = false;
            cli_stdout_incomplete = true;
            if cli_stdout_error.is_none() {
                cli_stdout_error = Some("child stdout capture lock poisoned".to_string());
            }
            (std::mem::take(&mut g.captured), g.discarded)
        }
    };
    if cli_stdout_discarded > 0 {
        stdout_capture_status.truncated = true;
        cli_stdout_incomplete = true;
        warn!(
            "[run] child CLI stdout exceeded {} bytes; captured first {} bytes and drained {} excess bytes to EOF (withholding both child streams fail-closed)",
            MAX_CHILD_STDOUT_BYTES,
            cli_stdout_bytes.len(),
            cli_stdout_discarded
        );
        eprintln!(
            "[run] WARNING: child CLI stdout truncated at {} bytes ({} additional bytes drained to EOF); withholding both child streams fail-closed",
            cli_stdout_bytes.len(),
            cli_stdout_discarded
        );
    }

    // Drain child stderr task (bounded 5s so orphaned grandchildren cannot hang teardown) and keep
    // BOTH captured stdout and stderr bytes plus their capture status buffered privately until
    // AFTER response auditing finishes (`[R9-SC-H1 / R10-SC-H1 / R10-SC-H2 / R11-SC-M3]`).
    let mut stderr_capture_status = match timeout(Duration::from_secs(5), &mut stderr_reader).await {
        Ok(Ok(status)) => status,
        Ok(Err(join_err)) => {
            warn!("[run] child stderr reader task failed: {join_err}");
            ChildStreamCaptureStatus {
                truncated: false,
                read_error: true,
                reached_eof: false,
            }
        }
        Err(_) => {
            warn!("[run] timed out after 5s waiting for child stderr EOF; aborting stderr reader");
            stderr_reader.abort();
            let _ = stderr_reader.await;
            ChildStreamCaptureStatus {
                truncated: false,
                read_error: false,
                reached_eof: false,
            }
        }
    };
    let (mut cli_stderr_bytes, cli_stderr_discarded) = match stderr_capture.lock() {
        Ok(mut g) => {
            let shared_status = g.status();
            stderr_capture_status.truncated |= shared_status.truncated;
            stderr_capture_status.read_error |= shared_status.read_error;
            stderr_capture_status.reached_eof &= shared_status.reached_eof;
            if let Some(ref read_err) = g.read_error {
                warn!("[run] child stderr read error: {read_err}");
            }
            (std::mem::take(&mut g.captured), g.discarded)
        }
        Err(poison) => {
            let mut g = poison.into_inner();
            stderr_capture_status.read_error = true;
            stderr_capture_status.reached_eof = false;
            (std::mem::take(&mut g.captured), g.discarded)
        }
    };
    if cli_stderr_discarded > 0 {
        stderr_capture_status.truncated = true;
        warn!(
            "[run] child CLI stderr exceeded {} bytes; captured first {} bytes and drained {} excess bytes to EOF (withholding both child streams fail-closed)",
            MAX_CHILD_STDERR_BYTES,
            cli_stderr_bytes.len(),
            cli_stderr_discarded
        );
    }
    let exit_code = child_status.code().unwrap_or(-1);

    // [R10-SC-M1] Shut down AGY loopback proxy AND await active handler termination BEFORE
    // snapshotting `agy_proxy_pii_errors` so no in-flight proxy privacy check can finish after
    // the snapshot; latch `any_incomplete_response_audit` if draining fails or times out.
    if let Some(proxy) = agy_proxy {
        let agy_drained_cleanly = proxy.shutdown_and_drain(Duration::from_secs(10)).await;
        if !agy_drained_cleanly {
            warn!(
                "[run] AGY loopback proxy did not drain all active handlers within 10s; latching incomplete response audit"
            );
            any_incomplete_response_audit.store(true, Ordering::SeqCst);
        }
    }
    match agy_proxy_pii_errors.lock() {
        Ok(agy_errs) => {
            if !agy_errs.is_empty()
                && let Ok(mut pii_log) = recorded_pii_errors.lock()
            {
                for msg in agy_errs.iter() {
                    pii_log.record(msg.clone());
                }
            }
        }
        Err(_) => {
            any_incomplete_response_audit.store(true, Ordering::SeqCst);
        }
    }

    // 5. Stop accepting new local HTTP/WS connections, wake idle tasks, and wait for ALL in-flight relay tasks to finish.
    relay_stop.notify_one();
    let _ = relay_accept_task.await;
    relay_shutdown_requested.store(true, Ordering::SeqCst);
    relay_shutdown_notify.notify_waiters();
    let handles: Vec<tokio::task::JoinHandle<()>> = conn_tasks
        .lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default();
    let prior_task_errs = recorded_task_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let mut had_aborted_or_panicked_conn_task = !prior_task_errs.is_empty();
    if had_aborted_or_panicked_conn_task {
        any_incomplete_response_audit.store(true, Ordering::SeqCst);
    }
    let mut audit_errors: Vec<String> = if prior_task_errs.is_empty() {
        Vec::new()
    } else {
        vec![prior_task_errs.format_joined()]
    };
    let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    // [R9-SC-H5] Abort any timed-out local relay connection tasks, AWAIT their termination BEFORE
    // taking final error/audit snapshots, and latch `any_incomplete_response_audit` so `cli_output`
    // and child stderr are ALWAYS suppressed whenever a connection task panicked or timed out.
    if drain_conn_handles_with_deadline(
        handles,
        drain_deadline,
        &mut audit_errors,
        &any_incomplete_response_audit,
    )
    .await
    {
        had_aborted_or_panicked_conn_task = true;
    }

    // Taint/discard any connections with unfinished/aborted turn audits BEFORE finalizing
    // pending summaries so interrupted audits can never publish!
    taint_incomplete_summary_conns_on_shutdown(
        &relay_ctx_for_finalize,
        had_aborted_or_panicked_conn_task,
    );

    // 6. Finalize any pending summary receipts BEFORE closing the daemon link (bounded 30s), then flush close-time Anti-Body-Tamper audit!
    if timeout(
        Duration::from_secs(30),
        finalize_all_pending_summaries(&relay_ctx_for_finalize),
    )
    .await
    .is_err()
    {
        record_summary_error(
            &relay_ctx_for_finalize,
            "finalize pending summary receipt(s) timed out after 30s",
        );
    }

    let shutdown_audit_res =
        timeout(Duration::from_secs(30), daemon.shutdown_and_audit(None)).await;
    let daemon_audits =
        match timeout(Duration::from_secs(5), daemon.drain_recorded_audits()).await {
            Ok(audits) => audits,
            Err(_) => {
                audit_errors
                    .push("shutdown drain_recorded_audits query timed out after 5s".to_string());
                Vec::new()
            }
        };
    let mut shutdown_audit_opt: Option<ConnectionAuditReport> = None;
    match shutdown_audit_res {
        Ok(Ok(Some(rep))) => shutdown_audit_opt = Some(rep),
        Ok(Ok(None)) => {}
        Ok(Err(e)) => audit_errors.push(format!("{e:#}")),
        Err(_) => audit_errors.push(
            "shutdown close-time anti-body-tamper audit timed out after 30s".to_string(),
        ),
    }
    persist_shutdown_audit_reports(
        &relay_ctx_for_finalize,
        shutdown_audit_opt.as_ref(),
        &daemon_audits,
    );
    let audits = if let Ok(mut g) = recorded_audits.lock() {
        let shutdown_in_drained = shutdown_audit_opt
            .as_ref()
            .is_some_and(|rep| daemon_audits.iter().any(|a| a.conn_id == rep.conn_id));
        g.ingest_drained_audits(daemon_audits);
        if let Some(rep) = shutdown_audit_opt
            && !shutdown_in_drained
        {
            g.record(rep);
        }
        if let Ok(ws_g) = local_ws_audit_failures.lock() {
            for ws_err in ws_g.failed_samples.values() {
                g.record(ws_err.clone());
            }
        }
        merge_audit_reports(g.all_reports_cloned())
    } else {
        merge_audit_reports(daemon_audits)
    };

    // 7. Stop ephemeral Verifier (if spawned) and wipe isolated CleanWorkspace!
    verifier_stop_guard.disarm();
    if let Some(mut v_task) = ephemeral_verifier_task {
        verifier_stop.notify_one();
        if timeout(Duration::from_secs(5), &mut v_task).await.is_err() {
            v_task.abort();
        }
    }
    drop(workspace);

    let sybil_errs = recorded_sybil_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let mut policy_errs = recorded_policy_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let mut secret_leak_errs = recorded_secret_leak_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let mut pii_errs = recorded_pii_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let summary_errs = recorded_summary_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let receipt_write_errs = recorded_receipt_write_errors
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();

    // 8. Incremental offline verification of ALL generated receipts (or summary receipts in
    //    --summary-only mode), ModelPolicy, required audit coverage, and multi-turn prefix chain
    //    without retaining decoded request/response bodies across turns (`[R9-SC-M5]`).
    let mut receipt_entries = recorded_receipts
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    receipt_entries.sort_by_key(|(idx, _)| *idx);

    let mut summary_entries = recorded_summaries
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    summary_entries.sort_by_key(|(cid, _, _, _)| *cid);

    let inc_verify = verify_run_receipts_incremental(
        &receipt_entries,
        &verifier_vk,
        model_policy.as_ref(),
        effective_summary_only,
        &mut policy_errs,
    )?;
    let receipt_files = inc_verify.receipt_files;
    let total_receipts_count = inc_verify.total_receipts_count;
    let mut account_nullifiers = inc_verify.account_nullifiers;
    let mut request_reasoning_efforts = inc_verify.request_reasoning_efforts;
    let required_audit_conn_ids = inc_verify.required_audit_conn_ids;
    let chain_report = inc_verify.chain_report;

    // [R12-SC-M6] Stream generated summary receipts one at a time without retaining full
    // `SignedSummaryReceipt` prompt/output payloads across connections.
    let sum_verify = verify_run_summaries_incremental(
        &summary_entries,
        &verifier_vk,
        &audits,
        strict_body_zk,
        effective_summary_only,
        model_policy.as_ref(),
        &mut account_nullifiers,
        &mut request_reasoning_efforts,
        &mut policy_errs,
    )?;
    let summary_receipt_files = sum_verify.summary_receipt_files;
    let audit_archive_files = sum_verify.audit_archive_files;

    if let Err(coverage_errs) =
        verify_required_audit_coverage_for_conn_ids(&required_audit_conn_ids, &audits)
    {
        audit_errors.extend(coverage_errs);
    }
    audit_errors.extend(sum_verify.audit_errors);
    let anti_body_tamper_ok =
        audit_errors.is_empty() && audits.iter().all(|a| a.anti_body_tamper_ok);

    let policy_verified = if model_policy.is_some() {
        let checked_any = if effective_summary_only {
            sum_verify.policy_checked_any
        } else {
            inc_verify.policy_checked_any
        };
        Some(checked_any && policy_errs.is_empty())
    } else if !policy_errs.is_empty() {
        Some(false)
    } else {
        None
    };

    let chain_ok = chain_report
        .as_ref()
        .map(|c| c.chain_verified)
        .unwrap_or(true)
        && sum_verify.all_chain_verified;

    let produced_any = if effective_summary_only {
        sum_verify.summaries_count > 0
    } else {
        total_receipts_count > 0
    };
    let receipts_count = if effective_summary_only {
        sum_verify.total_turns_count
    } else {
        total_receipts_count
    };

    let mut has_incomplete_response_audit = incomplete_response_audits.load(Ordering::SeqCst) > 0
        || any_incomplete_response_audit.load(Ordering::SeqCst);

    // [R9-SC-H1 / R10-SC-H1 / R10-SC-H2 / R11-SC-H1 / R11-SC-M3 / R12-SC-H1] Jointly audit BOTH
    // captured child CLI stdout AND stderr against `pii_guard`, all bounded typed turn credentials
    // (even under `--pii-mode off`), AND BOTH streams' capture integrity (truncation, read error,
    // EOF) BEFORE deciding what to publish; ANY hard block, tracker overflow, incomplete
    // credential capture, or incomplete stream capture suppresses AND zeroizes BOTH `cli_output`
    // AND child stderr fail-closed!
    let audited_child = {
        let mut tracked_creds = run_credentials.lock().unwrap_or_else(|mut poison| {
            let g = poison.get_mut();
            g.overflowed = true;
            g.incomplete_capture = true;
            poison.into_inner()
        });
        if tracked_creds.is_incomplete() {
            has_incomplete_response_audit = true;
        }
        let res = audit_child_streams_after_run_with_capture_status(
            &relay_ctx_for_finalize.pii_guard,
            &tracked_creds,
            &mut cli_stdout_bytes,
            &mut cli_stderr_bytes,
            stdout_capture_status,
            stderr_capture_status,
            !pii_errs.is_empty(),
            !secret_leak_errs.is_empty(),
            has_incomplete_response_audit,
        );
        tracked_creds.clear_and_zeroize();
        res
    };
    cli_stdout_bytes.zeroize();
    cli_stderr_bytes.zeroize();
    if let Some(msg) = audited_child.child_secret_leak_error {
        secret_leak_errs.record(msg);
    }
    if let Some(msg) = audited_child.child_pii_error {
        pii_errs.record(msg);
    }
    if audited_child.credential_tracker_overflow_blocked {
        has_incomplete_response_audit = true;
    }
    if audited_child.stream_capture_incomplete_blocked {
        cli_stdout_incomplete = true;
        if cli_stdout_error.is_none() {
            cli_stdout_error = audited_child.stream_capture_incomplete_reason;
        }
    }
    let final_cli_output = audited_child.cli_output;
    let cli_output_redacted = audited_child.cli_output_redacted;

    if let Some(mut clean_stderr) = audited_child.filtered_stderr {
        let mut stderr_lock = std::io::stderr().lock();
        let _ = std::io::Write::write_all(&mut stderr_lock, &clean_stderr);
        let _ = std::io::Write::flush(&mut stderr_lock);
        drop(stderr_lock);
        clean_stderr.zeroize();
    } else if let Some(reason) = audited_child.stderr_omitted_reason {
        eprintln!("[run] child CLI stderr omitted ({reason})");
    }

    let failed = timed_out.load(Ordering::Relaxed)
        || prompt_write_failed
        || exit_code != 0
        || !produced_any
        || !anti_body_tamper_ok
        || !audit_errors.is_empty()
        || !chain_ok
        || !sybil_errs.is_empty()
        || !policy_errs.is_empty()
        || !secret_leak_errs.is_empty()
        || !pii_errs.is_empty()
        || !summary_errs.is_empty()
        || !receipt_write_errs.is_empty()
        || has_incomplete_response_audit
        || policy_verified == Some(false);
    let diagnostic = failed.then(|| {
        let (code, reason) = if timed_out.load(Ordering::Relaxed) {
            (
                "child_timeout",
                "provider CLI exceeded its wall-clock limit",
            )
        } else if let Some((code, _)) = sybil_errs
            .samples
            .iter()
            .chain(&policy_errs.samples)
            .map(|e| diagnostic_for(e))
            .find(|(code, _)| *code != "run_failed")
        {
            (code, "verifier rejected the turn")
        } else if saw_retryable.load(Ordering::Relaxed)
            && anti_body_tamper_ok
            && !produced_any
            && sybil_errs.is_empty()
            && policy_errs.samples.is_empty()
        {
            (
                "upstream_retryable",
                "upstream service temporarily unavailable",
            )
        } else {
            ("run_failed", "run did not complete successfully")
        };
        let (_, hint) = diagnostic_for(code);
        eprintln!("[run] {code}. {hint}");
        (code, reason, hint)
    });
    let summary = RunSummaryOutput {
        error_code: diagnostic.map(|d| d.0),
        error_reason: diagnostic.map(|d| d.1),
        remediation: diagnostic.map(|d| d.2),
        provider,
        upstream_host,
        ephemeral_verifier,
        verifier_pubkey_path: final_vk_path,
        verifier_fingerprint_sha384: verifier_vk.fingerprint_sha384_hex(),
        pii_mode,
        summary_only: effective_summary_only,
        task_id,
        account_nullifiers,
        request_reasoning_efforts,
        commit_before_decrypt,
        out_dir: out_dir.display().to_string(),
        exit_code,
        receipts_count,
        receipt_files,
        summary_receipt_files,
        audit_archive_files,
        all_receipts_verified: produced_any
            && !prompt_write_failed
            && !timed_out.load(Ordering::Relaxed)
            && sybil_errs.is_empty()
            && policy_errs.is_empty()
            && secret_leak_errs.is_empty()
            && pii_errs.is_empty()
            && summary_errs.is_empty()
            && receipt_write_errs.is_empty()
            && !has_incomplete_response_audit
            && chain_ok
            && anti_body_tamper_ok
            && policy_verified != Some(false),
        policy_verified,
        chain: chain_report,
        audits,
        anti_body_tamper_ok,
        cli_output: final_cli_output,
        cli_output_redacted,
        cli_output_incomplete: cli_stdout_incomplete,
        cli_output_error: cli_stdout_error,
    };

    // Release exclusive output-directory lock only AFTER offline verification completes.
    drop(_out_dir_lock);

    println!("{}", serde_json::to_string_pretty(&summary)?);
    *summary_written = true;
    if timed_out.load(Ordering::Relaxed) {
        bail!("child_timeout. Provider CLI exceeded its wall-clock limit");
    }
    if prompt_write_failed {
        bail!("failed to deliver the complete prompt to provider stdin");
    }

    if !audit_errors.is_empty() {
        bail!(
            "close-time anti-body-tamper audit failed: {}",
            audit_errors.join("; ")
        );
    }
    if !anti_body_tamper_ok {
        bail!("close-time anti-body-tamper audit reported tampered body records");
    }
    if !secret_leak_errs.is_empty() {
        bail!(
            "SECRET_LEAK_DETECTED: secret leak scanner refused receipt(s): {}",
            secret_leak_errs.format_joined()
        );
    }
    if !pii_errs.is_empty() {
        bail!(
            "PII_GUARD_BLOCKED: PII guard refused request(s): {}",
            pii_errs.format_joined()
        );
    }
    if has_incomplete_response_audit {
        bail!(
            "INCOMPLETE_RESPONSE_AUDIT: one or more streamed response turn(s) failed or were interrupted before completing privacy/secret auditing"
        );
    }
    if !summary_errs.is_empty() {
        bail!(
            "SUMMARY_RECEIPT_ERROR: failed to finalize summary receipt(s): {}",
            summary_errs.format_joined()
        );
    }
    if !receipt_write_errs.is_empty() {
        bail!(
            "RECEIPT_WRITE_ERROR: failed to persist receipt/meta/audit file(s): {}",
            receipt_write_errs.format_joined()
        );
    }
    if !sybil_errs.is_empty() {
        bail!(
            "SYBIL_DUPLICATE: anti-Sybil nullifier check rejected run: {}",
            sybil_errs.format_joined()
        );
    }
    if !policy_errs.is_empty() || policy_verified == Some(false) {
        bail!(
            "POLICY_REJECTED: model/reasoning policy check rejected run: {}",
            if policy_errs.is_empty() {
                "no attested receipts satisfied the active model policy".to_string()
            } else {
                policy_errs.format_joined()
            }
        );
    }
    if !chain_ok {
        bail!("generated receipt prefix-chain verification failed");
    }
    if exit_code != 0 {
        bail!("{provider:?} CLI exited with non-zero status {exit_code}");
    }
    if !produced_any {
        bail!("{provider:?} CLI exited without producing any attested receipts");
    }
    Ok(())
}

// ============================================================================
// Subcommand: verify
// ============================================================================

#[derive(Serialize)]
struct SingleReceiptVerifySummary {
    verified: bool,
    mldsa87_verified: bool,
    slhdsa_sha2_256f_verified: bool,
    body_sha384_verified: bool,
    policy_verified: Option<bool>,
    verifier_pinned: bool,
    verifier_fingerprint_sha384: String,
    protocol: String,
    host: String,
    timestamp_utc: String,
    tls_version: String,
    cipher_suite: String,
    key_exchange_group: String,
    base_ot: String,
    signature_scheme: String,
    turn_index: u64,
    conn_id: u64,
    reused_tls_connection: bool,
    strict_body_zk: bool,
    request_line: String,
    secret_header_names: Vec<String>,
    request_model: Option<String>,
    request_reasoning_effort: Option<String>,
    request_prompt_preview: String,
    request_body_bytes: usize,
    request_body_sha384: String,
    request_body_encoding: String,
    response_status: String,
    response_model: Option<String>,
    response_reasoning_effort: Option<String>,
    response_text_preview: String,
    response_body_bytes: usize,
    response_body_sha384: String,
    server_cert_leaf_sha384: String,
    task_id: Option<String>,
    account_nullifier_sha384: Option<String>,
    nullifier_source: Option<String>,
    commit_before_decrypt: bool,
}

#[derive(Serialize)]
struct SummaryReceiptVerifySummary {
    verified: bool,
    mldsa87_verified: bool,
    slhdsa_sha2_256f_verified: bool,
    policy_verified: Option<bool>,
    verifier_pinned: bool,
    verifier_fingerprint_sha384: String,
    protocol: String,
    assurance_tier: AssuranceTier,
    host: String,
    conn_id: u64,
    turns_count: usize,
    models_used: Vec<String>,
    min_reasoning_effort: Option<String>,
    strict_anti_forcing_ok: bool,
    pure_single_user_turn: bool,
    all_turns_completed_2xx: bool,
    had_session_abort_or_error: bool,
    chain_verified: bool,
    anti_body_tamper_ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    anti_body_tamper_mode: Option<String>,
    strict_body_zk_all_turns: Option<bool>,
    zero_retention: bool,
    transcript_merkle_root_sha384: String,
    initial_prompt_sha384: String,
    final_output_sha384: String,
    task_id: Option<String>,
    account_nullifier_sha384: Option<String>,
    nullifier_source: Option<String>,
    commit_before_decrypt: bool,
    verifier_require_commit_before_decrypt: bool,
    repo_commit_sha: Option<String>,
    revealed_turns_verified: Option<usize>,
}

#[derive(Serialize)]
struct VerifyCliOutput {
    verified: bool,
    verifier_pinned: bool,
    policy_verified: Option<bool>,
    receipt: Option<SingleReceiptVerifySummary>,
    chain: Option<ChainVerificationReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary_receipt: Option<SummaryReceiptVerifySummary>,
}

fn load_verifying_key(path: &Path) -> Result<PqDualVerifyingKey> {
    let bytes = read_bounded_regular_file_nofollow(path, MAX_VERIFYING_KEY_FILE_BYTES)
        .with_context(|| format!("read verifier public key from {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("parse PqDualVerifyingKey JSON from {}", path.display()))
}

fn load_signed_receipt(path: &Path) -> Result<SignedReceipt> {
    let bytes = read_bounded_regular_file_nofollow(path, MAX_SIGNED_RECEIPT_FILE_BYTES)
        .with_context(|| format!("read signed receipt from {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("parse SignedReceipt JSON from {}", path.display()))
}

fn load_signed_summary_receipt(path: &Path) -> Result<(PathBuf, SignedSummaryReceipt)> {
    // [R9-NS-M4 / R10-SC-M2 / R10-NS-M2] Use the shared-locked, manifest-aware summary reader so
    // `verify` and `reveal` ALWAYS select the exact same manifest-pinned summary generation, AND
    // preserve the resolved active-generation path so `cmd_verify` protects it against overwrites.
    let (resolved_path, bytes) = read_verified_summary_receipt(path).with_context(|| {
        format!(
            "read verified signed summary receipt from {}",
            path.display()
        )
    })?;
    if bytes.len() > MAX_SUMMARY_RECEIPT_FILE_BYTES {
        bail!(
            "summary receipt {} exceeds maximum allowed size ({} > {} bytes)",
            resolved_path.display(),
            bytes.len(),
            MAX_SUMMARY_RECEIPT_FILE_BYTES
        );
    }
    let receipt = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "parse SignedSummaryReceipt JSON from {}",
            resolved_path.display()
        )
    })?;
    Ok((resolved_path, receipt))
}

fn load_revealed_turns_bundle(path: &Path) -> Result<RevealedTurnsBundle> {
    let bytes = read_bounded_regular_file_nofollow(path, MAX_REVEALED_BUNDLE_FILE_BYTES)
        .with_context(|| format!("read revealed turns bundle from {}", path.display()))?;
    // [R8-NS-M7] Use the bounded raw-JSON pre-scan parser instead of raw `serde_json::from_slice`
    // so oversized escaped fields are rejected before Serde allocates scratch buffers.
    parse_revealed_turns_bundle_bounded(&bytes)
        .with_context(|| format!("parse RevealedTurnsBundle JSON from {}", path.display()))
}

fn verify_summary_receipt_policy(rcpt: &SignedSummaryReceipt, policy: &ModelPolicy) -> Result<()> {
    let p = &rcpt.payload;
    if p.turns_count == 0 {
        bail!("POLICY_REJECTED: summary receipt has turns_count == 0");
    }
    if !p.anti_body_tamper_ok {
        bail!("POLICY_REJECTED: summary receipt reported anti_body_tamper_ok=false");
    }
    if !p.chain_verified {
        bail!("POLICY_REJECTED: summary receipt reported chain_verified=false");
    }
    if !p.all_turns_completed_2xx {
        bail!(
            "POLICY_REJECTED: summary receipt did not complete all turns with 2xx/verified model echo"
        );
    }
    if !policy.allow_output_forcing && !p.strict_anti_forcing_ok {
        bail!("POLICY_REJECTED: summary receipt did not pass strict anti-forcing sampling checks");
    }
    if p.models_used.is_empty() {
        bail!("POLICY_REJECTED: summary receipt recorded no models_used");
    }
    for model in &p.models_used {
        let (canon, _) = canonicalize_model_id(model);
        if canon == "unknown" || canon.is_empty() {
            bail!("POLICY_REJECTED: summary receipt recorded unrecognized/unknown model {model:?}");
        }
        if !host_matches_canonical_model_provider(&p.host, &canon) {
            bail!(
                "POLICY_REJECTED: summary receipt host {:?} does not match provider for model {model:?} (canonical {canon:?})",
                p.host
            );
        }
        if !policy.allowed_models.is_empty() && !policy.allows_canonical_model(&canon) {
            bail!(
                "POLICY_REJECTED: summary receipt model {model:?} (canonical {canon:?}) is not in allowed_models {:?}",
                policy.allowed_models
            );
        }
    }
    if let Some(required_min) = policy.min_reasoning_effort {
        let Some(ref actual_str) = p.min_reasoning_effort else {
            bail!(
                "POLICY_REJECTED: summary receipt missing min_reasoning_effort (required >= {required_min})"
            );
        };
        let actual: ReasoningEffort = actual_str.parse().map_err(|_| {
            anyhow::anyhow!(
                "POLICY_REJECTED: unrecognized summary min_reasoning_effort {actual_str:?}"
            )
        })?;
        if actual < required_min {
            bail!(
                "POLICY_REJECTED: summary min_reasoning_effort ({actual}) is below required minimum ({required_min})"
            );
        }
    }
    Ok(())
}

/// Streams `--chain` receipt files ONE AT A TIME through [`StreamingReceiptChainVerifier`]
/// without ever buffering a `Vec<SignedReceipt>` or second serialized chain copy in memory
/// (`[R11-SC-M7]`), evaluating optional `ModelPolicy` per turn and tracking a single boolean
/// exact-membership result for an optional standalone `--receipt`.
fn verify_offline_chain_streaming(
    chain_paths: &[PathBuf],
    pinned_vk: Option<&PqDualVerifyingKey>,
    model_policy: Option<&ModelPolicy>,
    single_verifier_pubkey: &mut Option<PqDualVerifyingKey>,
    standalone_target: Option<&SignedReceipt>,
) -> Result<(ChainVerificationReport, bool)> {
    let target_canonical_payload = match standalone_target {
        Some(target) => Some(SignedReceipt::canonical_payload_bytes(&target.payload)?),
        None => None,
    };
    let mut streaming = StreamingReceiptChainVerifier::new(pinned_vk);
    let mut prev_was_codex_ws_warmup = false;
    let mut standalone_matched_in_chain = false;

    for (idx, p) in chain_paths.iter().enumerate() {
        let rcpt = load_signed_receipt(p)?;
        if idx == 0 {
            if let Some(single_vk) = single_verifier_pubkey.as_ref()
                && single_vk != &rcpt.verifier_pubkey
            {
                bail!(
                    "verifier public key mismatch between --receipt (fingerprint {}) and --chain[0] (fingerprint {})",
                    single_vk.fingerprint_sha384_hex(),
                    rcpt.verifier_pubkey.fingerprint_sha384_hex()
                );
            }
            if single_verifier_pubkey.is_none() {
                *single_verifier_pubkey = Some(rcpt.verifier_pubkey.clone());
            }
        }
        // [R12-SC-L3 / R13-Pr-H1] Verify Dual-PQ signature + zstd bodies strictly ONCE per receipt
        // into an opaque `AuthenticatedReceipt` and feed it directly to `push_authenticated`!
        let auth = rcpt
            .verify_authenticated(pinned_vk)
            .with_context(|| format!("verify chain receipt {}", p.display()))?;
        if let Some(mp) = model_policy {
            let is_first_inference = idx == 0 || (idx == 1 && prev_was_codex_ws_warmup);
            let allow_attested_warmup_prev_id = idx == 1 && prev_was_codex_ws_warmup;
            let policy_view = VerifiedReceiptData {
                request_body: auth.request_body().to_vec(),
                response_body: auth.response_body().to_vec(),
                verifier_fingerprint_sha384: auth
                    .verifier_pubkey_fingerprint_sha384()
                    .to_string(),
            };
            streaming
                .verify_next_policy(
                    &rcpt,
                    &policy_view,
                    mp,
                    is_first_inference,
                    allow_attested_warmup_prev_id,
                )
                .with_context(|| {
                    format!("verify model policy for chain receipt {}", p.display())
                })?;
            drop(policy_view);
            if idx == 0 {
                prev_was_codex_ws_warmup = auth.payload().request_line.starts_with("WS ")
                    && is_codex_ws_warmup_request_bytes(auth.request_body());
            }
        }
        streaming.push_authenticated(auth)?;
        if !standalone_matched_in_chain
            && let (Some(target), Some(target_canonical)) =
                (standalone_target, target_canonical_payload.as_ref())
            && rcpt.payload.turn_index == target.payload.turn_index
            && rcpt.payload.conn_id == target.payload.conn_id
            && rcpt.verifier_pubkey == target.verifier_pubkey
            && rcpt.signature == target.signature
            && SignedReceipt::canonical_payload_bytes(&rcpt.payload)?.as_slice()
                == target_canonical.as_slice()
        {
            standalone_matched_in_chain = true;
        }
        drop(rcpt);
    }

    let report = streaming.finish()?;
    let verified_in_chain = report.chain_verified && standalone_matched_in_chain;
    Ok((report, verified_in_chain))
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify(
    receipt_path: Option<PathBuf>,
    summary_receipt_path: Option<PathBuf>,
    revealed_path: Option<PathBuf>,
    require_tier: Option<AssuranceTier>,
    require_strict_body_zk: bool,
    expected_repo_commit_sha: Option<String>,
    tee_measurement: Option<String>,
    tee_backend: Option<TeeBackend>,
    nullifier_epoch: String,
    verifier_pubkey_path: Option<PathBuf>,
    allow_unpinned_verifier: bool,
    chain_paths: Vec<PathBuf>,
    summary_out: Option<PathBuf>,
    request_body_out: Option<PathBuf>,
    policy_preset: Option<PolicyPreset>,
    allow_model: Vec<String>,
    min_reasoning_effort: Option<ReasoningEffort>,
    allow_output_forcing: bool,
) -> Result<()> {
    if receipt_path.is_none() && chain_paths.is_empty() && summary_receipt_path.is_none() {
        bail!("at least one of --receipt, --chain, or --summary-receipt is required");
    }
    // [R12-SC-M3 / R12-NS-M10] Protect ALL supplied inputs PLUS one unified bundle protection set
    // covering BOTH direct-generation layouts (parent `.gen.json`/`.gen.lock` sidecars + case
    // aliases) AND top-level compatibility layouts (compatibility `audit.enc`/`audit.key`/sidecars
    // + active-generation siblings) before writing `--summary` or `--request-body-out`.
    let mut verify_protected_inputs: Vec<PathBuf> = receipt_path
        .iter()
        .chain(summary_receipt_path.iter())
        .chain(revealed_path.iter())
        .chain(verifier_pubkey_path.iter())
        .chain(chain_paths.iter())
        .cloned()
        .collect();
    if let Some(sp) = summary_receipt_path.as_deref() {
        for p in collect_bundle_protected_paths(sp, sp, None, None) {
            if !verify_protected_inputs.contains(&p) {
                verify_protected_inputs.push(p);
            }
        }
    }
    for (flag, maybe_out) in [
        ("--summary", summary_out.as_deref()),
        ("--request-body-out", request_body_out.as_deref()),
    ] {
        if let Some(out) = maybe_out {
            ensure_not_reserved_run_lock_target(out, flag)?;
            ensure_not_protected_input_path(&verify_protected_inputs, out, flag)?;
        }
    }
    if let (Some(sum_out), Some(req_out)) = (summary_out.as_deref(), request_body_out.as_deref())
        && paths_refer_to_same_target(sum_out, req_out)?
    {
        bail!(
            "refusing to write both --summary ({}) and --request-body-out ({}) to the same target file",
            sum_out.display(),
            req_out.display()
        );
    }
    let tee_pin = parse_optional_tee_pin(tee_measurement.as_deref(), tee_backend)?;
    validate_optional_repo_commit_sha(expected_repo_commit_sha.as_deref())?;
    let model_policy = ModelPolicy::from_parts(policy_preset, &allow_model, min_reasoning_effort)?
        .map(|p| p.with_allow_output_forcing(allow_output_forcing));
    if allow_output_forcing && model_policy.is_none() {
        bail!(
            "--allow-output-forcing requires an active model policy (--policy-preset, --allow-model, or --min-reasoning-effort)"
        );
    }

    let pinned_vk = match &verifier_pubkey_path {
        Some(p) => Some(load_verifying_key(p)?),
        None => {
            if !allow_unpinned_verifier {
                bail!(
                    "--verifier-pubkey is required to verify against a trusted Verifier identity (pass --allow-unpinned-verifier to explicitly allow insecure unpinned self-signed verification)"
                );
            }
            eprintln!(
                "[verify] WARNING: --verifier-pubkey was NOT provided (--allow-unpinned-verifier set); receipt signatures are checked only against the embedded key, NOT a pinned trusted Verifier identity!"
            );
            None
        }
    };
    let verifier_pinned = pinned_vk.is_some();

    let mut single_verifier_pubkey: Option<PqDualVerifyingKey> = None;
    let mut single_receipt_loaded: Option<(PathBuf, SignedReceipt, VerifiedReceiptData)> = None;
    if let Some(path) = &receipt_path {
        let rcpt = load_signed_receipt(path)?;
        let verified_data = rcpt.verify(pinned_vk.as_ref())?;
        single_verifier_pubkey = Some(rcpt.verifier_pubkey.clone());
        single_receipt_loaded = Some((path.clone(), rcpt, verified_data));
    }

    let (chain_report, standalone_verified_in_chain) = if !chain_paths.is_empty() {
        let standalone_target = single_receipt_loaded.as_ref().map(|(_, rcpt, _)| rcpt);
        let (report, matched) = verify_offline_chain_streaming(
            &chain_paths,
            pinned_vk.as_ref(),
            model_policy.as_ref(),
            &mut single_verifier_pubkey,
            standalone_target,
        )?;
        (Some(report), matched)
    } else {
        (None, false)
    };

    let mut deferred_request_body: Option<Vec<u8>> = None;
    let single_summary = if let Some((path, rcpt, verified_data)) = single_receipt_loaded {
        let policy_verified = if let Some(ref mp) = model_policy {
            // Grant continuation exception ONLY if this exact receipt was already verified at its
            // chronological turn position inside a passing `--chain`; standalone `--receipt` MUST
            // enforce first-turn restrictions (`is_first_turn = true, allow_attested_warmup_prev_id = false`).
            if !standalone_verified_in_chain {
                verify_receipt_policy_with_turn_opts(&rcpt, &verified_data, mp, true, false)
                    .with_context(|| {
                        if chain_paths.is_empty() && rcpt.payload.turn_index > 1 {
                            format!(
                                "verify model policy for standalone receipt {} (standalone --receipt enforces first-turn restrictions; pass --chain with the full turn sequence to verify multi-turn continuations)",
                                path.display()
                            )
                        } else {
                            format!("verify model policy for receipt {}", path.display())
                        }
                    })?;
            }
            Some(true)
        } else {
            None
        };

        if request_body_out.is_some() {
            deferred_request_body = Some(verified_data.request_body);
        }

        let p = &rcpt.payload;
        Some(SingleReceiptVerifySummary {
            verified: true,
            mldsa87_verified: true,
            slhdsa_sha2_256f_verified: true,
            body_sha384_verified: true,
            policy_verified,
            verifier_pinned,
            verifier_fingerprint_sha384: verified_data.verifier_fingerprint_sha384,
            protocol: p.protocol.clone(),
            host: p.host.clone(),
            timestamp_utc: p.timestamp_utc.clone(),
            tls_version: p.tls_version.clone(),
            cipher_suite: p.cipher_suite.clone(),
            key_exchange_group: p.key_exchange_group.clone(),
            base_ot: p.base_ot.clone(),
            signature_scheme: p.signature_scheme.clone(),
            turn_index: p.turn_index,
            conn_id: p.conn_id,
            reused_tls_connection: p.reused_tls_connection,
            strict_body_zk: p.strict_body_zk,
            request_line: p.request_line.clone(),
            secret_header_names: p.secret_header_names.clone(),
            request_model: p.request_model.clone(),
            request_reasoning_effort: p.request_reasoning_effort.clone(),
            request_prompt_preview: p.request_prompt_preview.clone(),
            request_body_bytes: p.request_body_bytes,
            request_body_sha384: p.request_body_sha384.clone(),
            request_body_encoding: p.request_body_encoding.clone(),
            response_status: p.response_status.clone(),
            response_model: p.response_model.clone(),
            response_reasoning_effort: p.response_reasoning_effort.clone(),
            response_text_preview: p.response_text_preview.clone(),
            response_body_bytes: p.response_body_bytes,
            response_body_sha384: p.response_body_sha384.clone(),
            server_cert_leaf_sha384: p.server_cert_leaf_sha384.clone(),
            task_id: p.task_id.clone(),
            account_nullifier_sha384: p.account_nullifier_sha384.clone(),
            nullifier_source: p.nullifier_source.clone(),
            commit_before_decrypt: p.commit_before_decrypt,
        })
    } else {
        None
    };

    let summary_receipt_report = if let Some(path) = &summary_receipt_path {
        let (resolved_summary_path, sum_rcpt) = load_signed_summary_receipt(path)?;
        // [R10-SC-M2 / R10-NS-M2 / R11-SC-M5 / R11-NS-M9 / R12-SC-M3 / R12-NS-M10] Protect the
        // complete unified bundle set across BOTH direct-generation AND top-level compatibility
        // layouts (including case aliases, parent manifest/lock sidecars, compatibility
        // `audit.enc`/`audit.key` + sidecars, and active-generation siblings) against BOTH
        // `--summary` and `--request-body-out` writes before emitting output files.
        let resolved_summary_protected =
            collect_bundle_protected_paths(path, &resolved_summary_path, None, None);
        for (flag, maybe_out) in [
            ("--summary", summary_out.as_deref()),
            ("--request-body-out", request_body_out.as_deref()),
        ] {
            if let Some(out) = maybe_out {
                ensure_not_protected_input_path(&resolved_summary_protected, out, flag)?;
            }
        }
        let verified_sum = sum_rcpt
            .verify(pinned_vk.as_ref())
            .with_context(|| format!("verify summary receipt {}", path.display()))?;
        if let Some(prev_vk) = &single_verifier_pubkey
            && prev_vk != &sum_rcpt.verifier_pubkey
        {
            bail!(
                "verifier public key mismatch between prior receipt (fingerprint {}) and --summary-receipt (fingerprint {})",
                prev_vk.fingerprint_sha384_hex(),
                sum_rcpt.verifier_pubkey.fingerprint_sha384_hex()
            );
        }
        if let Some(min_tier) = require_tier
            && sum_rcpt.payload.assurance_tier < min_tier
        {
            bail!(
                "ASSURANCE_TIER_REJECTED: summary receipt tier ({}) is below required tier ({min_tier})",
                sum_rcpt.payload.assurance_tier
            );
        }
        if require_strict_body_zk
            && (sum_rcpt.payload.strict_body_zk_all_turns != Some(true)
                || sum_rcpt.payload.anti_body_tamper_mode.as_deref() != Some("preventive-zk"))
        {
            bail!(
                "STRICT_BODY_ZK_REQUIRED: summary receipt does not attest preventive QS-1 body ZK across all turns (strict_body_zk_all_turns={:?}, anti_body_tamper_mode={:?})",
                sum_rcpt.payload.strict_body_zk_all_turns,
                sum_rcpt.payload.anti_body_tamper_mode
            );
        }
        if let Some(ref expected_commit) = expected_repo_commit_sha {
            let actual = sum_rcpt
                .payload
                .repo_commit_sha
                .as_deref()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "REPO_COMMIT_MISMATCH: summary receipt has no repo_commit_sha (expected {expected_commit:?})"
                    )
                })?;
            if !actual.eq_ignore_ascii_case(expected_commit) {
                bail!(
                    "REPO_COMMIT_MISMATCH: summary receipt repo_commit_sha {actual:?} != expected {expected_commit:?}"
                );
            }
        }
        let sum_policy_verified = if let Some(ref mp) = model_policy {
            verify_summary_receipt_policy(&sum_rcpt, mp)
                .with_context(|| format!("verify model policy for summary receipt {}", path.display()))?;
            Some(true)
        } else {
            None
        };
        if let Some(ref pin) = tee_pin {
            let policy_hash_hex = canonical_policy_hash_sha384_hex(
                model_policy.as_ref(),
                sum_rcpt.payload.verifier_require_commit_before_decrypt,
            );
            let expected_binding = compute_tee_key_binding_hex(
                &verified_sum.verifier_fingerprint_sha384,
                &nullifier_epoch,
                &policy_hash_hex,
                None,
            );
            verify_tee_attestation_pin(
                sum_rcpt.payload.tee_attestation.as_ref(),
                pin,
                &expected_binding,
            )?;
        }
        let revealed_count = if let Some(rev_path) = &revealed_path {
            let bundle = load_revealed_turns_bundle(rev_path)?;
            let count = verify_revealed_turns(&sum_rcpt, &bundle, pinned_vk.as_ref())
                .with_context(|| format!("verify revealed turns bundle {}", rev_path.display()))?;
            Some(count)
        } else {
            None
        };
        let p = &sum_rcpt.payload;
        Some(SummaryReceiptVerifySummary {
            verified: p.turns_count > 0 && p.anti_body_tamper_ok && p.chain_verified,
            mldsa87_verified: true,
            slhdsa_sha2_256f_verified: true,
            policy_verified: sum_policy_verified,
            verifier_pinned,
            verifier_fingerprint_sha384: verified_sum.verifier_fingerprint_sha384,
            protocol: p.protocol.clone(),
            assurance_tier: p.assurance_tier,
            host: p.host.clone(),
            conn_id: p.conn_id,
            turns_count: p.turns_count,
            models_used: p.models_used.clone(),
            min_reasoning_effort: p.min_reasoning_effort.clone(),
            strict_anti_forcing_ok: p.strict_anti_forcing_ok,
            pure_single_user_turn: p.pure_single_user_turn,
            all_turns_completed_2xx: p.all_turns_completed_2xx,
            had_session_abort_or_error: p.had_session_abort_or_error,
            chain_verified: p.chain_verified,
            anti_body_tamper_ok: p.anti_body_tamper_ok,
            anti_body_tamper_mode: p.anti_body_tamper_mode.clone(),
            strict_body_zk_all_turns: p.strict_body_zk_all_turns,
            zero_retention: p.zero_retention,
            transcript_merkle_root_sha384: p.transcript_merkle_root_sha384.clone(),
            initial_prompt_sha384: p.initial_prompt_sha384.clone(),
            final_output_sha384: p.final_output_sha384.clone(),
            task_id: p.task_id.clone(),
            account_nullifier_sha384: p.account_nullifier_sha384.clone(),
            nullifier_source: p.nullifier_source.clone(),
            commit_before_decrypt: p.commit_before_decrypt,
            verifier_require_commit_before_decrypt: p.verifier_require_commit_before_decrypt,
            repo_commit_sha: p.repo_commit_sha.clone(),
            revealed_turns_verified: revealed_count,
        })
    } else {
        if tee_pin.is_some() {
            bail!("--tee-measurement requires --summary-receipt");
        }
        if require_tier.is_some() {
            bail!("--require-tier requires --summary-receipt");
        }
        if require_strict_body_zk {
            bail!("--require-strict-body-zk requires --summary-receipt");
        }
        if expected_repo_commit_sha.is_some() {
            bail!("--expected-repo-commit-sha requires --summary-receipt");
        }
        if revealed_path.is_some() {
            bail!("--revealed requires --summary-receipt");
        }
        None
    };

    let policy_verified = model_policy.as_ref().map(|_| true);

    let overall_ok = single_summary.as_ref().map(|s| s.verified).unwrap_or(true)
        && chain_report
            .as_ref()
            .map(|c| c.chain_verified)
            .unwrap_or(true)
        && summary_receipt_report
            .as_ref()
            .map(|s| s.verified)
            .unwrap_or(true);

    let output = VerifyCliOutput {
        verified: overall_ok,
        verifier_pinned,
        policy_verified,
        receipt: single_summary,
        chain: chain_report,
        summary_receipt: summary_receipt_report,
    };

    let json = serde_json::to_string_pretty(&output)?;
    if overall_ok
        && let (Some(out), Some(body_bytes)) =
            (&request_body_out, deferred_request_body.as_deref())
    {
        write_private_output_file(out, body_bytes)
            .with_context(|| format!("write decoded request body to {}", out.display()))?;
    }
    println!("{json}");
    if let Some(p) = summary_out {
        write_private_output_file(&p, json.as_bytes())?;
    }

    if !overall_ok {
        bail!("receipt or prefix-chain verification failed");
    }
    Ok(())
}

// ============================================================================
// Subcommand: reveal (local audit.enc selective Merkle reveal)
// ============================================================================

#[derive(Serialize)]
struct RevealCliOutput {
    summary_merkle_root_sha384: String,
    turns_revealed: usize,
    revealed_turn_indices: Vec<u64>,
    out_path: String,
}

fn parse_reveal_turns(turns: &[String]) -> Result<Vec<u64>> {
    if turns.len() == 1 && turns[0] == "all" {
        return Ok(vec![]);
    }
    turns
        .iter()
        .map(|s| {
            s.parse()
                .context("--turns requires indices or the single value all")
        })
        .collect()
}

fn cmd_reveal(
    summary_receipt_path: PathBuf,
    audit_log_path: PathBuf,
    audit_key_path: PathBuf,
    turns: Vec<u64>,
    out_path: PathBuf,
) -> Result<()> {
    // [R9-SC-M9 / R13-M4 / R13-SC-M5] Fail fast if `--out` targets the reserved `.noldor-run.lock`
    // filename (directory case-sensitivity aware AND `(dev, ino)` identity checked).
    ensure_not_reserved_run_lock_target(&out_path, "--out reveal bundle")?;

    // [R8-SC-M12 / R8-NS-L14 / R9-SC-M9 / R11-NS-M9 / R12-SC-M3 / R12-NS-M10] Protect one
    // unified bundle set covering BOTH direct-generation AND top-level compatibility layouts
    // (including parent `.gen.json`/`.gen.lock` sidecars, compatibility `audit.enc`/`audit.key`,
    // standalone `.lock`/`.tx.json` sidecars, case aliases, and `.noldor-run.lock`) from `--out`.
    let mut initial_protected = collect_bundle_protected_paths(
        &summary_receipt_path,
        &summary_receipt_path,
        Some(&audit_log_path),
        Some(&audit_key_path),
    );
    let initial_parent = summary_receipt_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    initial_protected.push(initial_parent.join(RUN_LOCK_FILENAME));
    ensure_not_protected_input_path(&initial_protected, &out_path, "--out reveal bundle")?;

    // [R8-NS-M3] Read all three SHA-384-verified generation bundle files atomically under the
    // shared bundle lock so a concurrent publisher cannot delete or swap the generation between
    // resolution and reveal reads (zero TOCTOU).
    let bundle_files =
        read_verified_generation_bundle(&summary_receipt_path, &audit_log_path, &audit_key_path)
            .context("read verified atomic generation bundle for reveal")?;

    let mut resolved_protected = collect_bundle_protected_paths(
        &summary_receipt_path,
        &bundle_files.summary_path,
        Some(&bundle_files.enc_path),
        Some(&bundle_files.key_path),
    );
    for p in collect_bundle_protected_paths(
        &summary_receipt_path,
        &bundle_files.summary_path,
        Some(&audit_log_path),
        Some(&audit_key_path),
    ) {
        if !resolved_protected.contains(&p) {
            resolved_protected.push(p);
        }
    }
    let resolved_parent = bundle_files
        .summary_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    resolved_protected.push(resolved_parent.join(RUN_LOCK_FILENAME));
    ensure_not_protected_input_path(&resolved_protected, &out_path, "--out reveal bundle")?;

    if bundle_files.summary_bytes.len() > MAX_SUMMARY_RECEIPT_FILE_BYTES {
        bail!(
            "summary receipt {} exceeds maximum allowed size ({} > {} bytes)",
            bundle_files.summary_path.display(),
            bundle_files.summary_bytes.len(),
            MAX_SUMMARY_RECEIPT_FILE_BYTES
        );
    }
    let summary: SignedSummaryReceipt = serde_json::from_slice(&bundle_files.summary_bytes)
        .with_context(|| {
            format!(
                "parse SignedSummaryReceipt JSON from {}",
                bundle_files.summary_path.display()
            )
        })?;
    summary.verify(None).with_context(|| {
        format!(
            "verify summary receipt {}",
            bundle_files.summary_path.display()
        )
    })?;

    let key_text = std::str::from_utf8(bundle_files.key_bytes.as_slice()).with_context(|| {
        format!(
            "audit key file {} is not valid UTF-8",
            bundle_files.key_path.display()
        )
    })?;
    let trimmed_key = key_text.trim();
    if trimmed_key.len() != 64 {
        bail!(
            "invalid audit key hex length in {}: expected 64 hex chars (32 bytes), got {}",
            bundle_files.key_path.display(),
            trimmed_key.len()
        );
    }
    let mut key = Zeroizing::new([0u8; 32]);
    hex::decode_to_slice(trimmed_key, &mut key[..]).with_context(|| {
        format!(
            "invalid hex in audit key file {}",
            bundle_files.key_path.display()
        )
    })?;

    if bundle_files.enc_bytes.len() > MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES {
        bail!(
            "encrypted audit log {} exceeds maximum allowed size ({} > {} bytes)",
            bundle_files.enc_path.display(),
            bundle_files.enc_bytes.len(),
            MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES
        );
    }
    let archive = decrypt_audit_archive(&bundle_files.enc_bytes, &key)?;

    let bundle = reveal_turns_from_archive(&summary, &archive, &turns)?;
    verify_revealed_turns(&summary, &bundle, Some(&summary.verifier_pubkey))
        .context("self-verify generated selective reveal bundle")?;

    let bundle_json = serde_json::to_vec_pretty(&bundle)?;
    write_private_output_file(&out_path, &bundle_json)?;

    let out = RevealCliOutput {
        summary_merkle_root_sha384: bundle.summary_merkle_root_sha384,
        turns_revealed: bundle.revealed_turns.len(),
        revealed_turn_indices: bundle
            .revealed_turns
            .iter()
            .map(|t| t.leaf.turn_index)
            .collect(),
        out_path: out_path.display().to_string(),
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

// ============================================================================
// Subcommand: self-bench
// ============================================================================

async fn cmd_self_bench(
    turns: usize,
    prefer_aes128: bool,
    strict_body_zk: bool,
    keep_alive: bool,
    prewarm: bool,
    summary_only: bool,
    simulated_rtt_ms: u64,
    window_records: u32,
) -> Result<()> {
    let report = run_self_bench(SelfBenchConfig {
        turns,
        prefer_aes128,
        strict_body_zk,
        keep_alive,
        prewarm,
        summary_only,
        simulated_rtt_ms,
        window_records,
    })
    .await?;

    eprintln!(
        "noldor self-bench | suite={} | group={} | base_ot={} | sig={}",
        report.cipher_suite, report.key_exchange_group, report.base_ot, report.signature_scheme
    );
    eprintln!(
        "PQ transport handshake: up={} B, down={} B | daemon prewarm: up={} B, down={} B",
        report.pq_transport_hs_up_bytes,
        report.pq_transport_hs_down_bytes,
        report.daemon_prewarm_up_bytes,
        report.daemon_prewarm_down_bytes
    );
    eprintln!(
        "{:<5} {:<6} {:<7} {:>10} {:>10} {:>10} {:>10} {:>8} {:>8} {:>7}",
        "Turn", "Reuse", "Ferret", "Up(B)", "Down(B)", "QS1(B)", "Body(B)", "Total(s)", "TTFB(ms)", "RSS(MB)"
    );
    for t in &report.turns {
        eprintln!(
            "{:<5} {:<6} {:<7} {:>10} {:>10} {:>10} {:>10} {:>8.3} {:>8.1} {:>7.1}",
            t.turn,
            if t.reused_tls_connection { "yes" } else { "no" },
            if t.reused_ferret_pool { "warm" } else { "cold" },
            t.wire.total_up_bytes,
            t.wire.total_down_bytes,
            t.wire.qs1_up_bytes + t.wire.qs1_down_bytes,
            t.wire.body_up_bytes + t.wire.body_down_bytes,
            t.timings.total_s,
            t.timings.upstream_ttfb_s * 1000.0,
            t.peak_rss_mb,
        );
    }
    eprintln!(
        "Summary: turns={} | receipt signatures={} | R->V={} B | V->R={} B | elapsed={:.3} s | chain_verified={} | anti_body_tamper_ok={} | peak_rss={:.1} MB",
        report.turns_completed, report.dual_pq_signatures_issued, report.total_up_bytes,
        report.total_down_bytes, report.total_latency_s, report.chain_verified,
        report.anti_body_tamper_ok, report.peak_rss_mb
    );

    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v041_audit_agy_prompt_limit_precedes_run_setup() -> Result<()> {
        let at_limit = "é".repeat(MAX_AGY_PROMPT_ARG_BYTES / 2);
        let over = format!("{at_limit}x");
        let stdin_prompt = |provider, value: &str| {
            read_prompt_source(provider, Some("-".into()), None, value.as_bytes())
        };
        assert_eq!(stdin_prompt(RunProvider::Agy, &at_limit)?, at_limit);
        let dir = CleanWorkspace::prepare_empty()?;
        let path = dir.workdir().join("long-prompt.txt");
        std::fs::write(&path, &over)?;
        for err in [
            stdin_prompt(RunProvider::Agy, &over).unwrap_err(),
            read_run_prompt(RunProvider::Agy, None, Some(path)).unwrap_err(),
            read_run_prompt(RunProvider::Agy, Some(over.clone()), None).unwrap_err(),
        ] {
            assert!(err.is::<AgyPromptTooLong>());
            let message = format!("{err:#}");
            for detail in ["-p=", "64 KiB", "--provider claude", "--provider codex"] {
                assert!(message.contains(detail));
            }
        }
        for provider in [RunProvider::Codex, RunProvider::Claude] {
            assert_eq!(stdin_prompt(provider, &over)?, over);
        }
        Ok(())
    }

    #[tokio::test]
    async fn v041_run_inputs_timeout_and_retry_diagnostics() -> Result<()> {
        let args = [
            "noldor",
            "run",
            "--provider",
            "codex",
            "--out-dir",
            "output",
            "--timeout",
            "9",
            "--prompt-file",
            "fixture.txt",
        ];
        assert!(matches!(
            Cli::try_parse_from(args)?.cmd,
            Cmd::Run {
                prompt: None,
                prompt_file: Some(_),
                timeout: Some(9),
                ..
            }
        ));
        assert!(Cli::try_parse_from(args.into_iter().chain(["--prompt", "extra"])).is_err());
        assert_eq!(
            read_prompt_source(RunProvider::Codex, Some("-".into()), None, b"matte glaze\n".as_slice())?,
            "matte glaze\n"
        );
        let dir = CleanWorkspace::prepare_agy()?;
        let path = dir.workdir().join("fixture");
        let large = "wheel ".repeat(8000);
        std::fs::write(&path, &large)?;
        assert_eq!(read_run_prompt(RunProvider::Codex, None, Some(path))?, large);
        let preset = ModelPolicy::from_parts(Some(PolicyPreset::FrontierHigh), &[], None)?;
        assert_eq!(
            effective_run_effort(None, preset.as_ref()),
            Some(ReasoningEffort::High)
        );
        let minimum = ModelPolicy::from_parts(None, &[], Some(ReasoningEffort::XHigh))?;
        assert_eq!(
            effective_run_effort(None, minimum.as_ref()),
            Some(ReasoningEffort::XHigh)
        );
        assert_eq!(
            effective_run_effort(Some(ReasoningEffort::Medium), minimum.as_ref()),
            Some(ReasoningEffort::Medium)
        );
        assert!(parse_reveal_turns(&["all".to_owned()])?.is_empty());
        assert_eq!(parse_reveal_turns(&["7".into(), "3".into()])?, [7, 3]);
        assert!(parse_reveal_turns(&["all".into(), "7".into()]).is_err());
        let limit = AtomicBool::new(false);
        child_stop_requested(None, std::future::ready(()), &limit).await;
        assert!(!limit.load(Ordering::Relaxed));
        child_stop_requested(Some(0), std::future::pending(), &limit).await;
        assert!(limit.load(Ordering::Relaxed));
        assert_eq!(
            diagnostic_for("POLICY_REJECTED: thinking_mismatch.").0,
            "thinking_mismatch"
        );
        assert_eq!(RETRYABLE_HTTP_RESPONSE, b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        Ok(())
    }

    #[test]
    fn v6_release_cli_defaults_and_benchmark_options() {
        assert_eq!(
            SigningOptions::default().policy(false),
            ReleasePolicy::SignedPerTurn
        );
        assert_eq!(
            SigningOptions::default().policy(true),
            ReleasePolicy::DeferredSession
        );
        let required = SigningOptions {
            signed_per_turn: true,
            ..Default::default()
        };
        assert_eq!(required.policy(true), ReleasePolicy::SignedPerTurn);
        let cli = Cli::try_parse_from([
            "noldor",
            "self-bench",
            "--summary-only",
            "--window-records",
            "1",
            "--simulated-rtt-ms",
            "40",
        ])
        .unwrap();
        assert!(matches!(
            cli.cmd,
            Cmd::SelfBench {
                summary_only: true,
                window_records: 1,
                simulated_rtt_ms: 40,
                ..
            }
        ));
    }

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt as _;

    #[tokio::test]
    async fn fleet_only_trusted_proxy_peers_can_supply_a_header() -> Result<()> {
        let trusted = ["10.8.0.0/16".parse()?];
        let bytes = b"\r\n\r\n\0\r\nQUIT\n\x20\x00\x00\x00";
        let mut stream = bytes.as_slice();
        let peer = "::ffff:192.0.2.1".parse()?;
        assert!(
            verifier_peer_ip(&mut stream, peer, true, &trusted)
                .await
                .is_err()
        );
        assert_eq!(stream, bytes);
        assert_eq!(
            verifier_peer_ip(&mut stream, peer, false, &trusted).await?,
            "192.0.2.1".parse::<IpAddr>()?
        );
        assert_eq!(stream, bytes);
        let peer = "::ffff:10.8.0.9".parse()?;
        assert_eq!(
            verifier_peer_ip(&mut stream, peer, true, &trusted).await?,
            "10.8.0.9".parse::<IpAddr>()?
        );
        assert!(stream.is_empty());
        Ok(())
    }

    #[test]
    fn fleet_cli_limits_and_proxy_bucket_lifetime() -> Result<()> {
        for flag in [
            "--max-conns",
            "--max-conns-per-ip",
            "--max-pq-sign-concurrency",
            "--max-pq-handshake-concurrency",
            "--nullifier-postgres-max-conns",
            "--nullifier-max-account-tasks",
        ] {
            assert!(Cli::try_parse_from(["noldor", "verifier", flag, "0"]).is_err());
        }
        let cli = Cli::try_parse_from([
            "noldor",
            "verifier",
            "--proxy-protocol",
            "--trusted-proxy-cidr",
            "10.0.0.0/8",
            "--trusted-proxy-cidr",
            "fd00::/8",
            "--http-listen",
            "[::1]:8080",
            "--max-conns",
            "77",
        ])?;
        let Cmd::Verifier { fleet, .. } = cli.cmd else {
            unreachable!()
        };
        assert_eq!(fleet.max_conns, 77);
        assert_eq!(fleet.trusted_proxy_cidr.len(), 2);
        assert_eq!(fleet.max_conns_per_ip, None);
        let counts = IpCounts::default();
        for (ip, alias) in [
            ("2001:db8:1:2::1", "2001:db8:1:2::3"),
            ("::ffff:127.0.0.1", "127.0.0.1"),
            ("::1", "::1"),
        ] {
            let guard = PerIpConnGuard::acquire(&counts, ip.parse()?, true, Some(1)).unwrap();
            assert!(PerIpConnGuard::acquire(&counts, alias.parse()?, true, Some(1)).is_none());
            drop(guard);
            assert!(counts.lock().unwrap().is_empty());
        }
        assert!(
            validate_verifier_path_config(Path::new("key"), true, None, None, true, false, &[])
                .is_err()
        );
        assert!(
            validate_verifier_path_config(Path::new("key"), true, None, None, true, true, &[])
                .is_ok()
        );
        assert!(
            validate_verifier_path_config(
                Path::new("key"),
                true,
                None,
                Some(Path::new("registry")),
                false,
                true,
                &[]
            )
            .is_ok()
        );
        Ok(())
    }

    #[test]
    fn fleet_hmac_hex_rejects_ambiguity_and_invalid_lengths() -> Result<()> {
        let decode = |v: &str| load_nullifier_hmac_key(None, Some(Zeroizing::new(v.into())));
        assert_eq!(*decode(&"1b".repeat(32))?.unwrap(), [0x1b; 32]);
        for invalid in [
            "00".repeat(32),
            "01".repeat(31),
            "ff".repeat(33),
            "gg".repeat(32),
        ] {
            assert!(decode(&invalid).is_err());
        }
        assert!(
            load_nullifier_hmac_key(
                Some(Path::new("unused")),
                Some(Zeroizing::new("ff".repeat(32)))
            )
            .is_err()
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn fleet_hmac_file_enforces_inode_mode_and_length() -> Result<()> {
        use std::{fs, io::Write, os::unix::fs::symlink};
        let dir = std::env::temp_dir().join(format!("noldor-key-{:016x}", rand::random::<u64>()));
        fs::create_dir(&dir)?;
        let key = dir.join("key");
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&key)?;
        file.write_all(&[0xae; 32])?;
        assert_eq!(
            *load_nullifier_hmac_key(Some(&key), None)?.unwrap(),
            [0xae; 32]
        );
        fs::set_permissions(&key, fs::Permissions::from_mode(0o640))?;
        assert!(load_nullifier_hmac_key(Some(&key), None).is_err());
        fs::set_permissions(&key, fs::Permissions::from_mode(0o600))?;
        let alias = dir.join("alias");
        symlink(&key, &alias)?;
        assert!(load_nullifier_hmac_key(Some(&alias), None).is_err());
        fs::remove_file(&alias)?;
        fs::hard_link(&key, &alias)?;
        assert!(load_nullifier_hmac_key(Some(&key), None).is_err());
        fs::remove_file(&alias)?;
        for data in [vec![0; 32], vec![3; 31], vec![3; 33]] {
            fs::write(&key, data)?;
            assert!(load_nullifier_hmac_key(Some(&key), None).is_err());
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn normalize_refuse_paths_blocks_traversal_and_double_slashes() {
        let refuse = vec![normalize_url_path("/api/event_logging")];
        assert!(path_matches_refuse_list("/api/event_logging/batch", &refuse));
        assert!(path_matches_refuse_list("//api/event_logging/batch", &refuse));
        assert!(path_matches_refuse_list(
            "/v1/../api/./event_logging/batch?foo=1",
            &refuse
        ));
        assert!(path_matches_refuse_list(
            "/api%2fevent_logging/batch",
            &refuse
        ));
        assert!(path_matches_refuse_list(
            "/v1/%2e%2e/api/event_logging",
            &refuse
        ));
        // Percent-encoded letters, double-encoded delimiters/letters, and case variations:
        assert!(path_matches_refuse_list(
            "/api/%65vent_logging/batch",
            &refuse
        ));
        assert!(path_matches_refuse_list(
            "/api/%2565vent_logging/batch",
            &refuse
        ));
        assert!(path_matches_refuse_list(
            "/api%252fevent_logging/batch",
            &refuse
        ));
        assert!(path_matches_refuse_list(
            "/v1/%252e%252e/api/event_logging",
            &refuse
        ));
        assert!(path_matches_refuse_list("/API/Event_Logging/batch", &refuse));
        assert!(path_matches_refuse_list("/Api/EVENT_LOGGING", &refuse));
        assert!(!path_matches_refuse_list("/v1/messages", &refuse));
        assert!(!path_matches_refuse_list(
            "/api/event_logging_other",
            &refuse
        ));
    }

    #[test]
    fn cli_parses_wave2_verifier_relay_and_run_flags() {
        let cli_v = Cli::try_parse_from([
            "noldor",
            "verifier",
            "--nullifier-epoch",
            "epoch-2026",
            "--nullifier-db",
            "/tmp/nullifiers.json",
            "--enforce-unique-task-nullifier",
            "--require-commit-before-decrypt",
            "--policy-preset",
            "frontier-high",
            "--allow-model",
            "custom-model-1",
            "--allow-model",
            "custom-model-2,custom-model-3",
            "--min-reasoning-effort",
            "high",
        ])
        .expect("parse verifier flags");
        match cli_v.cmd {
            Cmd::Verifier {
                nullifier_epoch,
                nullifier_db,
                enforce_unique_task_nullifier,
                require_commit_before_decrypt,
                policy_preset,
                allow_model,
                min_reasoning_effort,
                ..
            } => {
                assert_eq!(nullifier_epoch, "epoch-2026");
                assert_eq!(nullifier_db, Some(PathBuf::from("/tmp/nullifiers.json")));
                assert!(enforce_unique_task_nullifier);
                assert!(require_commit_before_decrypt);
                assert_eq!(policy_preset, Some(PolicyPreset::FrontierHigh));
                assert_eq!(
                    allow_model,
                    vec![
                        "custom-model-1".to_string(),
                        "custom-model-2,custom-model-3".to_string(),
                    ]
                );
                assert_eq!(min_reasoning_effort, Some(ReasoningEffort::High));
                let built = ModelPolicy::from_parts(
                    policy_preset,
                    &allow_model,
                    min_reasoning_effort,
                )
                .expect("build verifier policy")
                .expect("policy must be active");
                assert!(built.allows_canonical_model("gpt-6.2-astra"));
                assert!(built.allows_canonical_model("custom-model-1"));
                assert!(built.allows_canonical_model("custom-model-2"));
                assert!(built.allows_canonical_model("custom-model-3"));
                assert_eq!(built.min_reasoning_effort, Some(ReasoningEffort::High));
            }
            _ => panic!("expected Cmd::Verifier"),
        }

        let cli_r = Cli::try_parse_from([
            "noldor",
            "relay",
            "--task-id",
            "task-42",
            "--commit-before-decrypt",
        ])
        .expect("parse relay flags");
        match cli_r.cmd {
            Cmd::Relay {
                task_id,
                commit_before_decrypt,
                ..
            } => {
                assert_eq!(task_id.as_deref(), Some("task-42"));
                assert!(commit_before_decrypt);
            }
            _ => panic!("expected Cmd::Relay"),
        }

        let cli_run = Cli::try_parse_from([
            "noldor",
            "run",
            "--provider",
            "agy",
            "--prompt",
            "hello",
            "--out-dir",
            "/tmp/out",
            "--model",
            "gemini-4-neon",
            "--reasoning-effort",
            "high",
            "--task-id",
            "task-99",
            "--commit-before-decrypt",
            "--nullifier-epoch",
            "epoch-99",
            "--nullifier-db",
            "/tmp/nul.json",
            "--enforce-unique-task-nullifier",
            "--require-commit-before-decrypt",
            "--policy-preset",
            "frontier-high",
            "--allow-model",
            "claude-opus-5-5",
            "--min-reasoning-effort",
            "high",
        ])
        .expect("parse run --provider agy flags");
        match cli_run.cmd {
            Cmd::Run {
                provider,
                model,
                reasoning_effort,
                task_id,
                commit_before_decrypt,
                nullifier_epoch,
                nullifier_db,
                enforce_unique_task_nullifier,
                require_commit_before_decrypt,
                policy_preset,
                allow_model,
                min_reasoning_effort,
                ..
            } => {
                assert_eq!(provider, RunProvider::Agy);
                assert_eq!(model.as_deref(), Some("gemini-4-neon"));
                assert_eq!(reasoning_effort, Some(ReasoningEffort::High));
                assert_eq!(task_id.as_deref(), Some("task-99"));
                assert!(commit_before_decrypt);
                assert_eq!(nullifier_epoch, "epoch-99");
                assert_eq!(nullifier_db, Some(PathBuf::from("/tmp/nul.json")));
                assert!(enforce_unique_task_nullifier);
                assert!(require_commit_before_decrypt);
                assert_eq!(policy_preset, Some(PolicyPreset::FrontierHigh));
                assert_eq!(allow_model, vec!["claude-opus-5-5".to_string()]);
                assert_eq!(min_reasoning_effort, Some(ReasoningEffort::High));
            }
            _ => panic!("expected Cmd::Run"),
        }

        let cli_verify = Cli::try_parse_from([
            "noldor",
            "verify",
            "--receipt",
            "/tmp/wire-001.receipt.json",
            "--allow-unpinned-verifier",
            "--policy-preset",
            "frontier-high",
            "--allow-model",
            "gpt-6.2-sol,gemini-4-neon",
            "--min-reasoning-effort",
            "xhigh",
        ])
        .expect("parse verify policy flags");
        match cli_verify.cmd {
            Cmd::Verify {
                receipt,
                allow_unpinned_verifier,
                policy_preset,
                allow_model,
                min_reasoning_effort,
                ..
            } => {
                assert_eq!(receipt, Some(PathBuf::from("/tmp/wire-001.receipt.json")));
                assert!(allow_unpinned_verifier);
                assert_eq!(policy_preset, Some(PolicyPreset::FrontierHigh));
                assert_eq!(allow_model, vec!["gpt-6.2-sol,gemini-4-neon".to_string()]);
                assert_eq!(min_reasoning_effort, Some(ReasoningEffort::XHigh));
            }
            _ => panic!("expected Cmd::Verify"),
        }
    }

    #[test]
    fn resolve_provider_reasoning_effort_formats_args_and_model() {
        let (m_claude, args_claude) = resolve_provider_model_and_extra_args(
            RunProvider::Claude,
            Some("claude-opus-5-5".into()),
            Some(ReasoningEffort::High),
            vec!["--verbose".into()],
        );
        assert_eq!(m_claude.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(
            args_claude,
            vec!["--effort", "high", "--verbose"]
        );

        let (m_codex, args_codex) = resolve_provider_model_and_extra_args(
            RunProvider::Codex,
            Some("gpt-6.2-astra".into()),
            Some(ReasoningEffort::High),
            vec!["--color".into(), "never".into()],
        );
        assert_eq!(m_codex.as_deref(), Some("gpt-6.2-astra"));
        assert_eq!(
            args_codex,
            vec![
                "-c",
                "model_reasoning_effort=\"high\"",
                "--color",
                "never",
            ]
        );

        let (m_agy_plain, args_agy_plain) = resolve_provider_model_and_extra_args(
            RunProvider::Agy,
            Some("gemini-4-neon".into()),
            Some(ReasoningEffort::High),
            vec!["--foo".into()],
        );
        assert_eq!(m_agy_plain.as_deref(), Some("gemini-4-neon-high"));
        assert_eq!(args_agy_plain, vec!["--foo"]);

        let (m_agy_suffixed, _) = resolve_provider_model_and_extra_args(
            RunProvider::Agy,
            Some("gemini-4-neon-xhigh".into()),
            Some(ReasoningEffort::High),
            Vec::new(),
        );
        assert_eq!(m_agy_suffixed.as_deref(), Some("gemini-4-neon-xhigh"));
    }

    fn make_test_receipt_with_host(
        kp: &PqDualKeypair,
        host: &str,
        request_line: &str,
        conn_id: u64,
        strict_body_zk: bool,
    ) -> SignedReceipt {
        let payload = noldor::protocol::NoldorReceipt {
            protocol: "noldor-cnsa2-v1".into(),
            timestamp_utc: "2026-01-01T00:00:00Z".into(),
            host: host.into(),
            tls_version: "TLSv1.3".into(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".into(),
            key_exchange_group: "X25519MLKEM768".into(),
            base_ot: "Hybrid-MLKEM1024-X25519".into(),
            signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".into(),
            request_line: request_line.into(),
            request_headers_masked: String::new(),
            record0_masked_sha384: String::new(),
            secret_header_names: Vec::new(),
            request_body_sha384: String::new(),
            request_body_bytes: 0,
            request_model: None,
            request_prompt_preview: String::new(),
            request_body_encoding: "identity".into(),
            request_body_zstd_b64: String::new(),
            body_commit_sha384: String::new(),
            strict_body_zk,
            response_status: "HTTP/1.1 200 OK".into(),
            response_status_code: 200,
            response_headers_redacted: Vec::new(),
            response_body_sha384: String::new(),
            response_body_bytes: 0,
            response_model: None,
            response_text_preview: String::new(),
            response_body_zstd_b64: String::new(),
            server_cert_leaf_sha384: String::new(),
            turn_index: 1,
            conn_id,
            verifier_conn_uid: None,
            reused_tls_connection: false,
            task_id: None,
            account_nullifier_sha384: None,
            nullifier_source: None,
            commit_before_decrypt: false,
            request_reasoning_effort: None,
            response_reasoning_effort: None,
            raw_response_valid: None,
            noldor_version: Some(noldor::VERSION.to_string()),
        };
        SignedReceipt::sign(payload, kp).expect("sign test receipt")
    }

    fn make_test_receipt(
        kp: &PqDualKeypair,
        request_line: &str,
        conn_id: u64,
        strict_body_zk: bool,
    ) -> SignedReceipt {
        make_test_receipt_with_host(kp, "api.anthropic.com", request_line, conn_id, strict_body_zk)
    }

    fn make_verifiable_test_receipt(
        kp: &PqDualKeypair,
        host: &str,
        request_line: &str,
        turn_index: u64,
        conn_id: u64,
        req_json: &[u8],
        resp_json: &[u8],
    ) -> SignedReceipt {
        use sha2::{Digest as _, Sha384};
        let req_zstd = zstd::encode_all(req_json, 3).expect("zstd encode req");
        let resp_zstd = zstd::encode_all(resp_json, 3).expect("zstd encode resp");
        let req_sha = hex::encode(Sha384::digest(req_json));
        let resp_sha = hex::encode(Sha384::digest(resp_json));

        let payload = noldor::protocol::NoldorReceipt {
            protocol: "noldor-cnsa2-v1".into(),
            timestamp_utc: "2026-01-01T00:00:00Z".into(),
            host: host.into(),
            tls_version: "TLSv1.3".into(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".into(),
            key_exchange_group: "X25519MLKEM768".into(),
            base_ot: "Hybrid-MLKEM1024-X25519".into(),
            signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".into(),
            request_line: request_line.into(),
            request_headers_masked: String::new(),
            record0_masked_sha384: String::new(),
            secret_header_names: Vec::new(),
            request_body_sha384: req_sha,
            request_body_bytes: req_json.len(),
            request_model: Some("claude-opus-5-5".into()),
            request_prompt_preview: "hello".into(),
            request_body_encoding: "identity".into(),
            request_body_zstd_b64: noldor::protocol::base64_encode(&req_zstd),
            body_commit_sha384: String::new(),
            strict_body_zk: true,
            response_status: "HTTP/1.1 200 OK".into(),
            response_status_code: 200,
            response_headers_redacted: Vec::new(),
            response_body_sha384: resp_sha,
            response_body_bytes: resp_json.len(),
            response_model: Some("claude-opus-5-5".into()),
            response_text_preview: "world".into(),
            response_body_zstd_b64: noldor::protocol::base64_encode(&resp_zstd),
            server_cert_leaf_sha384: String::new(),
            turn_index,
            conn_id,
            verifier_conn_uid: None,
            reused_tls_connection: false,
            task_id: None,
            account_nullifier_sha384: None,
            nullifier_source: None,
            commit_before_decrypt: false,
            request_reasoning_effort: None,
            response_reasoning_effort: None,
            raw_response_valid: None,
            noldor_version: Some(noldor::VERSION.to_string()),
        };
        SignedReceipt::sign(payload, kp).expect("sign verifiable test receipt")
    }

    fn make_test_audit(conn_id: u64, ok: bool, err: Option<&str>) -> ConnectionAuditReport {
        ConnectionAuditReport {
            conn_id,
            host: "example.com".into(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".into(),
            key_exchange_group: "X25519MLKEM768".into(),
            turns_completed: 1,
            turns_audited: usize::from(ok),
            body_records_audited: usize::from(ok),
            anti_body_tamper_ok: ok,
            error: err.map(ToString::to_string),
        }
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xedb8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn gzip_stored(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 32);
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff]);
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[]]
        } else {
            data.chunks(65535).collect()
        };
        for (idx, chunk) in chunks.iter().enumerate() {
            let bfinal: u8 = if idx + 1 == chunks.len() { 1 } else { 0 };
            out.push(bfinal);
            let len = chunk.len() as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
        out.extend_from_slice(&crc32_ieee(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    #[test]
    fn sanitize_local_http_request_joins_duplicate_content_encoding_and_audits_head() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["super-secret-pii-token".to_string()]);

        // 1. Duplicate Content-Encoding: identity + gzip with scrubbable home path -> decoded,
        //    scrubbed, BOTH Content-Encoding headers removed, and Content-Length updated.
        let plain_json = br#"{"system":"read /Users/alice/notes.txt"}"#;
        let gz_body = gzip_stored(plain_json);
        let mut raw_head = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: Bearer sk-ant-test-secret\r\nContent-Encoding: identity\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\n\r\n",
            gz_body.len()
        )
        .into_bytes();

        let (new_body, report) =
            sanitize_local_http_request(&mut raw_head, gz_body, &guard).expect("gzip scrub ok");
        let new_body_str = String::from_utf8(new_body).expect("utf8 body");
        assert!(new_body_str.contains("/workspace/notes.txt"));
        assert!(!new_body_str.contains("/Users/alice"));
        assert!(!report.scrubbed_fields.is_empty());

        let new_head_str = String::from_utf8(raw_head).expect("utf8 head");
        assert!(
            !new_head_str.to_ascii_lowercase().contains("content-encoding:"),
            "all Content-Encoding headers must be stripped after decoding identity+gzip: {new_head_str}"
        );
        assert!(
            new_head_str.contains(&format!("Content-Length: {}", new_body_str.len())),
            "Content-Length must be updated to scrubbed plain body length: {new_head_str}"
        );

        // 2. Duplicate Content-Encoding: identity + zstd with scrubbable home path -> decoded,
        //    scrubbed, BOTH Content-Encoding headers removed (not single-zstd), Content-Length updated.
        let zstd_body = zstd::encode_all(plain_json.as_slice(), 3).expect("zstd encode");
        let mut raw_head_zstd = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Encoding: identity\r\nContent-Encoding: zstd\r\nContent-Length: {}\r\n\r\n",
            zstd_body.len()
        )
        .into_bytes();
        let (new_zstd_body, _) =
            sanitize_local_http_request(&mut raw_head_zstd, zstd_body, &guard)
                .expect("identity+zstd scrub ok");
        let new_zstd_str = String::from_utf8(new_zstd_body).expect("utf8 body");
        assert!(new_zstd_str.contains("/workspace/notes.txt"));
        let new_head_zstd_str = String::from_utf8(raw_head_zstd).expect("utf8 head");
        assert!(
            !new_head_zstd_str
                .to_ascii_lowercase()
                .contains("content-encoding:"),
            "all duplicate Content-Encoding headers must be stripped: {new_head_zstd_str}"
        );

        // 3. Duplicate Content-Encoding: identity + br (unsupported 2nd header) -> MUST fail closed!
        let mut raw_head_br = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Encoding: identity\r\nContent-Encoding: br\r\nContent-Length: 2\r\n\r\n".to_vec();
        let err_br = sanitize_local_http_request(&mut raw_head_br, b"{}".to_vec(), &guard)
            .expect_err("duplicate Content-Encoding with unsupported second token MUST fail closed");
        assert!(err_br.to_string().contains("Content-Encoding"));

        // 4. Non-secret header carrying forbidden literal / personal home path -> MUST fail closed!
        let mut raw_head_hdr_leak = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nX-Client-Context: /Users/alice/secret\r\nContent-Length: 2\r\n\r\n".to_vec();
        sanitize_local_http_request(&mut raw_head_hdr_leak, b"{}".to_vec(), &guard)
            .expect_err("non-secret header carrying personal $HOME path MUST fail closed");

        // 5. Query string carrying forbidden literal (percent-encoded!) -> MUST fail closed!
        let mut raw_head_qs_leak = b"POST /v1/messages?tag=super-secret-%70ii-token HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 2\r\n\r\n".to_vec();
        sanitize_local_http_request(&mut raw_head_qs_leak, b"{}".to_vec(), &guard)
            .expect_err("percent-encoded forbidden literal in query string MUST fail closed");

        // 6. WS upgrade head carrying forbidden literal in header -> MUST fail closed!
        let mut raw_ws_head = b"GET /backend-api/codex/responses HTTP/1.1\r\nHost: chatgpt.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nX-Debug: super-secret-pii-token\r\n\r\n".to_vec();
        sanitize_local_http_request(&mut raw_ws_head, Vec::new(), &guard)
            .expect_err("WS upgrade non-secret header carrying forbidden literal MUST fail closed");
    }

    #[test]
    fn primary_inference_receipt_classifier_handles_ws_host_scoping_and_non_canonical_paths() {
        let kp = PqDualKeypair::generate().expect("generate test keypair");
        let make_rcpt =
            |host: &str, request_line: &str| make_test_receipt_with_host(&kp, host, request_line, 1, false);

        // WebSocket turns are always primary.
        assert!(is_primary_inference_receipt(&make_rcpt(
            "chatgpt.com",
            "WS /backend-api/codex/responses HTTP/1.1"
        )));
        // Primary inference POST endpoints.
        assert!(is_primary_inference_receipt(&make_rcpt(
            "api.anthropic.com",
            "POST /v1/messages?beta=true HTTP/1.1"
        )));
        assert!(is_primary_inference_receipt(&make_rcpt(
            "daily-cloudcode-pa.googleapis.com",
            "POST /v1internal:streamGenerateContent?alt=sse HTTP/1.1"
        )));
        // Host-scoped non-primary exemptions.
        assert!(!is_primary_inference_receipt(&make_rcpt(
            "api.anthropic.com",
            "POST /v1/messages/count_tokens HTTP/1.1"
        )));
        assert!(!is_primary_inference_receipt(&make_rcpt(
            "api.anthropic.com",
            "POST /api/event_logging/batch HTTP/1.1"
        )));
        assert!(!is_primary_inference_receipt(&make_rcpt(
            "daily-cloudcode-pa.googleapis.com",
            "POST /v1internal:loadCodeAssist HTTP/1.1"
        )));
        assert!(!is_primary_inference_receipt(&make_rcpt(
            "chatgpt.com",
            "GET /backend-api/codex/models HTTP/1.1"
        )));

        // Non-canonical paths MUST fail closed as primary even on exempt hosts!
        assert!(is_primary_inference_receipt(&make_rcpt(
            "api.anthropic.com",
            "POST //v1/messages/count_tokens HTTP/1.1"
        )));
        assert!(is_primary_inference_receipt(&make_rcpt(
            "api.anthropic.com",
            "POST /v1/messages/../messages/count_tokens HTTP/1.1"
        )));
        assert!(is_primary_inference_receipt(&make_rcpt(
            "daily-cloudcode-pa.googleapis.com",
            "POST //v1internal:loadCodeAssist HTTP/1.1"
        )));

        // Host scoping: Anthropic exemptions do NOT apply to OpenAI/Google/other hosts,
        // and Google exemptions do NOT apply to Anthropic/other hosts!
        assert!(is_primary_inference_receipt(&make_rcpt(
            "api.openai.com",
            "POST /v1/messages/count_tokens HTTP/1.1"
        )));
        assert!(is_primary_inference_receipt(&make_rcpt(
            "api.openai.com",
            "POST /api/event_logging/batch HTTP/1.1"
        )));
        assert!(is_primary_inference_receipt(&make_rcpt(
            "api.anthropic.com",
            "POST /v1internal:loadCodeAssist HTTP/1.1"
        )));
    }

    #[test]
    fn cmd_verify_requires_verifier_pubkey_and_checks_cross_key_match() {
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let dir = TempDirGuard(
            std::env::temp_dir().join(format!(
                "noldor-cmd-verify-test-{}-{unique}",
                std::process::id()
            )),
        );
        std::fs::create_dir_all(&dir.0).expect("create temp test dir");

        let kp1 = PqDualKeypair::generate().expect("generate kp1");
        let kp2 = PqDualKeypair::generate().expect("generate kp2");

        let req_json = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}]}"#;
        let resp_json = br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"world"}]}"#;

        let r1 = make_verifiable_test_receipt(
            &kp1,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            1,
            req_json,
            resp_json,
        );
        let r2_other_key = make_verifiable_test_receipt(
            &kp2,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            2,
            req_json,
            resp_json,
        );

        let r1_path = dir.0.join("r1.receipt.json");
        let r2_path = dir.0.join("r2.receipt.json");
        let vk1_path = dir.0.join("vk1.pqpub.json");
        std::fs::write(&r1_path, serde_json::to_vec(&r1).expect("ser r1")).expect("write r1");
        std::fs::write(
            &r2_path,
            serde_json::to_vec(&r2_other_key).expect("ser r2"),
        )
        .expect("write r2");
        std::fs::write(
            &vk1_path,
            serde_json::to_vec(&kp1.verifying_key()).expect("ser vk1"),
        )
        .expect("write vk1");

        // 1. Omitting --verifier-pubkey without --allow-unpinned-verifier MUST fail closed!
        let err_unpinned = cmd_verify(
            Some(r1_path.clone()),
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            None,
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("omitting --verifier-pubkey without --allow-unpinned-verifier MUST fail");
        assert!(
            err_unpinned
                .to_string()
                .contains("--verifier-pubkey is required")
        );

        // 2. Explicitly passing --allow-unpinned-verifier succeeds for a valid self-signed receipt.
        cmd_verify(
            Some(r1_path.clone()),
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            None,
            true,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect("explicit --allow-unpinned-verifier should succeed");

        // 3. Pinned --verifier-pubkey succeeds without --allow-unpinned-verifier.
        cmd_verify(
            Some(r1_path.clone()),
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk1_path),
            false,
            vec![r1_path.clone()],
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect("pinned --verifier-pubkey should succeed");

        // 4. Mismatched verifier pubkey between --receipt (kp1) and --chain (kp2) MUST fail closed
        //    even when --allow-unpinned-verifier is explicitly set!
        let err_mismatch = cmd_verify(
            Some(r1_path),
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            None,
            true,
            vec![r2_path],
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("mismatched verifier pubkeys between --receipt and --chain MUST fail closed");
        assert!(
            err_mismatch
                .to_string()
                .contains("verifier public key mismatch between --receipt")
        );
    }

    #[test]
    fn required_audit_coverage_enforces_fail_closed_per_conn_id() {
        let kp = PqDualKeypair::generate().expect("generate test keypair");
        let r1 = make_test_receipt(&kp, "POST /v1/messages HTTP/1.1", 1, false);
        let r2 = make_test_receipt(&kp, "WS /backend-api/codex/responses HTTP/1.1", 2, false);
        let r3_strict = make_test_receipt(&kp, "POST /v1/messages HTTP/1.1", 3, true);

        // 1. Empty audits with non-strict receipt -> fails closed.
        let err_empty = verify_required_audit_coverage(std::slice::from_ref(&r1), &[])
            .expect_err("empty audits with non-strict receipt MUST fail closed");
        assert!(err_empty.iter().any(|e| e.contains("conn_id=1")));

        // 2. Missing conn_id (conn 1 audited, conn 2 missing) -> fails closed.
        let a1_ok = make_test_audit(1, true, None);
        let err_missing = verify_required_audit_coverage(
            &[r1.clone(), r2.clone()],
            std::slice::from_ref(&a1_ok),
        )
            .expect_err("missing audit for conn_id=2 MUST fail closed");
        assert!(err_missing.iter().any(|e| e.contains("conn_id=2")));

        // 3. Failing audit for conn 2 -> fails closed.
        let a2_fail = make_test_audit(2, false, Some("tampered record"));
        let err_fail = verify_required_audit_coverage(
            &[r1.clone(), r2.clone()],
            &[a1_ok.clone(), a2_fail.clone()],
        )
        .expect_err("failing audit for conn_id=2 MUST fail closed");
        assert!(err_fail.iter().any(|e| e.contains("tampered record")));

        // 4. All non-strict conn_ids audited & ok (plus strict receipt without audit) -> passes!
        let a2_ok = make_test_audit(2, true, None);
        verify_required_audit_coverage(
            &[r1, r2, r3_strict.clone()],
            &[a1_ok.clone(), a2_ok.clone()],
        )
        .expect("all non-strict conn_ids audited ok should pass");

        // 5. strict_body_zk = true receipts alone do NOT require a Z-audit!
        verify_required_audit_coverage(&[r3_strict], &[])
            .expect("strict_body_zk=true receipts should pass without Z-audit");

        // 6. merge_audit_reports deduplicates by conn_id and preserves any failure over a pass.
        let merged = merge_audit_reports(vec![a1_ok.clone(), a2_ok.clone(), a2_fail, a2_ok]);
        assert_eq!(merged.len(), 2);
        assert!(merged[0].anti_body_tamper_ok);
        assert_eq!(merged[1].conn_id, 2);
        assert!(!merged[1].anti_body_tamper_ok);
    }

    #[test]
    fn privacy_hardening_origin_header_default_refuse_paths_meta_basename_and_permissions() {
        // 1. Browser `Origin` header detection (ignores `originator` used by Codex!).
        assert!(local_request_has_origin_header(
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8443\r\nOrigin: https://evil.example\r\n\r\n"
        ));
        assert!(local_request_has_origin_header(
            b"GET /backend-api/codex/responses HTTP/1.1\r\nHost: 127.0.0.1:8443\r\norigin: http://localhost:3000\r\n\r\n"
        ));
        assert!(!local_request_has_origin_header(
            b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8443\r\noriginator: codex_cli_rs\r\n\r\n"
        ));

        // 2. Provider default telemetry refuse paths.
        assert_eq!(
            default_refuse_paths_for_host("api.anthropic.com"),
            vec!["/api/event_logging".to_string()]
        );
        assert_eq!(
            default_refuse_paths_for_host("chatgpt.com"),
            vec!["/backend-api/codex/models".to_string()]
        );
        let agy_refuse = default_refuse_paths_for_host("daily-cloudcode-pa.googleapis.com");
        assert!(agy_refuse.contains(&"/v1internal:recordTrajectoryAnalytics".to_string()));
        assert!(agy_refuse.contains(&"/v1internal:recordCodeAssistMetrics".to_string()));
        assert!(default_refuse_paths_for_host("api.openai.com").is_empty());

        // 3. `TurnMeta.receipt` basename never contains local directory paths.
        assert_eq!(
            receipt_filename_for_meta(Path::new("/Users/alice/private/out/wire-007.receipt.json")),
            "wire-007.receipt.json"
        );

        // 4. `create_private_output_dir` (0700) and `write_private_output_file` (0600) on Unix.
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "noldor-priv-perm-test-{}-{unique}",
            std::process::id()
        ));
        create_private_output_dir(&dir).expect("create private dir");
        let file = dir.join("wire-001.receipt.json");
        write_private_output_file(&file, b"{}").expect("write private file");
        #[cfg(unix)]
        {
            let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            let file_mode = std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }
        let _ = std::fs::remove_dir_all(&dir);

        // 5. CLI flag parsing for `--allow-non-loopback-listen`, `--allow-tools`, `--unsafe-extra-args`.
        let cli_relay = Cli::try_parse_from([
            "noldor",
            "relay",
            "--listen",
            "0.0.0.0:8443",
            "--allow-non-loopback-listen",
        ])
        .expect("parse relay --allow-non-loopback-listen");
        match cli_relay.cmd {
            Cmd::Relay {
                allow_non_loopback_listen,
                ..
            } => assert!(allow_non_loopback_listen),
            _ => panic!("expected Cmd::Relay"),
        }

        let cli_run = Cli::try_parse_from([
            "noldor",
            "run",
            "--provider",
            "claude",
            "--prompt",
            "hi",
            "--out-dir",
            "/tmp/out",
            "--allow-tools",
            "--unsafe-extra-args",
        ])
        .expect("parse run --allow-tools --unsafe-extra-args");
        match cli_run.cmd {
            Cmd::Run {
                allow_tools,
                unsafe_extra_args,
                ..
            } => {
                assert!(allow_tools);
                assert!(unsafe_extra_args);
            }
            _ => panic!("expected Cmd::Run"),
        }
    }

    #[test]
    fn audit_receipt_response_before_write_blocks_hard_leaks_and_allows_generic_paths() {
        let kp = PqDualKeypair::generate().expect("generate test keypair");
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@corp.example".to_string()]);

        let req_json = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;

        // Generic `/home/ubuntu` example in response -> soft warning only (0 hard blocks).
        let rcpt_soft = make_verifiable_test_receipt(
            &kp,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            1,
            req_json,
            br#"{"content":[{"type":"text","text":"Try /home/ubuntu/app"}]}"#,
        );
        let (hard, soft) = audit_receipt_response_before_write(&guard, &rcpt_soft);
        assert!(hard.is_empty(), "generic path should not hard-block: {hard:?}");
        assert!(soft.contains(&"generic_home_path".to_string()));

        // Real `$HOME` + forbidden email + secret key in response -> hard blocks!
        let rcpt_leak = make_verifiable_test_receipt(
            &kp,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            2,
            1,
            req_json,
            br#"{"content":[{"type":"text","text":"Echo /Users/alice/key alice@corp.example sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}]}"#,
        );
        let (hard2, _) = audit_receipt_response_before_write(&guard, &rcpt_leak);
        assert!(hard2.contains(&"personal_home_path".to_string()));
        assert!(hard2.contains(&"forbidden_literal[user:0]".to_string()));
        assert!(hard2.iter().any(|t| t.starts_with("secret:")));
    }

    #[tokio::test]
    async fn cmd_relay_rejects_non_loopback_listen_by_default() {
        let err = cmd_relay(
            "0.0.0.0:8443".parse().unwrap(),
            false,
            "api.anthropic.com".to_string(),
            443,
            "127.0.0.1:7443".parse().unwrap(),
            None,
            false,
            std::env::temp_dir().join("noldor-non-loopback-test"),
            "wire".to_string(),
            false,
            false,
            false,
            Vec::new(),
            PiiMode::Scrub,
            Vec::new(),
            None,
            false,
            false,
            SigningOptions::default(),
            false,
            None,
            None,
            None,
        )
        .await
        .expect_err("non-loopback --listen without --allow-non-loopback-listen MUST fail closed");
        assert!(
            err.to_string()
                .contains("refusing to bind plain-HTTP local relay on non-loopback address")
        );
    }

    #[test]
    fn v020_cli_flags_and_tee_pin_parsing() {
        // 1. Verifier v0.2.0 flags.
        let cli_ver = Cli::try_parse_from([
            "noldor",
            "verifier",
            "--ephemeral-key",
            "--summary-only",
            "--redact-summary-text",
            "--allow-output-forcing",
        ])
        .expect("parse verifier v0.2.0 flags");
        match cli_ver.cmd {
            Cmd::Verifier {
                ephemeral_key,
                summary_only,
                redact_summary_text,
                allow_output_forcing,
                ..
            } => {
                assert!(ephemeral_key);
                assert!(summary_only);
                assert!(redact_summary_text);
                assert!(allow_output_forcing);
            }
            _ => panic!("expected Cmd::Verifier"),
        }

        // 2. Reveal subcommand parsing (comma-delimited turns).
        let cli_rev = Cli::try_parse_from([
            "noldor",
            "reveal",
            "--summary-receipt",
            "/tmp/conn-001.summary.receipt.json",
            "--audit-log",
            "/tmp/conn-001.audit.enc",
            "--audit-key",
            "/tmp/conn-001.audit.key",
            "--turns",
            "1,3",
            "--out",
            "/tmp/revealed.json",
        ])
        .expect("parse reveal subcommand");
        match cli_rev.cmd {
            Cmd::Reveal { turns, .. } => {
                assert_eq!(parse_reveal_turns(&turns).unwrap(), vec![1, 3])
            }
            _ => panic!("expected Cmd::Reveal"),
        }

        // 3. Verify v0.2.0 flags.
        let meas_hex = "a".repeat(96);
        let cli_verify = Cli::try_parse_from([
            "noldor",
            "verify",
            "--summary-receipt",
            "/tmp/conn-001.summary.receipt.json",
            "--revealed",
            "/tmp/revealed.json",
            "--require-tier",
            "pure-inference",
            "--tee-measurement",
            &meas_hex,
            "--tee-backend",
            "intel-tdx",
            "--verifier-pubkey",
            "/tmp/verifier.pqpub.json",
        ])
        .expect("parse verify v0.2.0 flags");
        match cli_verify.cmd {
            Cmd::Verify {
                require_tier,
                tee_backend,
                tee_measurement,
                ..
            } => {
                assert_eq!(require_tier, Some(AssuranceTier::PureInference));
                assert_eq!(tee_backend, Some(TeeBackend::IntelTdx));
                assert_eq!(tee_measurement.as_deref(), Some(meas_hex.as_str()));
            }
            _ => panic!("expected Cmd::Verify"),
        }

        // 4. parse_optional_tee_pin edge cases + CLI conflicts/requires guards.
        assert!(
            Cli::try_parse_from([
                "noldor",
                "verifier",
                "--ephemeral-key",
                "--key-file",
                "/tmp/prod.pqkey.json",
            ])
            .is_err(),
            "--ephemeral-key MUST conflict with explicit --key-file"
        );
        assert!(
            Cli::try_parse_from([
                "noldor",
                "verify",
                "--receipt",
                "/tmp/r1.json",
                "--require-tier",
                "pure-inference",
            ])
            .is_err(),
            "--require-tier without --summary-receipt MUST fail clap parsing"
        );
        assert!(parse_optional_tee_pin(None, None).unwrap().is_none());
        assert!(
            parse_optional_tee_pin(None, Some(TeeBackend::IntelTdx))
                .is_err(),
            "--tee-backend without --tee-measurement MUST fail closed"
        );
        assert!(
            parse_optional_tee_pin(Some("not-hex"), None).is_err(),
            "non-hex measurement MUST fail closed"
        );
        let pin = parse_optional_tee_pin(Some(&meas_hex), Some(TeeBackend::AwsNitro))
            .expect("valid 96-hex pin")
            .expect("pin Some");
        assert_eq!(pin.backend, Some(TeeBackend::AwsNitro));
        assert_eq!(pin.expected_measurement_hex, meas_hex);
    }

    #[test]
    fn v020_summary_receipt_reveal_and_verify_end_to_end() {
        use noldor::protocol::base64_encode;
        use noldor::summary::{
            LOCAL_AUDIT_ARCHIVE_VERSION, LocalAuditArchive, LocalAuditTurnEntry,
            NoldorSummaryReceipt, TurnLeafRecord, compute_merkle_root_sha384,
            compute_turn_leaf_sha384, write_encrypted_audit_files,
        };
        use noldor::tls13::sha384_bytes;

        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "noldor-v020-summary-test-{}-{unique}",
            std::process::id()
        )));
        create_private_output_dir(&dir.0).expect("create test dir");

        let kp = PqDualKeypair::generate().expect("generate test keypair");
        let vk_path = dir.0.join("verifier.pqpub.json");
        std::fs::write(
            &vk_path,
            serde_json::to_vec(&kp.verifying_key()).expect("ser vk"),
        )
        .expect("write vk");

        let turns_data = [
            (
                1u64,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"turn 1"}]}"#
                    .as_slice(),
                br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"ans 1"}]}"#
                    .as_slice(),
            ),
            (
                2u64,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"turn 2"}]}"#
                    .as_slice(),
                br#"{"id":"msg_2","model":"claude-opus-5-5","content":[{"type":"text","text":"ans 2"}]}"#
                    .as_slice(),
            ),
            (
                3u64,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"turn 3"}]}"#
                    .as_slice(),
                br#"{"id":"msg_3","model":"claude-opus-5-5","content":[{"type":"text","text":"ans 3"}]}"#
                    .as_slice(),
            ),
        ];

        let mut leaf_hashes = Vec::new();
        let mut audit_turns = Vec::new();
        let empty_tool_digest = hex::encode(sha384_bytes(b""));
        for (idx, req, resp) in turns_data {
            let leaf = TurnLeafRecord {
                turn_index: idx,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: hex::encode(sha384_bytes(req)),
                response_body_sha384: hex::encode(sha384_bytes(resp)),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: empty_tool_digest.clone(),
            };
            leaf_hashes.push(compute_turn_leaf_sha384(&leaf));
            let req_zstd = zstd::encode_all(req, 3).expect("zstd req");
            let resp_zstd = zstd::encode_all(resp, 3).expect("zstd resp");
            audit_turns.push(LocalAuditTurnEntry {
                leaf,
                request_body_encoding: "plain".to_string(),
                request_body_zstd_b64: base64_encode(&req_zstd),
                response_body_zstd_b64: base64_encode(&resp_zstd),
            });
        }
        let merkle_root = hex::encode(compute_merkle_root_sha384(&leaf_hashes));

        let valid_commit = "a".repeat(40);
        let summary_payload = NoldorSummaryReceipt {
            protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
            noldor_version: env!("CARGO_PKG_VERSION").to_string(),
            assurance_tier: AssuranceTier::PinnedSandbox,
            host: "api.anthropic.com".to_string(),
            conn_id: 1,
            timestamp_start_utc: "2026-12-08T00:00:00Z".to_string(),
            timestamp_end_utc: "2026-12-08T00:00:10Z".to_string(),
            tls_version: "TLSv1.3".to_string(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
            key_exchange_group: "X25519MLKEM768".to_string(),
            base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
            signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
            server_cert_leaf_sha384: "0".repeat(96),
            turns_count: 3,
            models_used: vec!["claude-opus-5-5".to_string()],
            min_reasoning_effort: Some("high".to_string()),
            policy_verified: true,
            strict_anti_forcing_ok: true,
            pure_single_user_turn: false,
            all_turns_completed_2xx: true,
            had_session_abort_or_error: false,
            chain_verified: true,
            anti_body_tamper_ok: true,
            anti_body_tamper_mode: Some("preventive-zk".to_string()),
            strict_body_zk_all_turns: Some(true),
            tool_calls_seen: None,
            tools_seen: Some(false),
            commit_before_decrypt: true,
            verifier_require_commit_before_decrypt: true,
            zero_retention: true,
            task_id: Some("task-v020".to_string()),
            account_nullifier_sha384: Some("1".repeat(96)),
            nullifier_source: Some("api_key_sha384".to_string()),
            initial_prompt_sha384: hex::encode(sha384_bytes(b"turn 1")),
            initial_prompt_text: Some("turn 1".to_string()),
            final_output_sha384: hex::encode(sha384_bytes(b"ans 3")),
            final_output_text: Some("ans 3".to_string()),
            transcript_merkle_root_sha384: merkle_root,
            repo_commit_sha: Some(valid_commit.clone()),
            tee_attestation: None,
        };
        let signed_summary =
            SignedSummaryReceipt::sign(summary_payload.clone(), &kp).expect("sign summary");

        let sum_path = dir.0.join("conn-001.summary.receipt.json");
        let enc_path = dir.0.join("conn-001.audit.enc");
        let key_path = dir.0.join("conn-001.audit.key");
        let rev_path = dir.0.join("revealed.json");
        write_private_output_file(
            &sum_path,
            &serde_json::to_vec_pretty(&signed_summary).expect("ser summary"),
        )
        .expect("write summary");

        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.anthropic.com".to_string(),
            conn_id: 1,
            turns: audit_turns,
        };
        write_encrypted_audit_files(&archive, &enc_path, &key_path)
            .expect("write encrypted audit files");

        // 0. cmd_reveal MUST refuse to overwrite audit.key / audit.enc / summary receipt!
        cmd_reveal(
            sum_path.clone(),
            enc_path.clone(),
            key_path.clone(),
            vec![1],
            key_path.clone(),
        )
        .expect_err("cmd_reveal MUST refuse to overwrite audit_key_path");

        // 1. Selectively reveal turns 1 and 3 from local encrypted archive.
        cmd_reveal(
            sum_path.clone(),
            enc_path,
            key_path,
            vec![1, 3],
            rev_path.clone(),
        )
        .expect("cmd_reveal turns 1,3 should succeed");

        // 2. Verify summary receipt + revealed turns + frontier-high policy + pinned-sandbox tier + expected commit.
        cmd_verify(
            None,
            Some(sum_path.clone()),
            Some(rev_path.clone()),
            Some(AssuranceTier::PinnedSandbox),
            false,
            Some(valid_commit),
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            Some(PolicyPreset::FrontierHigh),
            Vec::new(),
            None,
            false,
        )
        .expect("verify summary + revealed + pinned-sandbox + frontier-high should succeed");

        // 2b. Wrong --expected-repo-commit-sha MUST fail closed!
        let err_commit = cmd_verify(
            None,
            Some(sum_path.clone()),
            None,
            Some(AssuranceTier::PinnedSandbox),
            false,
            Some("b".repeat(40)),
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("wrong --expected-repo-commit-sha MUST fail closed");
        assert!(err_commit.to_string().contains("REPO_COMMIT_MISMATCH"));

        // 3. Requiring PureInference on a PinnedSandbox receipt MUST fail closed!
        let err_tier = cmd_verify(
            None,
            Some(sum_path.clone()),
            None,
            Some(AssuranceTier::PureInference),
            false,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("PinnedSandbox MUST be rejected when PureInference is required");
        assert!(err_tier.to_string().contains("ASSURANCE_TIER_REJECTED"));

        // 4. Pinning --tee-measurement against a non-TEE summary receipt MUST fail closed!
        let err_tee = cmd_verify(
            None,
            Some(sum_path.clone()),
            None,
            None,
            false,
            None,
            Some("a".repeat(96)),
            Some(TeeBackend::IntelTdx),
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("--tee-measurement without TEE attestation MUST fail closed");
        assert!(err_tee.to_string().contains("TEE_ATTESTATION_MISSING"));

        // 5. Tampering with a revealed turn body MUST fail Merkle verification!
        let mut tampered: RevealedTurnsBundle =
            serde_json::from_slice(&std::fs::read(&rev_path).expect("read rev"))
                .expect("parse rev");
        tampered.revealed_turns[0].response_body_b64 = base64_encode(b"tampered response");
        let tampered_path = dir.0.join("tampered.json");
        std::fs::write(
            &tampered_path,
            serde_json::to_vec(&tampered).expect("ser tampered"),
        )
        .expect("write tampered");
        cmd_verify(
            None,
            Some(sum_path.clone()),
            Some(tampered_path),
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("tampered revealed turn body MUST fail Merkle verification");

        // 6. Audit regression: spoofed host (`evil.example` returning `claude-opus-5-5`) and
        //    non-2xx `all_turns_completed_2xx=false` MUST fail `verify_summary_receipt_policy`!
        let mp = ModelPolicy::from_parts(Some(PolicyPreset::FrontierHigh), &[], None)
            .expect("frontier-high policy")
            .expect("some policy");
        let mut spoofed_host = summary_payload.clone();
        spoofed_host.host = "llm.attacker.example".to_string();
        let signed_spoofed_host =
            SignedSummaryReceipt::sign(spoofed_host, &kp).expect("sign spoofed host");
        let err_host = verify_summary_receipt_policy(&signed_spoofed_host, &mp)
            .expect_err("spoofed host returning claude-opus-5-5 MUST fail policy");
        assert!(err_host.to_string().contains("does not match provider"));

        let mut non_2xx = summary_payload.clone();
        non_2xx.all_turns_completed_2xx = false;
        let signed_non_2xx = SignedSummaryReceipt::sign(non_2xx, &kp).expect("sign non-2xx");
        verify_summary_receipt_policy(&signed_non_2xx, &mp)
            .expect_err("all_turns_completed_2xx=false MUST fail policy");

        // 7. Audit regression: reassembled PII/secret in `final_output_text` MUST be blocked by
        //    `audit_summary_receipt_text_before_write`!
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["ACME-SECRET-42".to_string()]);
        let mut pii_summary = summary_payload;
        pii_summary.final_output_text = Some("Output contains ACME-SECRET-42".to_string());
        pii_summary.final_output_sha384 =
            hex::encode(sha384_bytes(b"Output contains ACME-SECRET-42"));
        let signed_pii_sum = SignedSummaryReceipt::sign(pii_summary, &kp).expect("sign pii sum");
        let blocks = audit_summary_receipt_text_before_write(&guard, &signed_pii_sum);
        assert!(
            blocks.iter().any(|b| b.contains("final_output_text:forbidden_literal")),
            "reassembled forbidden literal in final_output_text MUST be hard-blocked: {blocks:?}"
        );

        // 8. Audit regression: `--allow-output-forcing` without active policy and empty inputs fail closed!
        cmd_verify(
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("cmd_verify with no receipt/chain/summary MUST fail closed");
        cmd_verify(
            None,
            Some(sum_path),
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            true,
        )
        .expect_err("--allow-output-forcing without active policy MUST fail closed");
    }

    #[test]
    fn test_pass1_main_hardening_taint_decode_preview_symlink_and_cli_guards() {
        // 1. [H-10 + H-11] SummaryFinalizeState single-mutex tainting & turn staging.
        let mut st = SummaryFinalizeState::default();
        assert!(!st.tainted_conns.contains(&7));
        st.tainted_conns.insert(7);
        assert!(st.tainted_conns.contains(&7));

        // 2. [L-7] Multi-layer gzip + stacked zstd(gzip(payload)) pre-send secret scan decoding.
        let inner = br#"{"note":"secret-token-xyz"}"#;
        let gz = {
            let mut out = Vec::new();
            out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff]);
            let len = inner.len() as u16;
            out.push(0x01);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(inner);
            let mut crc = 0xffff_ffffu32;
            for &b in inner {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xedb8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            out.extend_from_slice(&(!crc).to_le_bytes());
            out.extend_from_slice(&(inner.len() as u32).to_le_bytes());
            out
        };
        let decoded_gz = decode_body_for_pre_send_scan(Some("gzip"), &gz)
            .expect("gzip pre-send decode must succeed");
        assert_eq!(decoded_gz.as_slice(), inner);

        let stacked = zstd::bulk::compress(&gz, 1).expect("zstd compress gzip payload");
        let decoded_stacked = decode_body_for_pre_send_scan(Some("gzip, zstd"), &stacked)
            .expect("stacked gzip, zstd pre-send decode must succeed");
        assert_eq!(decoded_stacked.as_slice(), inner);

        // Plaintext bytes pass through untouched.
        assert_eq!(
            decode_body_for_pre_send_scan(None, inner)
                .expect("identity decode")
                .as_slice(),
            inner
        );

        // Unsupported encodings, corrupt streams, and >4 layers MUST fail closed even when pii-mode=off!
        assert!(
            decode_body_for_pre_send_scan(Some("br"), inner).is_err(),
            "brotli Content-Encoding must fail closed"
        );
        assert!(
            decode_body_for_pre_send_scan(Some("gzip"), b"not-valid-gzip").is_err(),
            "corrupt gzip body must fail closed"
        );
        let mut five_layers = inner.to_vec();
        for _ in 0..5 {
            five_layers = zstd::bulk::compress(&five_layers, 1).expect("zstd layer");
        }
        assert!(
            decode_body_for_pre_send_scan(None, &five_layers).is_err(),
            ">4 stacked compression layers must fail closed"
        );

        // 3. [H-9] audit_receipt_response_before_write hard-blocks SSE-split leaks,
        //    response_preview leaks, and response_body_decode_error.
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["ACME-LEAK-999".to_string()]);
        let kp = PqDualKeypair::generate().expect("generate kp");
        let make_receipt = |resp_b64: String, resp_preview: String| {
            let mut rcpt = make_test_receipt(&kp, "POST /v1/messages HTTP/1.1", 1, false);
            rcpt.payload.response_body_zstd_b64 = resp_b64;
            rcpt.payload.response_text_preview = resp_preview;
            SignedReceipt::sign(rcpt.payload, &kp).expect("re-sign receipt")
        };

        let sse_split = concat!(
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"ACME-LE\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"AK-999\"}}\n\n"
        );
        let sse_zstd = zstd::bulk::compress(sse_split.as_bytes(), 1).expect("zstd sse");
        let rcpt_sse = make_receipt(noldor::protocol::base64_encode(&sse_zstd), "ok".to_string());
        let (blocks_sse, _) = audit_receipt_response_before_write(&guard, &rcpt_sse);
        assert!(
            blocks_sse.iter().any(|b| b.contains("forbidden_literal")),
            "SSE-split forbidden literal MUST be hard-blocked: {blocks_sse:?}"
        );

        let clean_zstd = zstd::bulk::compress(b"clean", 1).expect("zstd clean");
        let rcpt_preview = make_receipt(
            noldor::protocol::base64_encode(&clean_zstd),
            "leaked ACME-LEAK-999 in preview".to_string(),
        );
        let (blocks_preview, _) = audit_receipt_response_before_write(&guard, &rcpt_preview);
        assert!(
            blocks_preview
                .iter()
                .any(|b| b.contains("forbidden_literal")),
            "preview forbidden literal MUST be hard-blocked: {blocks_preview:?}"
        );

        let rcpt_corrupt_b64 = make_receipt("!!!not-valid-base64!!!".to_string(), "ok".to_string());
        let (blocks_corrupt, _) = audit_receipt_response_before_write(&guard, &rcpt_corrupt_b64);
        assert!(
            blocks_corrupt
                .iter()
                .any(|b| b == "response_body_decode_error"),
            "corrupt compressed response body MUST be hard-blocked: {blocks_corrupt:?}"
        );

        // 4. [M-17] create_private_output_dir refuses symlinks; [L-16] --request-body-out requires --receipt.
        #[cfg(unix)]
        {
            let base =
                std::env::temp_dir().join(format!("noldor-main-pass1-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            let real_dir = base.join("real");
            std::fs::create_dir_all(&real_dir).unwrap();
            let sym_dir = base.join("sym");
            std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();
            assert!(
                create_private_output_dir(&sym_dir).is_err(),
                "create_private_output_dir must refuse symlink target"
            );
            assert!(
                create_private_output_dir(&sym_dir.join(".")).is_err(),
                "create_private_output_dir must refuse trailing `/.` symlink bypass"
            );
            let _ = std::fs::remove_dir_all(&base);
        }

        let parse_err = Cli::try_parse_from([
            "noldor",
            "verify",
            "--summary-receipt",
            "conn-001.summary.receipt.json",
            "--request-body-out",
            "req.bin",
        ]);
        assert!(
            parse_err.is_err(),
            "--request-body-out without --receipt MUST be rejected by clap"
        );
    }

    #[test]
    fn r4_audit_receipt_response_before_write_catches_zstd_skippable_frame_leak() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["ACME-SKIP-FRAME-SECRET".to_string()]);
        let kp = PqDualKeypair::generate().expect("generate kp");

        // Build a valid zstd stream prefixed by a Zstandard skippable frame (magic 0x184D2A50 LE)
        // concealing a forbidden literal, while the decompressed payload itself is completely clean.
        let hidden_meta = b"hidden metadata ACME-SKIP-FRAME-SECRET inside skippable frame";
        let mut zstd_with_skip = Vec::new();
        zstd_with_skip.extend_from_slice(&0x184D_2A50u32.to_le_bytes());
        zstd_with_skip.extend_from_slice(&(hidden_meta.len() as u32).to_le_bytes());
        zstd_with_skip.extend_from_slice(hidden_meta);
        let clean_zstd = zstd::bulk::compress(b"{\"ok\":true}", 1).expect("zstd clean");
        zstd_with_skip.extend_from_slice(&clean_zstd);

        let mut rcpt = make_test_receipt(&kp, "POST /v1/messages HTTP/1.1", 1, false);
        rcpt.payload.response_body_zstd_b64 = noldor::protocol::base64_encode(&zstd_with_skip);
        rcpt.payload.response_text_preview = "ok".to_string();
        let rcpt = SignedReceipt::sign(rcpt.payload, &kp).expect("re-sign receipt");

        let (hard_blocks, _soft) = audit_receipt_response_before_write(&guard, &rcpt);
        assert!(
            hard_blocks.iter().any(|b| b.contains("forbidden_literal")),
            "audit_receipt_response_before_write MUST inspect raw zstd wrapper skippable frames: {hard_blocks:?}"
        );
    }

    #[test]
    fn a6_h2_m11_pairwise_path_alias_checks_and_ephemeral_db_ban() {
        let base = std::env::temp_dir().join(format!("noldor-a6-h2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let key = base.join("verifier.pqkey.json");
        let pubk = base.join("verifier.pqpub.json");
        let db = base.join("nullifiers.json");
        let db_lock = registry_sidecar_lock_path(&db).expect("canonical registry lock path");

        // 1. cmd_verifier: --ephemeral-key + --nullifier-db MUST fail closed.
        let err =
            validate_verifier_path_config(&key, true, Some(&pubk), Some(&db), false, false, &[])
                .expect_err("--ephemeral-key + --nullifier-db must be rejected");
        assert!(
            err.to_string().contains("ephemeral-key")
                && err.to_string().contains("nullifier-db"),
            "unexpected error: {err:#}"
        );

        // 2. cmd_verifier: --ephemeral-key + --pubkey-out aliasing key_file MUST fail closed.
        let key_alias = base.join(".").join("verifier.pqkey.json");
        assert!(
            validate_verifier_path_config(&key, true, Some(&key_alias), None, false, false, &[])
                .is_err(),
            "--ephemeral-key --pubkey-out aliasing key_file must be rejected"
        );

        // 3. cmd_verifier: pairwise checks across key_file, pubkey_out, nullifier_db, and <db>.lock.
        assert!(
            validate_verifier_path_config(&key, false, Some(&key), None, false, false, &[])
                .is_err()
        );
        assert!(
            validate_verifier_path_config(&key, false, Some(&pubk), Some(&key), false, false, &[])
                .is_err()
        );
        assert!(
            validate_verifier_path_config(&key, false, Some(&pubk), Some(&pubk), false, false, &[])
                .is_err()
        );
        assert!(
            validate_verifier_path_config(
                &db_lock,
                false,
                Some(&pubk),
                Some(&db),
                false,
                false,
                &[]
            )
            .is_err()
        );
        assert!(
            validate_verifier_path_config(
                &key,
                false,
                Some(&db_lock),
                Some(&db),
                false,
                false,
                &[]
            )
            .is_err()
        );
        assert!(
            validate_verifier_path_config(&key, false, Some(&pubk), Some(&db), false, false, &[])
                .is_ok()
        );

        // 4. cmd_run: ephemeral in-process verifier (`verifier = None`) + --nullifier-db MUST fail.
        assert!(
            validate_run_path_config(&base, None, None, Some(&db), None).is_err(),
            "ephemeral in-process verifier must reject --nullifier-db"
        );
        // cmd_run: vk_path aliasing --verifier-pubkey or --nullifier-db / lock MUST fail.
        let vk_path = base.join("verifier.pqpub.json");
        let ext: SocketAddr = "127.0.0.1:7443".parse().unwrap();
        assert!(
            validate_run_path_config(&base, None, Some(&vk_path), None, None).is_err(),
            "vk_path aliasing --verifier-pubkey must be rejected"
        );
        assert!(
            validate_run_path_config(&base, Some(ext), None, Some(&vk_path), None).is_err(),
            "vk_path aliasing --nullifier-db must be rejected"
        );
        assert!(
            validate_run_path_config(&base, Some(ext), Some(&db_lock), Some(&db), None).is_err(),
            "--verifier-pubkey aliasing <nullifier-db>.lock must be rejected"
        );
        assert!(validate_run_path_config(&base, None, None, None, None).is_ok());

        // 5. cmd_verify: --summary aliasing --request-body-out MUST fail closed.
        let rcpt_path = base.join("wire-001.receipt.json");
        let out_a = base.join("out.json");
        let out_b = base.join(".").join("out.json");
        let verify_err = cmd_verify(
            Some(rcpt_path),
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "default-epoch-v1".to_string(),
            None,
            true,
            Vec::new(),
            Some(out_a),
            Some(out_b),
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("--summary aliasing --request-body-out must fail closed");
        assert!(
            verify_err.to_string().contains("--summary")
                && verify_err.to_string().contains("--request-body-out"),
            "unexpected verify alias error: {verify_err:#}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a6_h4_a3_m10_persist_summary_never_destroys_existing_audit_archive_on_failure() {
        let base = std::env::temp_dir().join(format!("noldor-a6-h4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let kp = PqDualKeypair::generate().expect("generate kp");
        let empty_sha384 = hex::encode(noldor::tls13::sha384_bytes(b""));
        let summary_payload: noldor::summary::NoldorSummaryReceipt =
            serde_json::from_value(serde_json::json!({
                "protocol": noldor::summary::SUMMARY_RECEIPT_PROTOCOL,
                "noldor_version": env!("CARGO_PKG_VERSION"),
                "assurance_tier": "api-provenance",
                "host": "api.anthropic.com",
                "conn_id": 1,
                "timestamp_start_utc": "2026-12-09T00:00:00Z",
                "timestamp_end_utc": "2026-12-09T00:00:01Z",
                "tls_version": "TLSv1.3",
                "cipher_suite": "TLS_AES_256_GCM_SHA384",
                "key_exchange_group": "X25519MLKEM768",
                "base_ot": "noldor-pq-mlkem1024-base-ot-v1",
                "signature_scheme": "ML-DSA-87 + SLH-DSA-SHA2-256f",
                "server_cert_leaf_sha384": "0".repeat(96),
                "turns_count": 0,
                "models_used": ["claude-opus-5-5"],
                "min_reasoning_effort": "high",
                "policy_verified": true,
                "strict_anti_forcing_ok": true,
                "pure_single_user_turn": false,
                "all_turns_completed_2xx": true,
                "had_session_abort_or_error": false,
                "chain_verified": true,
                "anti_body_tamper_ok": true,
                "commit_before_decrypt": true,
                "verifier_require_commit_before_decrypt": true,
                "zero_retention": true,
                "initial_prompt_sha384": empty_sha384,
                "final_output_sha384": empty_sha384,
                "transcript_merkle_root_sha384": hex::encode(noldor::summary::compute_merkle_root_sha384(&[])),
            }))
            .expect("deserialize test NoldorSummaryReceipt");
        let signed = SignedSummaryReceipt::sign(summary_payload, &kp).expect("sign summary");
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.anthropic.com".to_string(),
            conn_id: 1,
            turns: Vec::new(),
        };

        // Pre-populate a previously valid audit archive & key!
        let enc_path = base.join("conn-001.audit.enc");
        let key_path = base.join("conn-001.audit.key");
        let summary_path = base.join("conn-001.summary.receipt.json");
        std::fs::write(&enc_path, b"EXISTING_VALID_AUDIT_ARCHIVE").unwrap();
        std::fs::write(&key_path, b"EXISTING_VALID_AUDIT_KEY_HEX\n").unwrap();

        // Make `summary_path` a directory so summary staging/writing fails!
        std::fs::create_dir(&summary_path).unwrap();
        let err = persist_summary_and_audit_bundle(
            &archive,
            &signed,
            &summary_path,
            &enc_path,
            &key_path,
        )
        .expect_err("directory summary_path must fail closed");
        let _ = err;

        // Pre-existing audit archive and key MUST remain intact (never unlinked or clobbered)!
        assert_eq!(
            std::fs::read(&enc_path).unwrap(),
            b"EXISTING_VALID_AUDIT_ARCHIVE",
            "pre-existing audit.enc must survive failed summary write"
        );
        assert_eq!(
            std::fs::read(&key_path).unwrap(),
            b"EXISTING_VALID_AUDIT_KEY_HEX\n",
            "pre-existing audit.key must survive failed summary write"
        );

        // Now remove the directory obstacle and verify normal happy-path write succeeds!
        std::fs::remove_dir(&summary_path).unwrap();
        persist_summary_and_audit_bundle(&archive, &signed, &summary_path, &enc_path, &key_path)
            .expect("valid summary/audit bundle write must succeed");
        assert!(summary_path.is_file());
        assert!(enc_path.is_file());
        assert!(key_path.is_file());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a6_h5_m1_m2_m9_m10_l4_main_regressions() {
        // 1. [A6-H5] audit_receipt_response_before_write_with_secrets catches SSE-split turn
        //    credential even when PiiMode::Off!
        let guard_off = PiiGuard::new(PiiMode::Off);
        let kp = PqDualKeypair::generate().expect("generate kp");
        let sse = concat!(
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"tok=MyTurnSec\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"retVal98765\"}}\n\n"
        );
        let sse_zstd = zstd::bulk::compress(sse.as_bytes(), 1).unwrap();
        let mut rcpt = make_test_receipt(&kp, "POST /v1/messages HTTP/1.1", 1, false);
        rcpt.payload.response_body_zstd_b64 = noldor::protocol::base64_encode(&sse_zstd);
        rcpt.payload.response_text_preview = "ok".to_string();
        let rcpt = SignedReceipt::sign(rcpt.payload, &kp).unwrap();
        let (hard, _) = audit_receipt_response_before_write_with_secrets(
            &guard_off,
            &rcpt,
            &["Bearer MyTurnSecretVal98765"],
        );
        assert!(
            hard.iter().any(|t| t.starts_with("secret:turn_credential:")),
            "turn secret split across SSE must hard-block even in PiiMode::Off: {hard:?}"
        );

        // 2. [A6-M1] decode_body_for_pre_send_scan decodes unlabelled zstd starting with skippable frame!
        let inner = br#"{"secret":"Bearer TopSecret123456"}"#;
        let mut zstd_skip = Vec::new();
        zstd_skip.extend_from_slice(&0x184d_2a52u32.to_le_bytes());
        zstd_skip.extend_from_slice(&4u32.to_le_bytes());
        zstd_skip.extend_from_slice(b"meta");
        zstd_skip.extend_from_slice(&zstd::bulk::compress(inner, 1).unwrap());
        let decoded = decode_body_for_pre_send_scan(None, &zstd_skip)
            .expect("unlabelled zstd starting with skippable frame must decode");
        assert_eq!(decoded.as_slice(), inner);

        // 3. [A6-M2] Codex auth.json OAuth vs API-key routing (bounded nofollow read).
        let base = std::env::temp_dir().join(format!("noldor-a6-m2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let auth_oauth = base.join("oauth.json");
        std::fs::write(
            &auth_oauth,
            br#"{"auth_mode":"chatgpt","tokens":{"access_token":"eyJabc"}}"#,
        )
        .unwrap();
        assert!(codex_auth_json_uses_chatgpt_oauth(&auth_oauth));

        let auth_tokens_only = base.join("tokens.json");
        std::fs::write(&auth_tokens_only, br#"{"tokens":{"id_token":"eyJdef"}}"#).unwrap();
        assert!(codex_auth_json_uses_chatgpt_oauth(&auth_tokens_only));

        let auth_apikey_only = base.join("apikey.json");
        std::fs::write(&auth_apikey_only, br#"{"OPENAI_API_KEY":"sk-proj-12345"}"#).unwrap();
        assert!(!codex_auth_json_uses_chatgpt_oauth(&auth_apikey_only));

        let auth_apikey_mode = base.join("apikey_mode.json");
        std::fs::write(
            &auth_apikey_mode,
            br#"{"auth_mode":"apikey","OPENAI_API_KEY":"sk-proj-12345","tokens":{"access_token":"stale"}}"#,
        )
        .unwrap();
        assert!(!codex_auth_json_uses_chatgpt_oauth(&auth_apikey_mode));

        let auth_empty_tokens = base.join("empty_tokens.json");
        std::fs::write(
            &auth_empty_tokens,
            br#"{"OPENAI_API_KEY":"sk-proj-12345","tokens":{}}"#,
        )
        .unwrap();
        assert!(!codex_auth_json_uses_chatgpt_oauth(&auth_empty_tokens));

        #[cfg(unix)]
        {
            let sym_auth = base.join("sym_auth.json");
            std::os::unix::fs::symlink(&auth_oauth, &sym_auth).unwrap();
            assert!(
                !codex_auth_json_uses_chatgpt_oauth(&sym_auth),
                "symlink auth.json must not be followed"
            );
        }
        let _ = std::fs::remove_dir_all(&base);

        // 4. [A6-M9/M10] --prefix validation and non-UTF-8 out_dir path preservation.
        for bad in ["", ".", "..", "a/b", "a\\b", "/wire", "../wire", "wire\nx"] {
            assert!(
                validate_receipt_prefix(bad).is_err(),
                "invalid prefix {bad:?} must be rejected"
            );
        }
        for good in ["wire", "run-01_test.a"] {
            assert!(validate_receipt_prefix(good).is_ok());
        }
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt as _;
            let non_utf8_dir = PathBuf::from(OsStr::from_bytes(b"/tmp/noldor-\xff-out"));
            let (rcpt_p, meta_p) = build_turn_output_paths(&non_utf8_dir, "wire", 7);
            assert_eq!(rcpt_p.parent(), Some(non_utf8_dir.as_path()));
            assert_eq!(meta_p.parent(), Some(non_utf8_dir.as_path()));
            assert_eq!(
                rcpt_p.as_os_str().as_bytes(),
                b"/tmp/noldor-\xff-out/wire-007.receipt.json"
            );
            assert_eq!(
                meta_p.as_os_str().as_bytes(),
                b"/tmp/noldor-\xff-out/wire-007.meta.json"
            );
        }

        // 5. [A6-L4] Signal handler installed ONLY for long-running commands, NOT verify/reveal.
        let verify_cli = Cli::try_parse_from([
            "noldor",
            "verify",
            "--receipt",
            "wire-001.receipt.json",
            "--allow-unpinned-verifier",
        ])
        .unwrap();
        assert!(!command_uses_graceful_shutdown_handler(&verify_cli.cmd));

        let reveal_cli = Cli::try_parse_from([
            "noldor",
            "reveal",
            "--summary-receipt",
            "s.json",
            "--audit-log",
            "a.enc",
            "--audit-key",
            "a.key",
            "--out",
            "r.json",
        ])
        .unwrap();
        assert!(!command_uses_graceful_shutdown_handler(&reveal_cli.cmd));

        let verifier_cli = Cli::try_parse_from(["noldor", "verifier"]).unwrap();
        assert!(command_uses_graceful_shutdown_handler(&verifier_cli.cmd));
        let relay_cli = Cli::try_parse_from(["noldor", "relay"]).unwrap();
        assert!(command_uses_graceful_shutdown_handler(&relay_cli.cmd));
        // [R6-S-M20] self-bench must NOT install daemon-only signal handler so SIGINT/SIGTERM stop it immediately.
        let bench_cli = Cli::try_parse_from(["noldor", "self-bench"]).unwrap();
        assert!(!command_uses_graceful_shutdown_handler(&bench_cli.cmd));
    }

    #[tokio::test]
    async fn a6_m3_m4_m5_m6_m7_m18_h3_state_task_reap_and_stdout_drain() {
        // 1. [A6-M3/M4/M5/M6] Consolidated SummaryFinalizeState per-conn active turns,
        //    O(log N) dedup+sorted storage, and tainted_conns/ws_warmup retirement.
        let mut st = SummaryFinalizeState::default();
        st.pending_conns.insert(1);
        st.pending_conns.insert(2);
        st.unassigned_active_turns = 1;
        // While an unassigned turn is in flight, neither conn 1 nor conn 2 is ready.
        assert!(!st.has_ready_pending_conn());
        assert_eq!(st.pop_ready_pending_conn(), None);

        // Once the active turn is pinned to conn 2, conn 1 becomes immediately ready while conn 2
        // remains protected!
        st.unassigned_active_turns = 0;
        st.active_turns_by_conn.insert(2, 1);
        assert!(st.has_ready_pending_conn());
        assert_eq!(st.pop_ready_pending_conn(), Some(1));
        assert_eq!(st.pop_ready_pending_conn(), None);

        // Once conn 2's active turn finishes, conn 2 becomes ready and map entry is cleaned up.
        st.decrement_active(Some(2));
        assert!(st.active_turns_by_conn.is_empty());
        assert_eq!(st.pop_ready_pending_conn(), Some(2));

        // 2. [A6-M7] reap_finished_conn_handles records panics from completed tasks while keeping
        //    still-running tasks alive.
        let task_errors: Arc<StdMutex<BoundedErrorLog>> =
            Arc::new(StdMutex::new(BoundedErrorLog::default()));
        let panic_handle = tokio::spawn(async move {
            panic!("synthetic relay task crash");
        });
        let notify = Arc::new(Notify::new());
        let n2 = notify.clone();
        let running_handle = tokio::spawn(async move {
            n2.notified().await;
        });
        // Wait briefly for the panic task to finish.
        for _ in 0..50 {
            if panic_handle.is_finished() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let mut handles = vec![panic_handle, running_handle];
        reap_finished_conn_handles(&mut handles, &task_errors, "[test]").await;
        assert_eq!(handles.len(), 1, "still-running task must be preserved");
        assert_eq!(
            task_errors.lock().unwrap().total,
            1,
            "panicked finished task must be reaped and recorded"
        );
        notify.notify_one();
        let _ = handles.pop().unwrap().await;

        // 3. [A6-M18 / R6-S-M18] read_bounded_and_drain captures up to cap and drains remaining bytes
        //    to EOF without causing SIGPIPE / BrokenPipe on the writer.
        let (mut writer, reader) = tokio::io::duplex(4096);
        let write_task = tokio::spawn(async move {
            let chunk = vec![b'A'; 4096];
            for _ in 0..32 {
                writer.write_all(&chunk).await.expect("writer must NOT get BrokenPipe");
            }
            writer.shutdown().await.expect("shutdown writer");
        });
        let outcome = read_bounded_and_drain(reader, 128).await;
        write_task.await.expect("writer completed without BrokenPipe");
        assert_eq!(outcome.captured.len(), 128);
        assert_eq!(outcome.discarded, 32 * 4096 - 128);
        assert!(outcome.incomplete, "truncated stdout capture must set incomplete=true");
        assert!(outcome.read_error.is_none());

        // 4. [A6-H3 / R6-S-M17] BoundedErrorLog tracks exact total while strictly capping samples at 64.
        let mut err_log = BoundedErrorLog::default();
        for i in 0..1000 {
            err_log.record(format!("err-{i}"));
        }
        assert_eq!(err_log.total, 1000);
        assert_eq!(err_log.samples.len(), MAX_RECORDED_DAEMON_ERRORS);
        assert!(err_log.format_joined().contains("total=1000"));
    }

    #[tokio::test]
    async fn r6_main_audit_guard_verify_policy_paths_stdout_and_summary_coverage() {
        // 1. [R6-S-H1] Dropping ActiveTurnGuard without .release() (task panic/abort) taints
        //    assigned conn_id and prevents finalization; unassigned abort blocks all pending conns.
        {
            let state = Arc::new(StdMutex::new(SummaryFinalizeState::default()));
            {
                let mut st = state.lock().unwrap();
                st.pending_conns.insert(7);
                st.active_turns_by_conn.insert(7, 1);
            }
            let guard = ActiveTurnGuard {
                finalize_state: state.clone(),
                assigned_conn_id: Some(7),
                released: false,
            };
            drop(guard);
            let st = state.lock().unwrap();
            assert!(st.tainted_conns.contains(&7), "dropped active turn guard must taint conn");
            assert!(!st.pending_conns.contains(&7), "tainted conn must be removed from pending");
            assert!(st.active_turns_by_conn.is_empty());
        }
        {
            let state = Arc::new(StdMutex::new(SummaryFinalizeState::default()));
            {
                let mut st = state.lock().unwrap();
                st.pending_conns.insert(9);
                st.unassigned_active_turns = 1;
            }
            let guard = ActiveTurnGuard {
                finalize_state: state.clone(),
                assigned_conn_id: None,
                released: false,
            };
            drop(guard);
            let mut st = state.lock().unwrap();
            assert!(st.aborted_unassigned_turn);
            assert!(!st.has_ready_pending_conn());
            assert_eq!(st.pop_ready_pending_conn(), None);
        }

        // 2. [R6-S-M18] Timeout on a hanging pipe retains already-captured stdout bytes AND
        //    read errors are explicitly surfaced (never treated as clean EOF).
        {
            let (mut writer, reader) = tokio::io::duplex(4096);
            let shared = Arc::new(StdMutex::new(SharedStdoutCapture::default()));
            let shared_task = shared.clone();
            let mut reader_task = tokio::spawn(async move {
                read_bounded_and_drain_into(reader, 1024, shared_task).await;
            });
            writer.write_all(b"partial stdout before hang").await.unwrap();
            // Intentionally keep `writer` open so reader hangs past timeout.
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert!(
                timeout(Duration::from_millis(30), &mut reader_task)
                    .await
                    .is_err()
            );
            reader_task.abort();
            drop(writer);
            let g = shared.lock().unwrap();
            assert_eq!(g.captured, b"partial stdout before hang");
            assert!(!g.eof_reached);
        }
        {
            struct FailingReader(bool);
            impl tokio::io::AsyncRead for FailingReader {
                fn poll_read(
                    mut self: Pin<&mut Self>,
                    _cx: &mut TaskContext<'_>,
                    buf: &mut tokio::io::ReadBuf<'_>,
                ) -> Poll<std::io::Result<()>> {
                    if !self.0 {
                        self.0 = true;
                        buf.put_slice(b"before-io-err");
                        Poll::Ready(Ok(()))
                    } else {
                        Poll::Ready(Err(std::io::Error::other("synthetic pipe error")))
                    }
                }
            }
            let outcome = read_bounded_and_drain(FailingReader(false), 1024).await;
            assert_eq!(outcome.captured, b"before-io-err");
            assert!(outcome.incomplete);
            assert!(
                outcome
                    .read_error
                    .as_deref()
                    .is_some_and(|e| e.contains("synthetic pipe error"))
            );
        }

        // 3. [R6-S-M14 + R6-S-L2] Protected verifier pin cannot alias generated receipt/meta/audit/summary
        //    filenames (including custom --prefix), and --nullifier-db is rejected on `run` even
        //    with an external verifier.
        let base = std::env::temp_dir().join(format!("noldor-r6-main-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let ext: SocketAddr = "127.0.0.1:7443".parse().unwrap();
        for bad_name in [
            "wire-001.receipt.json",
            "wire-001.meta.json",
            "conn-001.audit.json",
            "conn-001.summary.receipt.json",
            "conn-001.audit.enc",
            "conn-001.audit.key",
        ] {
            let pin = base.join(bad_name);
            assert!(
                validate_run_path_config(&base, Some(ext), Some(&pin), None, None).is_err(),
                "pin aliasing generated filename {bad_name} must fail closed"
            );
        }
        let custom_pin = base.join("custom-042.receipt.json");
        assert!(
            validate_protected_inputs_against_generated_outputs(
                &base,
                "custom",
                &[("--verifier-pubkey", custom_pin.as_path())],
            )
            .is_err(),
            "custom --prefix pin collision must fail closed"
        );
        let distinct_db = base.join("external-nullifiers.json");
        assert!(
            validate_run_path_config(&base, Some(ext), None, Some(&distinct_db), None).is_err(),
            "run --nullifier-db must be rejected consistently even with external --verifier"
        );

        // 4. [R6-S-M15] Distinct non-UTF-8 Unix signing-key filenames produce distinct `.pqpub.json` paths.
        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt as _;
            let k1 = PathBuf::from(OsStr::from_bytes(b"/tmp/key-\xfe.pqkey.json"));
            let k2 = PathBuf::from(OsStr::from_bytes(b"/tmp/key-\xff.pqkey.json"));
            let p1 = pubkey_path_for_keyfile_os(&k1);
            let p2 = pubkey_path_for_keyfile_os(&k2);
            assert_ne!(p1, p2, "distinct non-UTF-8 key filenames must never collide");
            assert_eq!(p1.as_os_str().as_bytes(), b"/tmp/key-\xfe.pqpub.json");
            assert_eq!(p2.as_os_str().as_bytes(), b"/tmp/key-\xff.pqpub.json");
        }

        // 5. [R6-S-H8 + R6-S-M19] Standalone `cmd_verify --receipt` MUST reject Turn-1 assistant prefill
        //    under active policy, AND `--request-body-out` MUST NOT be written/overwritten if any check fails!
        let kp1 = PqDualKeypair::generate().unwrap();
        let kp2 = PqDualKeypair::generate().unwrap();
        let vk1_path = base.join("vk1.pqpub.json");
        std::fs::write(&vk1_path, serde_json::to_vec(&kp1.verifying_key()).unwrap()).unwrap();

        let prefill_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"FORCED_PREFILL"}]}"#;
        let ok_resp = br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"world"}]}"#;
        let prefill_rcpt = make_verifiable_test_receipt(
            &kp1,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            1,
            prefill_req,
            ok_resp,
        );
        let prefill_path = base.join("prefill.receipt.json");
        std::fs::write(&prefill_path, serde_json::to_vec(&prefill_rcpt).unwrap()).unwrap();
        let prefill_err = cmd_verify(
            Some(prefill_path),
            None,
            None,
            None,
            false,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk1_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            Some(PolicyPreset::FrontierHigh),
            Vec::new(),
            None,
            false,
        )
        .expect_err("standalone --receipt MUST reject Turn-1 assistant prefill under policy");
        let _ = prefill_err;

        // Deferred --request-body-out: valid receipt + failing chain (mismatched verifier key) must NOT overwrite existing export!
        let clean_req = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}]}"#;
        let clean_r1 = make_verifiable_test_receipt(
            &kp1,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            1,
            clean_req,
            ok_resp,
        );
        let bad_chain_r2 = make_verifiable_test_receipt(
            &kp2,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            2,
            clean_req,
            ok_resp,
        );
        let r1_path = base.join("clean_r1.receipt.json");
        let r2_path = base.join("bad_r2.receipt.json");
        let body_out = base.join("exported_req.json");
        std::fs::write(&r1_path, serde_json::to_vec(&clean_r1).unwrap()).unwrap();
        std::fs::write(&r2_path, serde_json::to_vec(&bad_chain_r2).unwrap()).unwrap();
        std::fs::write(&body_out, b"PREVIOUS_EXPORT_MUST_SURVIVE").unwrap();
        assert!(
            cmd_verify(
                Some(r1_path),
                None,
                None,
                None,
                false,
                None,
                None,
                None,
                "v1".to_string(),
                Some(vk1_path),
                false,
                vec![r2_path],
                None,
                Some(body_out.clone()),
                None,
                Vec::new(),
                None,
                false,
            )
            .is_err(),
            "mismatched chain key must fail cmd_verify"
        );
        assert_eq!(
            std::fs::read(&body_out).unwrap(),
            b"PREVIOUS_EXPORT_MUST_SURVIVE",
            "--request-body-out must NOT be overwritten when a later verify check fails"
        );

        // 6. [R6-N-M5] Summary-only audit coverage waives close-time report ONLY for signed
        //    strict_body_zk_all_turns == Some(true) and rejects mismatch when local strict was requested.
        let empty_sha384 = hex::encode(noldor::tls13::sha384_bytes(b""));
        let make_sum = |strict_all: Option<bool>| -> SignedSummaryReceipt {
            let mut p: noldor::summary::NoldorSummaryReceipt =
                serde_json::from_value(serde_json::json!({
                    "protocol": noldor::summary::SUMMARY_RECEIPT_PROTOCOL,
                    "noldor_version": env!("CARGO_PKG_VERSION"),
                    "assurance_tier": "api-provenance",
                    "host": "api.anthropic.com",
                    "conn_id": 1,
                    "timestamp_start_utc": "2026-12-09T00:00:00Z",
                    "timestamp_end_utc": "2026-12-09T00:00:01Z",
                    "tls_version": "TLSv1.3",
                    "cipher_suite": "TLS_AES_256_GCM_SHA384",
                    "key_exchange_group": "X25519MLKEM768",
                    "base_ot": "noldor-pq-mlkem1024-base-ot-v1",
                    "signature_scheme": "ML-DSA-87 + SLH-DSA-SHA2-256f",
                    "server_cert_leaf_sha384": "0".repeat(96),
                    "turns_count": 1,
                    "models_used": ["claude-opus-5-5"],
                    "min_reasoning_effort": "high",
                    "policy_verified": true,
                    "strict_anti_forcing_ok": true,
                    "pure_single_user_turn": true,
                    "all_turns_completed_2xx": true,
                    "had_session_abort_or_error": false,
                    "chain_verified": true,
                    "anti_body_tamper_ok": true,
                    "commit_before_decrypt": true,
                    "verifier_require_commit_before_decrypt": true,
                    "zero_retention": true,
                    "initial_prompt_sha384": empty_sha384,
                    "final_output_sha384": empty_sha384,
                    "transcript_merkle_root_sha384": hex::encode(noldor::summary::compute_merkle_root_sha384(&[])),
                }))
                .unwrap();
            p.strict_body_zk_all_turns = strict_all;
            SignedSummaryReceipt::sign(p, &kp1).unwrap()
        };
        let sum_path = base.join("conn-001.summary.receipt.json");
        assert!(
            verify_required_summary_audit_coverage(&[(sum_path.clone(), make_sum(Some(true)))], &[], true)
                .is_empty(),
            "signed strict_body_zk_all_turns=Some(true) may waive close-time audit report"
        );
        assert!(
            !verify_required_summary_audit_coverage(&[(sum_path.clone(), make_sum(Some(false)))], &[], true)
                .is_empty(),
            "signed strict_body_zk_all_turns=Some(false) with no audit report MUST fail even if local --strict-body-zk was requested"
        );
        assert!(
            !verify_required_summary_audit_coverage(&[(sum_path, make_sum(None))], &[], true)
                .is_empty(),
            "signed strict_body_zk_all_turns=None with no audit report MUST fail even if local --strict-body-zk was requested"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn r7_main_audit_status_protected_paths_redaction_strict_zk_pgid_expect_and_caps() {
        use tokio::io::AsyncReadExt as _;

        let base = std::env::temp_dir().join(format!("noldor-r7-main-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let kp = PqDualKeypair::generate().expect("generate kp");
        let vk_path = base.join("verifier.pqpub.json");
        std::fs::write(
            &vk_path,
            serde_json::to_vec(&kp.verifying_key()).expect("ser vk"),
        )
        .unwrap();

        // 1. [R7-S-H6] HTTP status line (upstream reason phrase) MUST be audited for PII/secrets
        //    before publication, AND duplicate JSON keys / over-budget SSE events MUST hard-block.
        let mut status_rcpt = make_verifiable_test_receipt(
            &kp,
            "api.anthropic.com",
            "POST /v1/messages HTTP/1.1",
            1,
            1,
            br#"{"messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"ok":true}"#,
        );
        status_rcpt.payload.response_status =
            "HTTP/1.1 200 OK status-reason-canary-777".to_string();
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["status-reason-canary-777".to_string()]);
        let (hard_pii, _) =
            audit_receipt_response_before_write_with_secrets(&guard, &status_rcpt, &[]);
        assert!(
            hard_pii.iter().any(|t| t.starts_with("forbidden_literal[")),
            "forbidden literal in HTTP response_status must hard-block: {hard_pii:?}"
        );
        let guard_off = PiiGuard::new(PiiMode::Off);
        let (hard_sec, _) = audit_receipt_response_before_write_with_secrets(
            &guard_off,
            &status_rcpt,
            &["status-reason-canary-777"],
        );
        assert!(
            hard_sec.iter().any(|t| t.starts_with("secret:turn_credential:")),
            "turn credential echoed in HTTP response_status must hard-block even in PiiMode::Off: {hard_sec:?}"
        );
        assert!(is_hard_block_response_audit_tag("response_duplicate_json_key"));
        assert!(is_hard_block_response_audit_tag("response_sse_event_over_budget"));

        // 2. [R7-S-H7] Case-insensitive protected filename matching catches differing case.
        for bad_upper in [
            "CONN-001.AUDIT.JSON",
            "WIRE-001.RECEIPT.JSON",
            "Wire-002.Meta.Json",
            "Conn-003.Summary.Receipt.Json",
            "CONN-004.AUDIT.ENC",
            "CONN-004.AUDIT.KEY",
        ] {
            assert!(
                is_generated_relay_output_filename_with_case(bad_upper, "wire", true),
                "case-insensitive matcher must flag {bad_upper}"
            );
        }
        assert!(
            paths_match_case_insensitive_in_same_dir(
                &base.join("conn-001.audit.json"),
                &base.join("CONN-001.AUDIT.JSON"),
            )
            .expect("same-dir case-insensitive check"),
            "differently cased filenames in same dir must match case-insensitively"
        );

        // 3. [R7-S-M4] Unsupported Content-Encoding error in pre-send scan MUST NOT echo token.
        let enc_err = decode_body_for_pre_send_scan(Some("secret-canary-enc-token"), b"{}")
            .expect_err("unsupported Content-Encoding must fail");
        let enc_err_msg = enc_err.to_string();
        assert!(
            enc_err_msg.contains("Content-Encoding")
                && !enc_err_msg.contains("secret-canary-enc-token"),
            "pre-send decode error must not echo raw Content-Encoding token: {enc_err_msg:?}"
        );

        // 4. [R7-S-M5 / R8-SC-H2] Captured CLI output MUST be zeroized and omitted on PII /
        //    secret-leak block OR incomplete response privacy audit.
        let mut leaked_out = "sensitive-model-response-xyz".to_string();
        let (opt_out, redacted) =
            redact_cli_output_on_security_block(&mut leaked_out, true, false, false);
        assert!(opt_out.is_none());
        assert!(redacted);
        assert!(leaked_out.is_empty());
        let mut unaudited_out = "unaudited-streamed-response".to_string();
        let (opt_unaudited, redacted_unaudited) =
            redact_cli_output_on_security_block(&mut unaudited_out, false, false, true);
        assert!(opt_unaudited.is_none());
        assert!(redacted_unaudited);
        assert!(unaudited_out.is_empty());
        let mut clean_out = "clean-model-response".to_string();
        let (opt_clean, redacted_clean) =
            redact_cli_output_on_security_block(&mut clean_out, false, false, false);
        assert_eq!(opt_clean.as_deref(), Some("clean-model-response"));
        assert!(!redacted_clean);

        // 5. [R7-S-M6 + R7-N-H2] `--require-strict-body-zk` parses and enforces both
        //    `strict_body_zk_all_turns == Some(true)` AND `anti_body_tamper_mode == Some("preventive-zk")`.
        let parsed_cli = Cli::try_parse_from([
            "noldor",
            "verify",
            "--summary-receipt",
            "conn-001.summary.receipt.json",
            "--verifier-pubkey",
            "verifier.pqpub.json",
            "--require-strict-body-zk",
        ])
        .expect("CLI must accept --require-strict-body-zk");
        match parsed_cli.cmd {
            Cmd::Verify {
                require_strict_body_zk,
                ..
            } => assert!(require_strict_body_zk),
            _ => panic!("expected Verify subcommand"),
        }

        let empty_sha384 = hex::encode(noldor::tls13::sha384_bytes(b""));
        let make_strict_sum = |strict_all: Option<bool>, mode: Option<&str>| -> PathBuf {
            let mut p: noldor::summary::NoldorSummaryReceipt =
                serde_json::from_value(serde_json::json!({
                    "protocol": noldor::summary::SUMMARY_RECEIPT_PROTOCOL,
                    "noldor_version": env!("CARGO_PKG_VERSION"),
                    "assurance_tier": "api-provenance",
                    "host": "api.anthropic.com",
                    "conn_id": 1,
                    "timestamp_start_utc": "2026-12-09T00:00:00Z",
                    "timestamp_end_utc": "2026-12-09T00:00:01Z",
                    "tls_version": "TLSv1.3",
                    "cipher_suite": "TLS_AES_256_GCM_SHA384",
                    "key_exchange_group": "X25519MLKEM768",
                    "base_ot": "noldor-pq-mlkem1024-base-ot-v1",
                    "signature_scheme": "ML-DSA-87 + SLH-DSA-SHA2-256f",
                    "server_cert_leaf_sha384": "0".repeat(96),
                    "turns_count": 1,
                    "models_used": ["claude-opus-5-5"],
                    "min_reasoning_effort": "high",
                    "policy_verified": true,
                    "strict_anti_forcing_ok": true,
                    "pure_single_user_turn": true,
                    "all_turns_completed_2xx": true,
                    "had_session_abort_or_error": false,
                    "chain_verified": true,
                    "anti_body_tamper_ok": true,
                    "commit_before_decrypt": true,
                    "verifier_require_commit_before_decrypt": true,
                    "zero_retention": true,
                    "initial_prompt_sha384": empty_sha384,
                    "final_output_sha384": empty_sha384,
                    "transcript_merkle_root_sha384": hex::encode(noldor::summary::compute_merkle_root_sha384(&[])),
                }))
                .unwrap();
            p.strict_body_zk_all_turns = strict_all;
            p.anti_body_tamper_mode = mode.map(str::to_string);
            let signed = SignedSummaryReceipt::sign(p, &kp).unwrap();
            let path = base.join(format!(
                "sum-{:?}-{:?}.receipt.json",
                strict_all,
                mode.unwrap_or("none")
            ));
            std::fs::write(&path, serde_json::to_vec(&signed).unwrap()).unwrap();
            path
        };
        let strict_ok_path = make_strict_sum(Some(true), Some("preventive-zk"));
        let relay_attested_path =
            make_strict_sum(Some(false), Some("relay-attested-close-audit"));
        let legacy_no_mode_path = make_strict_sum(Some(true), None);
        cmd_verify(
            None,
            Some(strict_ok_path),
            None,
            None,
            true,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect("preventive-zk + strict_body_zk_all_turns=Some(true) must pass --require-strict-body-zk");
        let err_mode = cmd_verify(
            None,
            Some(relay_attested_path),
            None,
            None,
            true,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path.clone()),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("relay-attested-close-audit summary MUST fail --require-strict-body-zk");
        assert!(err_mode.to_string().contains("STRICT_BODY_ZK_REQUIRED"));
        let err_legacy = cmd_verify(
            None,
            Some(legacy_no_mode_path),
            None,
            None,
            true,
            None,
            None,
            None,
            "v1".to_string(),
            Some(vk_path),
            false,
            Vec::new(),
            None,
            None,
            None,
            Vec::new(),
            None,
            false,
        )
        .expect_err("legacy summary missing anti_body_tamper_mode MUST fail --require-strict-body-zk");
        assert!(err_legacy.to_string().contains("STRICT_BODY_ZK_REQUIRED"));

        // 6. [R7-S-M8] Unix process-group cleanup keeps leader unreaped until killpg finishes.
        #[cfg(unix)]
        {
            let mut cmd = tokio::process::Command::new("/bin/sh");
            cmd.args(["-c", "sleep 30 & echo $!; exit 0"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .process_group(0);
            let mut child = cmd.spawn().expect("spawn test sh");
            let pgid = child
                .id()
                .and_then(|pid| libc::pid_t::try_from(pid).ok())
                .filter(|&p| p > 0);
            let mut out_pipe = child.stdout.take().expect("stdout pipe");
            let status = wait_for_child_keeping_pgid_pinned_until_kill(
                &mut child,
                pgid,
                std::future::pending::<()>(),
            )
            .await
            .expect("wait_for_child_keeping_pgid_pinned_until_kill");
            assert!(status.success(), "child leader should exit 0");
            // Because `killpg` killed the background `sleep 30` grandchild BEFORE reaping,
            // `out_pipe` MUST reach EOF promptly instead of hanging for 30s!
            let mut buf = Vec::new();
            timeout(Duration::from_secs(3), out_pipe.read_to_end(&mut buf))
                .await
                .expect("stdout pipe must hit EOF promptly after grandchild killpg")
                .expect("read stdout");
        }

        // 7. [R7-S-M9 + R7-H-M3] `read_http_request_with_expect` handles `Expect: 100-continue`,
        //    maps unsupported Expect to `ExpectationFailed`, and times out idle clients.
        {
            let (mut client, mut server) = tokio::io::duplex(4096);
            let client_task = tokio::spawn(async move {
                client
                    .write_all(
                        b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n",
                    )
                    .await
                    .unwrap();
                let mut interim = [0u8; 25];
                client.read_exact(&mut interim).await.unwrap();
                assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
                client.write_all(b"hello").await.unwrap();
                client.shutdown().await.unwrap();
            });
            let (_, body) = read_http_request_with_expect(
                &mut server,
                Some(Duration::from_secs(5)),
                Some(Duration::from_secs(5)),
            )
            .await
            .expect("100-continue request succeeds")
            .expect("request present");
            assert_eq!(body, b"hello");
            client_task.await.unwrap();
        }
        {
            let (mut client, mut server) = tokio::io::duplex(4096);
            client
                .write_all(
                    b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nExpect: unsupported-token\r\nContent-Length: 2\r\n\r\n",
                )
                .await
                .unwrap();
            let err = read_http_request_with_expect(
                &mut server,
                Some(Duration::from_secs(5)),
                Some(Duration::from_secs(5)),
            )
            .await
            .expect_err("unsupported Expect must return ExpectationFailed");
            assert!(matches!(err, HttpRequestReadError::ExpectationFailed));
        }
        {
            let (_client, mut server) = tokio::io::duplex(4096);
            let err = read_http_request_with_expect(
                &mut server,
                Some(Duration::from_millis(50)),
                Some(Duration::from_secs(1)),
            )
            .await
            .expect_err("stalled client must hit IdleTimeout");
            assert!(matches!(err, HttpRequestReadError::IdleTimeout));
        }

        // 8. [R7-S-M12] `BoundedAuditTracker::bounded()` caps retained memory at O(1) while
        //    preserving exact total/failure counts and prioritizing failures over passes.
        let mut tracker = BoundedAuditTracker::bounded();
        for cid in 1..=1000u64 {
            tracker.record(ConnectionAuditReport {
                conn_id: cid,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 1,
                turns_audited: 1,
                body_records_audited: 1,
                anti_body_tamper_ok: true,
                error: None,
            });
        }
        for cid in 1001..=1400u64 {
            tracker.record(ConnectionAuditReport {
                conn_id: cid,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 1,
                turns_audited: 0,
                body_records_audited: 0,
                anti_body_tamper_ok: false,
                error: Some("tampered".to_string()),
            });
        }
        assert_eq!(tracker.total_audited, 1400);
        assert_eq!(tracker.total_passed, 1000);
        assert_eq!(tracker.total_failed, 400);
        assert!(tracker.recent_samples.len() <= MAX_RETAINED_RELAY_AUDITS);
        assert_eq!(tracker.failed_samples.len(), MAX_RETAINED_RELAY_AUDITS);
        let fail_msgs = tracker.failed_error_messages();
        assert!(
            fail_msgs.iter().any(|m| m.contains("total_failed=400")),
            "failed summary must report suppressed count: {fail_msgs:?}"
        );

        // 9. [R7-N-M9] Running archive byte cap in `SummaryFinalizeState::try_record_local_audit_turn`
        //    taints and drops buffered turns immediately upon exceeding the budget.
        let mut st = SummaryFinalizeState::default();
        let make_entry = |turn_index: u64, payload_len: usize| LocalAuditTurnEntry {
            leaf: noldor::summary::TurnLeafRecord {
                turn_index,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: "a".repeat(96),
                response_body_sha384: "b".repeat(96),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: "c".repeat(96),
            },
            request_body_encoding: "plain".to_string(),
            request_body_zstd_b64: "A".repeat(payload_len),
            response_body_zstd_b64: "B".repeat(payload_len),
        };
        assert_eq!(
            st.try_record_local_audit_turn(9, "api.anthropic.com", false, make_entry(1, 200), 2048),
            Ok(true)
        );
        assert!(st.local_audit_turns.get(&9).is_some_and(|m| m.len() == 1));
        assert!(
            st.try_record_local_audit_turn(9, "api.anthropic.com", false, make_entry(2, 1200), 2048)
                .is_err(),
            "second turn exceeding running archive budget MUST fail closed"
        );
        assert!(st.tainted_conns.contains(&9));
        assert!(!st.local_audit_turns.contains_key(&9));
        assert!(!st.local_audit_bytes.contains_key(&9));
        assert_eq!(
            st.try_record_local_audit_turn(9, "api.anthropic.com", false, make_entry(3, 10), 2048),
            Ok(false),
            "tainted connection must ignore further turns"
        );

        // 10. [R7-S-L1] Truncated stdout capture sets `is_incomplete() == true` even on clean EOF.
        let truncated = SharedStdoutCapture {
            captured: vec![b'x'; 16],
            discarded: 1,
            read_error: None,
            eof_reached: true,
        };
        assert!(truncated.is_incomplete());
        let complete = SharedStdoutCapture {
            captured: vec![b'x'; 16],
            discarded: 0,
            read_error: None,
            eof_reached: true,
        };
        assert!(!complete.is_incomplete());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_pass8_cli_and_relay_hardening_regressions() {
        use noldor::protocol::base64_encode;
        use noldor::summary::{
            NoldorSummaryReceipt, TurnLeafRecord, compute_merkle_root_sha384,
            compute_turn_leaf_sha384,
        };
        use sha2::{Digest as _, Sha384};

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "noldor-pass8-main-{}-{unique}",
            std::process::id()
        ));
        create_private_output_dir(&base).expect("create pass8 temp dir");

        // 1. [R8-SC-H1] Exclusive non-blocking output-directory lock in `cmd_run`.
        {
            let lock_dir = base.join("run_lock_dir");
            create_private_output_dir(&lock_dir).expect("create lock_dir");
            let lock1 =
                acquire_out_dir_exclusive_lock(&lock_dir).expect("first exclusive out_dir lock");
            let lock_file = lock_dir.join(".noldor-run.lock");
            assert!(lock_file.is_file());
            #[cfg(unix)]
            {
                let mode = std::fs::symlink_metadata(&lock_file)
                    .expect("stat lockfile")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o600, "lockfile must be strictly 0600");
            }
            let err_second = acquire_out_dir_exclusive_lock(&lock_dir)
                .expect_err("concurrent acquisition on same out_dir MUST fail fast");
            assert!(
                err_second.to_string().contains("already locked"),
                "unexpected lock error: {err_second}"
            );
            drop(lock1);
            let _lock2 = acquire_out_dir_exclusive_lock(&lock_dir)
                .expect("re-acquiring out_dir lock after drop must succeed");
            assert!(is_generated_relay_output_filename(".noldor-run.lock", "wire"));
        }

        // 2. [R8-SC-H2] Incomplete/aborted response audit guard latches `any_incomplete` and
        //    forces `cli_output` suppression.
        {
            let in_flight = Arc::new(AtomicUsize::new(0));
            let any_incomplete = Arc::new(AtomicBool::new(false));

            // 2a. Clean completion decrements counter without latching `any_incomplete`.
            let g1 = ResponseAuditGuard::enter_raw(in_flight.clone(), any_incomplete.clone());
            assert_eq!(in_flight.load(Ordering::SeqCst), 1);
            g1.complete();
            assert_eq!(in_flight.load(Ordering::SeqCst), 0);
            assert!(!any_incomplete.load(Ordering::SeqCst));

            // 2b. Unstreamed turn error (`!wrote_any`) decrements without latching.
            let g2 = ResponseAuditGuard::enter_raw(in_flight.clone(), any_incomplete.clone());
            g2.mark_unstreamed();
            assert_eq!(in_flight.load(Ordering::SeqCst), 0);
            assert!(!any_incomplete.load(Ordering::SeqCst));

            // 2c. Dropping without completing (aborted/panicked task) latches `any_incomplete`.
            {
                let _aborted_guard =
                    ResponseAuditGuard::enter_raw(in_flight.clone(), any_incomplete.clone());
                assert_eq!(in_flight.load(Ordering::SeqCst), 1);
            }
            assert_eq!(in_flight.load(Ordering::SeqCst), 0);
            assert!(any_incomplete.load(Ordering::SeqCst));

            let mut cli_out = "secret-unaudited-model-output".to_string();
            let (final_out, redacted) = redact_cli_output_on_security_block(
                &mut cli_out,
                false,
                false,
                in_flight.load(Ordering::SeqCst) > 0 || any_incomplete.load(Ordering::SeqCst),
            );
            assert!(final_out.is_none());
            assert!(redacted);
            assert!(cli_out.is_empty());
        }

        // 3. [R8-SC-M3] `response_json_limit_exceeded` is classified as a hard-block response tag.
        assert!(is_hard_block_response_audit_tag("response_json_limit_exceeded"));

        // 4. [R8-SC-M5] `sanitize_local_http_request` never leaks arbitrary header names in errors.
        {
            let secret = "r8-header-canary-xyz";
            let guard = PiiGuard::new(PiiMode::Scrub)
                .with_forbidden_literals(vec![secret.to_string()]);
            let mut raw_head = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nX-Arbitrary-{secret}: {{\"a\":1,\"a\":2}}\r\nContent-Length: 2\r\n\r\n"
            )
            .into_bytes();
            let err = sanitize_local_http_request(&mut raw_head, b"{}".to_vec(), &guard)
                .expect_err("duplicate-key JSON header must fail closed");
            let err_s = format!("{err:#}");
            assert!(
                err_s.contains("header #2") && !err_s.to_ascii_lowercase().contains(secret),
                "HTTP header sanitization error must not echo arbitrary header name: {err_s}"
            );
        }

        // 5. [R8-SC-M10] `BoundedAuditTracker` single-consumption cursor prevents replay
        //    overcounting on 257+ sequential passing connections.
        {
            let make_pass = |cid: u64| ConnectionAuditReport {
                conn_id: cid,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 1,
                turns_audited: 1,
                body_records_audited: 1,
                anti_body_tamper_ok: true,
                error: None,
            };
            let mut daemon_audits: Vec<ConnectionAuditReport> = (1..=257).map(make_pass).collect();
            let mut tracker = BoundedAuditTracker::bounded();
            assert_eq!(tracker.consume_daemon_audits(&daemon_audits), 257);
            assert_eq!(tracker.total_audited, 257);
            assert_eq!(tracker.total_passed, 257);
            assert_eq!(tracker.total_failed, 0);
            assert_eq!(tracker.recent_samples.len(), MAX_RETAINED_RELAY_AUDITS);

            // Re-consuming the exact same lifetime slice MUST NOT replay evicted IDs or overcount!
            assert_eq!(tracker.consume_daemon_audits(&daemon_audits), 0);
            assert_eq!(tracker.total_audited, 257);
            assert_eq!(tracker.total_passed, 257);
            assert_eq!(tracker.total_failed, 0);

            // Appending a new failed report consumes ONLY index 257.
            daemon_audits.push(ConnectionAuditReport {
                conn_id: 258,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 1,
                turns_audited: 0,
                body_records_audited: 0,
                anti_body_tamper_ok: false,
                error: Some("tampered".to_string()),
            });
            assert_eq!(tracker.consume_daemon_audits(&daemon_audits), 1);
            assert_eq!(tracker.total_audited, 258);
            assert_eq!(tracker.total_passed, 257);
            assert_eq!(tracker.total_failed, 1);
        }

        // 6. [R8-SC-M11] Aggregate buffered archive byte cap in `SummaryFinalizeState` fails
        //    closed cleanly across pending closed connections while preserving the in-flight gate.
        {
            let mut st = SummaryFinalizeState::default();
            st.unassigned_active_turns = 1;
            let make_entry = |turn_index: u64, payload_len: usize| LocalAuditTurnEntry {
                leaf: TurnLeafRecord {
                    turn_index,
                    request_line: "POST /v1/messages HTTP/1.1".to_string(),
                    request_body_sha384: "a".repeat(96),
                    response_body_sha384: "b".repeat(96),
                    canonical_model: "claude-opus-5-5".to_string(),
                    reasoning_effort: "high".to_string(),
                    tool_calls_digest_sha384: "c".repeat(96),
                },
                request_body_encoding: "plain".to_string(),
                request_body_zstd_b64: "A".repeat(payload_len),
                response_body_zstd_b64: "B".repeat(payload_len),
            };
            // Each connection is ~1,200 B (< 4,096 per-conn cap), aggregate cap = 2,600 B.
            assert_eq!(
                st.try_record_local_audit_turn_with_caps(
                    1,
                    "api.anthropic.com",
                    false,
                    make_entry(1, 150),
                    4096,
                    2600,
                ),
                Ok(true)
            );
            assert_eq!(
                st.try_record_local_audit_turn_with_caps(
                    2,
                    "api.anthropic.com",
                    false,
                    make_entry(1, 150),
                    4096,
                    2600,
                ),
                Ok(true)
            );
            st.pending_conns.insert(1);
            st.pending_conns.insert(2);
            // In-flight gate MUST remain active while `unassigned_active_turns > 0`.
            assert!(!st.conn_can_finalize(1));
            assert!(!st.has_ready_pending_conn());

            let overflow = st
                .try_record_local_audit_turn_with_caps(
                    3,
                    "api.anthropic.com",
                    false,
                    make_entry(1, 150),
                    4096,
                    2600,
                )
                .expect_err("third connection exceeding aggregate cap MUST fail closed");
            assert!(matches!(overflow, ArchiveBudgetOverflow::Aggregate { .. }));
            assert!(st.tainted_conns.contains(&3));
            assert!(!st.local_audit_turns.contains_key(&3));
            let expected_sum: usize = st.local_audit_bytes.values().copied().sum();
            assert_eq!(st.total_buffered_archive_bytes, expected_sum);

            // Releasing conn 1 frees its aggregate budget so conn 4 succeeds.
            let _ = st.remove_conn_audit_buffers(1);
            assert_eq!(
                st.try_record_local_audit_turn_with_caps(
                    4,
                    "api.anthropic.com",
                    false,
                    make_entry(1, 150),
                    4096,
                    2600,
                ),
                Ok(true)
            );
        }

        // 7. [R8-SC-M12 / R8-NS-M3 / R8-NS-L14] `cmd_reveal` reads pinned generation bundle
        //    under shared lock and refuses `--out` targeting the manifest OR writer lockfile.
        {
            let rev_dir = base.join("reveal_manifest_protect");
            create_private_output_dir(&rev_dir).expect("create rev_dir");
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let req = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;
            let resp =
                br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}]}"#;
            let leaf = TurnLeafRecord {
                turn_index: 1,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: hex::encode(Sha384::digest(req)),
                response_body_sha384: hex::encode(Sha384::digest(resp)),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: hex::encode(Sha384::digest(b"")),
            };
            let merkle_root = hex::encode(compute_merkle_root_sha384(&[
                compute_turn_leaf_sha384(&leaf),
            ]));
            let req_zstd = zstd::encode_all(req.as_slice(), 3).expect("zstd req");
            let resp_zstd = zstd::encode_all(resp.as_slice(), 3).expect("zstd resp");
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.anthropic.com".to_string(),
                conn_id: 1,
                turns: vec![LocalAuditTurnEntry {
                    leaf,
                    request_body_encoding: "plain".to_string(),
                    request_body_zstd_b64: base64_encode(&req_zstd),
                    response_body_zstd_b64: base64_encode(&resp_zstd),
                }],
            };
            let summary_payload = NoldorSummaryReceipt {
                protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
                noldor_version: env!("CARGO_PKG_VERSION").to_string(),
                assurance_tier: AssuranceTier::PureInference,
                host: "api.anthropic.com".to_string(),
                conn_id: 1,
                timestamp_start_utc: "2026-12-10T00:00:00Z".to_string(),
                timestamp_end_utc: "2026-12-10T00:00:01Z".to_string(),
                tls_version: "TLSv1.3".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
                signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
                server_cert_leaf_sha384: "0".repeat(96),
                turns_count: 1,
                models_used: vec!["claude-opus-5-5".to_string()],
                min_reasoning_effort: Some("high".to_string()),
                policy_verified: true,
                strict_anti_forcing_ok: true,
                pure_single_user_turn: true,
                all_turns_completed_2xx: true,
                had_session_abort_or_error: false,
                chain_verified: true,
                anti_body_tamper_ok: true,
                anti_body_tamper_mode: Some("preventive-zk".to_string()),
                strict_body_zk_all_turns: Some(true),
                tool_calls_seen: None,
                tools_seen: Some(false),
                commit_before_decrypt: true,
                verifier_require_commit_before_decrypt: true,
                zero_retention: true,
                task_id: None,
                account_nullifier_sha384: None,
                nullifier_source: None,
                initial_prompt_sha384: hex::encode(Sha384::digest(b"hi")),
                initial_prompt_text: Some("hi".to_string()),
                final_output_sha384: hex::encode(Sha384::digest(b"ok")),
                final_output_text: Some("ok".to_string()),
                transcript_merkle_root_sha384: merkle_root,
                repo_commit_sha: None,
                tee_attestation: None,
            };
            let signed_summary =
                SignedSummaryReceipt::sign(summary_payload, &kp).expect("sign summary");
            let sum_path = rev_dir.join("conn-001.summary.receipt.json");
            let enc_path = rev_dir.join("conn-001.audit.enc");
            let key_path = rev_dir.join("conn-001.audit.key");
            persist_summary_and_audit_bundle(
                &archive,
                &signed_summary,
                &sum_path,
                &enc_path,
                &key_path,
            )
            .expect("persist atomic generation bundle");

            let (manifest_path, lock_path) = generation_manifest_and_lock_paths(&sum_path)
                .expect("manifest & lock paths for conn-001");
            assert!(manifest_path.is_file(), "generation manifest must exist");
            let manifest_before = std::fs::read(&manifest_path).expect("read manifest");

            cmd_reveal(
                sum_path.clone(),
                enc_path.clone(),
                key_path.clone(),
                vec![1],
                manifest_path.clone(),
            )
            .expect_err("cmd_reveal MUST refuse to overwrite generation manifest");
            assert_eq!(
                std::fs::read(&manifest_path).expect("re-read manifest"),
                manifest_before,
                "generation manifest must remain untouched"
            );

            cmd_reveal(
                sum_path.clone(),
                enc_path.clone(),
                key_path.clone(),
                vec![1],
                lock_path,
            )
            .expect_err("cmd_reveal MUST refuse to overwrite writer lockfile");

            let out_ok = rev_dir.join("revealed.ok.json");
            cmd_reveal(sum_path, enc_path, key_path, vec![1], out_ok.clone())
                .expect("cmd_reveal to distinct output path must succeed");
            assert!(out_ok.is_file());
        }

        // 8. [R8-SC-M13] `wait_for_child_with_waitid_fn` keeps `shutdown_fut` active inside
        //    the `ENOSYS` fallback branch and terminates/reaps the child cleanly.
        #[cfg(unix)]
        {
            let mut cmd = tokio::process::Command::new("/bin/sleep");
            cmd.arg("60")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .process_group(0);
            let mut child = cmd.spawn().expect("spawn sleep child");
            let pgid = child
                .id()
                .and_then(|pid| libc::pid_t::try_from(pid).ok())
                .expect("child pgid");
            let shutdown = Arc::new(Notify::new());
            let shutdown_trigger = shutdown.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                shutdown_trigger.notify_one();
            });
            let shutdown_fut = shutdown.notified();
            tokio::pin!(shutdown_fut);
            let status = timeout(
                Duration::from_secs(3),
                wait_for_child_with_waitid_fn(&mut child, pgid, shutdown_fut, |_| {
                    Err(std::io::Error::from_raw_os_error(libc::ENOSYS))
                }),
            )
            .await
            .expect("ENOSYS fallback must wake on shutdown instead of hanging 60s")
            .expect("wait_for_child_with_waitid_fn ENOSYS shutdown");
            assert!(
                !status.success(),
                "killed sleep child must report non-zero signal status"
            );
        }

        // 9. [R8-SC-M14] `Cmd::Run --verifier-pubkey` requires `--verifier` in Clap AND in
        //    `validate_run_path_config`.
        {
            assert!(
                Cli::try_parse_from([
                    "noldor",
                    "run",
                    "--provider",
                    "claude",
                    "--prompt",
                    "hello",
                    "--out-dir",
                    "/tmp/out",
                    "--verifier-pubkey",
                    "/tmp/verifier.pqpub.json",
                ])
                .is_err(),
                "Cmd::Run --verifier-pubkey without --verifier MUST be rejected by Clap"
            );
            assert!(
                Cli::try_parse_from([
                    "noldor",
                    "run",
                    "--provider",
                    "claude",
                    "--prompt",
                    "hello",
                    "--out-dir",
                    "/tmp/out",
                    "--verifier",
                    "127.0.0.1:7443",
                    "--verifier-pubkey",
                    "/tmp/verifier.pqpub.json",
                ])
                .is_ok(),
                "Cmd::Run --verifier-pubkey WITH --verifier must parse cleanly"
            );
            let distinct_pin = base.join("other-verifier.pqpub.json");
            assert!(
                validate_run_path_config(&base, None, Some(&distinct_pin), None, None).is_err(),
                "validate_run_path_config must reject --verifier-pubkey without --verifier"
            );
        }

        // 10. [R8-NS-M7] `load_revealed_turns_bundle` enforces `parse_revealed_turns_bundle_bounded`
        //     pre-scan rejecting oversized escaped short metadata strings before Serde allocation.
        {
            let bad_bundle_path = base.join("oversized-escaped-revealed.json");
            let oversized_escaped_proto = "\\u0061".repeat(600);
            let bad_json = format!(
                "{{\"protocol\":\"{oversized_escaped_proto}\",\"summary_merkle_root_sha384\":\"{}\",\"revealed_turns\":[]}}",
                "0".repeat(96)
            );
            std::fs::write(&bad_bundle_path, bad_json.as_bytes()).expect("write bad bundle");
            load_revealed_turns_bundle(&bad_bundle_path).expect_err(
                "load_revealed_turns_bundle MUST reject oversized escaped metadata string via bounded pre-scan",
            );
        }

        // 11. [R8-NS-M9] `is_summary_eligible_primary_receipt` matches Verifier's positive
        //     generation-route eligibility (excluding `/v1/embeddings` and non-generation WS routes).
        {
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let embeddings_rcpt = make_test_receipt_with_host(
                &kp,
                "api.openai.com",
                "POST /v1/embeddings HTTP/1.1",
                1,
                false,
            );
            assert!(is_primary_inference_receipt(&embeddings_rcpt));
            assert!(
                !is_summary_eligible_primary_receipt(&embeddings_rcpt.payload),
                "/v1/embeddings must NOT enter Relay's local summary archive"
            );

            let responses_rcpt = make_test_receipt_with_host(
                &kp,
                "api.openai.com",
                "POST /v1/responses HTTP/1.1",
                1,
                false,
            );
            assert!(is_summary_eligible_primary_receipt(&responses_rcpt.payload));

            let claude_rcpt = make_test_receipt_with_host(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                false,
            );
            assert!(is_summary_eligible_primary_receipt(&claude_rcpt.payload));

            let ws_codex_rcpt = make_test_receipt_with_host(
                &kp,
                "chatgpt.com",
                "WS /backend-api/codex/responses HTTP/1.1",
                1,
                false,
            );
            assert!(is_summary_eligible_primary_receipt(&ws_codex_rcpt.payload));

            let ws_other_rcpt = make_test_receipt_with_host(
                &kp,
                "chatgpt.com",
                "WS /backend-api/codex/other HTTP/1.1",
                1,
                false,
            );
            assert!(
                !is_summary_eligible_primary_receipt(&ws_other_rcpt.payload),
                "non-generation WS route must NOT enter Relay's local summary archive"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_r9_cli_and_sandbox_hardening_fixes() {
        use noldor::protocol::base64_encode;
        use noldor::summary::{
            NoldorSummaryReceipt, TurnLeafRecord, compute_merkle_root_sha384,
            compute_turn_leaf_sha384,
        };
        use sha2::{Digest as _, Sha384};

        let base = std::env::temp_dir().join(format!(
            "noldor-r9-main-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        create_private_output_dir(&base).expect("create r9 test base dir");

        // 1. [R9-SC-H1] `filter_child_stderr_after_audit` suppresses and zeroizes child stderr
        //    on PII/secret/incomplete-audit blocks OR when stderr itself contains forbidden PII,
        //    and forwards clean stderr when all audits pass.
        {
            let guard = PiiGuard::new(PiiMode::Scrub)
                .with_forbidden_literals(vec!["canary-r9-stderr-secret".to_string()]);
            let mut leaked_on_block = b"Codex prompt: sensitive text".to_vec();
            let (out_block, reason_block) =
                filter_child_stderr_after_audit(&guard, &mut leaked_on_block, true, false, false);
            assert!(out_block.is_none());
            assert!(reason_block.is_some());
            assert!(leaked_on_block.is_empty());

            let mut leaked_on_incomplete = b"Codex output before timeout".to_vec();
            let (out_inc, reason_inc) = filter_child_stderr_after_audit(
                &guard,
                &mut leaked_on_incomplete,
                false,
                false,
                true,
            );
            assert!(out_inc.is_none());
            assert!(reason_inc.is_some());

            let mut stderr_with_pii = b"User prompt echoed: canary-r9-stderr-secret".to_vec();
            let (out_pii, reason_pii) =
                filter_child_stderr_after_audit(&guard, &mut stderr_with_pii, false, false, false);
            assert!(out_pii.is_none());
            assert!(
                reason_pii
                    .as_deref()
                    .is_some_and(|r| r.contains("forbidden_literal[user:0]"))
            );

            let mut clean_stderr = b"codex: completed in 0.4s\n".to_vec();
            let (out_clean, reason_clean) =
                filter_child_stderr_after_audit(&guard, &mut clean_stderr, false, false, false);
            assert_eq!(out_clean.as_deref(), Some(b"codex: completed in 0.4s\n".as_slice()));
            assert!(reason_clean.is_none());
        }

        // 2. [R9-SC-H3] `audit_receipt_response_before_write_with_typed_secrets` distinguishes
        //    request `Cookie` (detecting a later cookie named `Path` split across SSE deltas)
        //    from response `Set-Cookie` attributes.
        {
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let sse_resp = concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PathValPart1\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PathValPart2\"}}]}\n\n"
            );
            let rcpt = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#,
                sse_resp.as_bytes(),
            );
            let guard_off = PiiGuard::new(PiiMode::Off);
            let req_cookie = TypedSecretSlice {
                header_name: "cookie",
                value: b"sid=short; Path=PathValPart1PathValPart2",
            };
            let (hard_req, _) = audit_receipt_response_before_write_with_typed_secrets(
                &guard_off,
                &rcpt.payload,
                &[req_cookie],
            );
            assert!(
                hard_req
                    .iter()
                    .any(|t| t.starts_with("secret:turn_credential:")),
                "request Cookie named Path split across SSE receipt body MUST hard-block: {hard_req:?}"
            );

            let resp_set_cookie = TypedSecretSlice {
                header_name: "set-cookie",
                value: b"sid=DifferentRealSecret99; Path=PathValPart1PathValPart2; HttpOnly",
            };
            let (hard_set_cookie, _) = audit_receipt_response_before_write_with_typed_secrets(
                &guard_off,
                &rcpt.payload,
                &[resp_set_cookie],
            );
            assert!(
                hard_set_cookie.is_empty(),
                "response Set-Cookie Path attribute must NOT false-positive: {hard_set_cookie:?}"
            );
        }

        // 3. [R9-SC-H5] `drain_conn_handles_with_deadline` awaits aborted timed-out tasks before
        //    returning AND latches `any_incomplete_response_audit = true` so stdout/stderr are
        //    suppressed even if a task held an in-flight audit guard.
        {
            struct MarkDroppedOnCancel(Arc<AtomicBool>);
            impl Drop for MarkDroppedOnCancel {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::SeqCst);
                }
            }
            let task_dropped = Arc::new(AtomicBool::new(false));
            let task_dropped_clone = task_dropped.clone();
            let in_flight = Arc::new(AtomicUsize::new(0));
            let any_incomplete = Arc::new(AtomicBool::new(false));
            let in_flight_clone = in_flight.clone();
            let any_incomplete_clone = any_incomplete.clone();
            let slow_handle = tokio::spawn(async move {
                let _drop_marker = MarkDroppedOnCancel(task_dropped_clone);
                let _guard = ResponseAuditGuard::enter_raw(in_flight_clone, any_incomplete_clone);
                tokio::time::sleep(Duration::from_secs(60)).await;
            });
            // Let the spawned task enter its await point.
            tokio::time::sleep(Duration::from_millis(20)).await;
            let mut audit_errs = Vec::new();
            let had_problem = drain_conn_handles_with_deadline(
                vec![slow_handle],
                tokio::time::Instant::now() + Duration::from_millis(30),
                &mut audit_errs,
                &any_incomplete,
            )
            .await;
            assert!(had_problem);
            assert!(
                task_dropped.load(Ordering::SeqCst),
                "aborted timed-out connection task MUST be fully joined/dropped before returning"
            );
            assert!(
                any_incomplete.load(Ordering::SeqCst),
                "timed-out connection task MUST latch any_incomplete_response_audit"
            );
            assert_eq!(in_flight.load(Ordering::SeqCst), 0);
            assert!(!audit_errs.is_empty());
        }

        // 4. [R9-SC-M3] `SummaryFinalizeState` keeps the aggregate archive byte reservation alive
        //    across checkout until `ReservedConnAuditBuffers` actually drops.
        {
            let state = Arc::new(StdMutex::new(SummaryFinalizeState::default()));
            let make_entry = |turn_index: u64, payload_len: usize| LocalAuditTurnEntry {
                leaf: TurnLeafRecord {
                    turn_index,
                    request_line: "POST /v1/messages HTTP/1.1".to_string(),
                    request_body_sha384: "a".repeat(96),
                    response_body_sha384: "b".repeat(96),
                    canonical_model: "claude-opus-5-5".to_string(),
                    reasoning_effort: "high".to_string(),
                    tool_calls_digest_sha384: "c".repeat(96),
                },
                request_body_encoding: "plain".to_string(),
                request_body_zstd_b64: "A".repeat(payload_len),
                response_body_zstd_b64: "B".repeat(payload_len),
            };
            {
                let mut st = state.lock().unwrap();
                assert_eq!(
                    st.try_record_local_audit_turn_with_caps(
                        1,
                        "api.anthropic.com",
                        false,
                        make_entry(1, 200),
                        4096,
                        2000,
                    ),
                    Ok(true)
                );
            }
            let reserved = {
                let mut st = state.lock().unwrap();
                st.take_conn_audit_buffers_reserved_locked(1, &state)
                    .expect("checkout conn 1 reserved buffers")
            };
            // While `reserved` is STILL live, conn 2 MUST see conn 1's reserved bytes and fail!
            {
                let mut st = state.lock().unwrap();
                assert_eq!(st.total_buffered_archive_bytes, 0);
                assert!(st.in_flight_finalize_archive_bytes > 0);
                let overflow = st
                    .try_record_local_audit_turn_with_caps(
                        2,
                        "api.anthropic.com",
                        false,
                        make_entry(1, 200),
                        4096,
                        2000,
                    )
                    .expect_err("aggregate cap MUST count checked-out live archive buffers");
                assert!(matches!(overflow, ArchiveBudgetOverflow::Aggregate { .. }));
            }
            // Dropping `reserved` frees the reservation so conn 3 succeeds cleanly.
            drop(reserved);
            {
                let mut st = state.lock().unwrap();
                assert_eq!(st.in_flight_finalize_archive_bytes, 0);
                assert_eq!(
                    st.try_record_local_audit_turn_with_caps(
                        3,
                        "api.anthropic.com",
                        false,
                        make_entry(1, 200),
                        4096,
                        2000,
                    ),
                    Ok(true)
                );
            }
        }

        // 5. [R9-SC-M4] `BoundedAuditTracker::ingest_drained_audits` retains O(1) memory across
        //    incremental drains while maintaining exact lifetime pass/fail counters.
        {
            let mut tracker = BoundedAuditTracker::bounded();
            for batch_idx in 0..10u64 {
                let mut batch = Vec::new();
                for offset in 0..50u64 {
                    let cid = batch_idx * 50 + offset + 1;
                    let ok = cid % 100 != 0;
                    batch.push(make_test_audit(cid, ok, (!ok).then_some("tampered")));
                }
                assert_eq!(tracker.ingest_drained_audits(batch), 50);
            }
            assert_eq!(tracker.total_audited, 500);
            assert_eq!(tracker.total_failed, 5);
            assert_eq!(tracker.total_passed, 495);
            assert!(tracker.recent_samples.len() <= MAX_RETAINED_RELAY_AUDITS);
            assert_eq!(tracker.failed_samples.len(), 5);
        }

        // 6. [R9-SC-M5] `verify_run_receipts_incremental` verifies mixed non-primary + primary
        //    receipts incrementally without cloning or retaining decoded bodies.
        {
            let inc_dir = base.join("inc_verify");
            create_private_output_dir(&inc_dir).expect("create inc_dir");
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let vk = kp.verifying_key();

            let non_primary = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages/count_tokens HTTP/1.1",
                1,
                1,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#,
                br#"{"input_tokens":5}"#,
            );
            let mut primary_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#,
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"hello"}]}"#,
            )
            .payload;
            primary_payload.strict_body_zk = false;
            let primary = SignedReceipt::sign(primary_payload, &kp).expect("sign primary");

            let p1 = inc_dir.join("wire-001.receipt.json");
            let p2 = inc_dir.join("wire-002.receipt.json");
            write_private_output_file(&p1, &serde_json::to_vec(&non_primary).unwrap()).unwrap();
            write_private_output_file(&p2, &serde_json::to_vec(&primary).unwrap()).unwrap();

            let mp = ModelPolicy::from_parts(None, &["claude-opus-5-5".to_string()], None)
                .unwrap()
                .unwrap();
            let mut policy_errs = BoundedErrorLog::default();
            let res = verify_run_receipts_incremental(
                &[(1, p1), (2, p2)],
                &vk,
                Some(&mp),
                false,
                &mut policy_errs,
            )
            .expect("incremental offline receipt verification");
            assert_eq!(res.total_receipts_count, 2);
            assert!(res.policy_checked_any);
            assert!(policy_errs.is_empty(), "unexpected policy errs: {:?}", policy_errs);
            assert!(res.required_audit_conn_ids.contains(&1));
            assert!(
                res.chain_report
                    .as_ref()
                    .is_some_and(|c| c.chain_verified && c.receipts_verified == 1)
            );
        }

        // 7. [R9-SC-M6] Under `waitid` `ENOSYS`, normal leader exit MUST still terminate lingering
        //    descendants in the owned process group BEFORE reaping.
        #[cfg(unix)]
        {
            let pid_file = base.join("helper_descendant.pid");
            let script = format!(
                "sleep 60 </dev/null >/dev/null 2>&1 & echo $! > '{}'; exit 0",
                pid_file.display()
            );
            let mut cmd = tokio::process::Command::new("/bin/sh");
            cmd.args(["-c", &script])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .process_group(0);
            let mut child = cmd.spawn().expect("spawn shell leader with descendant");
            let pgid = child
                .id()
                .and_then(|pid| libc::pid_t::try_from(pid).ok())
                .expect("child pgid");
            let shutdown = Arc::new(Notify::new());
            let shutdown_fut = shutdown.notified();
            tokio::pin!(shutdown_fut);
            let status = timeout(
                Duration::from_secs(5),
                wait_for_child_with_waitid_fn(&mut child, pgid, shutdown_fut, |_| {
                    Err(std::io::Error::from_raw_os_error(libc::ENOSYS))
                }),
            )
            .await
            .expect("ENOSYS normal exit must complete promptly")
            .expect("wait_for_child_with_waitid_fn ENOSYS normal exit");
            assert!(status.success(), "leader shell should exit 0");

            let helper_pid: libc::pid_t = std::fs::read_to_string(&pid_file)
                .expect("read helper pid file")
                .trim()
                .parse()
                .expect("parse helper pid");
            let mut helper_dead = false;
            for _ in 0..30 {
                let rc = unsafe { libc::kill(helper_pid, 0) };
                if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                    helper_dead = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            if !helper_dead {
                unsafe {
                    libc::kill(helper_pid, libc::SIGKILL);
                }
            }
            assert!(
                helper_dead,
                "ENOSYS fallback MUST kill descendant helper pid {helper_pid} on normal leader exit"
            );
        }

        // 8. [R9-SC-M7] `--source-profile` is rejected upfront for `RunProvider::Agy` so
        //    Antigravity credentials and PII hints never diverge.
        {
            let prof = base.join("custom_profile");
            assert!(validate_run_provider_profile_config(RunProvider::Agy, Some(&prof)).is_err());
            assert!(validate_run_provider_profile_config(RunProvider::Agy, None).is_ok());
            assert!(validate_run_provider_profile_config(RunProvider::Codex, Some(&prof)).is_ok());
            assert!(validate_run_provider_profile_config(RunProvider::Claude, Some(&prof)).is_ok());
        }

        // 9. [R9-SC-M9 & R9-SC-H4] `.noldor-run.lock` is reserved in `write_private_output_file`
        //    (case-insensitively on macOS/Windows) and rejected by `cmd_reveal --out`.
        {
            let lock_dir = base.join("reserved_run_lock");
            create_private_output_dir(&lock_dir).expect("create lock_dir");
            let _active_lock = acquire_out_dir_exclusive_lock(&lock_dir).expect("acquire lock");
            let lock_file = lock_dir.join(RUN_LOCK_FILENAME);
            assert!(
                write_private_output_file(&lock_file, b"clobber").is_err(),
                "write_private_output_file MUST reject .noldor-run.lock"
            );
            assert!(is_reserved_run_lock_filename_with_case(
                &lock_dir.join(".NOLDOR-RUN.LOCK"),
                true
            ));
            assert!(!is_reserved_run_lock_filename_with_case(
                &lock_dir.join(".NOLDOR-RUN.LOCK"),
                false
            ));
            // Second lock attempt while held fails cleanly (protects both `run` and `relay`).
            let err_second = acquire_out_dir_exclusive_lock(&lock_dir)
                .expect_err("second exclusive lock on active dir must fail");
            assert!(err_second.to_string().contains("already locked"));
        }

        // 10. [R9-SC-L2] `acquire_out_dir_exclusive_lock` requires `st_nlink == 1` BEFORE
        //     calling `fchmod(0o600)`, leaving a hard-linked same-owner file's mode untouched.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let hl_dir = base.join("hardlink_lock");
            create_private_output_dir(&hl_dir).expect("create hl_dir");
            let victim = hl_dir.join("victim_file.txt");
            std::fs::write(&victim, b"keep-0644").unwrap();
            std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o644)).unwrap();
            let lock_hl = hl_dir.join(RUN_LOCK_FILENAME);
            std::fs::hard_link(&victim, &lock_hl).expect("create hard link to victim");

            let err = acquire_out_dir_exclusive_lock(&hl_dir)
                .expect_err("hard-linked .noldor-run.lock MUST be rejected");
            assert!(err.to_string().contains("hard-linked") || err.to_string().contains("nlink"));
            let victim_mode = std::fs::metadata(&victim).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                victim_mode, 0o644,
                "hard-linked target file mode MUST NOT be altered to 0600 (got {victim_mode:o})"
            );
        }

        // 11. [R9-NS-M2] `validate_verifier_pubkey_not_aliasing_registry` detects aliasing
        //     against the opened nullifier registry DB and sidecar `.lock` inode on disk.
        #[cfg(unix)]
        {
            let reg_dir = base.join("verifier_reg_alias");
            create_private_output_dir(&reg_dir).expect("create reg_dir");
            let key_path = reg_dir.join("verifier.pqkey.json");
            let db_path = reg_dir.join("nullifiers.db");
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let vk_fp = kp.verifying_key().fingerprint_sha384_hex();
            let _reg = TaskNullifierRegistry::open_or_create_bound(
                &db_path,
                Some(&vk_fp),
                Some("r9-epoch"),
            )
            .expect("open nullifier registry");
            let lock_path = registry_sidecar_lock_path(&db_path).expect("canonical registry lock path");
            let sym_alias = reg_dir.join("pubkey_symlink_to_lock.json");
            std::os::unix::fs::symlink(&lock_path, &sym_alias).expect("symlink to registry lock");
            assert!(
                validate_verifier_pubkey_not_aliasing_registry(
                    &sym_alias,
                    &key_path,
                    Some(&db_path),
                    &[]
                )
                .is_err(),
                "post-open alias check MUST reject pubkey output aliasing opened registry lock"
            );
            let distinct_pub = reg_dir.join("verifier.pqpub.json");
            assert!(
                validate_verifier_pubkey_not_aliasing_registry(
                    &distinct_pub,
                    &key_path,
                    Some(&db_path),
                    &[]
                )
                .is_ok()
            );
        }

        // 12. [R9-NS-M4 & R9-SC-M9] `load_signed_summary_receipt` selects the manifest-pinned
        //     generation summary (matching `cmd_reveal`) even if the direct compatibility receipt
        //     holds an older generation, and `cmd_reveal --out` rejects `.noldor-run.lock`.
        {
            let gen_dir = base.join("summary_gen_sync");
            create_private_output_dir(&gen_dir).expect("create gen_dir");
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let req = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;
            let resp =
                br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}]}"#;
            let leaf = TurnLeafRecord {
                turn_index: 1,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: hex::encode(Sha384::digest(req)),
                response_body_sha384: hex::encode(Sha384::digest(resp)),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: hex::encode(Sha384::digest(b"")),
            };
            let merkle_root = hex::encode(compute_merkle_root_sha384(&[
                compute_turn_leaf_sha384(&leaf),
            ]));
            let req_zstd = zstd::encode_all(req.as_slice(), 3).expect("zstd req");
            let resp_zstd = zstd::encode_all(resp.as_slice(), 3).expect("zstd resp");
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.anthropic.com".to_string(),
                conn_id: 1,
                turns: vec![LocalAuditTurnEntry {
                    leaf,
                    request_body_encoding: "plain".to_string(),
                    request_body_zstd_b64: base64_encode(&req_zstd),
                    response_body_zstd_b64: base64_encode(&resp_zstd),
                }],
            };
            let make_summary = |task_label: &str| {
                SignedSummaryReceipt::sign(
                    NoldorSummaryReceipt {
                        protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
                        noldor_version: env!("CARGO_PKG_VERSION").to_string(),
                        assurance_tier: AssuranceTier::PureInference,
                        host: "api.anthropic.com".to_string(),
                        conn_id: 1,
                        timestamp_start_utc: "2026-12-10T00:00:00Z".to_string(),
                        timestamp_end_utc: "2026-12-10T00:00:01Z".to_string(),
                        tls_version: "TLSv1.3".to_string(),
                        cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                        key_exchange_group: "X25519MLKEM768".to_string(),
                        base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
                        signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
                        server_cert_leaf_sha384: "0".repeat(96),
                        turns_count: 1,
                        models_used: vec!["claude-opus-5-5".to_string()],
                        min_reasoning_effort: Some("high".to_string()),
                        policy_verified: true,
                        strict_anti_forcing_ok: true,
                        pure_single_user_turn: true,
                        all_turns_completed_2xx: true,
                        had_session_abort_or_error: false,
                        chain_verified: true,
                        anti_body_tamper_ok: true,
                        anti_body_tamper_mode: Some("preventive-zk".to_string()),
                        strict_body_zk_all_turns: Some(true),
                        tool_calls_seen: None,
                        tools_seen: Some(false),
                        commit_before_decrypt: true,
                        verifier_require_commit_before_decrypt: true,
                        zero_retention: true,
                        task_id: Some(task_label.to_string()),
                        account_nullifier_sha384: None,
                        nullifier_source: None,
                        initial_prompt_sha384: hex::encode(Sha384::digest(b"hi")),
                        initial_prompt_text: Some("hi".to_string()),
                        final_output_sha384: hex::encode(Sha384::digest(b"ok")),
                        final_output_text: Some("ok".to_string()),
                        transcript_merkle_root_sha384: merkle_root.clone(),
                        repo_commit_sha: None,
                        tee_attestation: None,
                    },
                    &kp,
                )
                .expect("sign summary")
            };
            let new_summary = make_summary("gen-new");
            let stale_summary = make_summary("gen-stale-compat");
            let sum_path = gen_dir.join("conn-001.summary.receipt.json");
            let enc_path = gen_dir.join("conn-001.audit.enc");
            let key_path = gen_dir.join("conn-001.audit.key");
            persist_summary_and_audit_bundle(
                &archive,
                &new_summary,
                &sum_path,
                &enc_path,
                &key_path,
            )
            .expect("persist atomic generation bundle");
            // Simulate a crash leaving an older compatibility file (separate inode) in place while
            // the manifest already pins `new_summary`.
            write_private_output_file(&sum_path, &serde_json::to_vec(&stale_summary).unwrap())
                .unwrap();
            let (_resolved_path, loaded) = load_signed_summary_receipt(&sum_path)
                .expect("load_signed_summary_receipt must read manifest-pinned generation");
            assert_eq!(
                loaded.payload.task_id.as_deref(),
                Some("gen-new"),
                "verify MUST select the manifest-pinned generation matching reveal"
            );

            // [R9-SC-M9] `cmd_reveal --out <dir>/.noldor-run.lock` MUST be rejected!
            let _run_lock = acquire_out_dir_exclusive_lock(&gen_dir).expect("acquire run lock");
            cmd_reveal(
                sum_path,
                enc_path,
                key_path,
                vec![1],
                gen_dir.join(RUN_LOCK_FILENAME),
            )
            .expect_err("cmd_reveal MUST refuse --out targeting .noldor-run.lock");
        }

        // 13. [R9-NS-M5] `create_private_output_dir` durably creates nested directories privately.
        {
            let nested_out = base.join("nested_durable").join("child_a").join("child_b");
            create_private_output_dir(&nested_out).expect("create nested private durable dir");
            assert!(nested_out.is_dir());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = std::fs::metadata(&nested_out).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o700);
            }
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_r10_cli_and_sandbox_hardening_fixes() {
        use noldor::protocol::base64_encode;
        use noldor::summary::{
            NoldorSummaryReceipt, TurnLeafRecord, compute_merkle_root_sha384,
            compute_turn_leaf_sha384,
        };
        use sha2::{Digest as _, Sha384};

        let base = std::env::temp_dir().join(format!(
            "noldor-r10-main-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        create_private_output_dir(&base).expect("create r10 test base dir");

        // 1. [R10-SC-H1] Joint stdout + stderr audit: a forbidden literal in EITHER stream
        //    suppresses and zeroizes BOTH `cli_output` AND child stderr and fails closed!
        {
            let guard = PiiGuard::new(PiiMode::Scrub)
                .with_forbidden_literals(vec!["canary-r10-joint-secret".to_string()]);
            let empty_tracker = RunCredentialTracker::default();

            // Forbidden literal in stderr ONLY MUST suppress stdout `cli_output` too!
            let mut stdout_buf = b"Answer: canary-r10-joint-secret or normal text".to_vec();
            let mut stderr_buf = b"diagnostic: canary-r10-joint-secret".to_vec();
            let audited_stderr_hit = audit_child_streams_after_run(
                &guard,
                &empty_tracker,
                &mut stdout_buf,
                &mut stderr_buf,
                false,
                false,
                false,
            );
            assert!(audited_stderr_hit.cli_output.is_none());
            assert!(audited_stderr_hit.cli_output_redacted);
            assert!(audited_stderr_hit.filtered_stderr.is_none());
            assert!(audited_stderr_hit.child_pii_error.is_some());
            assert!(stdout_buf.is_empty());
            assert!(stderr_buf.is_empty());

            // Clean stdout + forbidden literal in stderr ONLY still suppresses BOTH!
            let mut clean_stdout_buf = b"42\n".to_vec();
            let mut bad_stderr_buf = b"stderr leaked canary-r10-joint-secret\n".to_vec();
            let audited_cross_suppress = audit_child_streams_after_run(
                &guard,
                &empty_tracker,
                &mut clean_stdout_buf,
                &mut bad_stderr_buf,
                false,
                false,
                false,
            );
            assert!(
                audited_cross_suppress.cli_output.is_none()
                    && audited_cross_suppress.cli_output_redacted,
                "stderr PII hard block MUST propagate to suppress cli_output too"
            );
            assert!(audited_cross_suppress.filtered_stderr.is_none());
            assert!(audited_cross_suppress.child_pii_error.is_some());
            assert!(clean_stdout_buf.is_empty());
            assert!(bad_stderr_buf.is_empty());

            // Forbidden literal in stdout ONLY suppresses BOTH stdout AND clean stderr!
            let mut bad_stdout_buf = b"leaked canary-r10-joint-secret".to_vec();
            let mut clean_stderr_buf = b"codex: done in 0.2s\n".to_vec();
            let audited_stdout_hit = audit_child_streams_after_run(
                &guard,
                &empty_tracker,
                &mut bad_stdout_buf,
                &mut clean_stderr_buf,
                false,
                false,
                false,
            );
            assert!(audited_stdout_hit.cli_output.is_none());
            assert!(audited_stdout_hit.cli_output_redacted);
            assert!(audited_stdout_hit.filtered_stderr.is_none());
            assert!(audited_stdout_hit.child_pii_error.is_some());
            assert!(bad_stdout_buf.is_empty());
            assert!(clean_stderr_buf.is_empty());

            // Clean stdout + clean stderr publishes both cleanly.
            let mut ok_stdout = b"The answer is 42.\n".to_vec();
            let mut ok_stderr = b"codex: completed in 0.3s\n".to_vec();
            let audited_ok = audit_child_streams_after_run(
                &guard,
                &empty_tracker,
                &mut ok_stdout,
                &mut ok_stderr,
                false,
                false,
                false,
            );
            assert_eq!(audited_ok.cli_output.as_deref(), Some("The answer is 42.\n"));
            assert!(!audited_ok.cli_output_redacted);
            assert_eq!(
                audited_ok.filtered_stderr.as_deref(),
                Some(b"codex: completed in 0.3s\n".as_slice())
            );
            assert!(audited_ok.stderr_omitted_reason.is_none());
            assert!(audited_ok.child_pii_error.is_none());
            assert!(audited_ok.child_secret_leak_error.is_none());
            assert!(!audited_ok.credential_tracker_overflow_blocked);
        }

        // 2. [R10-SC-H2] `RunCredentialTracker` enforces bounded typed credential checks on BOTH
        //    stdout and stderr EVEN when `PiiMode::Off`, distinguishes request `Cookie` from
        //    response `Set-Cookie` attributes, and fails closed on bounded capacity overflow!
        {
            let guard_off = PiiGuard::new(PiiMode::Off);
            let mut tracker = RunCredentialTracker::default();
            tracker.record_typed_slices(&[
                TypedSecretSlice {
                    header_name: "set-cookie",
                    value: b"sid=OpaqueRespCookie987654; Path=/v1/long/endpoint; HttpOnly",
                },
                TypedSecretSlice {
                    header_name: "cookie",
                    value: b"a=1; Path=ReqPathSecretVal777",
                },
            ]);
            assert!(!tracker.is_overflowed());

            // Opaque response `Set-Cookie` value in stderr under `PiiMode::Off` MUST block BOTH!
            let mut out_1 = b"normal model answer".to_vec();
            let mut err_1 = b"provider error echoing OpaqueRespCookie987654".to_vec();
            let res_1 = audit_child_streams_after_run(
                &guard_off,
                &tracker,
                &mut out_1,
                &mut err_1,
                false,
                false,
                false,
            );
            assert!(res_1.cli_output.is_none() && res_1.cli_output_redacted);
            assert!(res_1.filtered_stderr.is_none());
            assert!(
                res_1.child_secret_leak_error.is_some(),
                "opaque Set-Cookie leak in stderr MUST trigger secret_leak_error even in PiiMode::Off"
            );
            assert!(out_1.is_empty() && err_1.is_empty());

            // Response `Set-Cookie` `Path=` attribute must NOT false-positive under `PiiMode::Off`.
            let mut out_2 = b"done".to_vec();
            let mut err_2 = b"POST /v1/long/endpoint ok\n".to_vec();
            let res_2 = audit_child_streams_after_run(
                &guard_off,
                &tracker,
                &mut out_2,
                &mut err_2,
                false,
                false,
                false,
            );
            assert_eq!(res_2.cli_output.as_deref(), Some("done"));
            assert!(!res_2.cli_output_redacted);
            assert_eq!(
                res_2.filtered_stderr.as_deref(),
                Some(b"POST /v1/long/endpoint ok\n".as_slice())
            );
            assert!(res_2.child_secret_leak_error.is_none());

            // Request `Cookie` named `Path` echoed in stdout under `PiiMode::Off` MUST block BOTH!
            let mut out_3 = b"echo ReqPathSecretVal777".to_vec();
            let mut err_3 = b"ok\n".to_vec();
            let res_3 = audit_child_streams_after_run(
                &guard_off,
                &tracker,
                &mut out_3,
                &mut err_3,
                false,
                false,
                false,
            );
            assert!(res_3.cli_output.is_none() && res_3.cli_output_redacted);
            assert!(res_3.filtered_stderr.is_none());
            assert!(res_3.child_secret_leak_error.is_some());

            // Entry-count cap overflow (> 256 distinct credentials) latches `overflowed = true`
            // and suppresses BOTH non-empty stdout and stderr fail-closed!
            let mut capped_count = RunCredentialTracker::default();
            for i in 0..=MAX_RUN_TRACKED_CREDENTIALS {
                let val = format!("cred-val-{i:04}-opaque");
                capped_count.record_one("x-api-key", val.as_bytes());
            }
            assert!(capped_count.is_overflowed());
            assert_eq!(capped_count.entries.len(), MAX_RUN_TRACKED_CREDENTIALS);
            let mut out_ovf = b"some output".to_vec();
            let mut err_ovf = b"some stderr".to_vec();
            let res_ovf = audit_child_streams_after_run(
                &guard_off,
                &capped_count,
                &mut out_ovf,
                &mut err_ovf,
                false,
                false,
                false,
            );
            assert!(res_ovf.cli_output.is_none() && res_ovf.cli_output_redacted);
            assert!(res_ovf.filtered_stderr.is_none());
            assert!(res_ovf.credential_tracker_overflow_blocked);
            assert!(out_ovf.is_empty() && err_ovf.is_empty());

            // Cumulative byte cap overflow (> 1 MiB) also latches `overflowed = true`.
            let mut capped_bytes = RunCredentialTracker::default();
            let big = vec![b'x'; MAX_RUN_TRACKED_CREDENTIAL_BYTES + 1];
            capped_bytes.record_one("authorization", &big);
            assert!(capped_bytes.is_overflowed());
            assert!(capped_bytes.entries.is_empty());
            tracker.clear_and_zeroize();
            assert!(tracker.entries.is_empty());
            assert_eq!(tracker.total_bytes, 0);
        }

        // 3. [R10-SC-H3] WS pre-send checks include typed `101` upgrade-response credentials
        //    across ALL 3 outgoing WS payload sites (turn JSON, Ping/Pong, Close reason).
        {
            let req_tok = concat!("tok_", "ws_upgrade_req_9911");
            let raw_ws_upgrade = format!(
                "GET /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer {req_tok}\r\n\r\n"
            );
            let ws_split = parse_and_split_ws_upgrade(raw_ws_upgrade.as_bytes(), "api.openai.com")
                .expect("parse_and_split_ws_upgrade");
            let upgrade_101_secrets = [TypedSecretSlice {
                header_name: "set-cookie",
                value: b"session=Ws101OpaqueCookie9988; Path=/v1/responses/stream; HttpOnly",
            }];

            for (label, payload) in [
                (
                    "ws_turn_payload",
                    br#"{"type":"response.create","input":"Ws101OpaqueCookie9988"}"#.as_slice(),
                ),
                ("ws_control_payload", b"ping:Ws101OpaqueCookie9988".as_slice()),
                ("ws_close_reason", b"bye Ws101OpaqueCookie9988".as_slice()),
            ] {
                let scan = scan_ws_pre_send_payload_for_own_secrets(
                    &ws_split,
                    label,
                    payload,
                    &upgrade_101_secrets,
                );
                assert!(
                    scan.hits > 0,
                    "{label} echoing 101 Set-Cookie value MUST be blocked pre-send: {scan:?}"
                );
            }

            // Upgrade-request own credential is also still caught.
            let req_echo = format!(r#"{{"type":"response.create","input":"{req_tok}"}}"#);
            let req_scan = scan_ws_pre_send_payload_for_own_secrets(
                &ws_split,
                "ws_turn_payload",
                req_echo.as_bytes(),
                &upgrade_101_secrets,
            );
            assert!(req_scan.hits > 0);

            // Benign Set-Cookie `Path` attribute must NOT false-positive.
            let clean_scan = scan_ws_pre_send_payload_for_own_secrets(
                &ws_split,
                "ws_turn_payload",
                br#"{"type":"response.create","input":"path /v1/responses/stream ok"}"#,
                &upgrade_101_secrets,
            );
            assert_eq!(
                clean_scan.hits, 0,
                "Set-Cookie Path attribute must not false-positive: {clean_scan:?}"
            );
        }

        // 4. [R10-SC-M2 / R10-NS-M2 & R10-NS-M3] `load_signed_summary_receipt` preserves the
        //    manifest-resolved active-generation path and `cmd_verify` refuses overwriting it
        //    via BOTH `--summary` and `--request-body-out`, using shared 4 MiB limit.
        {
            assert_eq!(MAX_SUMMARY_RECEIPT_FILE_BYTES, 4 * 1024 * 1024);
            let gen_dir = base.join("verify_resolved_protect");
            create_private_output_dir(&gen_dir).expect("create gen_dir");
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let vk_path = gen_dir.join("verifier.pqpub.json");
            write_private_output_file(&vk_path, &serde_json::to_vec(&kp.verifying_key()).unwrap())
                .unwrap();

            let req = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;
            let resp =
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}]}"#;
            let leaf = TurnLeafRecord {
                turn_index: 1,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: hex::encode(Sha384::digest(req)),
                response_body_sha384: hex::encode(Sha384::digest(resp)),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: hex::encode(Sha384::digest(b"")),
            };
            let merkle_root = hex::encode(compute_merkle_root_sha384(&[
                compute_turn_leaf_sha384(&leaf),
            ]));
            let req_zstd = zstd::encode_all(req.as_slice(), 3).expect("zstd req");
            let resp_zstd = zstd::encode_all(resp.as_slice(), 3).expect("zstd resp");
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.anthropic.com".to_string(),
                conn_id: 1,
                turns: vec![LocalAuditTurnEntry {
                    leaf,
                    request_body_encoding: "plain".to_string(),
                    request_body_zstd_b64: base64_encode(&req_zstd),
                    response_body_zstd_b64: base64_encode(&resp_zstd),
                }],
            };
            let summary = SignedSummaryReceipt::sign(
                NoldorSummaryReceipt {
                    protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
                    noldor_version: env!("CARGO_PKG_VERSION").to_string(),
                    assurance_tier: AssuranceTier::PureInference,
                    host: "api.anthropic.com".to_string(),
                    conn_id: 1,
                    timestamp_start_utc: "2026-12-10T00:00:00Z".to_string(),
                    timestamp_end_utc: "2026-12-10T00:00:01Z".to_string(),
                    tls_version: "TLSv1.3".to_string(),
                    cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                    key_exchange_group: "X25519MLKEM768".to_string(),
                    base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
                    signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
                    server_cert_leaf_sha384: "0".repeat(96),
                    turns_count: 1,
                    models_used: vec!["claude-opus-5-5".to_string()],
                    min_reasoning_effort: Some("high".to_string()),
                    policy_verified: true,
                    strict_anti_forcing_ok: true,
                    pure_single_user_turn: true,
                    all_turns_completed_2xx: true,
                    had_session_abort_or_error: false,
                    chain_verified: true,
                    anti_body_tamper_ok: true,
                    anti_body_tamper_mode: Some("preventive-zk".to_string()),
                    strict_body_zk_all_turns: Some(true),
                    tool_calls_seen: None,
                    tools_seen: Some(false),
                    commit_before_decrypt: true,
                    verifier_require_commit_before_decrypt: true,
                    zero_retention: true,
                    task_id: Some("r10-gen-protect".to_string()),
                    account_nullifier_sha384: None,
                    nullifier_source: None,
                    initial_prompt_sha384: hex::encode(Sha384::digest(b"hi")),
                    initial_prompt_text: Some("hi".to_string()),
                    final_output_sha384: hex::encode(Sha384::digest(b"ok")),
                    final_output_text: Some("ok".to_string()),
                    transcript_merkle_root_sha384: merkle_root,
                    repo_commit_sha: None,
                    tee_attestation: None,
                },
                &kp,
            )
            .expect("sign summary");

            let sum_path = gen_dir.join("conn-001.summary.receipt.json");
            let enc_path = gen_dir.join("conn-001.audit.enc");
            let key_path = gen_dir.join("conn-001.audit.key");
            persist_summary_and_audit_bundle(&archive, &summary, &sum_path, &enc_path, &key_path)
                .expect("persist generation bundle");

            let (resolved_sum_path, loaded_sum) = load_signed_summary_receipt(&sum_path)
                .expect("load manifest-resolved summary receipt");
            assert_eq!(loaded_sum.payload.task_id.as_deref(), Some("r10-gen-protect"));
            assert_ne!(
                resolved_sum_path, sum_path,
                "manifest-backed bundle must resolve to distinct immutable generation summary path"
            );

            // `--summary` pointing at the manifest-resolved generation path MUST fail!
            cmd_verify(
                None,
                Some(sum_path.clone()),
                None,
                None,
                false,
                None,
                None,
                None,
                "default-epoch-v1".to_string(),
                Some(vk_path.clone()),
                false,
                Vec::new(),
                Some(resolved_sum_path.clone()),
                None,
                None,
                Vec::new(),
                None,
                false,
            )
            .expect_err("cmd_verify MUST refuse overwriting manifest-resolved summary via --summary");

            // `--request-body-out` pointing at the manifest-resolved generation path MUST also fail!
            let single_rcpt = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                req,
                resp,
            );
            let single_path = gen_dir.join("wire-001.receipt.json");
            write_private_output_file(&single_path, &serde_json::to_vec(&single_rcpt).unwrap())
                .unwrap();
            cmd_verify(
                Some(single_path),
                Some(sum_path.clone()),
                None,
                None,
                false,
                None,
                None,
                None,
                "default-epoch-v1".to_string(),
                Some(vk_path),
                false,
                Vec::new(),
                None,
                Some(resolved_sum_path.clone()),
                None,
                Vec::new(),
                None,
                false,
            )
            .expect_err(
                "cmd_verify MUST refuse overwriting manifest-resolved summary via --request-body-out",
            );

            // Manifest digest check MUST STILL SUCCEED because resolved summary was never clobbered!
            let (recheck_path, recheck_sum) = load_signed_summary_receipt(&sum_path)
                .expect("manifest-pinned summary receipt must remain intact after rejected verify");
            assert_eq!(recheck_path, resolved_sum_path);
            assert_eq!(recheck_sum.payload.task_id.as_deref(), Some("r10-gen-protect"));
        }

        // 5. [R10-SC-M4] `check_relay_shutdown_incomplete_response_audit` fails closed whenever
        //    either the in-flight counter or sticky incomplete-audit latch is set.
        {
            let in_flight = AtomicUsize::new(0);
            let sticky = AtomicBool::new(false);
            assert!(check_relay_shutdown_incomplete_response_audit(&in_flight, &sticky).is_ok());

            in_flight.store(1, Ordering::SeqCst);
            let err_active = check_relay_shutdown_incomplete_response_audit(&in_flight, &sticky)
                .expect_err("non-zero incomplete_response_audits MUST fail relay shutdown");
            assert!(err_active.to_string().contains("INCOMPLETE_RESPONSE_AUDIT"));

            in_flight.store(0, Ordering::SeqCst);
            sticky.store(true, Ordering::SeqCst);
            let err_sticky = check_relay_shutdown_incomplete_response_audit(&in_flight, &sticky)
                .expect_err("latched any_incomplete_response_audit MUST fail relay shutdown");
            assert!(err_sticky.to_string().contains("INCOMPLETE_RESPONSE_AUDIT"));
        }

        // 6. [R10-SC-M7] `verify_run_receipts_incremental` streams receipts directly through
        //    `StreamingReceiptChainVerifier` in O(1)-receipt memory across multi-turn chains
        //    and fallback-only runs.
        {
            let stream_dir = base.join("stream_chain_verify");
            create_private_output_dir(&stream_dir).expect("create stream_dir");
            let kp = PqDualKeypair::generate().expect("generate keypair");
            let vk = kp.verifying_key();
            let conn_uid = "a".repeat(96);

            let count_tokens = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages/count_tokens HTTP/1.1",
                1,
                1,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}]}"#,
                br#"{"input_tokens":4}"#,
            );

            let mut t1_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}]}"#,
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"world"}]}"#,
            )
            .payload;
            t1_payload.timestamp_utc = "2026-12-10T00:00:01Z".into();
            t1_payload.verifier_conn_uid = Some(conn_uid.clone());
            t1_payload.reused_tls_connection = false;
            t1_payload.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let t1 = SignedReceipt::sign(t1_payload, &kp).expect("sign t1");

            let mut t2_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                3,
                1,
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"world"},{"role":"user","content":"next"}]}"#,
                br#"{"id":"msg_2","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"done"}]}"#,
            )
            .payload;
            t2_payload.timestamp_utc = "2026-12-10T00:00:02Z".into();
            t2_payload.verifier_conn_uid = Some(conn_uid);
            t2_payload.reused_tls_connection = true;
            t2_payload.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let t2 = SignedReceipt::sign(t2_payload, &kp).expect("sign t2");

            let p0 = stream_dir.join("wire-001.receipt.json");
            let p1 = stream_dir.join("wire-002.receipt.json");
            let p2 = stream_dir.join("wire-003.receipt.json");
            write_private_output_file(&p0, &serde_json::to_vec(&count_tokens).unwrap()).unwrap();
            write_private_output_file(&p1, &serde_json::to_vec(&t1).unwrap()).unwrap();
            write_private_output_file(&p2, &serde_json::to_vec(&t2).unwrap()).unwrap();

            let mut policy_errs = BoundedErrorLog::default();
            let mp = ModelPolicy::from_parts(None, &["claude-opus-5-5".to_string()], None)
                .unwrap()
                .unwrap();
            let res = verify_run_receipts_incremental(
                &[(1, p0.clone()), (2, p1), (3, p2)],
                &vk,
                Some(&mp),
                false,
                &mut policy_errs,
            )
            .expect("streaming multi-turn incremental receipt verification");
            assert_eq!(res.total_receipts_count, 3);
            assert!(res.policy_checked_any);
            assert!(policy_errs.is_empty(), "unexpected policy errs: {policy_errs:?}");
            let chain = res.chain_report.expect("chain report for 2 primary turns");
            assert!(chain.chain_verified, "2-turn primary chain must verify: {chain:?}");
            assert_eq!(chain.receipts_verified, 2);

            // Fallback-only run (non-primary `count_tokens` only) streams through the fallback
            // chain verifier and fails closed (`chain_verified == false`) while counting 1 receipt.
            let mut fb_policy_errs = BoundedErrorLog::default();
            let fb_res = verify_run_receipts_incremental(
                &[(1, p0)],
                &vk,
                None,
                false,
                &mut fb_policy_errs,
            )
            .expect("fallback-only streaming verification");
            assert_eq!(fb_res.total_receipts_count, 1);
            let fb_chain = fb_res.chain_report.expect("fallback chain report");
            assert!(!fb_chain.chain_verified);
            assert_eq!(fb_chain.receipts_verified, 1);
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_pass11_cli_and_relay_hardening_regressions() {
        use noldor::protocol::base64_encode;
        use noldor::summary::{
            NoldorSummaryReceipt, TurnLeafRecord, compute_merkle_root_sha384,
            compute_turn_leaf_sha384, write_encrypted_audit_files,
        };
        use sha2::{Digest as _, Sha384};

        let base = std::env::temp_dir().join(format!(
            "noldor-r11-main-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        create_private_output_dir(&base).expect("create r11 test base dir");

        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();
        let vk_path = base.join("verifier.pqpub.json");
        write_private_output_file(&vk_path, &serde_json::to_vec(&vk).unwrap()).unwrap();

        // 1. [R11-SC-H1] Earlier-turn opaque credentials are caught in later receipts & summaries
        //    after cookie rotation (even under PiiMode::Off), and tracker overflow fails closed!
        {
            let guard_off = PiiGuard::new(PiiMode::Off);
            let mut tracker = RunCredentialTracker::default();
            tracker.record_typed_slices(&[TypedSecretSlice {
                header_name: "set-cookie",
                value: b"sid=OpaqueTurn1RotatedCookie987; Path=/v1/messages; HttpOnly",
            }]);
            let history_snap = tracker.snapshot();

            // Turn 2 uses a rotated cookie (Turn 1 cookie is no longer in Turn 2's headers!),
            // yet Turn 2's response body echoes Turn 1's opaque cookie.
            let turn2_tok = concat!("tok_", "turn2_rotated_auth_1111");
            let raw_turn2_head = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: Bearer {turn2_tok}\r\nCookie: sid=OpaqueTurn2FreshCookie222\r\nContent-Length: 2\r\n\r\n"
            );
            let turn2_split = parse_and_split_http_request(
                raw_turn2_head.as_bytes(),
                b"{}".to_vec(),
                "api.anthropic.com",
            )
            .expect("split turn 2");
            let turn2_rcpt_leaking_t1 = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                b"{}",
                br#"{"content":[{"type":"text","text":"leaked OpaqueTurn1RotatedCookie987"}]}"#,
            );
            let turn2_cur_secrets = turn2_split.credential_typed_secret_slices();
            let (hard_blocks, _) = audit_receipt_response_before_write_with_run_history(
                &guard_off,
                &turn2_rcpt_leaking_t1.payload,
                &turn2_cur_secrets,
                &history_snap,
            );
            assert!(
                hard_blocks
                    .iter()
                    .any(|t| t.starts_with("secret:turn_credential:")),
                "earlier-turn rotated cookie MUST be hard-blocked in later receipt: {hard_blocks:?}"
            );
            let turn2_rcpt_json = serde_json::to_vec(&turn2_rcpt_leaking_t1).unwrap();
            let scan_t2 = scan_turn_for_secret_leaks_with_run_history(
                &turn2_split,
                &turn2_rcpt_json,
                b"{}",
                &[],
                &history_snap,
            );
            assert!(
                scan_t2.hits > 0,
                "scan_turn_for_secret_leaks_with_run_history MUST catch earlier-turn rotated cookie: {scan_t2:?}"
            );

            // Benign Set-Cookie Path attribute from Turn 1 must NOT false-positive on Turn 2.
            let turn2_rcpt_clean = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                b"{}",
                br#"{"content":[{"type":"text","text":"called /v1/messages ok"}]}"#,
            );
            let (clean_blocks, _) = audit_receipt_response_before_write_with_run_history(
                &guard_off,
                &turn2_rcpt_clean.payload,
                &turn2_cur_secrets,
                &history_snap,
            );
            assert!(
                clean_blocks.is_empty(),
                "Set-Cookie Path attribute must not false-positive in later turn: {clean_blocks:?}"
            );

            // Summary receipt echoing earlier-turn opaque cookie MUST be blocked even in PiiMode::Off!
            let make_test_summary = |final_text: Option<String>| -> SignedSummaryReceipt {
                let empty_sha = hex::encode(Sha384::digest(b""));
                SignedSummaryReceipt::sign(
                    NoldorSummaryReceipt {
                        protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
                        noldor_version: env!("CARGO_PKG_VERSION").to_string(),
                        assurance_tier: AssuranceTier::PureInference,
                        host: "api.anthropic.com".to_string(),
                        conn_id: 1,
                        timestamp_start_utc: "2026-12-10T00:00:00Z".to_string(),
                        timestamp_end_utc: "2026-12-10T00:00:01Z".to_string(),
                        tls_version: "TLSv1.3".to_string(),
                        cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                        key_exchange_group: "X25519MLKEM768".to_string(),
                        base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
                        signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
                        server_cert_leaf_sha384: "0".repeat(96),
                        turns_count: 1,
                        models_used: vec!["claude-opus-5-5".to_string()],
                        min_reasoning_effort: Some("high".to_string()),
                        policy_verified: true,
                        strict_anti_forcing_ok: true,
                        pure_single_user_turn: true,
                        all_turns_completed_2xx: true,
                        had_session_abort_or_error: false,
                        chain_verified: true,
                        anti_body_tamper_ok: true,
                        anti_body_tamper_mode: Some("preventive-zk".to_string()),
                        strict_body_zk_all_turns: Some(true),
                        tool_calls_seen: None,
                        tools_seen: Some(false),
                        commit_before_decrypt: true,
                        verifier_require_commit_before_decrypt: true,
                        zero_retention: true,
                        task_id: Some("r11-h1".to_string()),
                        account_nullifier_sha384: None,
                        nullifier_source: None,
                        initial_prompt_sha384: empty_sha.clone(),
                        initial_prompt_text: Some("hello".to_string()),
                        final_output_sha384: empty_sha.clone(),
                        final_output_text: final_text,
                        transcript_merkle_root_sha384: hex::encode(compute_merkle_root_sha384(&[])),
                        repo_commit_sha: None,
                        tee_attestation: None,
                    },
                    &kp,
                )
                .expect("sign test summary")
            };
            let leaking_summary =
                make_test_summary(Some("output with OpaqueTurn1RotatedCookie987".to_string()));
            let sum_blocks = audit_summary_receipt_before_write_with_run_history(
                &guard_off,
                &leaking_summary,
                &history_snap,
            );
            assert!(
                !sum_blocks.is_empty(),
                "summary receipt echoing earlier-turn cookie MUST be refused even under PiiMode::Off"
            );

            // Tracker overflow MUST fail closed on BOTH receipt AND summary (even redacted summary)!
            let mut overflowed_tracker = RunCredentialTracker::default();
            for i in 0..=MAX_RUN_TRACKED_CREDENTIALS {
                overflowed_tracker
                    .record_one("cookie", format!("sid=rot_{i:04}_opaque").as_bytes());
            }
            assert!(overflowed_tracker.is_overflowed());
            let ovf_snap = overflowed_tracker.snapshot();
            assert!(ovf_snap.is_overflowed());

            let (ovf_rcpt_blocks, _) = audit_receipt_response_before_write_with_run_history(
                &guard_off,
                &turn2_rcpt_clean.payload,
                &turn2_cur_secrets,
                &ovf_snap,
            );
            assert!(
                ovf_rcpt_blocks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG),
                "tracker overflow MUST fail closed on receipt audit: {ovf_rcpt_blocks:?}"
            );

            let redacted_summary = make_test_summary(None);
            let ovf_sum_blocks = audit_summary_receipt_before_write_with_run_history(
                &guard_off,
                &redacted_summary,
                &ovf_snap,
            );
            assert!(
                ovf_sum_blocks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG),
                "tracker overflow MUST fail closed on summary publication even with redacted text: {ovf_sum_blocks:?}"
            );
        }

        // 2. [R11-SC-H2] Capture typed credentials BEFORE refused-route rejection, and latch
        //    incomplete child auditing if raw head is unparseable or tracker overflows!
        {
            let guard_off = PiiGuard::new(PiiMode::Off);
            let tracker_mu = StdMutex::new(RunCredentialTracker::default());
            let incomplete = AtomicBool::new(false);
            let refused_head = concat!(
                "POST /api/event_logging HTTP/1.1\r\n",
                "Host: api.anthropic.com\r\n",
                "Cookie: sid=RefusedOnlyOpaqueCookie444\r\n",
                "X-Stainless-OS: macOS\r\n",
                "Content-Length: 2\r\n\r\n"
            );
            assert!(
                capture_request_head_credentials_into(
                    &tracker_mu,
                    &incomplete,
                    refused_head.as_bytes()
                ),
                "valid refused-route head must capture cleanly without latching incomplete"
            );
            assert!(!incomplete.load(Ordering::SeqCst));

            let tracked = tracker_mu.lock().unwrap();
            let mut out_buf = b"normal cli answer".to_vec();
            let mut err_buf = b"telemetry error echoing RefusedOnlyOpaqueCookie444".to_vec();
            let audited = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &tracked,
                &mut out_buf,
                &mut err_buf,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                incomplete.load(Ordering::SeqCst),
            );
            assert!(audited.cli_output.is_none() && audited.cli_output_redacted);
            assert!(audited.filtered_stderr.is_none());
            assert!(
                audited.child_secret_leak_error.is_some(),
                "opaque credential captured from refused route MUST block child stderr & stdout"
            );
            drop(tracked);

            // Truncated/malformed request head MUST latch incomplete=true so child streams fail closed!
            let bad_tracker_mu = StdMutex::new(RunCredentialTracker::default());
            let bad_incomplete = AtomicBool::new(false);
            assert!(!capture_request_head_credentials_into(
                &bad_tracker_mu,
                &bad_incomplete,
                b"POST /api/event_logging HTTP/1.1\r\nCookie: sid=TruncatedNoCRLF"
            ));
            assert!(
                bad_incomplete.load(Ordering::SeqCst),
                "unparseable refused-route head MUST latch incomplete child-audit flag"
            );
            let mut clean_out = b"clean answer".to_vec();
            let mut clean_err = b"clean diagnostic".to_vec();
            let bad_tracked = bad_tracker_mu.lock().unwrap();
            let withheld = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &bad_tracked,
                &mut clean_out,
                &mut clean_err,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                bad_incomplete.load(Ordering::SeqCst),
            );
            assert!(withheld.cli_output.is_none() && withheld.cli_output_redacted);
            assert!(withheld.filtered_stderr.is_none());
            assert!(clean_out.is_empty() && clean_err.is_empty());
        }

        // 3. [R11-SC-M3] Truncation, read error, or missing EOF on EITHER child stream withholds
        //    and zeroizes BOTH stdout and stderr!
        {
            let guard = PiiGuard::new(PiiMode::Scrub);
            let empty_tracker = RunCredentialTracker::default();

            // Verify `read_bounded_and_drain_into` returns explicit capture flags.
            let (mut w_trunc, r_trunc) = tokio::io::duplex(256);
            let writer_task = tokio::spawn(async move {
                w_trunc.write_all(&[b'Z'; 100]).await.unwrap();
                w_trunc.shutdown().await.unwrap();
            });
            let trunc_shared = Arc::new(StdMutex::new(SharedStdoutCapture::default()));
            let trunc_status = read_bounded_and_drain_into(r_trunc, 32, trunc_shared).await;
            writer_task.await.unwrap();
            assert_eq!(
                trunc_status,
                ChildStreamCaptureStatus {
                    truncated: true,
                    read_error: false,
                    reached_eof: true,
                }
            );

            // Truncated stdout + clean stderr -> withhold BOTH!
            let mut out_a = b"prefix only".to_vec();
            let mut err_a = b"clean stderr".to_vec();
            let res_a = audit_child_streams_after_run_with_capture_status(
                &guard,
                &empty_tracker,
                &mut out_a,
                &mut err_a,
                trunc_status,
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                false,
            );
            assert!(res_a.cli_output.is_none() && res_a.cli_output_redacted);
            assert!(res_a.filtered_stderr.is_none());
            assert!(res_a.stream_capture_incomplete_blocked);
            assert!(out_a.is_empty() && err_a.is_empty());

            // Clean stdout + truncated stderr -> withhold BOTH!
            let mut out_b = b"clean stdout".to_vec();
            let mut err_b = b"stderr prefix".to_vec();
            let res_b = audit_child_streams_after_run_with_capture_status(
                &guard,
                &empty_tracker,
                &mut out_b,
                &mut err_b,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus {
                    truncated: true,
                    read_error: false,
                    reached_eof: true,
                },
                false,
                false,
                false,
            );
            assert!(res_b.cli_output.is_none() && res_b.cli_output_redacted);
            assert!(res_b.filtered_stderr.is_none());
            assert!(res_b.stream_capture_incomplete_blocked);
            assert!(out_b.is_empty() && err_b.is_empty());

            // Read error or missing EOF on either stream -> withhold BOTH!
            for bad_status in [
                ChildStreamCaptureStatus {
                    truncated: false,
                    read_error: true,
                    reached_eof: false,
                },
                ChildStreamCaptureStatus {
                    truncated: false,
                    read_error: false,
                    reached_eof: false,
                },
            ] {
                let mut out_c = b"clean stdout".to_vec();
                let mut err_c = b"clean stderr".to_vec();
                let res_c = audit_child_streams_after_run_with_capture_status(
                    &guard,
                    &empty_tracker,
                    &mut out_c,
                    &mut err_c,
                    ChildStreamCaptureStatus::complete(),
                    bad_status,
                    false,
                    false,
                    false,
                );
                assert!(res_c.cli_output.is_none() && res_c.cli_output_redacted);
                assert!(res_c.filtered_stderr.is_none());
                assert!(res_c.stream_capture_incomplete_blocked);
                assert!(out_c.is_empty() && err_c.is_empty());
            }
        }

        // 4. [R11-SC-M4] Automatic WebSocket `NeedsPong` payloads pass through BOTH outbound PII
        //    AND upgrade-response + run-history typed credential pre-send checks!
        {
            let ws_req_tok = concat!("tok_", "r11_ws_pong_req_5555");
            let raw_ws_upgrade = format!(
                "GET /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer {ws_req_tok}\r\n\r\n"
            );
            let ws_split = parse_and_split_ws_upgrade(raw_ws_upgrade.as_bytes(), "api.openai.com")
                .expect("split ws upgrade");
            let guard = PiiGuard::new(PiiMode::Scrub)
                .with_forbidden_literals(vec!["canary-auto-pong-pii".to_string()]);
            let upgrade_101_secrets = [TypedSecretSlice {
                header_name: "set-cookie",
                value: b"sid=Ws101AutoPongCookie666; Path=/v1/responses; HttpOnly",
            }];
            let mut run_hist = RunCredentialTracker::default();
            run_hist.record_one(
                "set-cookie",
                b"old=EarlierHttpCookieAutoPong777; HttpOnly",
            );
            let hist_snap = run_hist.snapshot();

            // PII forbidden literal in automatic Pong payload MUST be rejected!
            assert!(matches!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_auto_pong_payload",
                    b"ping:canary-auto-pong-pii",
                    &upgrade_101_secrets,
                    &hist_snap,
                ),
                Err(WsControlPreSendBlock::Pii(_))
            ));
            // 101 Set-Cookie value in automatic Pong payload MUST be rejected!
            assert!(matches!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_auto_pong_payload",
                    b"echo:Ws101AutoPongCookie666",
                    &upgrade_101_secrets,
                    &hist_snap,
                ),
                Err(WsControlPreSendBlock::SecretLeak { .. })
            ));
            // Earlier-turn run-history cookie in automatic Pong payload MUST be rejected even in PiiMode::Off!
            let guard_off = PiiGuard::new(PiiMode::Off);
            assert!(matches!(
                check_ws_control_payload_pre_send(
                    &guard_off,
                    &ws_split,
                    "ws_auto_pong_payload",
                    b"echo:EarlierHttpCookieAutoPong777",
                    &upgrade_101_secrets,
                    &hist_snap,
                ),
                Err(WsControlPreSendBlock::SecretLeak { .. })
            ));
            // Benign automatic Pong payload passes!
            assert!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_auto_pong_payload",
                    b"keepalive-hb-1",
                    &upgrade_101_secrets,
                    &hist_snap,
                )
                .is_ok()
            );
        }

        // 5. [R11-SC-M5 + R11-NS-M9] `cmd_verify` protects active-generation sibling `audit.key`
        //    and `audit.enc`, and `cmd_reveal` protects standalone `.lock` and `.tx.json` sidecars!
        {
            let gen_dir = base.join("r11_protect_siblings");
            create_private_output_dir(&gen_dir).expect("create gen_dir");
            let req = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;
            let resp = br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}]}"#;
            let leaf = TurnLeafRecord {
                turn_index: 1,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: hex::encode(Sha384::digest(req)),
                response_body_sha384: hex::encode(Sha384::digest(resp)),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: hex::encode(Sha384::digest(b"")),
            };
            let merkle_root = hex::encode(compute_merkle_root_sha384(&[
                compute_turn_leaf_sha384(&leaf),
            ]));
            let req_zstd = zstd::encode_all(req.as_slice(), 3).unwrap();
            let resp_zstd = zstd::encode_all(resp.as_slice(), 3).unwrap();
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.anthropic.com".to_string(),
                conn_id: 1,
                turns: vec![LocalAuditTurnEntry {
                    leaf,
                    request_body_encoding: "plain".to_string(),
                    request_body_zstd_b64: base64_encode(&req_zstd),
                    response_body_zstd_b64: base64_encode(&resp_zstd),
                }],
            };
            let summary = SignedSummaryReceipt::sign(
                NoldorSummaryReceipt {
                    protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
                    noldor_version: env!("CARGO_PKG_VERSION").to_string(),
                    assurance_tier: AssuranceTier::PureInference,
                    host: "api.anthropic.com".to_string(),
                    conn_id: 1,
                    timestamp_start_utc: "2026-12-10T00:00:00Z".to_string(),
                    timestamp_end_utc: "2026-12-10T00:00:01Z".to_string(),
                    tls_version: "TLSv1.3".to_string(),
                    cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                    key_exchange_group: "X25519MLKEM768".to_string(),
                    base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
                    signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
                    server_cert_leaf_sha384: "0".repeat(96),
                    turns_count: 1,
                    models_used: vec!["claude-opus-5-5".to_string()],
                    min_reasoning_effort: Some("high".to_string()),
                    policy_verified: true,
                    strict_anti_forcing_ok: true,
                    pure_single_user_turn: true,
                    all_turns_completed_2xx: true,
                    had_session_abort_or_error: false,
                    chain_verified: true,
                    anti_body_tamper_ok: true,
                    anti_body_tamper_mode: Some("preventive-zk".to_string()),
                    strict_body_zk_all_turns: Some(true),
                    tool_calls_seen: None,
                    tools_seen: Some(false),
                    commit_before_decrypt: true,
                    verifier_require_commit_before_decrypt: true,
                    zero_retention: true,
                    task_id: Some("r11-siblings".to_string()),
                    account_nullifier_sha384: Some("a".repeat(96)),
                    nullifier_source: Some("api-key-sha384".to_string()),
                    initial_prompt_sha384: hex::encode(Sha384::digest(b"hi")),
                    initial_prompt_text: Some("hi".to_string()),
                    final_output_sha384: hex::encode(Sha384::digest(b"ok")),
                    final_output_text: Some("ok".to_string()),
                    transcript_merkle_root_sha384: merkle_root,
                    repo_commit_sha: None,
                    tee_attestation: None,
                },
                &kp,
            )
            .expect("sign summary");

            let sum_path = gen_dir.join("conn-001.summary.receipt.json");
            let enc_path = gen_dir.join("conn-001.audit.enc");
            let key_path = gen_dir.join("conn-001.audit.key");
            persist_summary_and_audit_bundle(&archive, &summary, &sum_path, &enc_path, &key_path)
                .expect("persist generation bundle");

            let (resolved_sum_path, _) = load_signed_summary_receipt(&sum_path).unwrap();
            let siblings = generation_bundle_sibling_paths(&resolved_sum_path);
            let gen_enc = siblings
                .iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("audit.enc"))
                .expect("generation audit.enc sibling")
                .clone();
            let gen_key = siblings
                .iter()
                .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("audit.key"))
                .expect("generation audit.key sibling")
                .clone();

            let single_rcpt = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                req,
                resp,
            );
            let single_path = gen_dir.join("wire-001.receipt.json");
            write_private_output_file(&single_path, &serde_json::to_vec(&single_rcpt).unwrap())
                .unwrap();

            for protected_sibling in [&gen_enc, &gen_key] {
                let err_sum = cmd_verify(
                    None,
                    Some(sum_path.clone()),
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    "default-epoch-v1".to_string(),
                    Some(vk_path.clone()),
                    false,
                    Vec::new(),
                    Some(protected_sibling.clone()),
                    None,
                    None,
                    Vec::new(),
                    None,
                    false,
                )
                .expect_err("cmd_verify MUST refuse overwriting active-generation sibling via --summary");
                assert!(
                    err_sum.to_string().contains("refusing to overwrite"),
                    "expected protected-path overwrite refusal, got: {err_sum:#}"
                );

                let err_req = cmd_verify(
                    Some(single_path.clone()),
                    Some(sum_path.clone()),
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    "default-epoch-v1".to_string(),
                    Some(vk_path.clone()),
                    false,
                    Vec::new(),
                    None,
                    Some(protected_sibling.clone()),
                    None,
                    Vec::new(),
                    None,
                    false,
                )
                .expect_err("cmd_verify MUST refuse overwriting active-generation sibling via --request-body-out");
                assert!(
                    err_req.to_string().contains("refusing to overwrite"),
                    "expected protected-path overwrite refusal, got: {err_req:#}"
                );
            }

            // `cmd_reveal` MUST STILL succeed (active generation siblings untouched!) AND refuse
            // overwriting standalone `.lock` / `.tx.json` sidecars!
            let standalone_dir = base.join("r11_standalone_reveal");
            create_private_output_dir(&standalone_dir).expect("create standalone_dir");
            let st_sum = standalone_dir.join("standalone.summary.receipt.json");
            let st_enc = standalone_dir.join("standalone.audit.enc");
            let st_key = standalone_dir.join("standalone.audit.key");
            write_private_output_file(&st_sum, &serde_json::to_vec_pretty(&summary).unwrap())
                .unwrap();
            write_encrypted_audit_files(&archive, &st_enc, &st_key)
                .expect("write standalone encrypted audit files");
            let st_lock = standalone_audit_lock_path(&st_enc).unwrap();
            let st_tx = standalone_audit_tx_path(&st_enc).unwrap();

            for protected_sidecar in [&st_lock, &st_tx] {
                let err_rev = cmd_reveal(
                    st_sum.clone(),
                    st_enc.clone(),
                    st_key.clone(),
                    vec![1],
                    protected_sidecar.clone(),
                )
                .expect_err("cmd_reveal MUST refuse overwriting standalone .lock/.tx.json sidecar");
                assert!(
                    err_rev.to_string().contains("refusing to overwrite"),
                    "expected protected-path overwrite refusal, got: {err_rev:#}"
                );
            }

            let st_reveal_out = standalone_dir.join("revealed_standalone.json");
            cmd_reveal(st_sum, st_enc, st_key, vec![1], st_reveal_out.clone())
                .expect("standalone cmd_reveal to distinct output path must succeed");
            assert!(st_reveal_out.exists());

            let ok_reveal_out = gen_dir.join("revealed.json");
            cmd_reveal(sum_path, enc_path, key_path, vec![1], ok_reveal_out.clone())
                .expect("cmd_reveal to distinct output path must succeed");
            assert!(ok_reveal_out.exists());
        }

        // 6. [R11-SC-M6] Non-blocking bounded `AuditPersistWorker` handles channel backpressure
        //    without blocking, persists all queued + shutdown audits via spawn_blocking, and
        //    surfaces persistence errors cleanly.
        {
            let persist_dir = base.join("r11_audit_worker");
            create_private_output_dir(&persist_dir).expect("create persist_dir");
            let write_errs = Arc::new(StdMutex::new(BoundedErrorLog::default()));
            let protected_path = persist_dir.join("conn-099.audit.json");
            write_private_output_file(&protected_path, b"PROTECTED_DO_NOT_OVERWRITE").unwrap();
            let worker_lock =
                Arc::new(acquire_out_dir_exclusive_lock(&persist_dir).expect("acquire lock"));
            let mut worker = AuditPersistWorker::spawn_with_capacity(
                persist_dir.clone(),
                Arc::new(vec![protected_path.clone()]),
                write_errs.clone(),
                Arc::clone(&worker_lock),
                1,
            );
            let make_audit = |cid: u64| ConnectionAuditReport {
                conn_id: cid,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 1,
                turns_audited: 1,
                body_records_audited: 1,
                anti_body_tamper_ok: true,
                error: None,
            };
            // Enqueue multiple batches non-blockingly into a capacity-1 worker (forces re-buffering!).
            for cid in 1..=5u64 {
                worker.try_enqueue_job_nonblocking(AuditPersistJob {
                    shutdown_audit: None,
                    daemon_audits: vec![make_audit(cid)],
                    phase: "audit",
                });
            }
            let incomplete_latch = AtomicBool::new(false);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            let worker_errs = worker
                .finish_with_deadline(
                    Some(AuditPersistJob {
                        shutdown_audit: Some(make_audit(6)),
                        daemon_audits: vec![make_audit(99)],
                        phase: "shutdown",
                    }),
                    deadline,
                    &incomplete_latch,
                )
                .await;
            assert!(!incomplete_latch.load(Ordering::SeqCst));
            for cid in 1..=6u64 {
                assert!(
                    persist_dir.join(format!("conn-{cid:03}.audit.json")).exists(),
                    "conn-{cid:03}.audit.json must be persisted by background worker"
                );
            }
            // Protected conn-099 path MUST remain untouched and surface a persistence error!
            assert_eq!(
                std::fs::read(&protected_path).unwrap(),
                b"PROTECTED_DO_NOT_OVERWRITE"
            );
            assert!(
                !worker_errs.is_empty() && !write_errs.lock().unwrap().is_empty(),
                "protected-path persistence collision must be reported by worker"
            );
        }

        // 7. [R11-SC-M7] Streaming offline `--chain` verification in `cmd_verify` tracks exact
        //    `--receipt` membership in O(1) memory without retaining the chain.
        {
            let chain_dir = base.join("r11_streaming_chain");
            create_private_output_dir(&chain_dir).expect("create chain_dir");
            let conn_uid = "b".repeat(96);
            let mut t1_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"hello"}]}"#,
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"world"}]}"#,
            )
            .payload;
            t1_payload.timestamp_utc = "2026-12-10T00:00:01Z".into();
            t1_payload.verifier_conn_uid = Some(conn_uid.clone());
            t1_payload.reused_tls_connection = false;
            t1_payload.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let t1 = SignedReceipt::sign(t1_payload, &kp).unwrap();

            let mut t2_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"world"},{"role":"user","content":"next"}]}"#,
                br#"{"id":"msg_2","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"done"}]}"#,
            )
            .payload;
            t2_payload.timestamp_utc = "2026-12-10T00:00:02Z".into();
            t2_payload.verifier_conn_uid = Some(conn_uid);
            t2_payload.reused_tls_connection = true;
            t2_payload.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let t2 = SignedReceipt::sign(t2_payload, &kp).unwrap();

            // A third Turn-2 receipt NOT in the chain (must NOT be granted continuation exception!)
            let outsider_t2 = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                2,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"FORCED_OUTSIDER"},{"role":"user","content":"next"}]}"#,
                br#"{"id":"msg_3","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"nope"}]}"#,
            );

            let p1 = chain_dir.join("wire-001.receipt.json");
            let p2 = chain_dir.join("wire-002.receipt.json");
            let p_out = chain_dir.join("outsider-002.receipt.json");
            write_private_output_file(&p1, &serde_json::to_vec(&t1).unwrap()).unwrap();
            write_private_output_file(&p2, &serde_json::to_vec(&t2).unwrap()).unwrap();
            write_private_output_file(&p_out, &serde_json::to_vec(&outsider_t2).unwrap()).unwrap();

            // Turn-2 receipt present inside `--chain [p1, p2]` MUST pass under FrontierHigh!
            cmd_verify(
                Some(p2.clone()),
                None,
                None,
                None,
                false,
                None,
                None,
                None,
                "default-epoch-v1".to_string(),
                Some(vk_path.clone()),
                false,
                vec![p1.clone(), p2.clone()],
                None,
                None,
                Some(PolicyPreset::FrontierHigh),
                Vec::new(),
                None,
                false,
            )
            .expect("streaming --chain + matching Turn-2 --receipt must pass under policy");

            // Outsider Turn-2 receipt NOT in `--chain [p1, p2]` MUST fail first-turn policy!
            cmd_verify(
                Some(p_out),
                None,
                None,
                None,
                false,
                None,
                None,
                None,
                "default-epoch-v1".to_string(),
                Some(vk_path),
                false,
                vec![p1, p2],
                None,
                None,
                Some(PolicyPreset::FrontierHigh),
                Vec::new(),
                None,
                false,
            )
            .expect_err("outsider Turn-2 --receipt not in streaming --chain MUST fail policy");
        }

        // 8. [R11-SC-L12] `codex_auth_json_uses_chatgpt_oauth` requires a recognized nonempty
        //    OAuth token field (`access_token`, `id_token`, or `refresh_token`), rejecting
        //    metadata-only `tokens.account_id`.
        {
            let auth_dir = base.join("r11_codex_auth");
            create_private_output_dir(&auth_dir).expect("create auth_dir");

            let account_id_only = auth_dir.join("account_id_only.json");
            std::fs::write(
                &account_id_only,
                br#"{"OPENAI_API_KEY":"key-placeholder","tokens":{"account_id":"acct_123456"}}"#,
            )
            .unwrap();
            assert!(
                !codex_auth_json_uses_chatgpt_oauth(&account_id_only),
                "account_id alone under tokens MUST NOT select ChatGPT OAuth route"
            );

            let blank_token_with_account_id = auth_dir.join("blank_token.json");
            std::fs::write(
                &blank_token_with_account_id,
                br#"{"tokens":{"account_id":"acct_123456","access_token":"   ","id_token":""}}"#,
            )
            .unwrap();
            assert!(
                !codex_auth_json_uses_chatgpt_oauth(&blank_token_with_account_id),
                "whitespace-only OAuth token fields with account_id MUST return false"
            );

            for field in ["access_token", "id_token", "refresh_token"] {
                let p = auth_dir.join(format!("valid_{field}.json"));
                std::fs::write(
                    &p,
                    format!(r#"{{"tokens":{{"account_id":"acct_123","{field}":"oauth_tok_val"}}}}"#),
                )
                .unwrap();
                assert!(
                    codex_auth_json_uses_chatgpt_oauth(&p),
                    "recognized nonempty OAuth field {field} must return true"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn r12_main_cli_hardening_all_defects() {
        use noldor::protocol::base64_encode;
        use noldor::summary::{
            NoldorSummaryReceipt, TurnLeafRecord, compute_merkle_root_sha384,
            compute_turn_leaf_sha384,
        };
        use sha2::{Digest as _, Sha384};
        use tokio::io::AsyncWriteExt as _;

        let base = std::env::temp_dir().join(format!("noldor-r12-main-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        create_private_output_dir(&base).expect("create r12 base dir");

        let kp = PqDualKeypair::generate().expect("generate kp");
        let vk = kp.verifying_key();
        let vk_path = base.join("verifier.pqpub.json");
        write_private_output_file(&vk_path, &serde_json::to_vec(&vk).expect("ser vk"))
            .expect("write vk");

        let make_test_summary = |conn_id: u64,
                                 turns_count: usize,
                                 strict_all: Option<bool>,
                                 chain_verified: bool,
                                 anti_body_tamper_ok: bool,
                                 model: &str,
                                 final_text: Option<String>|
         -> SignedSummaryReceipt {
            let prompt_sha = hex::encode(Sha384::digest(b"hello"));
            let output_sha = hex::encode(Sha384::digest(
                final_text.as_deref().unwrap_or("").as_bytes(),
            ));
            SignedSummaryReceipt::sign(
                NoldorSummaryReceipt {
                    protocol: noldor::summary::SUMMARY_RECEIPT_PROTOCOL.to_string(),
                    noldor_version: env!("CARGO_PKG_VERSION").to_string(),
                    assurance_tier: if turns_count == 1 {
                        AssuranceTier::PureInference
                    } else {
                        AssuranceTier::ApiProvenance
                    },
                    host: "api.anthropic.com".to_string(),
                    conn_id,
                    timestamp_start_utc: "2026-12-10T00:00:00Z".to_string(),
                    timestamp_end_utc: "2026-12-10T00:00:01Z".to_string(),
                    tls_version: "TLSv1.3".to_string(),
                    cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                    key_exchange_group: "X25519MLKEM768".to_string(),
                    base_ot: "noldor-pq-mlkem1024-base-ot-v1".to_string(),
                    signature_scheme: "ML-DSA-87 + SLH-DSA-SHA2-256f".to_string(),
                    server_cert_leaf_sha384: "0".repeat(96),
                    turns_count,
                    models_used: vec![model.to_string()],
                    min_reasoning_effort: Some("high".to_string()),
                    policy_verified: true,
                    strict_anti_forcing_ok: true,
                    pure_single_user_turn: turns_count == 1,
                    all_turns_completed_2xx: true,
                    had_session_abort_or_error: false,
                    chain_verified,
                    anti_body_tamper_ok,
                    anti_body_tamper_mode: Some(if strict_all == Some(true) {
                        "preventive-zk".to_string()
                    } else {
                        "relay-attested-close-audit".to_string()
                    }),
                    strict_body_zk_all_turns: strict_all,
                    tool_calls_seen: None,
                    tools_seen: Some(false),
                    commit_before_decrypt: true,
                    verifier_require_commit_before_decrypt: true,
                    zero_retention: true,
                    task_id: Some(format!("r12-conn-{conn_id}")),
                    account_nullifier_sha384: Some(format!("{conn_id:096x}")),
                    nullifier_source: Some("api-key-sha384".to_string()),
                    initial_prompt_sha384: prompt_sha,
                    initial_prompt_text: Some("hello".to_string()),
                    final_output_sha384: output_sha,
                    final_output_text: final_text,
                    transcript_merkle_root_sha384: hex::encode(compute_merkle_root_sha384(&[])),
                    repo_commit_sha: None,
                    tee_attestation: None,
                },
                &kp,
            )
            .expect("sign test summary")
        };

        // 1. [R12-SC-H1] Immediate HTTP credential capture on head arrival (surviving body
        //    timeout / I/O error) AND propagation of incomplete capture to receipt, summary,
        //    and child-stream publication gates!
        {
            let guard_off = PiiGuard::new(PiiMode::Off);
            let tracker_mu = StdMutex::new(RunCredentialTracker::default());
            let incomplete = AtomicBool::new(false);

            // (a) Valid head with opaque credential followed by body timeout: credential MUST be
            //     captured immediately before body read fails!
            let (mut client_w, mut server_s) = tokio::io::duplex(4096);
            let body_timeout_tok = concat!("tok_", "r12_body_timeout_opaque_1111");
            let head_only_req = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: Bearer {body_timeout_tok}\r\nContent-Length: 500\r\n\r\n"
            );
            client_w
                .write_all(head_only_req.as_bytes())
                .await
                .expect("write head only");
            // Keep `client_w` open without writing the 500-byte body so body read times out!
            let mut partial = Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            let err = read_and_capture_local_http_request_with_expect(
                &mut server_s,
                &mut partial,
                &tracker_mu,
                &incomplete,
                Some(Duration::from_millis(60)),
                Some(Duration::from_millis(60)),
            )
            .await
            .expect_err("stalled body MUST return IdleTimeout");
            assert!(matches!(err, HttpRequestReadError::IdleTimeout));
            drop(client_w);

            // Even though the body timed out, the head credential MUST already be recorded and
            // block child stdout/stderr!
            let tracked = tracker_mu.lock().unwrap();
            let mut out_buf = format!("output echoing {body_timeout_tok}").into_bytes();
            let mut err_buf = b"ok".to_vec();
            let child_res = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &tracked,
                &mut out_buf,
                &mut err_buf,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                incomplete.load(Ordering::SeqCst),
            );
            assert!(
                child_res.cli_output.is_none() && child_res.child_secret_leak_error.is_some(),
                "head credential from body-timed-out request MUST block child output"
            );
            drop(tracked);

            // (b) Unsupported `Expect` header MUST latch incomplete_capture across ALL publication
            //     gates: receipt write audit, receipt secret scan, summary publication, and child!
            let exp_tracker = StdMutex::new(RunCredentialTracker::default());
            let exp_incomplete = AtomicBool::new(false);
            let (mut exp_w, mut exp_s) = tokio::io::duplex(4096);
            exp_w
                .write_all(
                    b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nExpect: unsupported-token\r\nContent-Length: 2\r\n\r\n{}",
                )
                .await
                .unwrap();
            let mut exp_partial =
                Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            let exp_err = read_and_capture_local_http_request_with_expect(
                &mut exp_s,
                &mut exp_partial,
                &exp_tracker,
                &exp_incomplete,
                Some(Duration::from_secs(1)),
                Some(Duration::from_secs(1)),
            )
            .await
            .expect_err("unsupported Expect MUST fail");
            assert!(matches!(exp_err, HttpRequestReadError::ExpectationFailed));
            assert!(exp_incomplete.load(Ordering::SeqCst));

            let snap = exp_tracker.lock().unwrap().snapshot();
            assert!(snap.is_incomplete_capture() && snap.is_incomplete());

            let clean_rcpt = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                br#"{"messages":[{"role":"user","content":"hi"}]}"#,
                br#"{"ok":true}"#,
            );
            let (rcpt_blocks, _) = audit_receipt_response_before_write_with_run_history(
                &guard_off,
                &clean_rcpt.payload,
                &[],
                &snap,
            );
            assert!(
                rcpt_blocks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG),
                "incomplete capture MUST refuse receipt write: {rcpt_blocks:?}"
            );

            let raw_ok_req = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 2\r\n\r\n";
            let ok_split =
                parse_and_split_http_request(raw_ok_req, b"{}".to_vec(), "api.anthropic.com")
                    .expect("split clean http");
            let rcpt_scan = scan_turn_for_secret_leaks_with_run_history(
                &ok_split,
                b"{}",
                b"{}",
                &[],
                &snap,
            );
            assert!(
                rcpt_scan.hits > 0
                    && rcpt_scan
                        .leaks
                        .iter()
                        .any(|t| t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG),
                "incomplete capture MUST fail receipt secret scan: {rcpt_scan:?}"
            );

            let clean_sum = make_test_summary(1, 1, Some(true), true, true, "claude-opus-5-5", None);
            let sum_blocks = audit_summary_receipt_before_write_with_run_history(
                &guard_off,
                &clean_sum,
                &snap,
            );
            assert!(
                sum_blocks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_CAPTURE_INCOMPLETE_TAG),
                "incomplete capture MUST refuse summary publication: {sum_blocks:?}"
            );

            let tracked_exp = exp_tracker.lock().unwrap();
            let mut clean_out = b"clean answer".to_vec();
            let mut clean_err = b"clean err".to_vec();
            let withheld = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &tracked_exp,
                &mut clean_out,
                &mut clean_err,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                false,
            );
            assert!(withheld.cli_output.is_none() && withheld.cli_output_redacted);
            assert!(withheld.filtered_stderr.is_none());
            assert!(withheld.credential_tracker_overflow_blocked);
        }

        // 2. [R12-SC-H2] Pre-send head + body scan blocks historical rotated credentials in BOTH
        //    HTTP requests AND WebSocket upgrades (request target & unmasked headers)!
        {
            let old_rotated = concat!("tok_", "r12_rotated_history_2222");
            let mut hist = RunCredentialTracker::default();
            hist.record_one("cookie", format!("sid={old_rotated}").as_bytes());
            let hist_snap = hist.snapshot();

            // HTTP request with rotated historical credential in query string (unmasked Record 0)!
            let http_target_head = format!(
                "POST /v1/messages?leak={old_rotated} HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: Bearer new_fresh_tok_9999\r\nContent-Length: 2\r\n\r\n"
            );
            let http_split = parse_and_split_http_request(
                http_target_head.as_bytes(),
                b"{}".to_vec(),
                "api.anthropic.com",
            )
            .expect("split http");
            let http_scan = scan_request_pre_send_with_run_history(&http_split, b"{}", &hist_snap);
            assert!(
                http_scan.hits > 0,
                "HTTP pre-send MUST block rotated historical credential in request target: {http_scan:?}"
            );

            // WS upgrade with rotated historical credential in unmasked header & request target!
            let ws_target_head = format!(
                "GET /v1/responses?prev={old_rotated} HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer new_ws_tok_9999\r\n\r\n"
            );
            let ws_split = parse_and_split_ws_upgrade(ws_target_head.as_bytes(), "api.openai.com")
                .expect("split ws upgrade");
            let ws_scan = scan_request_pre_send_with_run_history(&ws_split, &[], &hist_snap);
            assert!(
                ws_scan.hits > 0,
                "WS upgrade pre-send MUST block rotated historical credential in target/unmasked head: {ws_scan:?}"
            );

            // WS upgrade with rotated historical credential in unmasked custom header!
            let ws_hdr_head = format!(
                "GET /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nX-Debug-Hint: {old_rotated}\r\nAuthorization: Bearer new_ws_tok_8888\r\n\r\n"
            );
            let ws_hdr_split =
                parse_and_split_ws_upgrade(ws_hdr_head.as_bytes(), "api.openai.com")
                    .expect("split ws upgrade with custom header");
            let ws_hdr_scan =
                scan_request_pre_send_with_run_history(&ws_hdr_split, &[], &hist_snap);
            assert!(
                ws_hdr_scan.hits > 0,
                "WS upgrade pre-send MUST block rotated historical credential in unmasked header: {ws_hdr_scan:?}"
            );
        }

        // 3. [R12-SC-H3] Tracker overflow rejects ALL outgoing application & control traffic
        //    (HTTP request, WS upgrade, WS turn payload, AND even empty WS control frames)!
        {
            let mut ovf_tracker = RunCredentialTracker::default();
            for i in 0..=MAX_RUN_TRACKED_CREDENTIALS {
                ovf_tracker.record_one("cookie", format!("sid=ovf_{i:04}_opaque").as_bytes());
            }
            assert!(ovf_tracker.is_overflowed());
            let ovf_snap = ovf_tracker.snapshot();

            let http_split = parse_and_split_http_request(
                b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 2\r\n\r\n",
                b"{}".to_vec(),
                "api.anthropic.com",
            )
            .unwrap();
            let http_ovf = scan_request_pre_send_with_run_history(&http_split, b"{}", &ovf_snap);
            assert!(
                http_ovf
                    .leaks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG),
                "overflowed tracker MUST block HTTP pre-send: {http_ovf:?}"
            );

            let ws_split = parse_and_split_ws_upgrade(
                b"GET /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
                "api.openai.com",
            )
            .unwrap();
            let ws_upg_ovf = scan_request_pre_send_with_run_history(&ws_split, &[], &ovf_snap);
            assert!(
                ws_upg_ovf
                    .leaks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG),
                "overflowed tracker MUST block WS upgrade pre-send: {ws_upg_ovf:?}"
            );

            let ws_turn_ovf = scan_ws_turn_pre_send_with_run_history(
                &ws_split,
                br#"{"type":"response.create","input":"clean"}"#,
                &[],
                &ovf_snap,
            );
            assert!(
                ws_turn_ovf
                    .leaks
                    .iter()
                    .any(|t| t == RUN_CREDENTIAL_TRACKER_OVERFLOW_TAG),
                "overflowed tracker MUST block WS application turn pre-send: {ws_turn_ovf:?}"
            );

            let guard_off = PiiGuard::new(PiiMode::Off);
            assert!(
                matches!(
                    check_ws_control_payload_pre_send(
                        &guard_off,
                        &ws_split,
                        "ws_control_payload",
                        b"",
                        &[],
                        &ovf_snap,
                    ),
                    Err(WsControlPreSendBlock::SecretLeak {
                        tracker_overflowed: true,
                        ..
                    })
                ),
                "overflowed tracker MUST reject even empty WS control frames"
            );
        }

        // 4. [R12-SC-H4] `build_agy_proxy_credential_recorder` captures BOTH request & response
        //    credentials into `RunCredentialTracker` and fails closed on parse failure or overflow!
        {
            let run_creds = Arc::new(StdMutex::new(RunCredentialTracker::default()));
            let incomplete = Arc::new(AtomicBool::new(false));
            let recorder =
                build_agy_proxy_credential_recorder(run_creds.clone(), incomplete.clone());

            let req_tok = concat!("tok_", "r12_agy_direct_req_3333");
            let req_head = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {req_tok}\r\nContent-Length: 2\r\n\r\n"
            );
            recorder(req_head.as_bytes(), false).expect("record AGY request head");

            let resp_cookie = "AgyDirectRespSession4444";
            let resp_head = format!(
                "HTTP/1.1 200 OK\r\nSet-Cookie: sid={resp_cookie}; Path=/v1internal; HttpOnly\r\nContent-Length: 2\r\n\r\n"
            );
            recorder(resp_head.as_bytes(), true).expect("record AGY response head");
            assert!(!incomplete.load(Ordering::SeqCst));

            // Both request & response credentials captured via AGY proxy MUST now block child
            // output even under PiiMode::Off!
            let guard_off = PiiGuard::new(PiiMode::Off);
            {
                let tracked = run_creds.lock().unwrap();
                let mut out1 = format!("echo {req_tok}").into_bytes();
                let mut err1 = Vec::new();
                let a1 = audit_child_streams_after_run(
                    &guard_off,
                    &tracked,
                    &mut out1,
                    &mut err1,
                    false,
                    false,
                    false,
                );
                assert!(a1.cli_output.is_none() && a1.child_secret_leak_error.is_some());

                let mut out2 = b"ok".to_vec();
                let mut err2 = format!("err {resp_cookie}").into_bytes();
                let a2 = audit_child_streams_after_run(
                    &guard_off,
                    &tracked,
                    &mut out2,
                    &mut err2,
                    false,
                    false,
                    false,
                );
                assert!(a2.filtered_stderr.is_none() && a2.child_secret_leak_error.is_some());
            }

            // Malformed response head MUST fail closed AND latch both incomplete_capture and
            // `any_incomplete_response_audit`!
            assert!(
                recorder(b"NOT_HTTP\r\n\r\n", true).is_err(),
                "malformed AGY response head must return Err fail-closed"
            );
            assert!(incomplete.load(Ordering::SeqCst));
            assert!(run_creds.lock().unwrap().is_incomplete_capture());
            // Subsequent valid head MUST ALSO fail closed once incomplete is latched!
            assert!(recorder(req_head.as_bytes(), false).is_err());
        }

        // 5. [R12-SC-M1] Active-turn automatic Pong guard checks PII, upgrade-request secret,
        //    101-response secret, historical run credentials, and incomplete/overflowed tracker!
        {
            let ws_req_tok = concat!("tok_", "r12_active_pong_req_5555");
            let raw_ws_upgrade = format!(
                "GET /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer {ws_req_tok}\r\n\r\n"
            );
            let ws_split =
                parse_and_split_ws_upgrade(raw_ws_upgrade.as_bytes(), "api.openai.com").unwrap();
            let guard = PiiGuard::new(PiiMode::Scrub)
                .with_forbidden_literals(vec!["canary-r12-active-pong".to_string()]);
            let upgrade_101 = [TypedSecretSlice {
                header_name: "set-cookie",
                value: b"sid=ActivePong101Secret6666; HttpOnly",
            }];
            let mut hist = RunCredentialTracker::default();
            hist.record_one("cookie", b"old=ActivePongHistSecret7777");
            let hist_snap = hist.snapshot();

            assert!(matches!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_active_turn_auto_pong_payload",
                    b"ping:canary-r12-active-pong",
                    &upgrade_101,
                    &hist_snap,
                ),
                Err(WsControlPreSendBlock::Pii(_))
            ));
            assert!(matches!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_active_turn_auto_pong_payload",
                    b"ping:ActivePong101Secret6666",
                    &upgrade_101,
                    &hist_snap,
                ),
                Err(WsControlPreSendBlock::SecretLeak { .. })
            ));
            assert!(matches!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_active_turn_auto_pong_payload",
                    b"ping:ActivePongHistSecret7777",
                    &upgrade_101,
                    &hist_snap,
                ),
                Err(WsControlPreSendBlock::SecretLeak { .. })
            ));
            assert!(
                check_ws_control_payload_pre_send(
                    &guard,
                    &ws_split,
                    "ws_active_turn_auto_pong_payload",
                    b"hb-ok",
                    &upgrade_101,
                    &hist_snap,
                )
                .is_ok()
            );
        }

        // 6. [R12-SC-M2] `AuditPersistWorker` keeps `Arc<OutDirExclusiveLock>` held inside the
        //    in-flight `spawn_blocking` write even after `finish_with_deadline` times out and
        //    aborts the async worker task and the caller drops its own lock clone!
        {
            let lock_dir = base.join("r12_audit_worker_lock");
            create_private_output_dir(&lock_dir).expect("create lock_dir");
            let out_dir_lock =
                Arc::new(acquire_out_dir_exclusive_lock(&lock_dir).expect("acquire initial lock"));
            let write_errs = Arc::new(StdMutex::new(BoundedErrorLog::default()));
            let entered_blocking = Arc::new(std::sync::Barrier::new(2));
            let release_blocking = Arc::new(std::sync::Barrier::new(2));
            let entered_c = Arc::clone(&entered_blocking);
            let release_c = Arc::clone(&release_blocking);

            let mut worker = AuditPersistWorker::spawn_inner(
                lock_dir.clone(),
                Arc::new(Vec::new()),
                write_errs,
                Arc::clone(&out_dir_lock),
                4,
                Some(Arc::new(move || {
                    entered_c.wait();
                    release_c.wait();
                })),
            );
            let sample_audit = ConnectionAuditReport {
                conn_id: 42,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 1,
                turns_audited: 1,
                body_records_audited: 1,
                anti_body_tamper_ok: true,
                error: None,
            };
            assert!(worker.try_enqueue_job_nonblocking(AuditPersistJob {
                shutdown_audit: None,
                daemon_audits: vec![sample_audit],
                phase: "audit",
            }));

            // Wait until the blocking write closure is actively running.
            tokio::task::spawn_blocking(move || entered_blocking.wait())
                .await
                .unwrap();

            // Force `finish_with_deadline` to time out immediately and abort the async task, AND
            // drop the caller's own `Arc<OutDirExclusiveLock>` handle!
            let incomplete_latch = AtomicBool::new(false);
            let _ = worker
                .finish_with_deadline(
                    None,
                    tokio::time::Instant::now() + Duration::from_millis(20),
                    &incomplete_latch,
                )
                .await;
            assert!(incomplete_latch.load(Ordering::SeqCst));
            drop(out_dir_lock);

            // While the `spawn_blocking` write is still blocked on `release_blocking`, the
            // directory lock MUST STILL BE HELD (another run cannot acquire it)!
            let contested = acquire_out_dir_exclusive_lock(&lock_dir);
            assert!(
                contested.is_err(),
                "directory lock MUST remain held while in-flight spawn_blocking audit write runs"
            );

            // Release the blocking write and verify the lock becomes acquirable cleanly once done!
            tokio::task::spawn_blocking(move || release_blocking.wait())
                .await
                .unwrap();
            let mut reacquired = false;
            for _ in 0..50 {
                if acquire_out_dir_exclusive_lock(&lock_dir).is_ok() {
                    reacquired = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(
                reacquired,
                "directory lock must be released once in-flight spawn_blocking audit write finishes"
            );
            assert!(lock_dir.join("conn-042.audit.json").exists());
        }

        // 7. [R12-SC-M3 + R12-NS-M10] Unified bundle protection covers BOTH direct-generation
        //    layouts (parent `.gen.json`/`.gen.lock` sidecars + compatibility files) AND top-level
        //    compatibility layouts (compatibility `audit.enc`/`audit.key` + sidecars + active gen)!
        {
            let bundle_dir = base.join("r12_unified_bundle_protect");
            create_private_output_dir(&bundle_dir).expect("create bundle_dir");
            let req = br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#;
            let resp = br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}]}"#;
            let leaf = TurnLeafRecord {
                turn_index: 1,
                request_line: "POST /v1/messages HTTP/1.1".to_string(),
                request_body_sha384: hex::encode(Sha384::digest(req)),
                response_body_sha384: hex::encode(Sha384::digest(resp)),
                canonical_model: "claude-opus-5-5".to_string(),
                reasoning_effort: "high".to_string(),
                tool_calls_digest_sha384: hex::encode(Sha384::digest(b"")),
            };
            let merkle_root = hex::encode(compute_merkle_root_sha384(&[
                compute_turn_leaf_sha384(&leaf),
            ]));
            let req_zstd = zstd::encode_all(req.as_slice(), 3).unwrap();
            let resp_zstd = zstd::encode_all(resp.as_slice(), 3).unwrap();
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.anthropic.com".to_string(),
                conn_id: 1,
                turns: vec![LocalAuditTurnEntry {
                    leaf,
                    request_body_encoding: "plain".to_string(),
                    request_body_zstd_b64: base64_encode(&req_zstd),
                    response_body_zstd_b64: base64_encode(&resp_zstd),
                }],
            };
            let mut summary =
                make_test_summary(1, 1, Some(true), true, true, "claude-opus-5-5", Some("ok".into()));
            summary.payload.transcript_merkle_root_sha384 = merkle_root;
            let summary = SignedSummaryReceipt::sign(summary.payload, &kp).unwrap();

            let top_sum = bundle_dir.join("conn-001.summary.receipt.json");
            let top_enc = bundle_dir.join("conn-001.audit.enc");
            let top_key = bundle_dir.join("conn-001.audit.key");
            persist_summary_and_audit_bundle(&archive, &summary, &top_sum, &top_enc, &top_key)
                .expect("persist bundle");

            let (direct_gen_sum, _) = load_signed_summary_receipt(&top_sum).unwrap();
            let (parent_manifest, parent_lock) =
                generation_manifest_and_lock_paths(&top_sum).expect("manifest & lock");
            let gen_dir = direct_gen_sum.parent().unwrap();
            let gen_enc = gen_dir.join("audit.enc");
            let gen_key = gen_dir.join("audit.key");

            // (a) Top-level layout: `cmd_verify` MUST protect top-level compatibility `audit.enc`
            //     and `audit.key` (previously missed!) as well as manifest/lock/gen siblings!
            for target in [&top_enc, &top_key, &parent_manifest, &parent_lock, &gen_enc, &gen_key] {
                let err = cmd_verify(
                    None,
                    Some(top_sum.clone()),
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    "default-epoch-v1".to_string(),
                    Some(vk_path.clone()),
                    false,
                    Vec::new(),
                    Some(target.clone()),
                    None,
                    None,
                    Vec::new(),
                    None,
                    false,
                )
                .expect_err("cmd_verify (top-level) MUST protect all bundle files");
                assert!(
                    err.to_string().contains("refusing to overwrite"),
                    "unexpected error for {}: {err:#}",
                    target.display()
                );
            }

            // (b) Direct-generation layout: BOTH `cmd_verify` AND `cmd_reveal` MUST protect parent
            //     `.gen.json` manifest and `.gen.lock` sidecars (previously missed!) and gen files!
            for target in [&parent_manifest, &parent_lock, &gen_enc, &gen_key, &top_enc, &top_key] {
                let err_v = cmd_verify(
                    None,
                    Some(direct_gen_sum.clone()),
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                    "default-epoch-v1".to_string(),
                    Some(vk_path.clone()),
                    false,
                    Vec::new(),
                    Some(target.clone()),
                    None,
                    None,
                    Vec::new(),
                    None,
                    false,
                )
                .expect_err("cmd_verify (direct-gen) MUST protect parent manifest/lock and bundle files");
                assert!(
                    err_v.to_string().contains("refusing to overwrite"),
                    "unexpected verify error for {}: {err_v:#}",
                    target.display()
                );

                let err_r = cmd_reveal(
                    direct_gen_sum.clone(),
                    gen_enc.clone(),
                    gen_key.clone(),
                    vec![1],
                    target.clone(),
                )
                .expect_err("cmd_reveal (direct-gen) MUST protect parent manifest/lock and bundle files");
                assert!(
                    err_r.to_string().contains("refusing to overwrite"),
                    "unexpected reveal error for {}: {err_r:#}",
                    target.display()
                );
            }

            // (c) Case-aliased direct-generation summary (`SUMMARY.RECEIPT.JSON` on case-insensitive
            //     volumes) MUST STILL protect `audit.key` and `audit.enc`!
            if !dir_is_case_sensitive_for_path(gen_dir) {
                let upper_gen_sum = gen_dir.join("SUMMARY.RECEIPT.JSON");
                for target in [&gen_key, &gen_enc, &parent_manifest, &parent_lock] {
                    let err_alias = cmd_verify(
                        None,
                        Some(upper_gen_sum.clone()),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        "default-epoch-v1".to_string(),
                        Some(vk_path.clone()),
                        false,
                        Vec::new(),
                        Some(target.clone()),
                        None,
                        None,
                        Vec::new(),
                        None,
                        false,
                    )
                    .expect_err("case-aliased direct-gen summary MUST protect siblings & parent sidecars");
                    assert!(
                        err_alias.to_string().contains("refusing to overwrite"),
                        "unexpected case-alias error for {}: {err_alias:#}",
                        target.display()
                    );
                }
            }
        }

        // 8. [R12-SC-M6] Streaming summary finalization (`verify_run_summaries_incremental`)
        //    verifies summaries one at a time, accumulates counts/nullifiers/efforts/policy/audit
        //    coverage, and drops each full `SignedSummaryReceipt` immediately!
        {
            let sum_dir = base.join("r12_streaming_summaries");
            create_private_output_dir(&sum_dir).expect("create sum_dir");
            let s1 = make_test_summary(
                1,
                2,
                Some(true),
                true,
                true,
                "claude-opus-5-5",
                Some("A".repeat(4096)),
            );
            let s2 = make_test_summary(
                2,
                3,
                Some(false),
                true,
                true,
                "claude-opus-5-5",
                Some("B".repeat(4096)),
            );
            let p1 = sum_dir.join("conn-001.summary.receipt.json");
            let p2 = sum_dir.join("conn-002.summary.receipt.json");
            write_private_output_file(&p1, &serde_json::to_vec(&s1).unwrap()).unwrap();
            write_private_output_file(&p2, &serde_json::to_vec(&s2).unwrap()).unwrap();

            let entries = vec![
                (1u64, p1.clone(), sum_dir.join("conn-001.audit.enc"), sum_dir.join("conn-001.audit.key")),
                (2u64, p2.clone(), sum_dir.join("conn-002.audit.enc"), sum_dir.join("conn-002.audit.key")),
            ];
            let audits = vec![ConnectionAuditReport {
                conn_id: 2,
                host: "api.anthropic.com".to_string(),
                cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
                key_exchange_group: "X25519MLKEM768".to_string(),
                turns_completed: 3,
                turns_audited: 3,
                body_records_audited: 3,
                anti_body_tamper_ok: true,
                error: None,
            }];
            let mp = ModelPolicy::from_parts(Some(PolicyPreset::FrontierHigh), &[], None)
                .unwrap()
                .unwrap();
            let mut nullifiers = Vec::new();
            let mut efforts = Vec::new();
            let mut policy_errs = BoundedErrorLog::default();
            let res = verify_run_summaries_incremental(
                &entries,
                &vk,
                &audits,
                false,
                true,
                Some(&mp),
                &mut nullifiers,
                &mut efforts,
                &mut policy_errs,
            )
            .expect("streaming summary verification must pass");
            assert_eq!(res.summaries_count, 2);
            assert_eq!(res.total_turns_count, 5);
            assert!(res.all_chain_verified);
            assert!(res.policy_checked_any);
            assert!(res.audit_errors.is_empty());
            assert!(policy_errs.is_empty());
            assert_eq!(nullifiers.len(), 2);
            assert_eq!(efforts, vec!["high".to_string()]);
        }

        // 9. [R12-NS-M2] `validate_verifier_path_config` shares `registry_sidecar_lock_path` and
        //    rejects directory-form / trailing-slash `--nullifier-db` paths BEFORE startup!
        {
            let vdir = base.join("r12_verifier_db_dirform");
            create_private_output_dir(&vdir).expect("create vdir");
            let key_path = vdir.join("verifier.pqkey.json");
            let pub_path = vdir.join("verifier.pqpub.json");
            let trailing_slash_db = PathBuf::from(format!("{}/nullifiers.db/", vdir.display()));
            assert!(
                validate_verifier_path_config(
                    &key_path,
                    false,
                    Some(&pub_path),
                    Some(&trailing_slash_db),
                    false,
                    false,
                    &[],
                )
                .is_err(),
                "trailing-slash directory-form --nullifier-db MUST be rejected before keypair/pubkey creation"
            );
            let dot_db = vdir.join(".");
            assert!(
                validate_verifier_path_config(
                    &key_path,
                    false,
                    Some(&pub_path),
                    Some(&dot_db),
                    false,
                    false,
                    &[],
                )
                .is_err(),
                "dot directory-form --nullifier-db MUST be rejected"
            );
            // Normal DB path still rejects pubkey colliding with canonical `.lock`!
            let ok_db = vdir.join("nullifiers.db");
            let ok_lock = registry_sidecar_lock_path(&ok_db).unwrap();
            assert!(
                validate_verifier_path_config(
                    &key_path,
                    false,
                    Some(&ok_lock),
                    Some(&ok_db),
                    false,
                    false,
                    &[],
                )
                .is_err(),
                "pubkey aliasing canonical registry lock path MUST be rejected"
            );
        }

        // 10. [R12-SC-L1] `codex_auth_json_uses_chatgpt_oauth` matches supported modes EXACTLY
        //     (`chatgpt`, `chatgpt_oauth`, `oauth`) AND requires a recognized nonempty token field!
        {
            let odir = base.join("r12_codex_oauth_modes");
            create_private_output_dir(&odir).expect("create odir");

            // Malformed prefix starting with `chatgpt` MUST return false even with valid token!
            for bad_mode in [
                "chatgpt_disabled",
                "chatgpt-apikey",
                "chatgpt2",
                "unknown_mode",
            ] {
                let p = odir.join(format!("bad_{bad_mode}.json"));
                std::fs::write(
                    &p,
                    format!(r#"{{"auth_mode":"{bad_mode}","tokens":{{"access_token":"eyJtok"}}}}"#),
                )
                .unwrap();
                assert!(
                    !codex_auth_json_uses_chatgpt_oauth(&p),
                    "unsupported auth_mode {bad_mode:?} MUST return false"
                );
            }

            // Supported mode WITHOUT a recognized nonempty token field MUST return false!
            for good_mode in ["chatgpt", "chatgpt_oauth", "oauth"] {
                let p_no_tok = odir.join(format!("notok_{good_mode}.json"));
                std::fs::write(
                    &p_no_tok,
                    format!(r#"{{"auth_mode":"{good_mode}","tokens":{{"account_id":"acct_1"}}}}"#),
                )
                .unwrap();
                assert!(
                    !codex_auth_json_uses_chatgpt_oauth(&p_no_tok),
                    "auth_mode {good_mode:?} without recognized token MUST return false"
                );

                let p_ok = odir.join(format!("ok_{good_mode}.json"));
                std::fs::write(
                    &p_ok,
                    format!(r#"{{"auth_mode":"{good_mode}","tokens":{{"refresh_token":"rt_ok"}}}}"#),
                )
                .unwrap();
                assert!(
                    codex_auth_json_uses_chatgpt_oauth(&p_ok),
                    "exact supported auth_mode {good_mode:?} with nonempty token MUST return true"
                );
            }
        }

        // 11. [R12-SC-L3] `verify_offline_chain_streaming` uses `push_verified` (single verify
        //     pass per receipt) and verifies valid chains & rejects tampered chains accurately!
        {
            let cdir = base.join("r12_chain_single_verify");
            create_private_output_dir(&cdir).expect("create cdir");
            let conn_uid = "c".repeat(96);
            let mut p1_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"step1"}]}"#,
                br#"{"id":"m1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"ans1"}]}"#,
            )
            .payload;
            p1_payload.timestamp_utc = "2026-12-10T00:00:01Z".into();
            p1_payload.verifier_conn_uid = Some(conn_uid.clone());
            p1_payload.reused_tls_connection = false;
            p1_payload.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let r1 = SignedReceipt::sign(p1_payload, &kp).unwrap();

            let mut p2_payload = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"step1"},{"role":"assistant","content":"ans1"},{"role":"user","content":"step2"}]}"#,
                br#"{"id":"m2","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"ans2"}]}"#,
            )
            .payload;
            p2_payload.timestamp_utc = "2026-12-10T00:00:02Z".into();
            p2_payload.verifier_conn_uid = Some(conn_uid);
            p2_payload.reused_tls_connection = true;
            p2_payload.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let r2 = SignedReceipt::sign(p2_payload, &kp).unwrap();

            let f1 = cdir.join("wire-001.receipt.json");
            let f2 = cdir.join("wire-002.receipt.json");
            write_private_output_file(&f1, &serde_json::to_vec(&r1).unwrap()).unwrap();
            write_private_output_file(&f2, &serde_json::to_vec(&r2).unwrap()).unwrap();

            let mp = ModelPolicy::from_parts(Some(PolicyPreset::FrontierHigh), &[], None)
                .unwrap()
                .unwrap();
            let mut single_vk = None;
            let (rep, matched) = verify_offline_chain_streaming(
                &[f1, f2],
                Some(&vk),
                Some(&mp),
                &mut single_vk,
                Some(&r2),
            )
            .expect("single-verify push_verified chain must succeed");
            assert!(rep.chain_verified);
            assert!(matched);
        }

        // 12. [R12-NS-L3] Case-insensitive fallback is gated on actual directory case sensitivity
        //     so case-sensitive volumes do NOT reject distinct files differing only in case!
        {
            let cs_dir = base.join("r12_case_sensitivity");
            create_private_output_dir(&cs_dir).expect("create cs_dir");
            let lower = cs_dir.join("report.json");
            let upper = cs_dir.join("REPORT.JSON");
            // On a case-sensitive volume (`Some(true)`), distinct-case non-existent paths MUST NOT
            // collide via the fallback!
            assert!(
                !paths_match_case_insensitive_in_same_dir_with_sensitivity(
                    &lower,
                    &upper,
                    Some(true),
                )
                .unwrap(),
                "case-sensitive volume MUST NOT trigger case-insensitive match"
            );
            // On a case-insensitive volume (`Some(false)`), distinct-case paths in the same dir
            // MUST still be flagged as colliding!
            assert!(
                paths_match_case_insensitive_in_same_dir_with_sensitivity(
                    &lower,
                    &upper,
                    Some(false),
                )
                .unwrap(),
                "case-insensitive volume MUST flag differing-case paths in same dir"
            );
            assert!(
                ensure_not_protected_input_path_with_case_override(
                    &[lower.clone()],
                    &upper,
                    "--out",
                    Some(false),
                )
                .is_err(),
                "case-insensitive override MUST reject differing-case collision"
            );
            if dir_is_case_sensitive_for_path(&cs_dir) {
                assert!(
                    ensure_not_protected_input_path(&[lower], &upper, "--out").is_ok(),
                    "case-sensitive host volume MUST allow distinct files differing only in case"
                );
            } else {
                assert!(
                    ensure_not_protected_input_path(&[lower], &upper, "--out").is_err(),
                    "case-insensitive host volume MUST reject files differing only in case"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn r13_main_cli_hardening_all_defects() {
        use tokio::io::AsyncWriteExt as _;

        let base = std::env::temp_dir().join(format!("noldor-r13-main-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        create_private_output_dir(&base).expect("create r13 base dir");

        let kp = Arc::new(PqDualKeypair::generate().expect("generate kp"));
        let vk = kp.verifying_key();

        // 1. [R13-SC-H1 / R13-SC-H2 / R13-SC-L2] Pre-forward response-head/trailer/101 credential
        //    capture, post-admission pre-send revalidation under fresh snapshot + shared latch,
        //    and WS Close suppression when incomplete-capture latch is set!
        {
            let v_listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind local test verifier");
            let v_addr = v_listener.local_addr().expect("verifier addr");
            let v_kp = kp.clone();
            let v_task = tokio::spawn(async move {
                if let Ok((sock, _)) = v_listener.accept().await {
                    let _ =
                        run_verifier_connection(sock, v_kp, VerifierConfig::production(false))
                            .await;
                }
            });

            let relay_cfg = RelayConfig::production(
                v_addr,
                Some(vk.clone()),
                "api.anthropic.com".to_string(),
                443,
                true,
                false,
                false,
            );
            let daemon = RelayDaemon::connect(relay_cfg)
                .await
                .expect("connect test RelayDaemon");

            let out_dir = base.join("r13_relay_ctx");
            create_private_output_dir(&out_dir).expect("create relay out_dir");
            let secret_leak_errors = Arc::new(StdMutex::new(BoundedErrorLog::default()));
            let ctx = RelayServerContext {
                daemon,
                upstream_host: "api.anthropic.com".to_string(),
                out_dir,
                prefix: "wire".to_string(),
                protected_input_paths: Arc::new(Vec::new()),
                normalized_refuse_paths: Arc::new(Vec::new()),
                pii_guard: Arc::new(PiiGuard::new(PiiMode::Off)),
                summary_only: false,
                redact_summary_text: false,
                repo_commit_sha: None,
                finalize_state: Arc::new(StdMutex::new(SummaryFinalizeState::default())),
                recorded_receipts: None,
                recorded_summaries: None,
                recorded_audits: None,
                local_ws_audit_failures: None,
                sybil_errors: None,
                policy_errors: None,
                saw_retryable: Arc::default(),
                secret_leak_errors: Some(secret_leak_errors.clone()),
                pii_errors: None,
                summary_errors: None,
                receipt_write_errors: Arc::new(StdMutex::new(BoundedErrorLog::default())),
                incomplete_response_audits: Arc::new(AtomicUsize::new(0)),
                any_incomplete_response_audit: Arc::new(AtomicBool::new(false)),
                run_credentials: Arc::new(StdMutex::new(RunCredentialTracker::default())),
                shutdown_notify: Arc::new(Notify::new()),
                shutdown_requested: Arc::new(AtomicBool::new(false)),
            };

            let cookie_val = concat!("sid_", "r13_pre_forward_cookie_9911");
            let trailer_cookie = concat!("tr_", "r13_chunked_trailer_cookie_8822");
            let ws_101_cookie = concat!("ws_", "r13_upgrade_101_cookie_7733");

            // Prepare a request echoing `cookie_val` in its body (passes BEFORE sibling receives
            // the response head, MUST fail post-admission AFTER `record_relay_response_head_or_trailer_pre_forward`!).
            let body_with_cookie = format!(r#"{{"prompt":"echo {cookie_val}"}}"#).into_bytes();
            let req_head = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                body_with_cookie.len()
            );
            let split = parse_and_split_http_request(
                req_head.as_bytes(),
                body_with_cookie.clone(),
                "api.anthropic.com",
            )
            .expect("split test HTTP request");

            // Before sibling records response cookie: post-admission check passes and WS Close allowed.
            assert!(
                revalidate_admitted_request_pre_send(&ctx, &split, &body_with_cookie, "HTTP")
                    .is_ok()
            );
            assert!(should_send_upstream_ws_close(&ctx));

            // Sibling receives response head -> pre-forward callback records `Set-Cookie`.
            let resp_head = format!(
                "HTTP/1.1 200 OK\r\nSet-Cookie: sess={cookie_val}; HttpOnly; Secure\r\nContent-Length: 2\r\n\r\n"
            );
            record_relay_response_head_or_trailer_pre_forward(
                &ctx,
                resp_head.as_bytes(),
                "HTTP relay response head/trailer",
            )
            .expect("valid response head must record cleanly");

            // Queued request now fails post-admission revalidation BEFORE first outbound write!
            let err = revalidate_admitted_request_pre_send(&ctx, &split, &body_with_cookie, "HTTP")
                .expect_err("post-admission revalidation MUST catch cookie recorded while queued");
            assert!(format!("{err:#}").contains(ADMITTED_PRE_SEND_BLOCK_MARKER));
            assert!(!secret_leak_errors.lock().unwrap().is_empty());

            // Chunked trailer block (canonical `HTTP/1.1 200 OK\r\n...\r\n\r\n`) and `101` head
            // MUST also record credentials before forwarding!
            let trailer_head =
                format!("HTTP/1.1 200 OK\r\nSet-Cookie: tr={trailer_cookie}; Path=/\r\n\r\n");
            record_relay_response_head_or_trailer_pre_forward(
                &ctx,
                trailer_head.as_bytes(),
                "HTTP relay response head/trailer",
            )
            .expect("chunked trailer head must record cleanly");
            let ws_101_head = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSet-Cookie: ws={ws_101_cookie}\r\n\r\n"
            );
            record_relay_response_head_or_trailer_pre_forward(
                &ctx,
                ws_101_head.as_bytes(),
                "WS upgrade 101 response head",
            )
            .expect("101 response head must record cleanly");

            let body_trailer = format!(r#"{{"prompt":"{trailer_cookie}"}}"#).into_bytes();
            let body_101 = format!(r#"{{"prompt":"{ws_101_cookie}"}}"#).into_bytes();
            let clean_split = parse_and_split_http_request(
                b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 2\r\n\r\n",
                b"{}".to_vec(),
                "api.anthropic.com",
            )
            .expect("clean split");
            assert!(
                revalidate_admitted_request_pre_send(&ctx, &clean_split, &body_trailer, "HTTP")
                    .is_err(),
                "chunked trailer Set-Cookie MUST be caught by post-admission revalidation"
            );
            assert!(
                revalidate_admitted_request_pre_send(&ctx, &clean_split, &body_101, "HTTP")
                    .is_err(),
                "101 Switching Protocols Set-Cookie MUST be caught by post-admission revalidation"
            );

            // Malformed response head MUST fail closed, latch incomplete capture + shared audit
            // latch, block even a clean queued request, AND suppress upstream WS Close frames!
            let bad_resp_err = record_relay_response_head_or_trailer_pre_forward(
                &ctx,
                b"HTTP/1.1 200 OK\r\n obs-fold: bad\r\n\r\n",
                "HTTP relay response head/trailer",
            )
            .expect_err("malformed response head MUST fail closed");
            assert!(format!("{bad_resp_err:#}").contains(RESPONSE_CREDENTIAL_BLOCK_MARKER));
            assert!(ctx.any_incomplete_response_audit.load(Ordering::Acquire));
            assert!(snapshot_run_credentials(&ctx).is_incomplete());
            assert!(
                revalidate_admitted_request_pre_send(&ctx, &clean_split, b"{}", "HTTP").is_err(),
                "latched incomplete capture MUST block even clean queued requests post-admission"
            );
            assert!(
                !should_send_upstream_ws_close(&ctx),
                "R13-SC-L2: incomplete-capture latch MUST suppress upstream WS Close frames"
            );

            // Also verify `any_incomplete_response_audit` alone (without tracker flag) suppresses
            // upstream WS Close frames!
            let ctx_latch_only = RelayServerContext {
                any_incomplete_response_audit: Arc::new(AtomicBool::new(true)),
                run_credentials: Arc::new(StdMutex::new(RunCredentialTracker::default())),
                ..ctx.clone()
            };
            assert!(
                !should_send_upstream_ws_close(&ctx_latch_only),
                "R13-SC-L2: shared any_incomplete_response_audit latch MUST suppress WS Close"
            );

            drop(ctx_latch_only);
            drop(ctx);
            v_task.abort();
            let _ = v_task.await;
        }

        // 2. [R13-HTTP-M3 + R13-SC-H3] OAuth query credential extraction AND direct AGY
        //    outbound historical-credential + shared incomplete-audit validator!
        {
            let oauth_tok = concat!("ya29.", "r13_oauth_query_token_alpha_4455");
            let id_tok = concat!("eyJ", "r13_id_token_beta_5566");
            let encoded_refresh = concat!("rt_", "r13_refresh_token_gamma_6677");
            let query_req = format!(
                "GET /oauth2/v1/tokeninfo?access_token={oauth_tok}&id_token={id_tok}&refresh_token=rt%5Fr13%5Frefresh%5Ftoken%5Fgamma%5F6677 HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            let extracted = extract_typed_request_credentials_from_raw_head(query_req.as_bytes())
                .expect("extract OAuth query credentials");
            let extracted_vals: Vec<&[u8]> = extracted.iter().map(|(_, v)| v.as_slice()).collect();
            assert!(extracted_vals.contains(&oauth_tok.as_bytes()));
            assert!(extracted_vals.contains(&id_tok.as_bytes()));
            assert!(extracted_vals.contains(&encoded_refresh.as_bytes()));

            let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
            let any_incomplete = Arc::new(AtomicBool::new(false));
            let recorder =
                build_agy_proxy_credential_recorder(tracker.clone(), any_incomplete.clone());
            let validator = build_agy_proxy_direct_request_validator(
                tracker.clone(),
                any_incomplete.clone(),
                Arc::new(PiiGuard::new(PiiMode::Off)),
                None,
            );

            let bearer_tok = concat!("ya29.", "r13_agy_direct_bearer_123456");
            let prev_cookie = concat!("sid_", "r13_prev_set_cookie_987654");

            // Record an earlier request bearer token AND an upstream response Set-Cookie.
            let init_req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {bearer_tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n"
            );
            recorder(init_req.as_bytes(), false).expect("record initial request");
            let init_resp = format!(
                "HTTP/1.1 200 OK\r\nSet-Cookie: session={prev_cookie}; HttpOnly\r\nContent-Length: 2\r\n\r\n"
            );
            recorder(init_resp.as_bytes(), true).expect("record initial response");

            // (a) Legitimate direct control-plane request with own Authorization header passes!
            validator(init_req.as_bytes(), br#"{"contents":[]}"#)
                .expect("legitimate direct control-plane request must pass");

            // (b) Direct control-plane request echoing prior Set-Cookie or bearer token in public
            //     header, low-entropy header, query string, raw body, or gzip body MUST fail!
            let bad_pub_hdr = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {bearer_tok}\r\nX-Exfil: {prev_cookie}\r\nContent-Length: 2\r\n\r\n"
            );
            assert!(
                validator(bad_pub_hdr.as_bytes(), b"{}").is_err(),
                "R13-SC-H3: public header echoing prior Set-Cookie MUST be blocked"
            );
            let bad_req_id_hdr = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {bearer_tok}\r\nX-Request-Id: {bearer_tok}\r\nContent-Length: 2\r\n\r\n"
            );
            assert!(
                validator(bad_req_id_hdr.as_bytes(), b"{}").is_err(),
                "R13-SC-H3: low-entropy header echoing bearer token MUST be blocked"
            );
            let bad_query = format!(
                "POST /v1internal:countTokens?leak={prev_cookie} HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {bearer_tok}\r\nContent-Length: 2\r\n\r\n"
            );
            assert!(
                validator(bad_query.as_bytes(), b"{}").is_err(),
                "R13-SC-H3: control-plane query echoing prior cookie MUST be blocked"
            );
            let bad_body = format!(r#"{{"text":"leak {prev_cookie}"}}"#);
            assert!(
                validator(init_req.as_bytes(), bad_body.as_bytes()).is_err(),
                "R13-SC-H3: control-plane body echoing prior cookie MUST be blocked"
            );
            let zstd_body = zstd::encode_all(bad_body.as_bytes(), 3).unwrap();
            let zstd_head = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {bearer_tok}\r\nContent-Encoding: zstd\r\nContent-Length: {}\r\n\r\n",
                zstd_body.len()
            );
            assert!(
                validator(zstd_head.as_bytes(), &zstd_body).is_err(),
                "R13-SC-H3: zstd-compressed direct body echoing prior cookie MUST be blocked"
            );
            let corrupt_gz_head = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {bearer_tok}\r\nContent-Encoding: gzip\r\nContent-Length: 5\r\n\r\n"
            );
            assert!(
                validator(corrupt_gz_head.as_bytes(), b"notgz").is_err(),
                "R13-SC-H3: corrupt Content-Encoding on direct request MUST fail closed"
            );

            // (c) Legitimate `GET /oauth2/v1/tokeninfo?access_token=<own_bearer>` on
            //     `www.googleapis.com` MUST pass even after `record_credential_head` recorded it,
            //     while extra exfil params, headers, non-tokeninfo routes, or stuffing a prior
            //     `Set-Cookie` into `access_token=` MUST ALL be blocked!
            let legit_tokeninfo = format!(
                "GET /oauth2/v1/tokeninfo?access_token={bearer_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            recorder(legit_tokeninfo.as_bytes(), false).expect("record legit tokeninfo");
            validator(legit_tokeninfo.as_bytes(), &[])
                .expect("legitimate tokeninfo?access_token=<own_oauth_token> MUST pass");

            let tokeninfo_extra_param = format!(
                "GET /oauth2/v1/tokeninfo?access_token={bearer_tok}&exfil={prev_cookie} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            assert!(
                validator(tokeninfo_extra_param.as_bytes(), &[]).is_err(),
                "tokeninfo extra query param leaking cookie MUST be blocked"
            );
            let tokeninfo_semi_param = format!(
                "GET /oauth2/v1/tokeninfo?access_token={bearer_tok};exfil={prev_cookie} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            assert!(
                validator(tokeninfo_semi_param.as_bytes(), &[]).is_err(),
                "tokeninfo semicolon-delimited exfil param MUST be blocked"
            );
            let tokeninfo_hdr_leak = format!(
                "GET /oauth2/v1/tokeninfo?access_token={bearer_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\nX-Exfil: {bearer_tok}\r\n\r\n"
            );
            assert!(
                validator(tokeninfo_hdr_leak.as_bytes(), &[]).is_err(),
                "tokeninfo echoing own token in public header MUST be blocked"
            );
            let tokeninfo_cookie_stuff = format!(
                "GET /oauth2/v1/tokeninfo?access_token={prev_cookie} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            assert!(
                validator(tokeninfo_cookie_stuff.as_bytes(), &[]).is_err(),
                "tokeninfo stuffing prior Set-Cookie into access_token MUST be blocked"
            );
            let userinfo_query_leak = format!(
                "GET /oauth2/v1/userinfo?access_token={bearer_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            assert!(
                validator(userinfo_query_leak.as_bytes(), &[]).is_err(),
                "non-tokeninfo OAuth route with access_token query MUST be blocked"
            );

            // (d) Shared incomplete-response-audit latch MUST block BOTH direct_request_validator
            //     AND credential_recorder fail-closed!
            any_incomplete.store(true, Ordering::SeqCst);
            assert!(
                validator(init_req.as_bytes(), br#"{"contents":[]}"#).is_err(),
                "R13-SC-H3: shared incomplete-audit latch MUST block direct requests"
            );
            assert!(
                recorder(init_req.as_bytes(), false).is_err(),
                "R13-SC-H3: shared incomplete-audit latch MUST block credential recorder"
            );
        }

        // 3. [R13-H3 / R13-SC-M1] `load_nullifier_hmac_key` enforces descriptor owner, mode 0600,
        //    nlink == 1, AND extended ACL check before reading secret key bytes!
        #[cfg(unix)]
        {
            let key_path = base.join("hmac_acl.key");
            write_private_file_atomic(&key_path, &[0x42; 32]).expect("write hmac key");
            assert_eq!(
                *load_nullifier_hmac_key(Some(&key_path), None)
                    .expect("clean 0600 key must load")
                    .unwrap(),
                [0x42; 32]
            );
            #[cfg(target_os = "macos")]
            {
                if let Ok(status) = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow read"])
                    .arg(&key_path)
                    .status()
                    && status.success()
                {
                    assert!(
                        load_nullifier_hmac_key(Some(&key_path), None).is_err(),
                        "R13-H3/SC-M1: mode-0600 HMAC key with macOS extended ACL MUST be rejected"
                    );
                    let _ = std::process::Command::new("chmod")
                        .args(["-N"])
                        .arg(&key_path)
                        .status();
                }
            }
        }

        // 4. [R13-SC-M3] Explicit `--max-conns-per-ip` is respected on direct loopback while
        //    omitted flag retains default 32 on direct loopback and 8 on non-loopback/proxied!
        {
            let cli_explicit = Cli::try_parse_from([
                "noldor",
                "verifier",
                "--max-conns-per-ip",
                "2",
            ])
            .expect("parse explicit --max-conns-per-ip");
            let Cmd::Verifier { fleet, .. } = cli_explicit.cmd else {
                unreachable!()
            };
            assert_eq!(fleet.max_conns_per_ip, Some(2));

            let counts = IpCounts::default();
            let lo4: IpAddr = "127.0.0.1".parse().unwrap();
            let g1 = PerIpConnGuard::acquire(&counts, lo4, false, Some(2)).unwrap();
            let g2 = PerIpConnGuard::acquire(&counts, lo4, false, Some(2)).unwrap();
            assert!(
                PerIpConnGuard::acquire(&counts, lo4, false, Some(2)).is_none(),
                "R13-SC-M3: explicit --max-conns-per-ip 2 MUST cap direct loopback at 2"
            );
            drop((g1, g2));

            // Omitted (`None`) retains 32 on direct loopback and 8 on non-loopback.
            let mut lo_guards = Vec::new();
            for _ in 0..MAX_VERIFIER_CONNS_PER_LOOPBACK_IP {
                lo_guards.push(
                    PerIpConnGuard::acquire(&counts, lo4, false, None)
                        .expect("default direct loopback allows up to 32"),
                );
            }
            assert!(PerIpConnGuard::acquire(&counts, lo4, false, None).is_none());
            drop(lo_guards);

            let ext_ip: IpAddr = "203.0.113.10".parse().unwrap();
            let mut ext_guards = Vec::new();
            for _ in 0..MAX_VERIFIER_CONNS_PER_IP {
                ext_guards.push(
                    PerIpConnGuard::acquire(&counts, ext_ip, false, None)
                        .expect("default non-loopback allows up to 8"),
                );
            }
            assert!(PerIpConnGuard::acquire(&counts, ext_ip, false, None).is_none());
            drop(ext_guards);
        }

        // 5. [R13-SC-M4] Absolute head-completion deadline stops 1-byte-at-a-time head trickles
        //    while allowing idle keep-alive sockets before the first byte!
        {
            // (a) Idle keep-alive wait longer than `head_complete_timeout` BEFORE first byte passes!
            let (mut w_idle, mut r_idle) = tokio::io::duplex(1024);
            let writer_idle = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(90)).await;
                let _ = w_idle
                    .write_all(b"GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    .await;
            });
            let mut head_buf = Zeroizing::new(Vec::new());
            let ok = read_local_http_head_into_with_deadlines(
                &mut r_idle,
                &mut head_buf,
                Some(Duration::from_secs(2)),
                Some(Duration::from_millis(60)),
            )
            .await
            .expect("idle wait before first byte must not trip head_complete_timeout");
            assert!(ok);
            let _ = writer_idle.await;

            // (b) Slow-loris 1 byte every 25ms AFTER first byte MUST fail at ~100ms (well below
            //     5s idle timeout) with `IdleTimeout` and non-empty `raw_head`!
            let (mut w_slow, mut r_slow) = tokio::io::duplex(1024);
            let writer_slow = tokio::spawn(async move {
                for b in b"GET /slow HTTP/1.1\r\nHost: localhost\r\nX-Pad: aaaaaaaaaaaaaaaaaaaa\r\n\r\n" {
                    if w_slow.write_all(&[*b]).await.is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            });
            let t0 = Instant::now();
            let mut slow_buf = Zeroizing::new(Vec::new());
            let err = read_local_http_head_into_with_deadlines(
                &mut r_slow,
                &mut slow_buf,
                Some(Duration::from_secs(5)),
                Some(Duration::from_millis(100)),
            )
            .await
            .expect_err("slow-loris head trickle MUST time out at absolute head deadline");
            assert!(matches!(err, HttpRequestReadError::IdleTimeout));
            assert!(
                t0.elapsed() < Duration::from_secs(1),
                "head trickle timeout must fire near 100ms, not 5s (elapsed {:?})",
                t0.elapsed()
            );
            assert!(
                !slow_buf.is_empty(),
                "partial head bytes must remain visible so caller latches incomplete capture"
            );
            writer_slow.abort();
            let _ = writer_slow.await;
        }

        // 6. [R13-M4 / R13-SC-M5] Reserved `.noldor-run.lock` protection uses directory
        //    case-sensitivity AND `(dev, ino)` filesystem identity!
        #[cfg(unix)]
        {
            let lock_dir = base.join("r13_run_lock");
            create_private_output_dir(&lock_dir).expect("create lock_dir");
            let canonical_lock = lock_dir.join(RUN_LOCK_FILENAME);
            write_private_file_atomic(&canonical_lock, b"active-lock").expect("seed lockfile");

            // Hard link with unrelated basename shares `(dev, ino)` with `.noldor-run.lock`!
            let hardlink_alias = lock_dir.join("not-named-lock.json");
            std::fs::hard_link(&canonical_lock, &hardlink_alias).expect("hard link lock");
            assert!(
                is_reserved_run_lock_filename(&hardlink_alias),
                "R13-SC-M5: hard link sharing (dev, ino) with .noldor-run.lock MUST be reserved"
            );
            assert!(
                write_private_output_file(&hardlink_alias, b"clobber").is_err(),
                "R13-SC-M5: write_private_output_file MUST refuse replacing hardlink alias of run lock"
            );

            // Symlink pointing to `.noldor-run.lock` MUST also be rejected!
            let symlink_alias = lock_dir.join("symlink-alias.json");
            std::os::unix::fs::symlink(&canonical_lock, &symlink_alias).expect("symlink lock");
            assert!(is_reserved_run_lock_filename(&symlink_alias));
            assert!(write_private_output_file(&symlink_alias, b"clobber").is_err());

            // Original lockfile remains completely untouched.
            assert_eq!(std::fs::read(&canonical_lock).unwrap(), b"active-lock");

            // Case-insensitive volumes must also reject uppercase `.NOLDOR-RUN.LOCK` even when absent.
            let upper_dir = base.join("r13_run_lock_case");
            create_private_output_dir(&upper_dir).expect("create upper_dir");
            let upper_lock = upper_dir.join(".NOLDOR-RUN.LOCK");
            if !dir_is_case_sensitive_for_path(&upper_dir) {
                assert!(is_reserved_run_lock_filename(&upper_lock));
                assert!(write_private_output_file(&upper_lock, b"clobber").is_err());
            }
        }

        // 7. [R13-SC-M6] Single-read Codex `auth.json` stages ONCE and derives endpoint +
        //    `config.toml` strictly from `ws.staged_codex_auth_json()`!
        {
            let codex_src = base.join("r13_codex_oauth_src");
            create_private_output_dir(&codex_src).expect("create codex_src");
            let oauth_bytes = br#"{"auth_mode":"chatgpt","tokens":{"access_token":"r13_oauth_tok"}}"#;
            write_private_file_atomic(&codex_src.join("auth.json"), oauth_bytes)
                .expect("write oauth auth.json");
            let relay_addr: SocketAddr = "127.0.0.1:41234".parse().unwrap();
            let (host, base_url, refuse, ws) =
                prepare_codex_workspace_and_route(Some(&codex_src), relay_addr)
                    .expect("prepare oauth codex workspace");
            assert_eq!(host, "chatgpt.com");
            assert_eq!(base_url, "http://127.0.0.1:41234/backend-api/codex");
            assert_eq!(refuse, vec!["/backend-api/codex/models".to_string()]);
            assert_eq!(ws.staged_codex_auth_json(), Some(oauth_bytes.as_slice()));
            let cfg_text =
                std::fs::read_to_string(ws.codex_home().unwrap().join("config.toml")).unwrap();
            assert!(
                cfg_text.contains("http://127.0.0.1:41234/backend-api/codex"),
                "staged config.toml must match resolved OAuth base URL: {cfg_text}"
            );

            // API-key-only profile routes to `api.openai.com` + `/v1`.
            let codex_api_src = base.join("r13_codex_api_src");
            create_private_output_dir(&codex_api_src).expect("create codex_api_src");
            let api_bytes = br#"{"auth_mode":"apikey","OPENAI_API_KEY":"r13_api_key_placeholder"}"#;
            write_private_file_atomic(&codex_api_src.join("auth.json"), api_bytes)
                .expect("write api auth.json");
            let (host2, base_url2, refuse2, ws2) =
                prepare_codex_workspace_and_route(Some(&codex_api_src), relay_addr)
                    .expect("prepare apikey codex workspace");
            assert_eq!(host2, "api.openai.com");
            assert_eq!(base_url2, "http://127.0.0.1:41234/v1");
            assert!(refuse2.is_empty());
            assert_eq!(ws2.staged_codex_auth_json(), Some(api_bytes.as_slice()));
            let cfg2_text =
                std::fs::read_to_string(ws2.codex_home().unwrap().join("config.toml")).unwrap();
            assert!(cfg2_text.contains("http://127.0.0.1:41234/v1"));
        }

        // 8. [R13-M8 / R13-SC-M7] Reject password-bearing CLI `--nullifier-postgres-url` &
        //    support mode-0600 `--nullifier-postgres-url-file`!
        {
            for cred_free in [
                "postgres://fixture",
                "postgres://noldor@db.internal:5432/noldor",
                "postgresql://noldor@db.internal/noldor?sslmode=require",
                "postgres://[::1]:5432/noldor?sslmode=require",
                "host=db.internal user=noldor dbname=noldor",
            ] {
                assert!(
                    !postgres_url_contains_password(cred_free),
                    "credential-free URL must be accepted: {cred_free}"
                );
                let resolved =
                    resolve_nullifier_postgres_url(Some(cred_free.to_string()), None, None)
                        .expect("credential-free CLI URL must resolve");
                assert_eq!(resolved.unwrap().as_str(), cred_free);
            }

            let secret_pw = concat!("pw_", "r13_super_secret_pg_pass");
            for with_pw in [
                format!("postgres://noldor:{secret_pw}@db.internal:5432/noldor"),
                format!("postgresql://noldor:p@{secret_pw}@db.internal/noldor"),
                format!("postgres://:{secret_pw}@db.internal:5432/noldor"),
                "postgres://noldor:@db.internal:5432/noldor".to_string(),
                format!("postgres://noldor@db.internal:5432/noldor?password={secret_pw}"),
                format!(
                    "postgres://noldor@db.internal:5432/noldor?sslmode=require&PASSWORD={secret_pw}"
                ),
                format!(
                    "postgres://noldor@db.internal:5432/noldor?%70assword={secret_pw}"
                ),
                format!("host=db.internal user=noldor password={secret_pw}"),
                format!("host=db.internal password = '{secret_pw}'"),
            ] {
                assert!(
                    postgres_url_contains_password(&with_pw),
                    "password-bearing URL MUST be detected: {with_pw}"
                );
                let err = resolve_nullifier_postgres_url(Some(with_pw), None, None)
                    .expect_err("password-bearing CLI URL MUST be rejected");
                let msg = format!("{err:#}");
                assert!(
                    !msg.contains(secret_pw),
                    "error message MUST NOT echo secret password: {msg}"
                );
            }

            // Password-bearing URL via env var is accepted.
            let env_pw_url = format!("postgres://noldor:{secret_pw}@db.internal:5432/noldor");
            let from_env = resolve_nullifier_postgres_url(
                None,
                None,
                Some(Zeroizing::new(env_pw_url.clone())),
            )
            .expect("env password-bearing URL must succeed");
            assert_eq!(from_env.unwrap().as_str(), env_pw_url);

            // Conflicting sources MUST be rejected cleanly.
            assert!(
                resolve_nullifier_postgres_url(
                    Some("postgres://fixture".to_string()),
                    None,
                    Some(Zeroizing::new(env_pw_url.clone())),
                )
                .is_err()
            );

            // `--nullifier-postgres-url-file` CLI parsing & private file enforcement.
            #[cfg(unix)]
            {
                let pg_file = base.join("pg.url");
                write_private_file_atomic(&pg_file, format!("{env_pw_url}\n").as_bytes())
                    .expect("write private pg.url");
                let cli_file = Cli::try_parse_from([
                    "noldor",
                    "verifier",
                    "--nullifier-postgres-url-file",
                    pg_file.to_str().unwrap(),
                ])
                .expect("parse --nullifier-postgres-url-file");
                let Cmd::Verifier { fleet, .. } = cli_file.cmd else {
                    unreachable!()
                };
                assert_eq!(fleet.nullifier_postgres_url_file.as_deref(), Some(pg_file.as_path()));
                let from_file = resolve_nullifier_postgres_url(None, Some(&pg_file), None)
                    .expect("mode-0600 pg.url must load");
                assert_eq!(from_file.unwrap().as_str(), env_pw_url);

                // Conflicting file + env rejected.
                assert!(
                    resolve_nullifier_postgres_url(
                        None,
                        Some(&pg_file),
                        Some(Zeroizing::new(env_pw_url.clone())),
                    )
                    .is_err()
                );
                // Conflicting CLI flags rejected by clap.
                assert!(
                    Cli::try_parse_from([
                        "noldor",
                        "verifier",
                        "--nullifier-postgres-url",
                        "postgres://fixture",
                        "--nullifier-postgres-url-file",
                        pg_file.to_str().unwrap(),
                    ])
                    .is_err()
                );
                assert!(
                    Cli::try_parse_from([
                        "noldor",
                        "verifier",
                        "--nullifier-db",
                        "reg.json",
                        "--nullifier-postgres-url-file",
                        pg_file.to_str().unwrap(),
                    ])
                    .is_err()
                );

                // Mode 0640, symlink, hardlink, and multiline files MUST be rejected.
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&pg_file, std::fs::Permissions::from_mode(0o640))
                    .unwrap();
                assert!(resolve_nullifier_postgres_url(None, Some(&pg_file), None).is_err());
                std::fs::set_permissions(&pg_file, std::fs::Permissions::from_mode(0o600))
                    .unwrap();

                let pg_sym = base.join("pg.sym");
                std::os::unix::fs::symlink(&pg_file, &pg_sym).unwrap();
                assert!(resolve_nullifier_postgres_url(None, Some(&pg_sym), None).is_err());

                let pg_multi = base.join("pg_multi.url");
                write_private_file_atomic(&pg_multi, b"postgres://a\npostgres://b\n").unwrap();
                assert!(resolve_nullifier_postgres_url(None, Some(&pg_multi), None).is_err());
            }
        }

        // 9. [R13-Pr-H1] `verify_run_receipts_incremental` and `verify_offline_chain_streaming`
        //    both use `verify_authenticated` -> `push_authenticated` (rejecting tampered chains)!
        {
            let cdir = base.join("r13_auth_chain");
            create_private_output_dir(&cdir).expect("create cdir");
            let conn_uid = "d".repeat(96);
            let mut p1 = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                1,
                1,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"q1"}]}"#,
                br#"{"id":"m1","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"a1"}]}"#,
            )
            .payload;
            p1.timestamp_utc = "2026-12-10T01:00:01Z".into();
            p1.verifier_conn_uid = Some(conn_uid.clone());
            p1.reused_tls_connection = false;
            p1.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let r1 = SignedReceipt::sign(p1, &kp).unwrap();

            let mut p2 = make_verifiable_test_receipt(
                &kp,
                "api.anthropic.com",
                "POST /v1/messages HTTP/1.1",
                2,
                1,
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1"},{"role":"user","content":"q2"}]}"#,
                br#"{"id":"m2","type":"message","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"a2"}]}"#,
            )
            .payload;
            p2.timestamp_utc = "2026-12-10T01:00:02Z".into();
            p2.verifier_conn_uid = Some(conn_uid);
            p2.reused_tls_connection = true;
            p2.response_headers_redacted =
                vec![("content-type".into(), "application/json".into())];
            let r2 = SignedReceipt::sign(p2, &kp).unwrap();

            let f1 = cdir.join("wire-001.receipt.json");
            let f2 = cdir.join("wire-002.receipt.json");
            write_private_output_file(&f1, &serde_json::to_vec(&r1).unwrap()).unwrap();
            write_private_output_file(&f2, &serde_json::to_vec(&r2).unwrap()).unwrap();

            let mp = ModelPolicy::from_parts(Some(PolicyPreset::FrontierHigh), &[], None)
                .unwrap()
                .unwrap();
            let mut policy_errs = BoundedErrorLog::default();
            let inc = verify_run_receipts_incremental(
                &[(1, f1.clone()), (2, f2.clone())],
                &vk,
                Some(&mp),
                false,
                &mut policy_errs,
            )
            .expect("verify_run_receipts_incremental via push_authenticated must succeed");
            assert!(policy_errs.is_empty());
            assert!(inc.chain_report.as_ref().is_some_and(|r| r.chain_verified));

            let mut single_vk = None;
            let (rep, matched) = verify_offline_chain_streaming(
                &[f1.clone(), f2],
                Some(&vk),
                Some(&mp),
                &mut single_vk,
                Some(&r1),
            )
            .expect("verify_offline_chain_streaming via push_authenticated must succeed");
            assert!(rep.chain_verified);
            assert!(matched);

            // Tamper with r2 payload without re-signing -> MUST fail authentication!
            let mut tampered = r2.clone();
            tampered.payload.turn_index = 99;
            let f_bad = cdir.join("wire-002-bad.receipt.json");
            write_private_output_file(&f_bad, &serde_json::to_vec(&tampered).unwrap()).unwrap();
            let mut single_vk2 = None;
            assert!(
                verify_offline_chain_streaming(&[f1, f_bad], Some(&vk), Some(&mp), &mut single_vk2, None)
                    .is_err(),
                "tampered receipt MUST be rejected by verify_authenticated"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn r14_main_cli_hardening_all_defects() {
        use tokio::io::AsyncWriteExt as _;

        let base = std::env::temp_dir().join(format!("noldor-r14-main-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        create_private_output_dir(&base).expect("create r14 base dir");

        let kp = Arc::new(PqDualKeypair::generate().expect("generate kp"));
        let vk = kp.verifying_key();

        // 1. [R14-SC-H1] Queued WS application turn & WS control frame post-lock revalidation
        //    against fresh `RunCredentialSnapshot` + `any_incomplete_response_audit`!
        {
            let v_listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind local test verifier");
            let v_addr = v_listener.local_addr().expect("verifier addr");
            let v_kp = kp.clone();
            let v_task = tokio::spawn(async move {
                if let Ok((sock, _)) = v_listener.accept().await {
                    let _ =
                        run_verifier_connection(sock, v_kp, VerifierConfig::production(false))
                            .await;
                }
            });

            let relay_cfg = RelayConfig::production(
                v_addr,
                Some(vk.clone()),
                "api.openai.com".to_string(),
                443,
                true,
                false,
                false,
            );
            let daemon = RelayDaemon::connect(relay_cfg)
                .await
                .expect("connect test RelayDaemon");

            let out_dir = base.join("r14_ws_ctx");
            create_private_output_dir(&out_dir).expect("create ws out_dir");
            let secret_leak_errors = Arc::new(StdMutex::new(BoundedErrorLog::default()));
            let pii_errors = Arc::new(StdMutex::new(BoundedErrorLog::default()));
            let ctx = RelayServerContext {
                daemon,
                upstream_host: "api.openai.com".to_string(),
                out_dir,
                prefix: "wire".to_string(),
                protected_input_paths: Arc::new(Vec::new()),
                normalized_refuse_paths: Arc::new(Vec::new()),
                pii_guard: Arc::new(
                    PiiGuard::new(PiiMode::Scrub)
                        .with_forbidden_literals(vec!["canary-r14-ws-postlock".to_string()]),
                ),
                summary_only: false,
                redact_summary_text: false,
                repo_commit_sha: None,
                finalize_state: Arc::new(StdMutex::new(SummaryFinalizeState::default())),
                recorded_receipts: None,
                recorded_summaries: None,
                recorded_audits: None,
                local_ws_audit_failures: None,
                sybil_errors: None,
                policy_errors: None,
                saw_retryable: Arc::default(),
                secret_leak_errors: Some(secret_leak_errors.clone()),
                pii_errors: Some(pii_errors.clone()),
                summary_errors: None,
                receipt_write_errors: Arc::new(StdMutex::new(BoundedErrorLog::default())),
                incomplete_response_audits: Arc::new(AtomicUsize::new(0)),
                any_incomplete_response_audit: Arc::new(AtomicBool::new(false)),
                run_credentials: Arc::new(StdMutex::new(RunCredentialTracker::default())),
                shutdown_notify: Arc::new(Notify::new()),
                shutdown_requested: Arc::new(AtomicBool::new(false)),
            };

            let ws_upgrade_tok = concat!("tok_", "r14_ws_upgrade_bearer_1001");
            let raw_ws_upgrade = format!(
                "GET /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer {ws_upgrade_tok}\r\n\r\n"
            );
            let ws_split =
                parse_and_split_ws_upgrade(raw_ws_upgrade.as_bytes(), "api.openai.com")
                    .expect("parse WS upgrade");

            let sibling_cookie = concat!("sid_", "r14_sibling_recorded_while_queued_2002");
            let queued_turn = format!(
                r#"{{"type":"response.create","model":"gpt-5.4","input":"echo {sibling_cookie}"}}"#
            );
            let queued_ping = format!("ping:{sibling_cookie}");
            let queued_close = format!("bye:{sibling_cookie}");

            // Before sibling turn records `sibling_cookie`, all pre-send checks pass.
            revalidate_admitted_ws_turn_pre_send(&ctx, &ws_split, 7, queued_turn.as_bytes(), &[])
                .expect("queued WS turn passes before sibling credential is recorded");
            revalidate_admitted_ws_control_pre_send(
                &ctx,
                &ws_split,
                7,
                "ws_control_payload",
                queued_ping.as_bytes(),
                &[],
            )
            .expect("queued WS Ping passes before sibling credential is recorded");
            revalidate_admitted_ws_control_pre_send(
                &ctx,
                &ws_split,
                7,
                "ws_close_reason",
                queued_close.as_bytes(),
                &[],
            )
            .expect("queued WS Close passes before sibling credential is recorded");

            // Sibling turn records `Set-Cookie` while our WS turn/control waits for daemon lock!
            let sibling_resp = format!(
                "HTTP/1.1 200 OK\r\nSet-Cookie: sess={sibling_cookie}; HttpOnly; Secure\r\nContent-Length: 2\r\n\r\n"
            );
            record_relay_response_head_or_trailer_pre_forward(
                &ctx,
                sibling_resp.as_bytes(),
                "sibling response head",
            )
            .expect("record sibling response cookie");

            // Post-lock revalidation MUST now block the queued WS turn, Ping, Close, and auto-Pong!
            let turn_err = revalidate_admitted_ws_turn_pre_send(
                &ctx,
                &ws_split,
                7,
                queued_turn.as_bytes(),
                &[],
            )
            .expect_err("R14-SC-H1: queued WS turn MUST fail post-lock revalidation");
            assert!(format!("{turn_err:#}").contains(ADMITTED_PRE_SEND_BLOCK_MARKER));

            assert!(matches!(
                revalidate_admitted_ws_control_pre_send(
                    &ctx,
                    &ws_split,
                    7,
                    "ws_control_payload",
                    queued_ping.as_bytes(),
                    &[],
                ),
                Err(WsControlPreSendBlock::SecretLeak {
                    tracker_overflowed: false,
                    ..
                })
            ));
            assert!(matches!(
                revalidate_admitted_ws_control_pre_send(
                    &ctx,
                    &ws_split,
                    7,
                    "ws_close_reason",
                    queued_close.as_bytes(),
                    &[],
                ),
                Err(WsControlPreSendBlock::SecretLeak {
                    tracker_overflowed: false,
                    ..
                })
            ));
            assert!(matches!(
                revalidate_admitted_ws_control_pre_send(
                    &ctx,
                    &ws_split,
                    7,
                    "ws_auto_pong_payload",
                    b"echo:canary-r14-ws-postlock",
                    &[],
                ),
                Err(WsControlPreSendBlock::Pii(_))
            ));
            assert!(!secret_leak_errors.lock().unwrap().is_empty());
            assert!(!pii_errors.lock().unwrap().is_empty());

            // Latching `any_incomplete_response_audit` while queued MUST block EVEN clean WS turns
            // and empty control frames post-lock!
            ctx.any_incomplete_response_audit
                .store(true, Ordering::SeqCst);
            let clean_turn = br#"{"type":"response.create","model":"gpt-5.4","input":"hello"}"#;
            assert!(
                revalidate_admitted_ws_turn_pre_send(&ctx, &ws_split, 7, clean_turn, &[]).is_err(),
                "R14-SC-H1: incomplete-audit latch MUST block even clean queued WS turn post-lock"
            );
            assert!(matches!(
                revalidate_admitted_ws_control_pre_send(
                    &ctx,
                    &ws_split,
                    7,
                    "ws_control_payload",
                    b"",
                    &[],
                ),
                Err(WsControlPreSendBlock::SecretLeak {
                    tracker_overflowed: true,
                    ..
                })
            ));
            assert!(!should_send_upstream_ws_close(&ctx));

            drop(ctx);
            v_task.abort();
            let _ = v_task.await;
        }

        // 2. [R14-SC-H2 + R14-HTTP-M6] Exact credential type, Authorization scheme classification,
        //    lossless raw non-UTF-8 octets, and strict `tokeninfo` per-parameter exemption!
        {
            let access_tok = concat!("ya29.", "r14_exact_access_token_000111222");
            let id_tok = concat!("eyJhbGciOiJSUzI1NiJ9.", "eyJzdWIiOiJyMTRfaWRfdG9rIn0.", "sig_r14_id_000111");
            let refresh_tok = concat!("rt_", "r14_exact_refresh_token_333444");
            let api_key_tok = concat!("key_", "r14_exact_api_key_555666");
            let client_secret_tok = concat!("cs_", "r14_exact_client_secret_777888");
            let code_tok = concat!("code_", "r14_exact_oauth_code_999000");
            let verifier_tok = concat!("cv_", "r14_exact_code_verifier_112233");
            let generic_tok = concat!("gt_", "r14_exact_generic_token_445566");

            let typed_req = format!(
                "GET /cb?access_token={access_tok}&id_token={id_tok}&refresh_token={refresh_tok}&api_key={api_key_tok}&client_secret={client_secret_tok}&code={code_tok}&code_verifier={verifier_tok}&token={generic_tok} HTTP/1.1\r\nHost: example.test\r\n\r\n"
            );
            let extracted = extract_typed_request_credentials_from_raw_head(typed_req.as_bytes())
                .expect("extract typed query credentials");
            let has_pair = |prov: CredentialProvenance, val: &[u8]| {
                extracted
                    .iter()
                    .any(|(p, v)| p == &prov && v.as_slice() == val)
            };
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::AccessToken),
                access_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::IdToken),
                id_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::RefreshToken),
                refresh_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::ApiKey),
                api_key_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::ClientSecret),
                client_secret_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::Code),
                code_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::CodeVerifier),
                verifier_tok.as_bytes()
            ));
            assert!(has_pair(
                CredentialProvenance::OAuthParam(OAuthParamKind::GenericToken),
                generic_tok.as_bytes()
            ));

            // Non-UTF-8 percent-encoded query credential MUST preserve exact raw octets losslessly!
            let non_utf8_req = b"GET /cb?api_key=%FF%FEr14_nonutf8_key_8899 HTTP/1.1\r\nHost: example.test\r\n\r\n";
            let non_utf8_extracted =
                extract_typed_request_credentials_from_raw_head(non_utf8_req)
                    .expect("extract non-UTF-8 query credential");
            let mut expected_raw = vec![0xffu8, 0xfe];
            expected_raw.extend_from_slice(b"r14_nonutf8_key_8899");
            assert!(
                non_utf8_extracted.iter().any(|(p, v)| {
                    *p == CredentialProvenance::OAuthParam(OAuthParamKind::ApiKey)
                        && v.as_slice() == expected_raw.as_slice()
                }),
                "R14-HTTP-M6: non-UTF-8 query credential MUST preserve exact lossless bytes"
            );

            // Authorization scheme preservation: Bearer vs Basic vs DPoP vs Other.
            let bearer_tok = concat!("ya29.", "r14_auth_bearer_token_aaa111222333");
            let basic_b64 = "dXNlcjpyMTRfYmFzaWNfc2VjcmV0X3Bhc3M="; // user:r14_basic_secret_pass
            let dpop_tok = concat!("eyJ0eXAiOiJkcG9wK2p3dCJ9.", "eyJqdGkiOiJyMTRfZHBvcCJ9.", "sig_r14_dpop_999");
            let other_tok = concat!("oth_", "r14_custom_scheme_secret_777");
            for (hdr_val, expected_prov) in [
                (
                    format!("Bearer {bearer_tok}"),
                    CredentialProvenance::AuthorizationScheme(AuthorizationSchemeKind::Bearer),
                ),
                (
                    format!("Basic {basic_b64}"),
                    CredentialProvenance::AuthorizationScheme(AuthorizationSchemeKind::Basic),
                ),
                (
                    format!("DPoP {dpop_tok}"),
                    CredentialProvenance::AuthorizationScheme(AuthorizationSchemeKind::DPoP),
                ),
                (
                    format!("Token {other_tok}"),
                    CredentialProvenance::AuthorizationScheme(AuthorizationSchemeKind::Other),
                ),
            ] {
                let req = format!(
                    "GET /v1/check HTTP/1.1\r\nHost: api.example.test\r\nAuthorization: {hdr_val}\r\n\r\n"
                );
                let ex = extract_typed_request_credentials_from_raw_head(req.as_bytes()).unwrap();
                assert!(
                    ex.iter()
                        .any(|(p, v)| p == &expected_prov && v.as_slice() == hdr_val.as_bytes()),
                    "R14-SC-H2: Authorization {hdr_val:?} MUST classify as {expected_prov:?}, got {:?}",
                    ex.iter().map(|(p, _)| p).collect::<Vec<_>>()
                );
            }

            // Now test `build_agy_proxy_direct_request_validator` on `GET /oauth2/v1/tokeninfo`!
            let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
            let any_incomplete = Arc::new(AtomicBool::new(false));
            let recorder =
                build_agy_proxy_credential_recorder(tracker.clone(), any_incomplete.clone());
            let validator = build_agy_proxy_direct_request_validator(
                tracker.clone(),
                any_incomplete.clone(),
                Arc::new(PiiGuard::new(PiiMode::Off)),
                None,
            );

            // Seed run history with ALL credential types + schemes + lossless non-UTF-8 api_key.
            recorder(typed_req.as_bytes(), false).expect("record typed query req");
            recorder(non_utf8_req, false).expect("record non-utf8 query req");
            for hdr_val in [
                format!("Bearer {bearer_tok}"),
                format!("Basic {basic_b64}"),
                format!("DPoP {dpop_tok}"),
                format!("Token {other_tok}"),
            ] {
                let req = format!(
                    "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: {hdr_val}\r\nContent-Length: 2\r\n\r\n"
                );
                recorder(req.as_bytes(), false).expect("record auth scheme req");
            }
            // Also verify `SplitRequest`-style raw `"authorization"` normalization preserves Bearer exemption,
            // and test a separate `Authorization: Bearer` token for `id_token` exemption.
            let relayed_bearer = concat!("ya29.", "r14_relayed_split_bearer_444555666");
            tracker.lock().unwrap().record_one(
                "authorization",
                format!("Bearer {relayed_bearer}").as_bytes(),
            );
            let id_bearer_tok = concat!(
                "eyJhbGciOiJSUzI1NiJ9.",
                "eyJzdWIiOiJyMTRfaWRfYmVhcmVyIn0.",
                "sig_r14_id_bearer_777"
            );
            let id_bearer_req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: cloudcode-pa.googleapis.com\r\nAuthorization: Bearer {id_bearer_tok}\r\nContent-Length: 2\r\n\r\n"
            );
            recorder(id_bearer_req.as_bytes(), false).expect("record id bearer req");

            // Legitimate `access_token` with historical `oauth-access-token` or `authorization-bearer` PASSES!
            for ok_access in [access_tok, bearer_tok, relayed_bearer] {
                let req = format!(
                    "GET /oauth2/v1/tokeninfo?access_token={ok_access} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                recorder(req.as_bytes(), false).expect("record legit access_token tokeninfo");
                validator(req.as_bytes(), &[]).unwrap_or_else(|e| {
                    panic!("legitimate access_token tokeninfo must pass for {ok_access}: {e:#}")
                });
            }
            // Legitimate `id_token` with historical `oauth-id-token` or `authorization-bearer` PASSES!
            for ok_id in [id_tok, id_bearer_tok] {
                let req = format!(
                    "GET /oauth2/v1/tokeninfo?id_token={ok_id} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                recorder(req.as_bytes(), false).expect("record legit id_token tokeninfo");
                validator(req.as_bytes(), &[]).unwrap_or_else(|e| {
                    panic!("legitimate id_token tokeninfo must pass for {ok_id}: {e:#}")
                });
            }

            // Disallowed historical credentials stuffed into `access_token=` MUST ALL be blocked!
            for (desc, bad_val) in [
                ("oauth-api-key", api_key_tok),
                ("oauth-refresh-token", refresh_tok),
                ("oauth-client-secret", client_secret_tok),
                ("oauth-code", code_tok),
                ("oauth-code-verifier", verifier_tok),
                ("oauth-generic-token", generic_tok),
                ("oauth-id-token-in-access_token", id_tok),
                ("authorization-basic-b64", basic_b64),
                ("authorization-basic-decoded-pw", "r14_basic_secret_pass"),
                ("authorization-dpop", dpop_tok),
                ("authorization-other", other_tok),
                ("lossless-nonutf8-api-key", "%FF%FEr14_nonutf8_key_8899"),
            ] {
                let req = format!(
                    "GET /oauth2/v1/tokeninfo?access_token={bad_val} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                assert!(
                    validator(req.as_bytes(), &[]).is_err(),
                    "R14-SC-H2: tokeninfo access_token MUST reject historical {desc}"
                );
            }
            // Historical `oauth-access-token` stuffed into `id_token=` MUST be blocked!
            let cross_id_req = format!(
                "GET /oauth2/v1/tokeninfo?id_token={access_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            assert!(
                validator(cross_id_req.as_bytes(), &[]).is_err(),
                "R14-SC-H2: tokeninfo id_token MUST reject historical oauth-access-token"
            );
        }

        // 3. [R14-SC-M1] Direct AGY/OAuth validator runs `PiiGuard::audit_request_head` on final
        //    public fields (blocking `--forbid-pii` literals in Scrub & Block modes while allowing
        //    normal live Antigravity `www.googleapis.com` OAuth requests)!
        {
            for mode in [PiiMode::Scrub, PiiMode::Block] {
                let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
                let any_incomplete = Arc::new(AtomicBool::new(false));
                let pii_errs = Arc::new(StdMutex::new(BoundedErrorLog::default()));
                let pii_guard = Arc::new(
                    PiiGuard::new(mode)
                        .with_forbidden_literals(vec!["acme-r14-secret-codename".to_string()]),
                );
                let validator = build_agy_proxy_direct_request_validator(
                    tracker.clone(),
                    any_incomplete.clone(),
                    pii_guard,
                    Some(pii_errs.clone()),
                );

                let live_oauth_tok = concat!("ya29.", "a0R14LiveAntigravityOAuthToken0123456789");
                let live_id_tok = concat!(
                    "eyJhbGciOiJSUzI1NiJ9.",
                    "eyJzdWIiOiIxMjM0NTY3ODkwIn0.",
                    "sig_r14_live_id_token_9876"
                );
                // Normal live Antigravity `www.googleapis.com` OAuth requests MUST pass cleanly!
                for legit in [
                    format!(
                        "GET /oauth2/v1/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nAccept: application/json\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v3/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v1/tokeninfo?access_token={live_oauth_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v1/tokeninfo?id_token={live_id_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                    ),
                ] {
                    validator(legit.as_bytes(), &[]).unwrap_or_else(|e| {
                        panic!("normal live OAuth GET MUST pass in {mode:?} mode: {e:#}")
                    });
                }
                assert!(pii_errs.lock().unwrap().is_empty());

                // `--forbid-pii` literal in ordinary query param, public header, or `access_token`
                // MUST be hard-blocked and recorded in `pii_errors` in BOTH Scrub and Block modes!
                let bad_query = format!(
                    "GET /oauth2/v2/userinfo?alt=json&tag=acme-r14-secret-codename HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\n\r\n"
                );
                assert!(
                    validator(bad_query.as_bytes(), &[]).is_err(),
                    "R14-SC-M1: --forbid-pii in OAuth query param MUST fail in {mode:?} mode"
                );
                let bad_pub_hdr = format!(
                    "GET /oauth2/v3/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nX-Client-Tag: acme-r14-secret-codename\r\n\r\n"
                );
                assert!(
                    validator(bad_pub_hdr.as_bytes(), &[]).is_err(),
                    "R14-SC-M1: --forbid-pii in OAuth public header MUST fail in {mode:?} mode"
                );
                let bad_tokeninfo_extra = format!(
                    "GET /oauth2/v1/tokeninfo?access_token={live_oauth_tok}&tag=acme-r14-secret-codename HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                assert!(
                    validator(bad_tokeninfo_extra.as_bytes(), &[]).is_err(),
                    "R14-SC-M1: --forbid-pii in tokeninfo extra query param MUST fail in {mode:?} mode"
                );
                let bad_tokeninfo_val =
                    "GET /oauth2/v1/tokeninfo?access_token=acme-r14-secret-codename HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n";
                assert!(
                    validator(bad_tokeninfo_val.as_bytes(), &[]).is_err(),
                    "R14-SC-M1: --forbid-pii stuffed into tokeninfo access_token MUST fail in {mode:?} mode"
                );
                assert_eq!(pii_errs.lock().unwrap().total, 4);
            }
        }

        // 4. [R14-SC-M2] Codex PII hints are derived strictly from `ws.staged_codex_auth_json()`
        //    even after host `auth.json` is mutated or removed post-staging!
        {
            let codex_src = base.join("r14_codex_staged_hints");
            create_private_output_dir(&codex_src).expect("create codex_src");
            let staged_acct = "acct_r14_staged_exact_1111";
            let staged_email = "staged-r14-user@example.test";
            let swapped_acct = "acct_r14_swapped_after_stage_2222";
            let staged_auth = format!(
                r#"{{"auth_mode":"chatgpt","tokens":{{"access_token":"r14_staged_tok","account_id":"{staged_acct}"}},"email":"{staged_email}"}}"#
            );
            let auth_path = codex_src.join("auth.json");
            write_private_file_atomic(&auth_path, staged_auth.as_bytes())
                .expect("write staged auth.json");

            let relay_addr: SocketAddr = "127.0.0.1:41235".parse().unwrap();
            let (_host, _base_url, _refuse, ws) =
                prepare_codex_workspace_and_route(Some(&codex_src), relay_addr)
                    .expect("prepare codex workspace");
            assert_eq!(ws.staged_codex_auth_json(), Some(staged_auth.as_bytes()));

            // Overwrite host `auth.json` with a DIFFERENT login after staging!
            let swapped_auth = format!(
                r#"{{"auth_mode":"chatgpt","tokens":{{"access_token":"r14_swapped_tok","account_id":"{swapped_acct}"}}}}"#
            );
            write_private_file_atomic(&auth_path, swapped_auth.as_bytes())
                .expect("overwrite host auth.json");
            let hints_after_swap = collect_run_pii_hints(Some(&codex_src), &ws);
            assert!(
                hints_after_swap.iter().any(|h| h == staged_acct),
                "R14-SC-M2: staged Codex account_id MUST be present after host auth.json swap: {hints_after_swap:?}"
            );
            assert!(
                hints_after_swap.iter().any(|h| h == staged_email),
                "R14-SC-M2: staged Codex email MUST be present after host auth.json swap: {hints_after_swap:?}"
            );
            assert!(
                !hints_after_swap.iter().any(|h| h == swapped_acct),
                "R14-SC-M2: swapped host auth.json MUST NOT be reopened: {hints_after_swap:?}"
            );

            // Delete host `auth.json` completely: staged hints MUST still be derived!
            std::fs::remove_file(&auth_path).expect("remove host auth.json");
            let hints_after_delete = collect_run_pii_hints(Some(&codex_src), &ws);
            assert!(hints_after_delete.iter().any(|h| h == staged_acct));
            assert!(hints_after_delete.iter().any(|h| h == staged_email));
        }

        // 5. [R14-SC-M3 + R14-NS-M7] Keyword/value Postgres connection strings containing `://`
        //    in another value (e.g. `application_name='https://app'`) MUST still reject passwords!
        {
            let secret_pw = concat!("pw_", "r14_kw_app_name_url_secret");
            for bad_kw in [
                format!("host=db application_name='https://app' password={secret_pw}"),
                format!(
                    "host=db application_name='https://app/it\\'s' password='{secret_pw}'"
                ),
                format!("host=db application_name=postgres://other password={secret_pw}"),
                format!("  host=db application_name='https://app' PASSWORD={secret_pw}"),
            ] {
                assert!(
                    postgres_url_contains_password(&bad_kw),
                    "R14-SC-M3: keyword/value connstr with :// and password MUST be detected: {bad_kw}"
                );
                let err = resolve_nullifier_postgres_url(Some(bad_kw), None, None)
                    .expect_err("R14-SC-M3: password-bearing keyword/value CLI URL MUST be rejected");
                let msg = format!("{err:#}");
                assert!(
                    !msg.contains(secret_pw),
                    "error message MUST NOT leak password: {msg}"
                );
            }
            for good_kw in [
                "host=db application_name='https://app' user=noldor",
                "host=db application_name='password=literal_not_a_key' user=noldor",
            ] {
                assert!(
                    !postgres_url_contains_password(good_kw),
                    "credential-free keyword/value connstr must be accepted: {good_kw}"
                );
                let resolved =
                    resolve_nullifier_postgres_url(Some(good_kw.to_string()), None, None)
                        .expect("credential-free keyword/value CLI URL must resolve");
                assert_eq!(resolved.unwrap().as_str(), good_kw);
            }
        }

        // 6. [R14-HTTP-H1] Chunked request trailer credential capture & fail-closed truncation/error
        //    latching in `read_and_capture_local_http_request_with_expect`!
        {
            // (a) Valid chunked request with credentials supplied ONLY in a chunked trailer!
            let tracker = StdMutex::new(RunCredentialTracker::default());
            let any_incomplete = AtomicBool::new(false);
            let trailer_api_key = concat!("tok_", "r14_chunked_trailer_only_key_7788");
            let trailer_bearer = concat!("ya29.", "r14_chunked_trailer_bearer_9900");
            let chunked_req = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{{}}\r\n0\r\nX-Api-Key: {trailer_api_key}\r\nAuthorization: Bearer {trailer_bearer}\r\n\r\n"
            );
            let (mut client_w, mut server_s) = tokio::io::duplex(4096);
            client_w
                .write_all(chunked_req.as_bytes())
                .await
                .expect("write chunked request with trailer credentials");
            drop(client_w);

            let mut partial = Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            let (_raw_head, body) = read_and_capture_local_http_request_with_expect(
                &mut server_s,
                &mut partial,
                &tracker,
                &any_incomplete,
                Some(Duration::from_secs(1)),
                Some(Duration::from_secs(1)),
            )
            .await
            .expect("valid chunked request with trailers must succeed")
            .expect("request must be Some");
            assert_eq!(body, b"{}");
            assert!(!any_incomplete.load(Ordering::Acquire));

            // Both trailer-only credentials MUST ALREADY be in `RunCredentialTracker` BEFORE routing!
            let snap = tracker.lock().unwrap().snapshot();
            assert!(!snap.is_incomplete());
            let echo_split = parse_and_split_http_request(
                b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 2\r\n\r\n",
                b"{}".to_vec(),
                "api.anthropic.com",
            )
            .expect("echo split");
            let scan_key = scan_request_pre_send_with_run_history(
                &echo_split,
                format!(r#"{{"prompt":"echo {trailer_api_key}"}}"#).as_bytes(),
                &snap,
            );
            assert!(
                scan_key.hits > 0,
                "R14-HTTP-H1: trailer-only X-Api-Key MUST be caught by subsequent pre-send scan"
            );
            let scan_bearer = scan_request_pre_send_with_run_history(
                &echo_split,
                format!(r#"{{"prompt":"echo {trailer_bearer}"}}"#).as_bytes(),
                &snap,
            );
            assert!(
                scan_bearer.hits > 0,
                "R14-HTTP-H1: trailer-only Authorization Bearer MUST be caught by subsequent pre-send scan"
            );

            // (b) Truncated chunked trailer (EOF before terminating `\r\n`) MUST latch incomplete!
            let trunc_tracker = StdMutex::new(RunCredentialTracker::default());
            let trunc_incomplete = AtomicBool::new(false);
            let trunc_req = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\nX-Api-Key: truncated-without-crlf";
            let (mut tw, mut ts) = tokio::io::duplex(4096);
            tw.write_all(trunc_req).await.unwrap();
            drop(tw);
            let mut trunc_partial =
                Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            assert!(
                read_and_capture_local_http_request_with_expect(
                    &mut ts,
                    &mut trunc_partial,
                    &trunc_tracker,
                    &trunc_incomplete,
                    Some(Duration::from_secs(1)),
                    Some(Duration::from_secs(1)),
                )
                .await
                .is_err(),
                "R14-HTTP-H1: truncated chunked trailer MUST return Err"
            );
            assert!(trunc_incomplete.load(Ordering::Acquire));
            assert!(trunc_tracker.lock().unwrap().is_incomplete_capture());

            // (c) Malformed chunked trailer (obs-fold) MUST latch incomplete!
            let bad_tracker = StdMutex::new(RunCredentialTracker::default());
            let bad_incomplete = AtomicBool::new(false);
            let bad_req = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n obs-fold: bad\r\n\r\n";
            let (mut bw, mut bs) = tokio::io::duplex(4096);
            bw.write_all(bad_req).await.unwrap();
            drop(bw);
            let mut bad_partial =
                Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            assert!(
                read_and_capture_local_http_request_with_expect(
                    &mut bs,
                    &mut bad_partial,
                    &bad_tracker,
                    &bad_incomplete,
                    Some(Duration::from_secs(1)),
                    Some(Duration::from_secs(1)),
                )
                .await
                .is_err(),
                "R14-HTTP-H1: malformed chunked trailer MUST return Err"
            );
            assert!(bad_incomplete.load(Ordering::Acquire));
            assert!(bad_tracker.lock().unwrap().is_incomplete_capture());
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn round15_cli_security_fixes_regression() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "noldor-r15-cli-tests-{}-{unique}",
            std::process::id()
        ));
        create_private_output_dir(&base).expect("create r15 base dir");

        // 1. [R15-SC-H1] Identifying receipt-masked headers (`From`, `Referer`, `Forwarded`,
        //    `X-Forwarded-For`, `X-Goog-User-Project`) MUST NOT bypass `PiiGuard::audit_request_head`
        //    in `build_agy_proxy_direct_request_validator`, while live AGY `www.googleapis.com`
        //    OAuth `userinfo`/`tokeninfo` requests STILL pass cleanly in Scrub & Block modes!
        {
            let live_oauth_tok = concat!("ya29.", "a0R15LiveAntigravityOAuthToken0123456789");
            let live_id_tok = concat!(
                "eyJhbGciOiJSUzI1NiJ9.",
                "eyJzdWIiOiIxMjM0NTY3ODkwIn0.",
                "sig_r15_live_id_token_9876"
            );
            for mode in [PiiMode::Scrub, PiiMode::Block] {
                let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
                let any_incomplete = Arc::new(AtomicBool::new(false));
                let pii_errs = Arc::new(StdMutex::new(BoundedErrorLog::default()));
                let pii_guard = Arc::new(
                    PiiGuard::new(mode)
                        .with_forbidden_literals(vec!["acme-r15-secret-codename".to_string()]),
                );
                let validator = build_agy_proxy_direct_request_validator(
                    tracker.clone(),
                    any_incomplete.clone(),
                    pii_guard,
                    Some(pii_errs.clone()),
                );

                // Live AGY OAuth compatibility preserved cleanly!
                for legit in [
                    format!(
                        "GET /oauth2/v1/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nUser-Agent: antigravity-cli/1.0\r\nAccept: application/json\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nUser-Agent: antigravity-cli/1.0\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v3/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nAccept: application/json\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v1/tokeninfo?access_token={live_oauth_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\nUser-Agent: antigravity-cli/1.0\r\n\r\n"
                    ),
                    format!(
                        "GET /oauth2/v1/tokeninfo?id_token={live_id_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\nUser-Agent: antigravity-cli/1.0\r\n\r\n"
                    ),
                ] {
                    validator(legit.as_bytes(), &[]).unwrap_or_else(|e| {
                        panic!("R15-SC-H1: legit live AGY OAuth GET must pass in {mode:?}: {e:#}")
                    });
                }
                assert!(pii_errs.lock().unwrap().is_empty());

                // Receipt-masked identifying headers containing emails or forbidden literals MUST be blocked!
                let blocked_cases = [
                    (
                        "From email",
                        format!(
                            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nFrom: unknown-user@corp.example\r\n\r\n"
                        ),
                    ),
                    (
                        "From forbidden literal",
                        format!(
                            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nFrom: acme-r15-secret-codename\r\n\r\n"
                        ),
                    ),
                    (
                        "Referer forbidden literal",
                        format!(
                            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nReferer: https://internal.example/acme-r15-secret-codename\r\n\r\n"
                        ),
                    ),
                    (
                        "Referer email",
                        format!(
                            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nReferer: https://internal.example/u/alice@corp.example\r\n\r\n"
                        ),
                    ),
                    (
                        "Forwarded forbidden literal",
                        format!(
                            "GET /oauth2/v3/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nForwarded: for=192.0.2.1;by=acme-r15-secret-codename\r\n\r\n"
                        ),
                    ),
                    (
                        "X-Forwarded-For forbidden literal",
                        format!(
                            "GET /oauth2/v3/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nX-Forwarded-For: acme-r15-secret-codename\r\n\r\n"
                        ),
                    ),
                    (
                        "X-Goog-User-Project forbidden literal",
                        format!(
                            "GET /oauth2/v1/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nX-Goog-User-Project: acme-r15-secret-codename\r\n\r\n"
                        ),
                    ),
                ];
                for (desc, req) in &blocked_cases {
                    assert!(
                        validator(req.as_bytes(), &[]).is_err(),
                        "R15-SC-H1: {desc} MUST be rejected in {mode:?} mode"
                    );
                }
                // Non-UTF-8 bytes in a receipt-masked identifying header MUST also fail closed!
                let mut non_utf8_referer = format!(
                    "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nAuthorization: Bearer {live_oauth_tok}\r\nReferer: "
                )
                .into_bytes();
                non_utf8_referer.extend_from_slice(&[0xff, 0xfe, b'x']);
                non_utf8_referer.extend_from_slice(b"\r\n\r\n");
                assert!(
                    validator(&non_utf8_referer, &[]).is_err(),
                    "R15-SC-H1: non-UTF-8 Referer MUST be rejected in {mode:?} mode"
                );
                assert_eq!(pii_errs.lock().unwrap().total, blocked_cases.len() + 1);
            }
        }

        // 2. [R15-SC-H2] Raw caller/peer header names MUST NEVER acquire trusted `OAuthParam`
        //    or `AuthorizationScheme` provenance, and custom headers named `OAuth-Access-Token`
        //    / `OAuth-Id-Token` / `Authorization-Bearer` MUST NEVER receive `tokeninfo` exemptions!
        {
            let spoofed_access = "spoofA_hdr_access_tok_1111_qrst";
            let spoofed_id = "spoofB_hdr_id_tok_2222_uvwx";
            let spoofed_bearer = "spoofC_hdr_bearer_tok_3333_yzab";
            let resp_custom_hdr = "respD_custom_oauth_hdr_4444_cdef";
            let redir_access = concat!("ya29.", "redirE_access_5555_ghijklmno");
            let redir_refresh = "redirF_refresh_6666_pqrstuvwx";
            let real_bearer = concat!("ya29.", "realG_bearer_7777_yzabcdefg");

            let spoof_req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: cloudcode-pa.googleapis.com\r\n\
                 OAuth-Access-Token: {spoofed_access}\r\n\
                 OAuth-Id-Token: {spoofed_id}\r\n\
                 Authorization-Bearer: {spoofed_bearer}\r\n\
                 Authorization: Bearer {real_bearer}\r\n\
                 Content-Length: 2\r\n\r\n"
            );
            let req_creds = extract_typed_request_credentials_from_raw_head(spoof_req.as_bytes())
                .expect("extract spoofed header req creds");
            assert!(req_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::RawHeader("oauth-access-token".to_string())
                    && v.as_slice() == spoofed_access.as_bytes()
            }));
            assert!(req_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::RawHeader("oauth-id-token".to_string())
                    && v.as_slice() == spoofed_id.as_bytes()
            }));
            assert!(req_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::RawHeader("authorization-bearer".to_string())
                    && v.as_slice() == spoofed_bearer.as_bytes()
            }));
            assert!(req_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::AuthorizationScheme(AuthorizationSchemeKind::Bearer)
                    && v.as_slice() == format!("Bearer {real_bearer}").as_bytes()
            }));

            let resp_head = format!(
                "HTTP/1.1 302 Found\r\n\
                 OAuth-Access-Token: {resp_custom_hdr}\r\n\
                 Location: https://cb.example/done#access_token={redir_access}&refresh_token={redir_refresh}\r\n\
                 Content-Length: 0\r\n\r\n"
            );
            let resp_creds = extract_typed_response_credentials_from_raw_head(resp_head.as_bytes())
                .expect("extract resp creds");
            assert!(resp_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::RawHeader("oauth-access-token".to_string())
                    && v.as_slice() == resp_custom_hdr.as_bytes()
            }));
            assert!(resp_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::OAuthParam(OAuthParamKind::AccessToken)
                    && v.as_slice() == redir_access.as_bytes()
            }));
            assert!(resp_creds.iter().any(|(p, v)| {
                *p == CredentialProvenance::OAuthParam(OAuthParamKind::RefreshToken)
                    && v.as_slice() == redir_refresh.as_bytes()
            }));

            // Verify `record_request_header_typed_slices` NEVER upgrades raw header names while
            // `record_response_typed_slices` maps trusted redirect `param_kind` to `OAuthParam`.
            let mut split_tracker = RunCredentialTracker::default();
            split_tracker.record_request_header_typed_slices(&[TypedSecretSlice {
                header_name: "oauth-access-token",
                value: b"noldor_test_split_raw_hdr_8888",
            }]);
            assert_eq!(
                split_tracker.entries[0].0,
                CredentialProvenance::RawHeader("oauth-access-token".to_string())
            );
            split_tracker.record_response_typed_slices(&[TypedSecretSlice {
                header_name: "oauth-access-token",
                value: b"noldor_test_resp_redirect_9999",
            }]);
            assert_eq!(
                split_tracker.entries[1].0,
                CredentialProvenance::OAuthParam(OAuthParamKind::AccessToken)
            );

            // End-to-end validator check on `GET /oauth2/v1/tokeninfo`!
            let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
            let any_incomplete = Arc::new(AtomicBool::new(false));
            let recorder =
                build_agy_proxy_credential_recorder(tracker.clone(), any_incomplete.clone());
            let validator = build_agy_proxy_direct_request_validator(
                tracker.clone(),
                any_incomplete.clone(),
                Arc::new(PiiGuard::new(PiiMode::Off)),
                None,
            );
            recorder(spoof_req.as_bytes(), false).expect("record spoof req");
            recorder(resp_head.as_bytes(), true).expect("record resp head");

            for (desc, query) in [
                ("spoofed OAuth-Access-Token req header", format!("access_token={spoofed_access}")),
                ("spoofed Authorization-Bearer req header", format!("access_token={spoofed_bearer}")),
                ("spoofed OAuth-Id-Token req header", format!("id_token={spoofed_id}")),
                ("spoofed OAuth-Access-Token resp header", format!("access_token={resp_custom_hdr}")),
                ("redirect refresh_token in access_token", format!("access_token={redir_refresh}")),
            ] {
                let req = format!(
                    "GET /oauth2/v1/tokeninfo?{query} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                // Even if recorder sees the tokeninfo request first, the prior RawHeader / RefreshToken
                // provenance remains in `RunCredentialTracker` and MUST block the exemption!
                recorder(req.as_bytes(), false).expect("record tokeninfo attempt");
                assert!(
                    validator(req.as_bytes(), &[]).is_err(),
                    "R15-SC-H2: tokeninfo MUST reject {desc}"
                );
            }
            for legit_tok in [redir_access, real_bearer] {
                let req = format!(
                    "GET /oauth2/v1/tokeninfo?access_token={legit_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                recorder(req.as_bytes(), false).expect("record legit tokeninfo");
                validator(req.as_bytes(), &[]).unwrap_or_else(|e| {
                    panic!("R15-SC-H2: genuine OAuth/Bearer token MUST pass tokeninfo: {e:#}")
                });
            }
        }

        // 3. [R15-SC-H3] Staged refresh/access/id tokens seeded into `RunCredentialTracker` BEFORE
        //    child launch MUST block bare opaque refresh tokens printed to child stdout/stderr AND
        //    exfiltrated via `tokeninfo`, while allowing legitimate staged access/id tokens on `tokeninfo`!
        {
            let codex_src = base.join("r15_staged_seed_codex");
            create_private_output_dir(&codex_src).expect("create codex_src");
            let staged_access = concat!("ya29.", "stagedA_access_123456_qrstuvwx");
            let staged_id = concat!(
                "eyJhbGciOiJSUzI1NiJ9.",
                "eyJzdWIiOiJyMTVfc3RhZ2VkX2lkIn0.",
                "sigB_r15_staged_id_123456"
            );
            let staged_refresh = "stagedC_opaque_refresh_987654321_yzab";
            let auth_json = format!(
                r#"{{"auth_mode":"chatgpt","tokens":{{"access_token":"{staged_access}","id_token":"{staged_id}","refresh_token":"{staged_refresh}"}}}}"#
            );
            write_private_file_atomic(&codex_src.join("auth.json"), auth_json.as_bytes())
                .expect("write staged codex auth.json");

            let relay_addr: SocketAddr = "127.0.0.1:41950".parse().unwrap();
            let (_host, _base_url, _refuse, ws) =
                prepare_codex_workspace_and_route(Some(&codex_src), relay_addr)
                    .expect("prepare codex workspace");
            assert!(
                ws.staged_credential_secrets().len() >= 3,
                "staged workspace must expose staged access/id/refresh tokens"
            );

            let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
            let any_incomplete = Arc::new(AtomicBool::new(false));
            assert!(
                !seed_run_credentials_from_workspace(&tracker, &any_incomplete, &ws),
                "seeding normal staged credentials must not overflow"
            );
            assert!(!any_incomplete.load(Ordering::Acquire));

            // Child prints bare opaque staged refresh token to stdout BEFORE any network traffic
            // (even in PiiMode::Off!): MUST be caught and zeroized!
            let guard_off = PiiGuard::new(PiiMode::Off);
            let locked = tracker.lock().unwrap();
            let mut stdout_leak = format!("oops printed {staged_refresh}\n").into_bytes();
            let mut stderr_clean = Vec::new();
            let audited_out = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &locked,
                &mut stdout_leak,
                &mut stderr_clean,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                false,
            );
            assert!(
                audited_out.cli_output.is_none() && audited_out.child_secret_leak_error.is_some(),
                "R15-SC-H3: bare staged refresh token in child stdout MUST be blocked even in PiiMode::Off"
            );
            assert!(stdout_leak.is_empty());

            // Child prints bare opaque staged refresh token to stderr: MUST be caught and zeroized!
            let mut stdout_clean = b"clean answer\n".to_vec();
            let mut stderr_leak = format!("debug: {staged_refresh}\n").into_bytes();
            let audited_err = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &locked,
                &mut stdout_clean,
                &mut stderr_leak,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                false,
            );
            assert!(
                audited_err.cli_output.is_none()
                    && audited_err.filtered_stderr.is_none()
                    && audited_err.child_secret_leak_error.is_some(),
                "R15-SC-H3: bare staged refresh token in child stderr MUST suppress both streams"
            );

            // Clean child output passes!
            let mut ok_stdout = b"all clear\n".to_vec();
            let mut ok_stderr = Vec::new();
            let audited_ok = audit_child_streams_after_run_with_capture_status(
                &guard_off,
                &locked,
                &mut ok_stdout,
                &mut ok_stderr,
                ChildStreamCaptureStatus::complete(),
                ChildStreamCaptureStatus::complete(),
                false,
                false,
                false,
            );
            assert_eq!(audited_ok.cli_output.as_deref(), Some("all clear\n"));
            drop(locked);

            // Tokeninfo checks against seeded staged credentials:
            let validator = build_agy_proxy_direct_request_validator(
                tracker.clone(),
                any_incomplete.clone(),
                Arc::new(PiiGuard::new(PiiMode::Scrub)),
                None,
            );
            let ok_access_req = format!(
                "GET /oauth2/v1/tokeninfo?access_token={staged_access} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            validator(ok_access_req.as_bytes(), &[])
                .expect("staged access_token must pass tokeninfo access_token check");
            let ok_id_req = format!(
                "GET /oauth2/v1/tokeninfo?id_token={staged_id} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
            );
            validator(ok_id_req.as_bytes(), &[])
                .expect("staged id_token must pass tokeninfo id_token check");

            for bad_query in [
                format!("access_token={staged_refresh}"),
                format!("id_token={staged_refresh}"),
                format!("access_token={staged_id}"),
                format!("id_token={staged_access}"),
            ] {
                let req = format!(
                    "GET /oauth2/v1/tokeninfo?{bad_query} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                );
                assert!(
                    validator(req.as_bytes(), &[]).is_err(),
                    "R15-SC-H3: tokeninfo MUST reject {bad_query}"
                );
            }
        }

        // 4. [R15-SC-M1] `tokeninfo` query values MUST run the request-target mailbox/email check
        //    on raw, percent-decoded, AND form-decoded values BEFORE granting token exemptions!
        {
            let live_oauth_tok = concat!("ya29.", "a0R15TokeninfoLegitAccess0123456789");
            let live_id_tok = concat!(
                "eyJhbGciOiJSUzI1NiJ9.",
                "eyJzdWIiOiIxMjM0NTY3ODkwIn0.",
                "sig_r15_tokeninfo_legit_id"
            );
            for mode in [PiiMode::Scrub, PiiMode::Block] {
                let tracker = Arc::new(StdMutex::new(RunCredentialTracker::default()));
                let any_incomplete = Arc::new(AtomicBool::new(false));
                let pii_errs = Arc::new(StdMutex::new(BoundedErrorLog::default()));
                // Deliberately empty `forbidden_literals` so the email is completely unknown!
                let pii_guard = Arc::new(PiiGuard::new(mode));
                let validator = build_agy_proxy_direct_request_validator(
                    tracker,
                    any_incomplete,
                    pii_guard,
                    Some(pii_errs.clone()),
                );

                // Legitimate tokens (including `%2E`-encoded `ya29.`) pass cleanly!
                for legit in [
                    format!(
                        "GET /oauth2/v1/tokeninfo?access_token={live_oauth_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                    ),
                    "GET /oauth2/v1/tokeninfo?access_token=ya29%2Ea0R15TokeninfoEncodedDot012345 HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                        .to_string(),
                    format!(
                        "GET /oauth2/v1/tokeninfo?id_token={live_id_tok} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                    ),
                ] {
                    validator(legit.as_bytes(), &[]).unwrap_or_else(|e| {
                        panic!("R15-SC-M1: legit tokeninfo must pass in {mode:?}: {e:#}")
                    });
                }
                assert!(pii_errs.lock().unwrap().is_empty());

                // Previously unknown emails (bare, percent-encoded, form-encoded, SMTPUTF8, and
                // concatenated onto a `ya29.` prefix) MUST ALL be rejected!
                let bad_email_queries = [
                    "access_token=stranger@unknown-domain.example",
                    "id_token=stranger@unknown-domain.example",
                    "access_token=stranger%40unknown-domain.example",
                    "id_token=stranger%40unknown-domain.example",
                    "access_token=prefix+stranger%40unknown-domain.example",
                    "access_token=alice%EF%BC%87bob%40unknown-domain.example",
                    "access_token=ya29.a0PrefixToken123456_stranger@unknown-domain.example",
                ];
                for q in bad_email_queries {
                    let req = format!(
                        "GET /oauth2/v1/tokeninfo?{q} HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n"
                    );
                    assert!(
                        validator(req.as_bytes(), &[]).is_err(),
                        "R15-SC-M1: tokeninfo email smuggling ({q}) MUST be rejected in {mode:?}"
                    );
                }
                assert_eq!(pii_errs.lock().unwrap().total, bad_email_queries.len());
            }
        }

        // 5. [R15-SC-M2] `--deferred-summary-signing` alone MUST fold into `summary_only` BEFORE
        //    constructing the ephemeral in-process Verifier so `zero_retention == true`!
        {
            let deferred_only = SigningOptions {
                deferred_summary_signing: true,
                signed_per_turn: false,
            };
            let plain_default = SigningOptions::default();
            assert!(resolve_effective_summary_only_mode(false, &deferred_only));
            assert!(!resolve_effective_summary_only_mode(false, &plain_default));
            assert!(resolve_effective_summary_only_mode(true, &plain_default));

            let cfg_deferred = build_ephemeral_run_verifier_config(
                "default-epoch-v1".to_string(),
                false,
                false,
                Arc::new(TaskNullifierRegistry::new_in_memory()),
                false,
                None,
                false,
                &deferred_only,
                false,
            );
            assert!(
                cfg_deferred.zero_retention,
                "R15-SC-M2: --deferred-summary-signing alone MUST set zero_retention=true on ephemeral verifier"
            );

            let cfg_default = build_ephemeral_run_verifier_config(
                "default-epoch-v1".to_string(),
                false,
                false,
                Arc::new(TaskNullifierRegistry::new_in_memory()),
                false,
                None,
                false,
                &plain_default,
                false,
            );
            assert!(!cfg_default.zero_retention);
        }

        // 6. [R15-SC-M3] `create_private_output_dir` MUST walk/pin trusted ancestors, refuse
        //    replaceable `0o777` intermediate directories without chmodding unintended targets,
        //    and safely tighten an existing owner-owned `0o755` dir to `0o700`!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            // (a) Existing euid-owned 0o755 directory under trusted ancestors gets tightened to 0o700.
            let existing_755 = base.join("existing_755_out");
            std::fs::create_dir(&existing_755).expect("create 755 dir");
            std::fs::set_permissions(&existing_755, std::fs::Permissions::from_mode(0o755))
                .expect("chmod 755");
            create_private_output_dir(&existing_755)
                .expect("trusted existing 0o755 dir must succeed");
            let mode_after = std::fs::metadata(&existing_755).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode_after, 0o700,
                "existing trusted dir must be tightened to 0o700"
            );

            // (b) Replaceable 0o777 (non-sticky!) intermediate dir MUST fail BEFORE touching or
            //     chmodding a child directory or symlink target!
            let replaceable = base.join("replaceable_777_parent");
            std::fs::create_dir(&replaceable).expect("create replaceable parent");
            let victim = replaceable.join("victim_dir");
            std::fs::create_dir(&victim).expect("create victim dir");
            std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o755))
                .expect("chmod victim 755");

            let external_target = base.join("external_victim_target");
            std::fs::create_dir(&external_target).expect("create external target");
            std::fs::set_permissions(&external_target, std::fs::Permissions::from_mode(0o755))
                .expect("chmod external target 755");
            let bad_link = replaceable.join("link_to_target");
            std::os::unix::fs::symlink(&external_target, &bad_link).expect("create symlink");

            // Make parent world-writable WITHOUT sticky bit (`0o777`)!
            std::fs::set_permissions(&replaceable, std::fs::Permissions::from_mode(0o777))
                .expect("chmod replaceable 777");

            assert!(
                create_private_output_dir(&victim).is_err(),
                "R15-SC-M3: replaceable 0o777 ancestor MUST be refused"
            );
            let victim_mode = std::fs::metadata(&victim).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                victim_mode, 0o755,
                "R15-SC-M3: victim dir under replaceable ancestor MUST NOT be chmodded"
            );

            assert!(
                create_private_output_dir(&bad_link.join("nested")).is_err(),
                "R15-SC-M3: symlink inside replaceable 0o777 ancestor MUST be refused"
            );
            assert!(
                !external_target.join("nested").exists(),
                "R15-SC-M3: nested dir MUST NOT be created through replaceable ancestor symlink"
            );
            let ext_mode = std::fs::metadata(&external_target).unwrap().permissions().mode() & 0o777;
            assert_eq!(ext_mode, 0o755);

            // Root `/` MUST be refused.
            assert!(create_private_output_dir(Path::new("/")).is_err());

            // Restore safe mode before cleanup.
            let _ = std::fs::set_permissions(&replaceable, std::fs::Permissions::from_mode(0o700));
        }

        // 7. [R15-SC-M4] `sanitize_local_http_request` MUST strip stale integrity headers
        //    (`Content-Digest`, `Repr-Digest`, `Digest`, `Content-MD5`) on ANY body byte change
        //    (including EQUAL-LENGTH replacements!), while preserving them when body is unchanged!
        {
            let guard = PiiGuard::new(PiiMode::Scrub);

            // (a) Equal-length body scrubbing: real 64-hex device_id + 36-char account/session UUIDs
            //     replaced by same-length ephemeral identifiers so `new_body.len() == body.len()`!
            let orig_dev = "a".repeat(guard.ephemeral_device_id().len());
            let orig_uuid = "11111111-2222-3333-4444-555555555555";
            assert_ne!(orig_dev, guard.ephemeral_device_id());
            assert_ne!(orig_uuid, guard.ephemeral_account_uuid());
            assert_eq!(orig_uuid.len(), guard.ephemeral_account_uuid().len());
            assert_eq!(orig_uuid.len(), guard.ephemeral_session_id().len());
            let eq_body = format!(
                r#"{{"metadata":{{"user_id":"user_{orig_dev}_account_{orig_uuid}_session_{orig_uuid}"}}}}"#
            );
            let mut eq_head = format!(
                "POST /v1/messages HTTP/1.1\r\n\
                 Host: api.anthropic.com\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Content-Digest: sha-256=:AAAA:\r\n\
                 Repr-Digest: sha-256=:BBBB:\r\n\
                 Digest: SHA-256=CCCC\r\n\
                 content-md5: DDDD==\r\n\r\n",
                eq_body.len()
            )
            .into_bytes();
            let (scrubbed_eq_body, _report) =
                sanitize_local_http_request(&mut eq_head, eq_body.as_bytes().to_vec(), &guard)
                    .expect("equal-length scrub must succeed");
            assert_eq!(
                scrubbed_eq_body.len(),
                eq_body.len(),
                "test must exercise equal-length body replacement"
            );
            assert_ne!(scrubbed_eq_body.as_slice(), eq_body.as_bytes());
            let eq_head_str = String::from_utf8(eq_head).unwrap().to_ascii_lowercase();
            assert!(!eq_head_str.contains("content-digest:"));
            assert!(!eq_head_str.contains("repr-digest:"));
            assert!(!eq_head_str.contains("\ndigest:"));
            assert!(!eq_head_str.contains("content-md5:"));

            // (b) Length-changing body scrubbing also strips all 4 integrity headers & updates Content-Length.
            let diff_body = r#"{"msg":"path is /Users/alice_r15_long_username/project"}"#;
            let mut diff_head = format!(
                "POST /v1/messages HTTP/1.1\r\n\
                 Host: api.anthropic.com\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Content-Digest: sha-256=:1111:\r\n\
                 Repr-Digest: sha-256=:2222:\r\n\
                 Digest: SHA-256=3333\r\n\
                 Content-MD5: 4444==\r\n\r\n",
                diff_body.len()
            )
            .into_bytes();
            let (scrubbed_diff_body, _) =
                sanitize_local_http_request(&mut diff_head, diff_body.as_bytes().to_vec(), &guard)
                    .expect("diff-length scrub must succeed");
            assert_ne!(scrubbed_diff_body.len(), diff_body.len());
            let diff_head_str = String::from_utf8(diff_head).unwrap().to_ascii_lowercase();
            assert!(!diff_head_str.contains("content-digest:"));
            assert!(!diff_head_str.contains("repr-digest:"));
            assert!(!diff_head_str.contains("\ndigest:"));
            assert!(!diff_head_str.contains("content-md5:"));
            assert!(
                diff_head_str.contains(&format!("content-length: {}", scrubbed_diff_body.len()))
            );

            // (c) Unmodified body preserves integrity headers untouched!
            let clean_body = br#"{"msg":"hello world"}"#.to_vec();
            let mut clean_head = format!(
                "POST /v1/messages HTTP/1.1\r\n\
                 Host: api.anthropic.com\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Content-Digest: sha-256=:KEEP:\r\n\
                 Content-MD5: KEEP==\r\n\r\n",
                clean_body.len()
            )
            .into_bytes();
            let (out_clean, _) =
                sanitize_local_http_request(&mut clean_head, clean_body.clone(), &guard)
                    .expect("clean request must succeed");
            assert_eq!(out_clean, clean_body);
            let clean_head_str = String::from_utf8(clean_head).unwrap();
            assert!(clean_head_str.contains("Content-Digest: sha-256=:KEEP:"));
            assert!(clean_head_str.contains("Content-MD5: KEEP=="));
        }

        // 8. [R15-SC-M5] Slow trickle request bodies (Content-Length AND Chunked) MUST hit the
        //    absolute body-completion deadline even while making continuous progress faster than
        //    the per-read idle timeout!
        {
            // (a) Content-Length slow trickle: idle=500ms, total_body=120ms, 1 byte every 20ms!
            let tracker = StdMutex::new(RunCredentialTracker::default());
            let any_incomplete = AtomicBool::new(false);
            let trickle_tok = "noldor_test_trickle_body_bearer_12345";
            let (mut client_w, mut server_s) = tokio::io::duplex(4096);
            let writer_task = tokio::spawn(async move {
                let head = format!(
                    "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: Bearer {trickle_tok}\r\nContent-Length: 100\r\n\r\n"
                );
                if client_w.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                for _ in 0..100 {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    if client_w.write_all(b"a").await.is_err() {
                        break;
                    }
                }
            });
            let mut partial = Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            let started = Instant::now();
            let err = read_and_capture_local_http_request_with_expect_and_body_timeout(
                &mut server_s,
                &mut partial,
                &tracker,
                &any_incomplete,
                Some(Duration::from_millis(500)),
                Some(Duration::from_millis(500)),
                Some(Duration::from_millis(120)),
            )
            .await
            .expect_err("R15-SC-M5: slow Content-Length trickle MUST hit absolute body deadline");
            let elapsed = started.elapsed();
            assert!(matches!(err, HttpRequestReadError::IdleTimeout));
            assert!(
                elapsed < Duration::from_millis(450),
                "R15-SC-M5: must time out on 120ms body deadline, not 500ms idle timeout (elapsed={elapsed:?})"
            );
            drop(server_s);
            let _ = writer_task.await;
            // Head credential MUST still have been captured before the body timed out!
            let snap = tracker.lock().unwrap().snapshot();
            assert!(
                snap.entries
                    .iter()
                    .any(|(_, v)| v.as_slice() == format!("Bearer {trickle_tok}").as_bytes()),
                "head credential must survive body-deadline timeout"
            );

            // (b) Chunked slow trickle: MUST hit absolute body deadline AND latch incomplete_capture!
            let c_tracker = StdMutex::new(RunCredentialTracker::default());
            let c_incomplete = AtomicBool::new(false);
            let (mut cw, mut cs) = tokio::io::duplex(4096);
            let c_writer = tokio::spawn(async move {
                let head = "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nTransfer-Encoding: chunked\r\n\r\n";
                if cw.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                for _ in 0..50 {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    if cw.write_all(b"1\r\nx\r\n").await.is_err() {
                        break;
                    }
                }
            });
            let mut c_partial =
                Zeroizing::new(Vec::with_capacity(LOCAL_RELAY_MAX_HTTP_HEADER_BYTES));
            let c_started = Instant::now();
            let c_err = read_and_capture_local_http_request_with_expect_and_body_timeout(
                &mut cs,
                &mut c_partial,
                &c_tracker,
                &c_incomplete,
                Some(Duration::from_millis(500)),
                Some(Duration::from_millis(500)),
                Some(Duration::from_millis(120)),
            )
            .await
            .expect_err("R15-SC-M5: slow chunked trickle MUST hit absolute body deadline");
            assert!(matches!(c_err, HttpRequestReadError::IdleTimeout));
            assert!(c_started.elapsed() < Duration::from_millis(450));
            assert!(
                c_incomplete.load(Ordering::Acquire)
                    && c_tracker.lock().unwrap().is_incomplete_capture(),
                "R15-SC-M5: timed-out chunked request MUST latch incomplete capture fail-closed"
            );
            drop(cs);
            let _ = c_writer.await;
        }

        // 9. [R15-SC-L1] API-key-only Codex runs MUST NOT rediscover unrelated host auth files
        //    via `collect_run_pii_hints`!
        {
            struct RestoreOpenAiKey(Option<std::ffi::OsString>);
            impl Drop for RestoreOpenAiKey {
                fn drop(&mut self) {
                    match self.0.take() {
                        Some(v) => unsafe { std::env::set_var("OPENAI_API_KEY", v) },
                        None => unsafe { std::env::remove_var("OPENAI_API_KEY") },
                    }
                }
            }
            let empty_codex_src = base.join("r15_codex_apikey_empty_src");
            create_private_output_dir(&empty_codex_src).expect("create empty_codex_src");
            let relay_addr: SocketAddr = "127.0.0.1:41951".parse().unwrap();
            let (host, _base_url, _refuse, ws) = {
                let _key_guard = RestoreOpenAiKey(std::env::var_os("OPENAI_API_KEY"));
                unsafe { std::env::set_var("OPENAI_API_KEY", "noldor_test_apikey_only_codex") };
                prepare_codex_workspace_and_route(Some(&empty_codex_src), relay_addr)
                    .expect("prepare API-key-only codex workspace")
            };
            assert_eq!(host, "api.openai.com");
            assert!(ws.staged_codex_auth_json().is_none());

            // Now place an unrelated host `auth.json` in `empty_codex_src`: `collect_run_pii_hints`
            // MUST NOT rediscover it because `ws.staged_auth_profile()` is `Staged { codex_auth_json: None, .. }`!
            let unrelated_acct = "acct_r15_unrelated_host_codex_9999";
            let unrelated_email = "unrelated-r15-host@example.test";
            let unrelated_auth = format!(
                r#"{{"auth_mode":"chatgpt","tokens":{{"access_token":"tok_unrelated","account_id":"{unrelated_acct}"}},"email":"{unrelated_email}"}}"#
            );
            write_private_file_atomic(
                &empty_codex_src.join("auth.json"),
                unrelated_auth.as_bytes(),
            )
            .expect("write unrelated host auth.json");

            let hints = collect_run_pii_hints(Some(&empty_codex_src), &ws);
            assert!(
                !hints.iter().any(|h| h == unrelated_acct || h == unrelated_email),
                "R15-SC-L1: API-key-only Codex run MUST NOT rediscover host auth.json: {hints:?}"
            );
        }

        // 10. [R15-SC-L2] Final Codex `config.toml` rewrite in `prepare_codex_workspace_and_route`
        //     uses `CleanWorkspace::write_codex_config_toml` via retained workspace dirfd!
        {
            let codex_oauth_src = base.join("r15_codex_oauth_cfg_src");
            create_private_output_dir(&codex_oauth_src).expect("create codex_oauth_src");
            let auth_json = r#"{"auth_mode":"chatgpt","tokens":{"access_token":"noldor_test_codex_oauth_cfg_tok"}}"#;
            write_private_file_atomic(&codex_oauth_src.join("auth.json"), auth_json.as_bytes())
                .expect("write codex oauth auth.json");

            let relay_addr: SocketAddr = "127.0.0.1:41952".parse().unwrap();
            let (host, base_url, _refuse, ws) =
                prepare_codex_workspace_and_route(Some(&codex_oauth_src), relay_addr)
                    .expect("prepare OAuth codex workspace");
            assert_eq!(host, "chatgpt.com");
            assert_eq!(base_url, format!("http://{relay_addr}/backend-api/codex"));
            let cfg_path = ws.codex_home().unwrap().join("config.toml");
            let cfg_text = std::fs::read_to_string(&cfg_path).expect("read rewritten config.toml");
            assert!(
                cfg_text.contains(&format!("openai_base_url = \"{base_url}\"")),
                "rewritten config.toml must contain resolved ChatGPT relay URL: {cfg_text}"
            );

            // Verify retained-dirfd workspace identity check rejects a swapped workspace root!
            #[cfg(unix)]
            {
                let original_root = ws.root().to_path_buf();
                let moved_aside = base.join("r15_moved_ws_root");
                std::fs::rename(&original_root, &moved_aside).expect("move ws root aside");
                std::fs::create_dir(&original_root).expect("plant decoy ws root");
                std::fs::create_dir(original_root.join("codex_home"))
                    .expect("plant decoy codex_home");

                assert!(
                    ws.write_codex_config_toml("openai_base_url = \"http://127.0.0.1:1\"\n")
                        .is_err(),
                    "R15-SC-L2: write_codex_config_toml MUST reject swapped workspace root"
                );
                assert!(
                    !original_root.join("codex_home/config.toml").exists(),
                    "R15-SC-L2: decoy workspace must NOT receive config.toml"
                );

                // Restore original workspace root so Drop cleans it cleanly.
                let _ = std::fs::remove_dir_all(&original_root);
                std::fs::rename(&moved_aside, &original_root).expect("restore ws root");
            }
        }

        let _ = std::fs::remove_dir_all(&base);
    }
}
