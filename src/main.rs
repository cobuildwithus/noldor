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
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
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
    fs::{DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _},
    io::AsRawFd as _,
};
#[cfg(all(unix, test))]
use std::os::unix::fs::PermissionsExt as _;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use tokio::{
    io::{AsyncWrite, AsyncWriteExt as _},
    net::{TcpListener, TcpStream},
    sync::{Notify, Semaphore},
    time::{timeout, timeout_at},
};
use tracing::warn;
use zeroize::{Zeroize as _, Zeroizing};

use noldor::{
    agy_proxy::{AgyLoopbackProxy, DEFAULT_AGY_UPSTREAM_HOST},
    http::{parse_and_split_http_request, zstd_decode_bounded},
    jwt_nullifier::TaskNullifierRegistry,
    policy::{
        ModelPolicy, PolicyPreset, ReasoningEffort, canonical_policy_hash_sha384_hex,
        canonicalize_model_id, host_matches_canonical_model_provider,
        is_codex_ws_warmup_request_bytes,
    },
    pq::{PqDualKeypair, PqDualVerifyingKey},
    protocol::{
        ChainVerificationReport, ConnectionAuditReport, RelayConfig, RelayDaemon, SelfBenchConfig,
        SignedReceipt, TurnExecutionResult, TurnMeta, TurnTimings, VerifiedReceiptData,
        VerifierConfig, WsIdleAction, base64_decode, compute_turn_leaf_from_receipt,
        is_primary_http_inference, local_request_has_upgrade, local_request_path,
        local_request_wants_close, peak_rss_mb, pubkey_path_for_keyfile, read_local_http_request,
        run_self_bench, run_verifier_connection, scan_pre_send_request_for_own_secrets,
        scan_turn_for_secret_leaks, verify_receipt_chain, verify_receipt_policy,
        verify_receipt_policy_with_turn,
    },
    sandbox::{
        CleanWorkspace, PiiAuditReport, PiiGuard, PiiMode, build_agy_command_with_options,
        build_claude_command_with_options, build_codex_command_with_options,
        collect_local_pii_hints, gunzip_bounded, validate_cli_model_arg, validate_extra_args,
    },
    summary::{
        AssuranceTier, LOCAL_AUDIT_ARCHIVE_VERSION, LocalAuditArchive, LocalAuditTurnEntry,
        MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES, RevealedTurnsBundle, SignedSummaryReceipt,
        decrypt_audit_archive, is_valid_repo_commit_or_digest, paths_refer_to_same_target,
        read_audit_key_file, read_bounded_regular_file_nofollow, reveal_turns_from_archive,
        verify_archive_merkle_root, verify_revealed_turns, write_encrypted_audit_files,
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
        /// Prompt text to send to the provider CLI.
        #[arg(long)]
        prompt: String,
        /// Output directory for attested receipts, metadata, audits, and verifier public key.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional external Verifier daemon TCP address (if omitted, starts an ephemeral in-process Verifier on `127.0.0.1:0` and pins its pubkey).
        #[arg(long)]
        verifier: Option<SocketAddr>,
        /// Optional pinned Verifier Dual-PQ public key JSON (used with external `--verifier`).
        #[arg(long)]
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
        /// Allow the launched CLI to invoke built-in tools (filesystem/shell/web); disabled by default for isolation.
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
        /// Optional JSON path for persistent per-task anti-Sybil nullifier storage (used with ephemeral in-process Verifier; auto-enables uniqueness enforcement).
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
        /// Optional comma-separated or repeatable 1-based turn indices to reveal (if omitted, reveals all archived turns).
        #[arg(long = "turns", value_delimiter = ',')]
        turns: Vec<u64>,
        /// Output path for the Merkle-verified `RevealedTurnsBundle` JSON (`0o600`).
        #[arg(long)]
        out: PathBuf,
    },

    /// Built-in local end-to-end protocol benchmark (PQ transport + PQ Base OT + X25519MLKEM768 + Dual-PQ receipts).
    SelfBench {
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

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn,noldor=info".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    install_signal_handlers();

    match Cli::parse().cmd {
        Cmd::Verifier {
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
            redact_summary_text,
            repo_commit_sha,
            allow_output_forcing,
            tee_measurement,
            tee_backend,
        } => {
            cmd_run(
                provider,
                prompt,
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
                redact_summary_text,
                repo_commit_sha,
                allow_output_forcing,
                tee_measurement,
                tee_backend,
            )
            .await
        }
        Cmd::Verify {
            receipt,
            summary_receipt,
            revealed,
            require_tier,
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
        } => cmd_reveal(summary_receipt, audit_log, audit_key, turns, out),
        Cmd::SelfBench {
            turns,
            prefer_aes128,
            strict_body_zk,
            no_keep_alive,
            prewarm,
        } => cmd_self_bench(turns, prefer_aes128, strict_body_zk, !no_keep_alive, prewarm).await,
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

#[allow(clippy::too_many_arguments)]
async fn cmd_verifier(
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

    let (keypair, key_source_label, written_pub_path, print_ephemeral_vk) = if ephemeral_key {
        let kp = Arc::new(PqDualKeypair::generate()?);
        let vk = kp.verifying_key();
        let (pub_path_str, should_print) = if let Some(out_p) = &pubkey_out {
            write_private_output_file(out_p, &serde_json::to_vec_pretty(&vk)?)
                .with_context(|| format!("write verifier public key to {}", out_p.display()))?;
            (out_p.display().to_string(), false)
        } else {
            (
                "stderr (in-memory ephemeral key; pass --pubkey-out <PATH> to write a file)"
                    .to_string(),
                true,
            )
        };
        (
            kp,
            "ephemeral-ram-only".to_string(),
            pub_path_str,
            should_print,
        )
    } else {
        let pub_path = pubkey_out.unwrap_or_else(|| pubkey_path_for_keyfile(&key_file));
        if paths_refer_to_same_target(&pub_path, &key_file)? {
            bail!(
                "refusing to overwrite private verifier key {} with --pubkey-out {}",
                key_file.display(),
                pub_path.display()
            );
        }
        let kp = Arc::new(PqDualKeypair::load_or_create(&key_file)?);
        let vk = kp.verifying_key();
        write_private_output_file(&pub_path, &serde_json::to_vec_pretty(&vk)?)
            .with_context(|| format!("write verifier public key to {}", pub_path.display()))?;
        (
            kp,
            key_file.display().to_string(),
            pub_path.display().to_string(),
            false,
        )
    };
    let vk = keypair.verifying_key();

    let enforce_unique = enforce_unique_task_nullifier || nullifier_db.is_some();
    let nullifier_registry = match &nullifier_db {
        Some(path) => Arc::new(
            TaskNullifierRegistry::open_or_create(path).with_context(|| {
                format!("open or create nullifier registry at {}", path.display())
            })?,
        ),
        None => Arc::new(TaskNullifierRegistry::new_in_memory()),
    };

    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("bind verifier listener on {listen}"))?;

    eprintln!(
        "noldor v{} verifier listening on {listen} | max_conns={MAX_CONCURRENT_VERIFIER_CONNS} | prewarm={prewarm} | zero_retention={summary_only} redact_summary_text={redact_summary_text} | dual-PQ fingerprint (SHA-384): {}",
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
            .unwrap_or_else(|| "in-memory".to_string())
    );
    eprintln!(
        "verifier policy: require_commit_before_decrypt={require_commit_before_decrypt} | {}",
        format_model_policy(model_policy.as_ref())
    );

    let daemon_counter = Arc::new(AtomicUsize::new(1));
    let conn_semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_VERIFIER_CONNS));
    let per_ip_conns: Arc<StdMutex<BTreeMap<IpAddr, usize>>> =
        Arc::new(StdMutex::new(BTreeMap::new()));
    let mut conn_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();

    struct PerIpConnGuard {
        counts: Arc<StdMutex<BTreeMap<IpAddr, usize>>>,
        ip: IpAddr,
    }
    impl Drop for PerIpConnGuard {
        fn drop(&mut self) {
            if let Ok(mut map) = self.counts.lock() {
                if let Some(c) = map.get_mut(&self.ip) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        map.remove(&self.ip);
                    }
                }
            }
        }
    }

    loop {
        tokio::select! {
            _ = wait_for_shutdown_signal() => {
                drop(listener);
                conn_handles.retain(|h| !h.is_finished());
                eprintln!(
                    "[verifier] shutdown signal received; draining {} active connection(s) (up to 30s grace period)...",
                    conn_handles.len()
                );
                let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
                let mut aborted = 0usize;
                for mut h in conn_handles.drain(..) {
                    match timeout_at(drain_deadline, &mut h).await {
                        Ok(_) => {}
                        Err(_) => {
                            h.abort();
                            aborted += 1;
                        }
                    }
                }
                if aborted > 0 {
                    warn!(
                        "[verifier] aborted {aborted} active connection(s) past 30s shutdown grace deadline"
                    );
                }
                eprintln!(
                    "[verifier] exiting cleanly (peak RSS {:.1} MB)",
                    peak_rss_mb()
                );
                break;
            }
            accepted = listener.accept() => {
                let (sock, peer) = match accepted {
                    Ok(v) => v,
                    Err(err) => {
                        warn!("[verifier] accept error (retrying): {err}");
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        continue;
                    }
                };
                conn_handles.retain(|h| !h.is_finished());
                let Ok(permit) = conn_semaphore.clone().try_acquire_owned() else {
                    warn!(
                        "[verifier] rejecting {peer}: concurrency limit ({MAX_CONCURRENT_VERIFIER_CONNS}) reached"
                    );
                    drop(sock);
                    continue;
                };
                let peer_ip = peer.ip();
                let per_ip_cap = if peer_ip.is_loopback() {
                    MAX_VERIFIER_CONNS_PER_LOOPBACK_IP
                } else {
                    MAX_VERIFIER_CONNS_PER_IP
                };
                let ip_guard = {
                    let mut map = per_ip_conns
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let cur = map.get(&peer_ip).copied().unwrap_or(0);
                    if cur >= per_ip_cap {
                        warn!(
                            "[verifier] rejecting {peer}: per-IP concurrency limit ({per_ip_cap}) reached for {peer_ip}"
                        );
                        drop(map);
                        drop(permit);
                        drop(sock);
                        continue;
                    }
                    map.insert(peer_ip, cur + 1);
                    PerIpConnGuard {
                        counts: per_ip_conns.clone(),
                        ip: peer_ip,
                    }
                };
                let kp = keypair.clone();
                let id = daemon_counter.fetch_add(1, Ordering::SeqCst);
                let cfg = VerifierConfig::production(prewarm)
                    .with_nullifier_epoch(nullifier_epoch.clone())
                    .with_enforce_unique_task_nullifier(enforce_unique)
                    .with_allow_shared_google_consumer_project(allow_shared_google_consumer_project)
                    .with_nullifier_registry(nullifier_registry.clone())
                    .with_require_commit_before_decrypt(require_commit_before_decrypt)
                    .with_model_policy(model_policy.clone())
                    .with_zero_retention(summary_only)
                    .with_redact_summary_text(redact_summary_text);
                let h = tokio::spawn(async move {
                    let _permit = permit;
                    let _ip_guard = ip_guard;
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
                conn_handles.push(h);
            }
        }
    }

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

/// Runs `PiiGuard` on the HTTP request body AND headers before `parse_and_split_http_request`,
/// rewriting `Content-Length` / `Content-Encoding` / anonymized tracking headers cleanly inside `raw_head`.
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

    let sanitized_headers = pii_guard.sanitize_request_headers(&mut headers);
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

    let body_len_changed = new_body.len() != body.len();
    let encoding_changed = new_encoding != content_encoding;
    if body_len_changed || encoding_changed || !sanitized_headers.is_empty() {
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
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const MAX_VERIFYING_KEY_FILE_BYTES: usize = 64 * 1024;
const MAX_SUMMARY_RECEIPT_FILE_BYTES: usize = 4 * 1024 * 1024;
const MAX_SIGNED_RECEIPT_FILE_BYTES: usize = 200 * 1024 * 1024;
const MAX_REVEALED_BUNDLE_FILE_BYTES: usize = 200 * 1024 * 1024;

fn create_private_output_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        // Normalize via `Path::components()` so trailing `/` and `/.` are stripped without
        // lossy UTF-8 conversion and `symlink_metadata` inspects the target itself rather than
        // dereferencing a symlinked directory path (e.g. `/tmp/sym/.`).
        let clean_path: PathBuf = path.components().collect();
        if clean_path.as_os_str().is_empty() {
            bail!("private output directory path must not be empty");
        }
        let euid = unsafe { libc::geteuid() };
        match std::fs::symlink_metadata(&clean_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    bail!(
                        "refusing to use symlink as private output directory {}",
                        clean_path.display()
                    );
                }
                if !meta.file_type().is_dir() {
                    bail!(
                        "private output directory path {} exists and is not a directory",
                        clean_path.display()
                    );
                }
                if meta.uid() != euid {
                    bail!(
                        "private output directory {} is owned by uid {} (expected current euid {euid})",
                        clean_path.display(),
                        meta.uid()
                    );
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(&clean_path)
                    .with_context(|| format!("create output directory {}", clean_path.display()))?;
                let meta = std::fs::symlink_metadata(&clean_path).with_context(|| {
                    format!("stat created output directory {}", clean_path.display())
                })?;
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    bail!(
                        "refusing to use non-directory or symlink output path {}",
                        clean_path.display()
                    );
                }
                if meta.uid() != euid {
                    bail!(
                        "created output directory {} is owned by uid {} (expected current euid {euid})",
                        clean_path.display(),
                        meta.uid()
                    );
                }
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("inspect output directory {}", clean_path.display())
                });
            }
        }
        // Open the verified directory fd with O_NOFOLLOW | O_DIRECTORY, re-verify owner/type
        // via fstat, and apply 0o700 via fchmod to eliminate symlink-swap TOCTOU races.
        let dir_fd = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(&clean_path)
            .with_context(|| {
                format!(
                    "open private output directory with O_NOFOLLOW {}",
                    clean_path.display()
                )
            })?;
        let fmeta = dir_fd.metadata().with_context(|| {
            format!("fstat private output directory {}", clean_path.display())
        })?;
        if !fmeta.file_type().is_dir() || fmeta.uid() != euid {
            bail!(
                "private output directory {} failed post-open directory/owner verification",
                clean_path.display()
            );
        }
        if unsafe { libc::fchmod(dir_fd.as_raw_fd(), 0o700) } != 0 {
            return Err(std::io::Error::last_os_error()).with_context(|| {
                format!("fchmod 0700 on output directory {}", clean_path.display())
            });
        }
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(path)
            .with_context(|| format!("create output directory {}", path.display()))?;
    }
    Ok(())
}

fn write_private_output_file(path: &Path, bytes: &[u8]) -> Result<()> {
    write_private_file_atomic(path, bytes)
        .with_context(|| format!("write private output file {}", path.display()))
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

fn merge_forbid_pii(user_forbid: Vec<String>, auto_hints: Vec<String>) -> Vec<String> {
    let mut merged = user_forbid;
    for hint in auto_hints {
        if !hint.is_empty() && !merged.iter().any(|existing| existing.eq_ignore_ascii_case(&hint)) {
            merged.push(hint);
        }
    }
    merged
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
                other => bail!(
                    "pre-send secret scan refuses unsupported Content-Encoding {other:?}"
                ),
            };
            current = Zeroizing::new(decoded);
        }
    }

    // Peel any remaining unlabelled zstd/gzip layers (failing closed on corrupt streams or >4 total layers).
    loop {
        if current.starts_with(&ZSTD_MAGIC) {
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
}

/// Audits a Verifier-signed receipt's sanitized response body, response preview, and redacted
/// response headers before writing `.receipt.json` to disk.
///
/// Returns `(hard_blocks, soft_warnings)`:
/// - `hard_blocks`: must fail closed and refuse writing the shareable receipt file.
/// - `soft_warnings`: informational warnings recorded in `TurnMeta.pii_audit.remaining_warnings`.
fn audit_receipt_response_before_write(
    pii_guard: &PiiGuard,
    receipt: &SignedReceipt,
) -> (Vec<String>, Vec<String>) {
    if pii_guard.mode() == PiiMode::Off {
        return (Vec::new(), Vec::new());
    }
    let mut all_warnings: Vec<String> = Vec::new();
    let resp_bytes = if receipt.payload.response_body_zstd_b64.is_empty() {
        Vec::new()
    } else {
        match base64_decode(&receipt.payload.response_body_zstd_b64) {
            Ok(zstd_bytes) => {
                match zstd_decode_bounded(&zstd_bytes, MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES) {
                    Ok(decoded) => decoded,
                    Err(_) => {
                        all_warnings.push("response_body_decode_error".to_string());
                        Vec::new()
                    }
                }
            }
            Err(_) => {
                all_warnings.push("response_body_decode_error".to_string());
                Vec::new()
            }
        }
    };
    for tag in pii_guard
        .audit_response_for_receipt(&resp_bytes, &receipt.payload.response_headers_redacted)
    {
        if !all_warnings.contains(&tag) {
            all_warnings.push(tag);
        }
    }
    if !receipt.payload.response_text_preview.is_empty() {
        for tag in pii_guard
            .audit_response_for_receipt(receipt.payload.response_text_preview.as_bytes(), &[])
        {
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

fn decode_receipt_bodies_for_leaf(rcpt: &SignedReceipt) -> (Vec<u8>, Vec<u8>) {
    let req_bytes = if rcpt.payload.request_body_zstd_b64.is_empty() {
        Vec::new()
    } else {
        base64_decode(&rcpt.payload.request_body_zstd_b64)
            .ok()
            .and_then(|z| zstd_decode_bounded(&z, MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES).ok())
            .unwrap_or_default()
    };
    let resp_bytes = if rcpt.payload.response_body_zstd_b64.is_empty() {
        Vec::new()
    } else {
        base64_decode(&rcpt.payload.response_body_zstd_b64)
            .ok()
            .and_then(|z| zstd_decode_bounded(&z, MAX_RESPONSE_AUDIT_DECOMPRESSED_BYTES).ok())
            .unwrap_or_default()
    };
    (req_bytes, resp_bytes)
}

#[derive(Default)]
struct SummaryFinalizeState {
    active_turns: usize,
    pending_conns: BTreeSet<u64>,
    tainted_conns: BTreeSet<u64>,
    ws_warmup_skipped_conns: BTreeSet<u64>,
}

#[derive(Clone)]
struct RelayServerContext {
    daemon: RelayDaemon,
    upstream_host: String,
    out_dir: PathBuf,
    prefix: String,
    normalized_refuse_paths: Arc<Vec<String>>,
    pii_guard: Arc<PiiGuard>,
    summary_only: bool,
    redact_summary_text: bool,
    repo_commit_sha: Option<String>,
    local_audit_turns: Arc<StdMutex<BTreeMap<u64, Vec<LocalAuditTurnEntry>>>>,
    finalize_state: Arc<StdMutex<SummaryFinalizeState>>,
    recorded_receipts: Option<Arc<StdMutex<Vec<(u64, PathBuf)>>>>,
    recorded_summaries: Option<Arc<StdMutex<Vec<(u64, PathBuf, PathBuf, PathBuf)>>>>,
    recorded_audits: Option<Arc<StdMutex<Vec<ConnectionAuditReport>>>>,
    sybil_errors: Option<Arc<StdMutex<Vec<String>>>>,
    policy_errors: Option<Arc<StdMutex<Vec<String>>>>,
    secret_leak_errors: Option<Arc<StdMutex<Vec<String>>>>,
    pii_errors: Option<Arc<StdMutex<Vec<String>>>>,
    summary_errors: Option<Arc<StdMutex<Vec<String>>>>,
    shutdown_notify: Arc<Notify>,
    shutdown_requested: Arc<AtomicBool>,
}

/// RAII guard tracking in-flight HTTP turns under `finalize_state` so concurrent `--summary-only`
/// sockets can never finalize a connection before every sibling turn finishes leaf insertion AND
/// PII/secret taint evaluation.
struct ActiveTurnGuard {
    finalize_state: Arc<StdMutex<SummaryFinalizeState>>,
    released: bool,
}

impl ActiveTurnGuard {
    fn enter(ctx: &RelayServerContext) -> Self {
        if let Ok(mut st) = ctx.finalize_state.lock() {
            st.active_turns = st.active_turns.saturating_add(1);
        }
        Self {
            finalize_state: ctx.finalize_state.clone(),
            released: false,
        }
    }

    /// Atomically decrements `active_turns` under the mutex and returns `true` iff zero turns
    /// remain in flight and at least one pending connection is queued for finalization.
    fn release(mut self) -> bool {
        self.released = true;
        if let Ok(mut st) = self.finalize_state.lock() {
            st.active_turns = st.active_turns.saturating_sub(1);
            st.active_turns == 0 && !st.pending_conns.is_empty()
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
            st.active_turns = st.active_turns.saturating_sub(1);
        }
    }
}

fn queue_conn_for_summary_finalize(ctx: &RelayServerContext, conn_id: u64) {
    if !ctx.summary_only {
        return;
    }
    if let Ok(mut st) = ctx.finalize_state.lock()
        && !st.tainted_conns.contains(&conn_id)
    {
        st.pending_conns.insert(conn_id);
    }
}

/// Marks `conn_id` as tainted (due to a response PII hard block or credential secret leak) so
/// `--summary-only` will NEVER persist `conn-NNN.summary.receipt.json` / `audit.enc` / `audit.key`
/// for that connection, discards any buffered local turns, and records a summary error.
fn taint_summary_conn(ctx: &RelayServerContext, conn_id: u64, reason: &str) {
    if !ctx.summary_only {
        return;
    }
    if let Ok(mut st) = ctx.finalize_state.lock() {
        st.tainted_conns.insert(conn_id);
        st.pending_conns.remove(&conn_id);
    }
    if let Ok(mut g) = ctx.local_audit_turns.lock() {
        g.remove(&conn_id);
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
        // Re-check `active_turns == 0` under the SAME mutex on EVERY iteration so concurrent
        // sockets entering during an `.await` can never race leaf insertion or taint marking.
        let next_conn = {
            let Ok(mut st) = ctx.finalize_state.lock() else {
                break;
            };
            if st.active_turns > 0 {
                break;
            }
            st.pending_conns.pop_first()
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
        g.push(message.to_string());
    }
}

fn record_policy_error(ctx: &RelayServerContext, message: &str) {
    if let Some(policy_list) = &ctx.policy_errors
        && let Ok(mut g) = policy_list.lock()
    {
        g.push(message.to_string());
    }
}

fn record_secret_leak_error(ctx: &RelayServerContext, message: &str) {
    if let Some(leak_list) = &ctx.secret_leak_errors
        && let Ok(mut g) = leak_list.lock()
    {
        g.push(message.to_string());
    }
}

fn record_pii_error(ctx: &RelayServerContext, message: &str) {
    if let Some(pii_list) = &ctx.pii_errors
        && let Ok(mut g) = pii_list.lock()
    {
        g.push(message.to_string());
    }
}

fn record_summary_error(ctx: &RelayServerContext, message: &str) {
    if let Some(sum_list) = &ctx.summary_errors
        && let Ok(mut g) = sum_list.lock()
    {
        g.push(message.to_string());
    }
}

fn record_local_audit_turn(ctx: &RelayServerContext, rcpt: &SignedReceipt) {
    if !ctx.summary_only || !is_primary_inference_receipt(rcpt) {
        return;
    }
    let conn_id = rcpt.payload.conn_id;
    let is_tainted = ctx
        .finalize_state
        .lock()
        .ok()
        .is_some_and(|st| st.tainted_conns.contains(&conn_id));
    if is_tainted {
        return;
    }
    let (req_bytes, resp_bytes) = decode_receipt_bodies_for_leaf(rcpt);
    // Keep Relay's local Merkle tree 1-for-1 synchronized with Verifier's SessionSummaryAccumulator:
    // ONLY the FIRST Codex WebSocket Turn-1 `generate: false` warm-up on a connection (when 0
    // primary turns have been recorded yet) is excluded from primary summary leaves.
    if rcpt.payload.request_line.starts_with("WS ") && is_codex_ws_warmup_request_bytes(&req_bytes)
    {
        let zero_recorded = ctx
            .local_audit_turns
            .lock()
            .ok()
            .is_none_or(|g| g.get(&conn_id).is_none_or(Vec::is_empty));
        if zero_recorded
            && ctx
                .finalize_state
                .lock()
                .ok()
                .is_some_and(|mut st| st.ws_warmup_skipped_conns.insert(conn_id))
        {
            return;
        }
    }
    let leaf = compute_turn_leaf_from_receipt(rcpt, &req_bytes, &resp_bytes);
    let entry = LocalAuditTurnEntry {
        leaf,
        request_body_encoding: rcpt.payload.request_body_encoding.clone(),
        request_body_zstd_b64: rcpt.payload.request_body_zstd_b64.clone(),
        response_body_zstd_b64: rcpt.payload.response_body_zstd_b64.clone(),
    };
    if let Ok(mut g) = ctx.local_audit_turns.lock() {
        let list = g.entry(conn_id).or_default();
        if !list
            .iter()
            .any(|existing| existing.leaf.turn_index == entry.leaf.turn_index)
        {
            list.push(entry);
            list.sort_by_key(|t| t.leaf.turn_index);
        }
    }
}

fn audit_summary_receipt_text_before_write(
    pii_guard: &PiiGuard,
    summary_receipt: &SignedSummaryReceipt,
) -> Vec<String> {
    if pii_guard.mode() == PiiMode::Off {
        return Vec::new();
    }
    let mut hard_blocks = Vec::new();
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
            for tag in pii_guard.audit_response_for_receipt(text.as_bytes(), &[]) {
                if is_hard_block_response_audit_tag(&tag) {
                    hard_blocks.push(format!("{field}:{tag}"));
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
    if ctx
        .finalize_state
        .lock()
        .ok()
        .is_some_and(|st| st.tainted_conns.contains(&conn_id))
    {
        if let Ok(mut g) = ctx.local_audit_turns.lock() {
            g.remove(&conn_id);
        }
        eprintln!(
            "[relay summary] REFUSING TO FINALIZE conn={conn_id}: connection was tainted by a PII or secret-leak block"
        );
        return;
    }
    // Take & sort local turns BEFORE calling the one-shot Verifier `FinalizeSummary` RPC so
    // turn bodies are immediately released from RAM and shutdown never re-calls the Verifier.
    let mut turns = match ctx
        .local_audit_turns
        .lock()
        .ok()
        .and_then(|mut g| g.remove(&conn_id))
    {
        Some(t) if !t.is_empty() => t,
        _ => return,
    };
    turns.sort_by_key(|t| t.leaf.turn_index);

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

    // Audit reassembled `initial_prompt_text` / `final_output_text` before persisting shareable summary JSON!
    let summary_pii_blocks =
        audit_summary_receipt_text_before_write(&ctx.pii_guard, &summary_receipt);
    if !summary_pii_blocks.is_empty() {
        let msg = format!(
            "conn={conn_id} summary receipt PII/secret audit refused write: {:?}",
            summary_pii_blocks
        );
        record_pii_error(ctx, &msg);
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] REFUSING TO WRITE SUMMARY RECEIPT: {msg}");
        return;
    }

    let summary_path = ctx
        .out_dir
        .join(format!("conn-{conn_id:03}.summary.receipt.json"));
    let enc_path = ctx.out_dir.join(format!("conn-{conn_id:03}.audit.enc"));
    let key_path = ctx.out_dir.join(format!("conn-{conn_id:03}.audit.key"));

    let summary_json = match serde_json::to_vec_pretty(&summary_receipt) {
        Ok(b) => b,
        Err(e) => {
            let msg = format!("conn={conn_id} serialize summary receipt failed: {e:#}");
            record_summary_error(ctx, &msg);
            eprintln!("[relay summary] {msg}");
            return;
        }
    };

    // Write encrypted local audit archive + 0o600 key FIRST so a failed archive write never
    // leaves an orphaned shareable summary receipt without its backing audit archive.
    if let Err(e) = write_encrypted_audit_files(&archive, &enc_path, &key_path) {
        let msg = format!("conn={conn_id} write encrypted audit archive failed: {e:#}");
        record_summary_error(ctx, &msg);
        eprintln!("[relay summary] {msg}");
        return;
    }
    if let Err(e) = write_private_output_file(&summary_path, &summary_json) {
        // Best-effort cleanup of newly written audit key/archive so a failed summary write
        // never leaves orphaned `.audit.enc`/`.audit.key` files on disk.
        for orphan in [&key_path, &enc_path] {
            if std::fs::symlink_metadata(orphan).is_ok_and(|m| m.file_type().is_file()) {
                let _ = std::fs::remove_file(orphan);
            }
        }
        let msg = format!("conn={conn_id} write summary receipt failed: {e:#}");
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

async fn finalize_all_pending_summaries(ctx: &RelayServerContext) {
    if !ctx.summary_only {
        return;
    }
    if let Ok(mut st) = ctx.finalize_state.lock() {
        st.pending_conns.clear();
    }
    let pending_conn_ids: Vec<u64> = ctx
        .local_audit_turns
        .lock()
        .map(|g| g.keys().copied().collect())
        .unwrap_or_default();
    for conn_id in pending_conn_ids {
        finalize_and_persist_summary_for_conn(ctx, conn_id).await;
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
/// (`!strict_body_zk`) receipt's `conn_id` has a matching passing audit report.
fn verify_required_audit_coverage(
    receipts: &[SignedReceipt],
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

    let required_conn_ids: BTreeSet<u64> = receipts
        .iter()
        .filter(|r| !r.payload.strict_body_zk)
        .map(|r| r.payload.conn_id)
        .collect();

    for conn_id in required_conn_ids {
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
                    &e.to_string(),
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

    // Pre-send own-secret check on the WS upgrade Record 0 masked header BEFORE dialing Verifier/upstream.
    let pre_upgrade_scan = scan_pre_send_request_for_own_secrets(&split, &[], &[]);
    if pre_upgrade_scan.hits > 0 {
        split.secret_bytes.zeroize();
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
            "refused to transmit request containing leaked secret header material",
        )
        .await;
        return;
    }

    let upgrade = match ctx.daemon.open_ws_session(&split).await {
        Ok(u) => u,
        Err(e) => {
            split.secret_bytes.zeroize();
            let err_msg = format!("{e:#}");
            eprintln!("[relay ws] upgrade FAILED: {err_msg}");
            if err_msg.contains("SYBIL_DUPLICATE") {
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
                            let close_msg =
                                WsMessage::Close(Some(1008), "pii_guard_blocked".to_string());
                            let _ = ctx
                                .daemon
                                .send_ws_control_frame(&mut ws_session, &close_msg)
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
                            let close_msg = WsMessage::Close(
                                Some(1008),
                                "invalid_utf8_after_pii_scrub".to_string(),
                            );
                            let _ = ctx
                                .daemon
                                .send_ws_control_frame(&mut ws_session, &close_msg)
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

                    // Pre-send own-secret scan: refuse BEFORE sending if the WS JSON message echoes
                    // any secret credential extracted from the WS upgrade headers (e.g., Bearer JWT).
                    let pre_ws_scan = scan_pre_send_request_for_own_secrets(
                        &split,
                        sanitized_str.as_bytes(),
                        &[],
                    );
                    if pre_ws_scan.hits > 0 {
                        let msg = format!(
                            "WS conn={ws_conn_id} pre-send secret leak check blocked: {} leak(s): {:?}",
                            pre_ws_scan.hits, pre_ws_scan.leaks
                        );
                        record_secret_leak_error(&ctx, &msg);
                        warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                        let close_msg =
                            WsMessage::Close(Some(1008), "secret_leak_blocked".to_string());
                        let _ = ctx
                            .daemon
                            .send_ws_control_frame(&mut ws_session, &close_msg)
                            .await;
                        send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked").await;
                        break;
                    }

                    let (turn_res, wrote_any) = {
                        let mut tracked = TrackWritten {
                            inner: &mut local_sock,
                            wrote_any: false,
                        };
                        let r = ctx
                            .daemon
                            .execute_ws_turn(&mut ws_session, &sanitized_str, &mut tracked)
                            .await;
                        (r, tracked.wrote_any())
                    };

                    match turn_res {
                        Ok(mut res) => {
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

                            let n = res.signed_receipt.payload.turn_index;
                            let pfx = ctx.out_dir.join(format!("{}-{n:03}", ctx.prefix));
                            let receipt_path =
                                PathBuf::from(format!("{}.receipt.json", pfx.display()));
                            let meta_path = PathBuf::from(format!("{}.meta.json", pfx.display()));

                            let receipt_json = match serde_json::to_vec_pretty(&res.signed_receipt)
                            {
                                Ok(b) => b,
                                Err(e) => {
                                    eprintln!(
                                        "[relay ws conn={ws_conn_id} #{n}] serialize receipt JSON failed: {e:#}"
                                    );
                                    break;
                                }
                            };

                            let mut meta = TurnMeta {
                                protocol: res.signed_receipt.payload.protocol.clone(),
                                turn_index: res.signed_receipt.payload.turn_index,
                                conn_id: res.signed_receipt.payload.conn_id,
                                host: res.signed_receipt.payload.host.clone(),
                                cipher_suite: res.signed_receipt.payload.cipher_suite.clone(),
                                key_exchange_group: res
                                    .signed_receipt
                                    .payload
                                    .key_exchange_group
                                    .clone(),
                                base_ot: res.signed_receipt.payload.base_ot.clone(),
                                signature_scheme: res
                                    .signed_receipt
                                    .payload
                                    .signature_scheme
                                    .clone(),
                                request_line: res.signed_receipt.payload.request_line.clone(),
                                response_status: res.signed_receipt.payload.response_status.clone(),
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
                                task_id: res.signed_receipt.payload.task_id.clone(),
                                account_nullifier_sha384: res
                                    .signed_receipt
                                    .payload
                                    .account_nullifier_sha384
                                    .clone(),
                                nullifier_source: res
                                    .signed_receipt
                                    .payload
                                    .nullifier_source
                                    .clone(),
                                commit_before_decrypt: res
                                    .signed_receipt
                                    .payload
                                    .commit_before_decrypt,
                                request_reasoning_effort: res
                                    .signed_receipt
                                    .payload
                                    .request_reasoning_effort
                                    .clone(),
                                response_reasoning_effort: res
                                    .signed_receipt
                                    .payload
                                    .response_reasoning_effort
                                    .clone(),
                                noldor_version: res
                                    .signed_receipt
                                    .payload
                                    .noldor_version
                                    .clone(),
                                receipt: receipt_filename_for_meta(&receipt_path),
                            };

                            // In --summary-only mode, record the Verifier-attested leaf immediately so
                            // local and Verifier Merkle roots never diverge even if a later PII/secret
                            // check aborts the socket (shareable summary JSON is still PII-audited
                            // before writing, and hard blocks still fail closed).
                            if ctx.summary_only {
                                record_local_audit_turn(&ctx, &res.signed_receipt);
                            }

                            let (resp_hard_blocks, resp_soft_warnings) =
                                audit_receipt_response_before_write(
                                    &ctx.pii_guard,
                                    &res.signed_receipt,
                                );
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
                                let msg = format!(
                                    "WS conn={ws_conn_id} turn #{n}: response PII/secret audit refused receipt write: {:?}",
                                    resp_hard_blocks
                                );
                                record_pii_error(&ctx, &msg);
                                taint_summary_conn(&ctx, ws_conn_id, &msg);
                                eprintln!(
                                    "[relay ws conn={ws_conn_id} #{n}] REFUSING TO WRITE RECEIPT: response PII/secret hits: {:?}",
                                    resp_hard_blocks
                                );
                                send_local_ws_close(&mut local_sock, 1011, "response_pii_blocked")
                                    .await;
                                break;
                            }

                            let pre_meta_json = serde_json::to_vec_pretty(&meta).unwrap_or_default();
                            // Scan against upgrade secret slices (`split.secret_slices()`).
                            let secret_scan =
                                scan_turn_for_secret_leaks(&split, &receipt_json, &pre_meta_json);

                            if secret_scan.hits > 0 {
                                let msg = format!(
                                    "WS conn={ws_conn_id} turn #{n}: {} secret leak(s) detected: {:?}",
                                    secret_scan.hits, secret_scan.leaks
                                );
                                record_secret_leak_error(&ctx, &msg);
                                taint_summary_conn(&ctx, ws_conn_id, &msg);
                                eprintln!(
                                    "[relay ws conn={ws_conn_id} #{n}] REFUSING TO WRITE RECEIPT: {} secret leak(s) detected: {:?}",
                                    secret_scan.hits, secret_scan.leaks
                                );
                                send_local_ws_close(&mut local_sock, 1011, "secret_leak_blocked")
                                    .await;
                                break;
                            }
                            meta.secret_scan = secret_scan;

                            if !ctx.summary_only {
                                let mut wrote_receipt = false;
                                if let Err(e) =
                                    write_private_output_file(&receipt_path, &receipt_json)
                                {
                                    eprintln!(
                                        "[relay ws conn={ws_conn_id} #{n}] write receipt failed: {e:#}"
                                    );
                                } else {
                                    wrote_receipt = true;
                                }
                                if let Ok(meta_json) = serde_json::to_vec_pretty(&meta)
                                    && let Err(e) =
                                        write_private_output_file(&meta_path, &meta_json)
                                {
                                    eprintln!(
                                        "[relay ws conn={ws_conn_id} #{n}] write meta failed: {e:#}"
                                    );
                                }
                                if wrote_receipt
                                    && let Some(rec_list) = &ctx.recorded_receipts
                                    && let Ok(mut g) = rec_list.lock()
                                {
                                    g.push((n, receipt_path.clone()));
                                }
                            }

                            let model_str = res
                                .signed_receipt
                                .payload
                                .response_model
                                .as_deref()
                                .or(res.signed_receipt.payload.request_model.as_deref())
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
                                response_status: meta.response_status.clone(),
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
                                if is_sybil {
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
                    if let Err(e) = ctx.pii_guard.audit_ws_control_payload(payload) {
                        let err_msg = format!("{e:#}");
                        record_pii_error(&ctx, &err_msg);
                        warn!(
                            "[relay ws conn={ws_conn_id}] {peer}: PII guard refused WS control frame: {err_msg}"
                        );
                        let close_msg =
                            WsMessage::Close(Some(1008), "pii_guard_blocked".to_string());
                        let _ = ctx
                            .daemon
                            .send_ws_control_frame(&mut ws_session, &close_msg)
                            .await;
                        send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked").await;
                        break;
                    }
                    let pre_ctrl_scan = scan_pre_send_request_for_own_secrets(&split, payload, &[]);
                    if pre_ctrl_scan.hits > 0 {
                        let msg = format!(
                            "WS conn={ws_conn_id} control frame pre-send secret leak check blocked: {} leak(s): {:?}",
                            pre_ctrl_scan.hits, pre_ctrl_scan.leaks
                        );
                        record_secret_leak_error(&ctx, &msg);
                        warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                        let close_msg =
                            WsMessage::Close(Some(1008), "secret_leak_blocked".to_string());
                        let _ = ctx
                            .daemon
                            .send_ws_control_frame(&mut ws_session, &close_msg)
                            .await;
                        send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked").await;
                        break;
                    }
                    if let Err(e) = ctx.daemon.send_ws_control_frame(&mut ws_session, &msg).await {
                        warn!(
                            "[relay ws conn={ws_conn_id}] {peer}: forward WS control frame failed: {e:#}"
                        );
                        break;
                    }
                }
                WsLoopEvent::Local(Ok(Some(msg @ WsMessage::Close(_, _)))) => {
                    let WsMessage::Close(_, ref reason) = msg else {
                        unreachable!();
                    };
                    if let Err(e) = ctx.pii_guard.audit_ws_control_payload(reason.as_bytes()) {
                        let err_msg = format!("{e:#}");
                        record_pii_error(&ctx, &err_msg);
                        warn!(
                            "[relay ws conn={ws_conn_id}] {peer}: PII guard refused WS Close reason: {err_msg}"
                        );
                        let sanitized_close =
                            WsMessage::Close(Some(1008), "pii_guard_blocked".to_string());
                        let _ = ctx
                            .daemon
                            .send_ws_control_frame(&mut ws_session, &sanitized_close)
                            .await;
                        send_local_ws_close(&mut local_sock, 1008, "pii_guard_blocked").await;
                        break;
                    }
                    let pre_close_scan =
                        scan_pre_send_request_for_own_secrets(&split, reason.as_bytes(), &[]);
                    if pre_close_scan.hits > 0 {
                        let msg = format!(
                            "WS conn={ws_conn_id} Close reason pre-send secret leak check blocked: {} leak(s): {:?}",
                            pre_close_scan.hits, pre_close_scan.leaks
                        );
                        record_secret_leak_error(&ctx, &msg);
                        warn!("[relay ws conn={ws_conn_id}] {peer}: {msg}");
                        let sanitized_close =
                            WsMessage::Close(Some(1008), "secret_leak_blocked".to_string());
                        let _ = ctx
                            .daemon
                            .send_ws_control_frame(&mut ws_session, &sanitized_close)
                            .await;
                        send_local_ws_close(&mut local_sock, 1008, "secret_leak_blocked").await;
                        break;
                    }
                    let _ = ctx.daemon.send_ws_control_frame(&mut ws_session, &msg).await;
                    let _ = local_sock.shutdown().await;
                    break;
                }
                WsLoopEvent::Local(Ok(Some(WsMessage::Text(other_text)))) => {
                    warn!(
                        "[relay ws conn={ws_conn_id}] {peer}: closing session on non-turn client WS text frame ({} B)",
                        other_text.len()
                    );
                    let close_msg =
                        WsMessage::Close(Some(1003), "unsupported_ws_message".to_string());
                    let _ = ctx
                        .daemon
                        .send_ws_control_frame(&mut ws_session, &close_msg)
                        .await;
                    send_local_ws_close(&mut local_sock, 1003, "unsupported_ws_message").await;
                    break;
                }
                WsLoopEvent::Local(Ok(Some(WsMessage::Binary(bin)))) => {
                    warn!(
                        "[relay ws conn={ws_conn_id}] {peer}: closing session on unsupported client WS binary frame ({} B)",
                        bin.len()
                    );
                    let close_msg =
                        WsMessage::Close(Some(1003), "unsupported_ws_binary".to_string());
                    let _ = ctx
                        .daemon
                        .send_ws_control_frame(&mut ws_session, &close_msg)
                        .await;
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
                            if let Err(e) = ctx
                                .daemon
                                .send_ws_control_frame(&mut ws_session, &WsMessage::Pong(p))
                                .await
                            {
                                warn!(
                                    "[relay ws conn={ws_conn_id}] {peer}: send WS Pong failed: {e:#}"
                                );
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
    match ctx.daemon.close_ws_session_and_audit(ws_session).await {
        Ok(Some(audit)) => {
            let audit_path = ctx
                .out_dir
                .join(format!("conn-{:03}.audit.json", audit.conn_id));
            if let Ok(audit_json) = serde_json::to_vec_pretty(&audit) {
                let _ = write_private_output_file(&audit_path, &audit_json);
            }
            if let Some(rec_audits) = &ctx.recorded_audits
                && let Ok(mut g) = rec_audits.lock()
            {
                g.push(audit.clone());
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
            }
        }
        Ok(None) => {
            eprintln!("[relay ws conn={ws_conn_id}] session closed cleanly (no audit report)");
            finalize_and_persist_summary_for_conn(&ctx, ws_conn_id).await;
        }
        Err(e) => {
            let err_msg = format!("{e:#}");
            eprintln!(
                "[relay ws conn={ws_conn_id}] close-time anti-body-tamper audit FAILED: {err_msg}"
            );
            if let Some(rec_audits) = &ctx.recorded_audits
                && let Ok(mut g) = rec_audits.lock()
            {
                g.push(ConnectionAuditReport {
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
}

async fn write_json_http_error(
    sock: &mut TcpStream,
    status_line: &str,
    err_type: &str,
    message: &str,
) {
    let msg = serde_json::json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message,
        }
    })
    .to_string();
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
        let (mut raw_head, body) = tokio::select! {
            _ = ctx.wait_for_shutdown() => {
                let _ = local_sock.shutdown().await;
                break;
            }
            req_res = read_local_http_request(&mut local_sock) => match req_res {
                Ok(Some(req)) => req,
                Ok(None) => break,
                Err(e) => {
                    warn!("[relay] {peer}: local HTTP read error: {e:#}");
                    break;
                }
            },
        };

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
            handle_local_ws_socket(local_sock, peer, raw_head, ctx).await;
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
                        &e.to_string(),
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

        // Pre-send own-secret body scan: refuse BEFORE sending to Verifier/upstream if Record 0
        // masked headers or the request body echoes any secret credential from this turn's headers.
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
        let pre_send_scan =
            scan_pre_send_request_for_own_secrets(&split, pre_send_decoded.as_slice(), &[]);
        drop(pre_send_decoded);
        if pre_send_scan.hits > 0 {
            split.secret_bytes.zeroize();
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
                "refused to transmit request containing leaked secret header material",
            )
            .await;
            break;
        }

        let active_turn_guard = ActiveTurnGuard::enter(&ctx);
        let (turn_res, wrote_any) = {
            let mut tracked = TrackWritten {
                inner: &mut local_sock,
                wrote_any: false,
            };
            let r = ctx.daemon.execute_turn(&split, &mut tracked).await;
            (r, tracked.wrote_any())
        };

        match turn_res {
            Ok(res) => {
                // Keep `active_turn_guard` held until BOTH leaf insertion AND PII/secret taint
                // evaluation complete so no sibling task can drain/finalize a tainted conn_id!
                let turn_conn_id = res.signed_receipt.payload.conn_id;
                if ctx.summary_only {
                    record_local_audit_turn(&ctx, &res.signed_receipt);
                }

                // Use the Verifier/Daemon-locked monotonic `turn_index` for race-free filenames!
                let n = res.signed_receipt.payload.turn_index;
                let pfx = ctx.out_dir.join(format!("{}-{n:03}", ctx.prefix));
                let receipt_path = PathBuf::from(format!("{}.receipt.json", pfx.display()));
                let meta_path = PathBuf::from(format!("{}.meta.json", pfx.display()));

                let receipt_json = match serde_json::to_vec_pretty(&res.signed_receipt) {
                    Ok(b) => b,
                    Err(e) => {
                        split.secret_bytes.zeroize();
                        eprintln!("[relay #{n}] serialize receipt JSON failed: {e:#}");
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
                    if let Ok(audit_json) = serde_json::to_vec_pretty(audit) {
                        let _ = write_private_output_file(&audit_path, &audit_json);
                    }
                    if let Some(rec_audits) = &ctx.recorded_audits
                        && let Ok(mut g) = rec_audits.lock()
                    {
                        g.push(audit.clone());
                    }
                }

                let mut meta = TurnMeta {
                    protocol: res.signed_receipt.payload.protocol.clone(),
                    turn_index: res.signed_receipt.payload.turn_index,
                    conn_id: res.signed_receipt.payload.conn_id,
                    host: res.signed_receipt.payload.host.clone(),
                    cipher_suite: res.signed_receipt.payload.cipher_suite.clone(),
                    key_exchange_group: res.signed_receipt.payload.key_exchange_group.clone(),
                    base_ot: res.signed_receipt.payload.base_ot.clone(),
                    signature_scheme: res.signed_receipt.payload.signature_scheme.clone(),
                    request_line: split.request_line.clone(),
                    response_status: res.signed_receipt.payload.response_status.clone(),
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
                    task_id: res.signed_receipt.payload.task_id.clone(),
                    account_nullifier_sha384: res
                        .signed_receipt
                        .payload
                        .account_nullifier_sha384
                        .clone(),
                    nullifier_source: res.signed_receipt.payload.nullifier_source.clone(),
                    commit_before_decrypt: res.signed_receipt.payload.commit_before_decrypt,
                    request_reasoning_effort: res
                        .signed_receipt
                        .payload
                        .request_reasoning_effort
                        .clone(),
                    response_reasoning_effort: res
                        .signed_receipt
                        .payload
                        .response_reasoning_effort
                        .clone(),
                    noldor_version: res.signed_receipt.payload.noldor_version.clone(),
                    receipt: receipt_filename_for_meta(&receipt_path),
                };

                let (resp_hard_blocks, resp_soft_warnings) =
                    audit_receipt_response_before_write(&ctx.pii_guard, &res.signed_receipt);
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
                    split.secret_bytes.zeroize();
                    let msg = format!(
                        "HTTP turn #{n}: response PII/secret audit refused receipt write: {:?}",
                        resp_hard_blocks
                    );
                    record_pii_error(&ctx, &msg);
                    taint_summary_conn(&ctx, turn_conn_id, &msg);
                    for audit in &res.prior_closed_audits {
                        if audit.anti_body_tamper_ok && audit.conn_id != turn_conn_id {
                            queue_conn_for_summary_finalize(&ctx, audit.conn_id);
                        }
                    }
                    let should_drain_summaries = active_turn_guard.release();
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
                let secret_scan = scan_turn_for_secret_leaks(&split, &receipt_json, &pre_meta_json);
                split.secret_bytes.zeroize();

                if secret_scan.hits > 0 {
                    let msg = format!(
                        "HTTP turn #{n}: {} secret leak(s) detected: {:?}",
                        secret_scan.hits, secret_scan.leaks
                    );
                    record_secret_leak_error(&ctx, &msg);
                    taint_summary_conn(&ctx, turn_conn_id, &msg);
                    for audit in &res.prior_closed_audits {
                        if audit.anti_body_tamper_ok && audit.conn_id != turn_conn_id {
                            queue_conn_for_summary_finalize(&ctx, audit.conn_id);
                        }
                    }
                    let should_drain_summaries = active_turn_guard.release();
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

                if ctx.summary_only {
                    for audit in res
                        .prior_closed_audits
                        .iter()
                        .chain(res.closed_audit.iter())
                    {
                        if audit.anti_body_tamper_ok {
                            queue_conn_for_summary_finalize(&ctx, audit.conn_id);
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
                    if let Err(e) = write_private_output_file(&receipt_path, &receipt_json) {
                        eprintln!("[relay #{n}] write receipt failed: {e:#}");
                    } else {
                        wrote_receipt = true;
                    }
                    if let Ok(meta_json) = serde_json::to_vec_pretty(&meta)
                        && let Err(e) = write_private_output_file(&meta_path, &meta_json)
                    {
                        eprintln!("[relay #{n}] write meta failed: {e:#}");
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
                    response_status: meta.response_status.clone(),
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

                if local_wants_close || !res.response_keep_alive {
                    let _ = local_sock.shutdown().await;
                    break;
                }
            }
            Err(e) => {
                let should_drain_summaries = active_turn_guard.release();
                if should_drain_summaries {
                    drain_pending_summary_finalizations(&ctx).await;
                }
                split.secret_bytes.zeroize();
                let err_msg = format!("{e:#}");
                eprintln!("[relay] turn FAILED: {err_msg}");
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
                    if is_sybil {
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
    response_status: String,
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

    let tee_pin = parse_optional_tee_pin(tee_measurement.as_deref(), tee_backend)?;
    validate_optional_repo_commit_sha(repo_commit_sha.as_deref())?;

    create_private_output_dir(&out_dir)?;

    let pinned_vk = validate_verifier_pinning(
        verifier,
        verifier_pubkey_path.as_deref(),
        allow_unpinned_verifier,
        "relay",
    )?;

    let relay_cfg = RelayConfig::production(
        verifier,
        pinned_vk,
        upstream_host.clone(),
        upstream_port,
        !prefer_aes128,
        strict_body_zk,
        !no_keep_alive,
    )
    .with_audit_out_dir(Some(out_dir.clone()))
    .with_task_id(task_id.clone())
    .with_commit_before_decrypt(commit_before_decrypt)
    .with_summary_only(summary_only)
    .with_redact_summary_text(redact_summary_text)
    .with_repo_commit_sha(repo_commit_sha.clone())
    .with_tee_pin(tee_pin);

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
    let effective_forbid_pii = if pii_mode == PiiMode::Off {
        forbid_pii
    } else {
        merge_forbid_pii(forbid_pii, collect_local_pii_hints(None))
    };
    let pii_guard = Arc::new(PiiGuard::new(pii_mode).with_forbidden_literals(effective_forbid_pii));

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
    let recorded_audits: Arc<StdMutex<Vec<ConnectionAuditReport>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let recorded_secret_leak_errors: Arc<StdMutex<Vec<String>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let recorded_pii_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_summary_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));

    let ctx = RelayServerContext {
        daemon: daemon.clone(),
        upstream_host,
        out_dir: out_dir.clone(),
        prefix,
        normalized_refuse_paths,
        pii_guard,
        summary_only: effective_summary_only,
        redact_summary_text,
        repo_commit_sha,
        local_audit_turns: Arc::new(StdMutex::new(BTreeMap::new())),
        finalize_state: Arc::new(StdMutex::new(SummaryFinalizeState::default())),
        recorded_receipts: None,
        recorded_summaries: None,
        recorded_audits: Some(recorded_audits.clone()),
        sybil_errors: None,
        policy_errors: None,
        secret_leak_errors: Some(recorded_secret_leak_errors.clone()),
        pii_errors: Some(recorded_pii_errors.clone()),
        summary_errors: Some(recorded_summary_errors.clone()),
        shutdown_notify: shutdown_notify.clone(),
        shutdown_requested: shutdown_requested.clone(),
    };

    let conn_semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_LOCAL_RELAY_CONNS));
    let mut conn_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();

    loop {
        tokio::select! {
            _ = wait_for_shutdown_signal() => {
                eprintln!("[relay] shutdown signal received; draining active connections & running close-time audits...");
                drop(listener);
                shutdown_requested.store(true, Ordering::SeqCst);
                shutdown_notify.notify_waiters();

                let mut audit_errors: Vec<String> = Vec::new();
                let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(60);
                for mut h in conn_handles.drain(..) {
                    match timeout_at(drain_deadline, &mut h).await {
                        Ok(Ok(())) => {}
                        Ok(Err(join_err)) => {
                            audit_errors.push(format!(
                                "local relay connection task panicked before close-time audit: {join_err}"
                            ));
                        }
                        Err(_) => {
                            h.abort();
                            audit_errors.push(
                                "local relay connection task timed out after 60s before completing close-time audit"
                                    .to_string(),
                            );
                        }
                    }
                }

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
                    timeout(Duration::from_secs(30), daemon.shutdown_and_audit(Some(&out_dir)))
                        .await;
                let mut all_audits = timeout(Duration::from_secs(5), daemon.recorded_audits())
                    .await
                    .unwrap_or_default();
                if let Ok(g) = recorded_audits.lock() {
                    all_audits.extend(g.iter().cloned());
                }
                match shutdown_audit_res {
                    Ok(Ok(Some(audit))) => {
                        eprintln!(
                            "[relay] close-time anti-body-tamper audit conn={} turns_audited={} records_audited={} ok={}",
                            audit.conn_id,
                            audit.turns_audited,
                            audit.body_records_audited,
                            audit.anti_body_tamper_ok
                        );
                        all_audits.push(audit);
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

                let merged_audits = merge_audit_reports(all_audits);
                for audit in &merged_audits {
                    if !audit.anti_body_tamper_ok {
                        audit_errors.push(format!(
                            "conn {} close-time anti-body-tamper audit failed: {}",
                            audit.conn_id,
                            audit.error.as_deref().unwrap_or("anti_body_tamper_ok=false")
                        ));
                    }
                }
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
                if !audit_errors.is_empty() {
                    bail!(
                        "close-time anti-body-tamper audit failed: {}",
                        audit_errors.join("; ")
                    );
                }
                if !secret_leak_errs.is_empty() {
                    bail!(
                        "SECRET_LEAK_DETECTED: secret leak scanner refused turn(s): {}",
                        secret_leak_errs.join("; ")
                    );
                }
                if !pii_errs.is_empty() {
                    bail!(
                        "PII_GUARD_BLOCKED: PII guard refused turn(s): {}",
                        pii_errs.join("; ")
                    );
                }
                if !summary_errs.is_empty() {
                    bail!(
                        "SUMMARY_RECEIPT_ERROR: failed to finalize summary receipt(s): {}",
                        summary_errs.join("; ")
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
                conn_handles.retain(|h| !h.is_finished());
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

    Ok(())
}

// ============================================================================
// Subcommand: run (isolated clean workspace + PII guard + relay + verification)
// ============================================================================

#[derive(Serialize)]
struct RunSummaryOutput {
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
    cli_output: String,
}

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

fn has_codex_auth_json(source_profile: Option<&Path>) -> bool {
    if let Some(dir) = source_profile {
        return dir.join("auth.json").is_file();
    }
    if let Some(env_dir) = std::env::var_os("CODEX_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(env_dir).join("auth.json").is_file();
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home)
            .join(".codex")
            .join("auth.json")
            .is_file();
    }
    false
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

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    provider: RunProvider,
    prompt: String,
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
    redact_summary_text: bool,
    repo_commit_sha: Option<String>,
    allow_output_forcing: bool,
    tee_measurement: Option<String>,
    tee_backend: Option<TeeBackend>,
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

    create_private_output_dir(&out_dir)?;

    // 1. Resolve Verifier (either external `--verifier` or ephemeral in-process Verifier on 127.0.0.1:0).
    let ephemeral_verifier = verifier.is_none();
    let verifier_stop = Arc::new(Notify::new());
    let (verifier_addr, pinned_vk, saved_vk_path, ephemeral_verifier_task) = match verifier {
        Some(addr) => {
            if nullifier_db.is_some()
                || enforce_unique_task_nullifier
                || allow_shared_google_consumer_project
                || require_commit_before_decrypt
                || nullifier_epoch != "default-epoch-v1"
            {
                eprintln!(
                    "[run] NOTE: --nullifier-epoch / --nullifier-db / --enforce-unique-task-nullifier / --allow-shared-google-consumer-project / --require-commit-before-decrypt only apply to the ephemeral in-process Verifier; configure them on the external verifier daemon at {addr}"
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
            let vk_path = out_dir.join("verifier.pqpub.json");
            write_private_output_file(&vk_path, &serde_json::to_vec_pretty(&vk)?)
                .with_context(|| format!("write ephemeral verifier pubkey to {}", vk_path.display()))?;

            let enforce_unique = enforce_unique_task_nullifier || nullifier_db.is_some();
            let nullifier_registry = match &nullifier_db {
                Some(path) => Arc::new(
                    TaskNullifierRegistry::open_or_create(path).with_context(|| {
                        format!("open or create nullifier registry at {}", path.display())
                    })?,
                ),
                None => Arc::new(TaskNullifierRegistry::new_in_memory()),
            };

            let v_listener = TcpListener::bind("127.0.0.1:0")
                .await
                .context("bind ephemeral in-process verifier listener")?;
            let v_addr = v_listener.local_addr()?;
            let stop_flag = verifier_stop.clone();
            let kp_clone = kp.clone();
            let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_VERIFIER_CONNS));
            let v_epoch = nullifier_epoch.clone();
            let v_registry = nullifier_registry.clone();
            let v_model_policy = model_policy.clone();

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
                            let v_cfg = VerifierConfig::production(false)
                                .with_nullifier_epoch(v_epoch.clone())
                                .with_enforce_unique_task_nullifier(enforce_unique)
                                .with_allow_shared_google_consumer_project(
                                    allow_shared_google_consumer_project,
                                )
                                .with_nullifier_registry(v_registry.clone())
                                .with_require_commit_before_decrypt(require_commit_before_decrypt)
                                .with_model_policy(v_model_policy.clone())
                                .with_zero_retention(summary_only)
                                .with_redact_summary_text(redact_summary_text);
                            tokio::spawn(async move {
                                let _permit = permit;
                                let _ = run_verifier_connection(sock, kp_conn, v_cfg).await;
                            });
                        }
                    }
                }
            });

            eprintln!(
                "[run] started ephemeral in-process Verifier on {v_addr} | pinned pubkey={} | nullifier_epoch={nullifier_epoch} enforce_unique_task_nullifier={enforce_unique} require_commit_before_decrypt={require_commit_before_decrypt} policy=({}) db={}",
                vk_path.display(),
                format_model_policy(model_policy.as_ref()),
                nullifier_db
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "in-memory".to_string())
            );
            (v_addr, Some(vk), vk_path.display().to_string(), Some(task))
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
            let uses_chatgpt_oauth = has_codex_auth_json(source_profile.as_deref());
            let (host, base_url, refuse) = if uses_chatgpt_oauth {
                (
                    "chatgpt.com".to_string(),
                    format!("http://{relay_addr}/backend-api/codex"),
                    vec!["/backend-api/codex/models".to_string()],
                )
            } else {
                (
                    "api.openai.com".to_string(),
                    format!("http://{relay_addr}/v1"),
                    Vec::new(),
                )
            };
            let ws = CleanWorkspace::prepare_codex(source_profile.as_deref(), &base_url)
                .context("prepare isolated Codex CleanWorkspace")?;
            (host, base_url, refuse, ws)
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
    let relay_cfg = RelayConfig::production(
        verifier_addr,
        pinned_vk,
        upstream_host.clone(),
        443,
        !prefer_aes128,
        strict_body_zk,
        true,
    )
    .with_audit_out_dir(Some(out_dir.clone()))
    .with_task_id(task_id.clone())
    .with_commit_before_decrypt(commit_before_decrypt)
    .with_summary_only(summary_only)
    .with_redact_summary_text(redact_summary_text)
    .with_repo_commit_sha(repo_commit_sha.clone())
    .with_tee_pin(tee_pin);

    let daemon = RelayDaemon::connect(relay_cfg).await?;
    let effective_summary_only = summary_only || daemon.verifier_zero_retention().await;
    let verifier_vk = daemon.verifier_pubkey().await;

    // Persist verifier pubkey in out_dir if external verifier was used without a local pubkey file.
    let final_vk_path = if saved_vk_path.is_empty() {
        let p = out_dir.join("verifier.pqpub.json");
        write_private_output_file(&p, &serde_json::to_vec_pretty(&verifier_vk)?)
            .with_context(|| format!("write verifier pubkey to {}", p.display()))?;
        p.display().to_string()
    } else {
        saved_vk_path
    };

    let effective_forbid_pii = if pii_mode == PiiMode::Off {
        forbid_pii
    } else {
        merge_forbid_pii(
            forbid_pii,
            collect_local_pii_hints(source_profile.as_deref()),
        )
    };
    let pii_guard = Arc::new(PiiGuard::new(pii_mode).with_forbidden_literals(effective_forbid_pii));
    let recorded_receipts: Arc<StdMutex<Vec<(u64, PathBuf)>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_summaries: Arc<StdMutex<Vec<(u64, PathBuf, PathBuf, PathBuf)>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let recorded_audits: Arc<StdMutex<Vec<ConnectionAuditReport>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let recorded_sybil_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_policy_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_secret_leak_errors: Arc<StdMutex<Vec<String>>> =
        Arc::new(StdMutex::new(Vec::new()));
    let recorded_pii_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let recorded_summary_errors: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let relay_shutdown_notify = Arc::new(Notify::new());
    let relay_shutdown_requested = Arc::new(AtomicBool::new(false));

    let relay_ctx = RelayServerContext {
        daemon: daemon.clone(),
        upstream_host: upstream_host.clone(),
        out_dir: out_dir.clone(),
        prefix: "wire".to_string(),
        normalized_refuse_paths: Arc::new(
            refuse_paths.iter().map(|p| normalize_url_path(p)).collect(),
        ),
        pii_guard,
        summary_only: effective_summary_only,
        redact_summary_text,
        repo_commit_sha,
        local_audit_turns: Arc::new(StdMutex::new(BTreeMap::new())),
        finalize_state: Arc::new(StdMutex::new(SummaryFinalizeState::default())),
        recorded_receipts: Some(recorded_receipts.clone()),
        recorded_summaries: Some(recorded_summaries.clone()),
        recorded_audits: Some(recorded_audits.clone()),
        sybil_errors: Some(recorded_sybil_errors.clone()),
        policy_errors: Some(recorded_policy_errors.clone()),
        secret_leak_errors: Some(recorded_secret_leak_errors.clone()),
        pii_errors: Some(recorded_pii_errors.clone()),
        summary_errors: Some(recorded_summary_errors.clone()),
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
                    if let Ok(mut g) = conn_tasks_clone.lock() {
                        g.retain(|task| !task.is_finished());
                        g.push(h);
                    }
                }
            }
        }
    });

    let agy_proxy = if provider == RunProvider::Agy {
        let cert_dir = workspace
            .cert_dir()
            .context("Antigravity CleanWorkspace missing cert_dir")?;
        let proxy = AgyLoopbackProxy::start_with_pii_guard_and_errors(
            &upstream_host,
            relay_addr,
            cert_dir,
            relay_ctx_for_finalize.pii_guard.clone(),
            Some(recorded_pii_errors.clone()),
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
    let (effective_model, effective_extra_args) =
        resolve_provider_model_and_extra_args(provider, model, reasoning_effort, extra_args);
    let mut cmd = match provider {
        RunProvider::Claude => build_claude_command_with_options(
            &workspace,
            &relay_base_url,
            effective_model.as_deref(),
            Some(&prompt),
            &effective_extra_args,
            allow_tools,
        ),
        RunProvider::Codex => build_codex_command_with_options(
            &workspace,
            &relay_base_url,
            effective_model.as_deref(),
            Some(&prompt),
            &effective_extra_args,
            allow_tools,
        ),
        RunProvider::Agy => {
            let proxy = agy_proxy
                .as_ref()
                .expect("agy_proxy must be initialized for RunProvider::Agy");
            build_agy_command_with_options(
                &workspace,
                &proxy.proxy_url(),
                proxy.ca_bundle_path(),
                effective_model.as_deref(),
                Some(&prompt),
                &effective_extra_args,
                allow_tools,
            )
        }
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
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

    let mut stdout_pipe = child.stdout.take();
    let mut stdout_reader = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(out) = stdout_pipe.take() {
            let mut limited = tokio::io::AsyncReadExt::take(out, MAX_CHILD_STDOUT_BYTES);
            let _ = tokio::io::AsyncReadExt::read_to_end(&mut limited, &mut buf).await;
        }
        buf
    });

    let child_status = tokio::select! {
        res = child.wait() => res.context("wait for provider CLI child process")?,
        _ = wait_for_shutdown_signal() => {
            eprintln!("[run] shutdown signal received; terminating child CLI process group...");
            #[cfg(unix)]
            if let Some(pgid) = child_pgid {
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            child.wait().await.context("wait for killed child process")?
        }
    };
    // Unconditionally terminate the child's process group after exit so no orphaned
    // grandchild can outlive the sandbox or keep holding stdout/proxy handles open.
    #[cfg(unix)]
    if let Some(pgid) = child_pgid {
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }
    }
    let cli_stdout_bytes = match timeout(Duration::from_secs(5), &mut stdout_reader).await {
        Ok(Ok(buf)) => buf,
        Ok(Err(join_err)) => {
            warn!("[run] child stdout reader task failed: {join_err}");
            Vec::new()
        }
        Err(_) => {
            warn!(
                "[run] timed out after 5s waiting for child stdout EOF (grandchild may still hold stdout open); aborting stdout reader"
            );
            stdout_reader.abort();
            Vec::new()
        }
    };
    let cli_output = String::from_utf8_lossy(&cli_stdout_bytes).to_string();
    let exit_code = child_status.code().unwrap_or(-1);

    // Shut down AGY loopback proxy cleanly before draining relay sockets and wiping workspace.
    if let Some(proxy) = agy_proxy {
        proxy.shutdown();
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
    let mut audit_errors: Vec<String> = Vec::new();
    let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    for mut h in handles {
        match timeout_at(drain_deadline, &mut h).await {
            Ok(Ok(())) => {}
            Ok(Err(join_err)) => {
                audit_errors.push(format!(
                    "local relay connection task panicked before close-time audit: {join_err}"
                ));
            }
            Err(_) => {
                h.abort();
                audit_errors.push(
                    "local relay connection task timed out after 60s before completing close-time audit"
                        .to_string(),
                );
            }
        }
    }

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
        timeout(Duration::from_secs(30), daemon.shutdown_and_audit(Some(&out_dir))).await;
    let mut raw_audits = timeout(Duration::from_secs(5), daemon.recorded_audits())
        .await
        .unwrap_or_default();
    if let Ok(g) = recorded_audits.lock() {
        raw_audits.extend(g.iter().cloned());
    }
    match shutdown_audit_res {
        Ok(Ok(Some(rep))) => raw_audits.push(rep),
        Ok(Ok(None)) => {}
        Ok(Err(e)) => audit_errors.push(format!("{e:#}")),
        Err(_) => audit_errors.push(
            "shutdown close-time anti-body-tamper audit timed out after 30s".to_string(),
        ),
    }
    let audits = merge_audit_reports(raw_audits);

    // 7. Stop ephemeral Verifier (if spawned) and wipe isolated CleanWorkspace!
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

    // 8. Offline verification of ALL generated receipts (or summary receipts in --summary-only mode),
    //    ModelPolicy, required audit coverage, and multi-turn prefix chain!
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

    let mut loaded_receipts: Vec<SignedReceipt> = Vec::with_capacity(receipt_entries.len());
    let mut verified_receipts: Vec<(PathBuf, VerifiedReceiptData)> =
        Vec::with_capacity(receipt_entries.len());
    let mut receipt_files: Vec<String> = Vec::with_capacity(receipt_entries.len());
    let mut summary_receipt_files: Vec<String> = Vec::with_capacity(summary_entries.len());
    let mut audit_archive_files: Vec<String> = Vec::with_capacity(summary_entries.len());
    let mut loaded_summaries: Vec<(PathBuf, SignedSummaryReceipt)> =
        Vec::with_capacity(summary_entries.len());
    let mut account_nullifiers: Vec<String> = Vec::new();
    let mut request_reasoning_efforts: Vec<String> = Vec::new();

    for (_, path) in &receipt_entries {
        let rcpt = load_signed_receipt(path)?;
        let verified_data = rcpt
            .verify(Some(&verifier_vk))
            .with_context(|| format!("verify generated receipt {}", path.display()))?;
        if let Some(ref nul) = rcpt.payload.account_nullifier_sha384
            && !account_nullifiers.contains(nul)
        {
            account_nullifiers.push(nul.clone());
        }
        if let Some(ref eff) = rcpt.payload.request_reasoning_effort
            && !request_reasoning_efforts.contains(eff)
        {
            request_reasoning_efforts.push(eff.clone());
        }
        loaded_receipts.push(rcpt);
        verified_receipts.push((path.clone(), verified_data));
        receipt_files.push(path.display().to_string());
    }

    for (_, sum_path, enc_path, _) in &summary_entries {
        let sum_rcpt = load_signed_summary_receipt(sum_path)?;
        sum_rcpt
            .verify(Some(&verifier_vk))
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
        summary_receipt_files.push(sum_path.display().to_string());
        audit_archive_files.push(enc_path.display().to_string());
        loaded_summaries.push((sum_path.clone(), sum_rcpt));
    }

    if let Err(coverage_errs) = verify_required_audit_coverage(&loaded_receipts, &audits) {
        audit_errors.extend(coverage_errs);
    }
    for (sum_path, sum_rcpt) in &loaded_summaries {
        if !sum_rcpt.payload.anti_body_tamper_ok {
            audit_errors.push(format!(
                "summary receipt {} reported anti_body_tamper_ok=false",
                sum_path.display()
            ));
        }
        if !audits
            .iter()
            .any(|a| a.conn_id == sum_rcpt.payload.conn_id && a.anti_body_tamper_ok)
            && !strict_body_zk
        {
            audit_errors.push(format!(
                "missing close-time anti-body-tamper audit report for summary receipt conn_id={}",
                sum_rcpt.payload.conn_id
            ));
        }
    }
    let anti_body_tamper_ok =
        audit_errors.is_empty() && audits.iter().all(|a| a.anti_body_tamper_ok);

    let policy_verified = if let Some(ref mp) = model_policy {
        let mut checked_any = false;
        if effective_summary_only {
            for (sum_path, sum_rcpt) in &loaded_summaries {
                checked_any = true;
                if let Err(e) = verify_summary_receipt_policy(sum_rcpt, mp) {
                    policy_errs.push(format!(
                        "offline summary policy check failed for {}: {e:#}",
                        sum_path.display()
                    ));
                }
            }
        } else {
            let primary_indices: Vec<usize> = loaded_receipts
                .iter()
                .enumerate()
                .filter_map(|(i, r)| is_primary_inference_receipt(r).then_some(i))
                .collect();
            let indices_to_check: Vec<usize> = if primary_indices.is_empty() {
                (0..loaded_receipts.len()).collect()
            } else {
                primary_indices
            };
            for (pos, idx) in indices_to_check.into_iter().enumerate() {
                checked_any = true;
                let rcpt = &loaded_receipts[idx];
                let (path, verified_data) = &verified_receipts[idx];
                if let Err(e) = verify_receipt_policy_with_turn(rcpt, verified_data, mp, pos == 0) {
                    policy_errs.push(format!(
                        "offline policy check failed for {}: {e:#}",
                        path.display()
                    ));
                }
            }
        }
        Some(checked_any && policy_errs.is_empty())
    } else if !policy_errs.is_empty() {
        Some(false)
    } else {
        None
    };

    let chain_report = if loaded_receipts.is_empty() {
        None
    } else {
        let primary: Vec<SignedReceipt> = loaded_receipts
            .iter()
            .filter(|r| is_primary_inference_receipt(r))
            .cloned()
            .collect();
        let to_check = if primary.is_empty() {
            loaded_receipts.as_slice()
        } else {
            primary.as_slice()
        };
        Some(verify_receipt_chain(to_check, Some(&verifier_vk))?)
    };

    let chain_ok = chain_report
        .as_ref()
        .map(|c| c.chain_verified)
        .unwrap_or(true)
        && loaded_summaries
            .iter()
            .all(|(_, s)| s.payload.chain_verified);

    let produced_any = if effective_summary_only {
        !loaded_summaries.is_empty()
    } else {
        !loaded_receipts.is_empty()
    };
    let receipts_count = if effective_summary_only {
        loaded_summaries
            .iter()
            .map(|(_, s)| s.payload.turns_count)
            .sum()
    } else {
        loaded_receipts.len()
    };

    let summary = RunSummaryOutput {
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
            && sybil_errs.is_empty()
            && policy_errs.is_empty()
            && secret_leak_errs.is_empty()
            && pii_errs.is_empty()
            && summary_errs.is_empty()
            && chain_ok
            && anti_body_tamper_ok
            && policy_verified != Some(false),
        policy_verified,
        chain: chain_report,
        audits,
        anti_body_tamper_ok,
        cli_output,
    };

    println!("{}", serde_json::to_string_pretty(&summary)?);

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
            secret_leak_errs.join("; ")
        );
    }
    if !pii_errs.is_empty() {
        bail!(
            "PII_GUARD_BLOCKED: PII guard refused request(s): {}",
            pii_errs.join("; ")
        );
    }
    if !summary_errs.is_empty() {
        bail!(
            "SUMMARY_RECEIPT_ERROR: failed to finalize summary receipt(s): {}",
            summary_errs.join("; ")
        );
    }
    if !sybil_errs.is_empty() {
        bail!(
            "SYBIL_DUPLICATE: anti-Sybil nullifier check rejected run: {}",
            sybil_errs.join("; ")
        );
    }
    if !policy_errs.is_empty() || policy_verified == Some(false) {
        bail!(
            "POLICY_REJECTED: model/reasoning policy check rejected run: {}",
            if policy_errs.is_empty() {
                "no attested receipts satisfied the active model policy".to_string()
            } else {
                policy_errs.join("; ")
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

fn load_signed_summary_receipt(path: &Path) -> Result<SignedSummaryReceipt> {
    let bytes = read_bounded_regular_file_nofollow(path, MAX_SUMMARY_RECEIPT_FILE_BYTES)
        .with_context(|| format!("read signed summary receipt from {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("parse SignedSummaryReceipt JSON from {}", path.display()))
}

fn load_revealed_turns_bundle(path: &Path) -> Result<RevealedTurnsBundle> {
    let bytes = read_bounded_regular_file_nofollow(path, MAX_REVEALED_BUNDLE_FILE_BYTES)
        .with_context(|| format!("read revealed turns bundle from {}", path.display()))?;
    serde_json::from_slice(&bytes)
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

#[allow(clippy::too_many_arguments)]
fn cmd_verify(
    receipt_path: Option<PathBuf>,
    summary_receipt_path: Option<PathBuf>,
    revealed_path: Option<PathBuf>,
    require_tier: Option<AssuranceTier>,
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
    let verify_input_paths: Vec<&Path> = receipt_path
        .as_deref()
        .into_iter()
        .chain(summary_receipt_path.as_deref())
        .chain(revealed_path.as_deref())
        .chain(verifier_pubkey_path.as_deref())
        .chain(chain_paths.iter().map(PathBuf::as_path))
        .collect();
    for (flag, maybe_out) in [
        ("--summary", summary_out.as_deref()),
        ("--request-body-out", request_body_out.as_deref()),
    ] {
        if let Some(out) = maybe_out {
            for inp in &verify_input_paths {
                if paths_refer_to_same_target(out, inp)? {
                    bail!(
                        "refusing to overwrite input file {} with {flag} {}",
                        inp.display(),
                        out.display()
                    );
                }
            }
        }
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
    let single_summary = if let Some(path) = &receipt_path {
        let rcpt = load_signed_receipt(path)?;
        let verified_data = rcpt.verify(pinned_vk.as_ref())?;
        single_verifier_pubkey = Some(rcpt.verifier_pubkey.clone());
        let policy_verified = if let Some(ref mp) = model_policy {
            verify_receipt_policy(&rcpt, &verified_data, mp)
                .with_context(|| format!("verify model policy for receipt {}", path.display()))?;
            Some(true)
        } else {
            None
        };

        if let Some(out) = &request_body_out {
            write_private_output_file(out, &verified_data.request_body)
                .with_context(|| format!("write decoded request body to {}", out.display()))?;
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

    let chain_report = if !chain_paths.is_empty() {
        let mut chain_receipts = Vec::with_capacity(chain_paths.len());
        for p in &chain_paths {
            chain_receipts.push(load_signed_receipt(p)?);
        }
        if let (Some(single_vk), Some(first_chain)) =
            (&single_verifier_pubkey, chain_receipts.first())
            && single_vk != &first_chain.verifier_pubkey
        {
            bail!(
                "verifier public key mismatch between --receipt (fingerprint {}) and --chain[0] (fingerprint {})",
                single_vk.fingerprint_sha384_hex(),
                first_chain.verifier_pubkey.fingerprint_sha384_hex()
            );
        }
        if single_verifier_pubkey.is_none()
            && let Some(first_chain) = chain_receipts.first()
        {
            single_verifier_pubkey = Some(first_chain.verifier_pubkey.clone());
        }
        if let Some(ref mp) = model_policy {
            for (idx, (p, rcpt)) in chain_paths.iter().zip(&chain_receipts).enumerate() {
                let verified = rcpt
                    .verify(pinned_vk.as_ref())
                    .with_context(|| format!("verify chain receipt {}", p.display()))?;
                verify_receipt_policy_with_turn(rcpt, &verified, mp, idx == 0).with_context(
                    || format!("verify model policy for chain receipt {}", p.display()),
                )?;
            }
        }
        Some(verify_receipt_chain(&chain_receipts, pinned_vk.as_ref())?)
    } else {
        None
    };

    let summary_receipt_report = if let Some(path) = &summary_receipt_path {
        let sum_rcpt = load_signed_summary_receipt(path)?;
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

fn cmd_reveal(
    summary_receipt_path: PathBuf,
    audit_log_path: PathBuf,
    audit_key_path: PathBuf,
    turns: Vec<u64>,
    out_path: PathBuf,
) -> Result<()> {
    if paths_refer_to_same_target(&out_path, &audit_key_path)?
        || paths_refer_to_same_target(&out_path, &audit_log_path)?
        || paths_refer_to_same_target(&out_path, &summary_receipt_path)?
    {
        bail!(
            "refusing to overwrite input file with --out {}",
            out_path.display()
        );
    }

    let summary = load_signed_summary_receipt(&summary_receipt_path)?;
    summary
        .verify(None)
        .with_context(|| format!("verify summary receipt {}", summary_receipt_path.display()))?;

    let key = read_audit_key_file(&audit_key_path)?;
    let ciphertext =
        read_bounded_regular_file_nofollow(&audit_log_path, MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES)
            .with_context(|| format!("read encrypted audit log {}", audit_log_path.display()))?;
    let archive = decrypt_audit_archive(&ciphertext, &key)?;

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
) -> Result<()> {
    let report = run_self_bench(SelfBenchConfig {
        turns,
        prefer_aes128,
        strict_body_zk,
        keep_alive,
        prewarm,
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
        "Summary: turns={} | chain_verified={} | anti_body_tamper_ok={} | peak_rss={:.1} MB",
        report.turns_completed, report.chain_verified, report.anti_body_tamper_ok, report.peak_rss_mb
    );

    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
            reused_tls_connection: false,
            task_id: None,
            account_nullifier_sha384: None,
            nullifier_source: None,
            commit_before_decrypt: false,
            request_reasoning_effort: None,
            response_reasoning_effort: None,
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
            reused_tls_connection: false,
            task_id: None,
            account_nullifier_sha384: None,
            nullifier_source: None,
            commit_before_decrypt: false,
            request_reasoning_effort: None,
            response_reasoning_effort: None,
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
        let plain_json = br#"{"messages":[{"role":"user","content":"open /Users/alice/notes.txt"}]}"#;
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
        let resp_json = br#"{"id":"msg_1","model":"claude-opus-5-5","content":[{"type":"text","text":"world"}]}"#;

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
        assert!(hard2.contains(&"forbidden_literal[0]".to_string()));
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
            Cmd::Reveal { turns, .. } => assert_eq!(turns, vec![1, 3]),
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
}
