//! Pure-Rust ephemeral local loopback HTTPS `CONNECT` shim for `noldor run --provider agy`.
//!
//! Antigravity (`agy` / Go `net/http`) routes HTTPS traffic via `HTTPS_PROXY` + `SSL_CERT_FILE`:
//! - For the configured model-inference `target_host:443` (default:
//!   `daily-cloudcode-pa.googleapis.com:443`), this shim terminates **only** the local `127.0.0.1`
//!   TLS hop using an ephemeral in-memory ECDSA P-256 CA + leaf certificate (pinning ALPN to
//!   `http/1.1`) and routes HTTP/1.1 requests on the terminated stream as follows:
//!   - **Telemetry RPCs** (`:recordTrajectoryAnalytics`, `:recordCodeAssistMetrics`): refused
//!     locally with `HTTP/1.1 404 Not Found` (zero bytes leave the machine).
//!   - **Non-inference control-plane RPCs** (`:fetchUserInfo`, `:retrieveUserQuotaSummary`,
//!     `:fetchAvailableModels`, `:fetchAdminControls`, `:listExperiments`, `:writeTrajectoryAcls`,
//!     `:countTokens`): forwarded directly over a validated `tokio-rustls` client TLS connection
//!     to `target_host:443` (using host OS system root CAs + DNS/SSRF validation), bypassing
//!     `noldor relay` and the Verifier so Mendel experiment IDs, quota reset timestamps, and
//!     account metadata never reach the Verifier or receipts.
//!   - **Inference RPCs & fail-closed default** (`:streamGenerateContent`, `:generateContent`,
//!     `:loadCodeAssist`, and any other/unknown/non-canonical path): forwarded over local TCP to
//!     `noldor relay` for full zkTLS attestation with live SSE streaming and HTTP/1.1 keep-alive.
//! - For strictly allowlisted Google OAuth/Account auth endpoints on port 443 ONLY
//!   (`oauth2.googleapis.com`, `accounts.google.com`), this shim inspects the client's initial
//!   TLS `ClientHello` SNI (`server_name` extension `0x0000`) and fails closed unless the SNI
//!   matches the `CONNECT` host (blocking Google Front End shared-Anycast IP coalescing bypasses),
//!   then resolves DNS, rejects any non-globally-routable IP (SSRF / DNS-rebinding defense), and
//!   transparently tunnels the untouched raw TLS stream directly upstream.
//! - All non-`CONNECT` methods, oversized headers (> 16 KiB), non-443 ports, IP literals, and
//!   non-allowlisted hosts are strictly rejected.

use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{self, Write as _},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::{Context as TaskContext, Poll},
    time::Duration,
};

#[cfg(unix)]
use std::ffi::{CString, OsString};
#[cfg(unix)]
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt as _;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _};

use anyhow::{Context as _, Result, bail};
use chrono::{Datelike as _, Duration as ChronoDuration, Utc};
use rcgen::{
    BasicConstraints, CertificateParams, CertifiedIssuer, DistinguishedName, DnType,
    ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose, PKCS_ECDSA_P256_SHA256, SanType,
    date_time_ymd, string::Ia5String,
};
use ring::rand::{SecureRandom as _, SystemRandom};
use tokio::{
    io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{Semaphore, watch},
    task::JoinHandle,
    time::{Instant, timeout},
};
use tokio_rustls::{
    TlsAcceptor, TlsConnector,
    rustls::{
        ClientConfig, RootCertStore, ServerConfig,
        pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, pem::PemObject as _},
    },
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use zeroize::{Zeroize as _, Zeroizing};

use crate::http::{
    HttpRequestReadError, HttpResponseStreamTracker, ParsedRequestHead, is_http_tchar,
    parse_request_head_for_read, read_http_head_into_with_timeout,
    read_parsed_request_body_with_trailer_hook, trim_ascii_ows_bytes, trim_http_ows,
};
use crate::sandbox::{PiiGuard, PiiMode};

/// Default Antigravity (`agy`) Cloud Code API upstream hostname intercepted on loopback.
pub const DEFAULT_AGY_UPSTREAM_HOST: &str = "daily-cloudcode-pa.googleapis.com";

/// Common Name (`CN`) embedded in the ephemeral loopback Root CA certificate.
const LOOPBACK_CA_COMMON_NAME: &str = "noldor-local-loopback-ca";

/// Default legacy filename used by dirfd unit tests; live proxies generate unique per-instance
/// filenames (`ca-bundle-<pid>-<rand16>.pem`) so concurrent proxies never overwrite each other.
#[cfg(test)]
const CA_BUNDLE_FILENAME: &str = "ca-bundle.pem";

/// Maximum permitted HTTP `CONNECT` request header size (16 KiB).
const MAX_CONNECT_HEADER_BYTES: usize = 16 * 1024;

/// Maximum permitted HTTP `101 Switching Protocols` response header size (64 KiB).
const MAX_WS_101_HEADER_BYTES: usize = 64 * 1024;

/// Maximum bounded number of interim `1xx` informational responses (`100`, `102`, `103`, etc.)
/// filtered and forwarded before a WebSocket `101` upgrade or final HTTP response (R8-Proxy-M4).
const MAX_WS_INTERIM_RESPONSES: usize = 16;

/// Maximum concurrent client connections served by a single loopback proxy instance.
const MAX_CONCURRENT_CONNS: usize = 128;

/// Maximum concurrent non-blocking 503 overflow rejection tasks.
const MAX_CONCURRENT_REJECTS: usize = 64;

/// Deadline for receiving the initial HTTP `CONNECT` request headers.
const CONNECT_HEADER_TIMEOUT: Duration = Duration::from_secs(15);

/// Deadline for completing the local `127.0.0.1` TLS handshake.
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);

/// Deadline for establishing the TCP connection to the local relay or passthrough upstream.
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Deadline for writing HTTP error responses (e.g., 503 overflow) so stalled clients cannot
/// block the accept loop or pin rejection tasks.
const ERROR_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Idle timeout for passthrough CONNECT tunnels so idle sockets cannot pin all 128 slots forever.
const PASSTHROUGH_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Deadline for receiving the initial TLS `ClientHello` record(s) on Route 2 passthrough tunnels.
const PASSTHROUGH_CLIENT_HELLO_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum total raw wire bytes buffered while reading the initial Route 2 TLS `ClientHello` (16 KiB).
const MAX_PASSTHROUGH_CLIENT_HELLO_BYTES: usize = 16 * 1024;

/// Maximum TLS Handshake records accepted while reassembling a Route 2 `ClientHello`.
const MAX_PASSTHROUGH_CLIENT_HELLO_RECORDS: usize = 16;

/// Per-read timeout for direct upstream non-inference control-plane RPC responses (Case B).
const DIRECT_UPSTREAM_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// Idle timeout waiting for the next HTTP/1.1 request on a Route 1 keep-alive TLS connection.
const ROUTE1_IDLE_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// Per-chunk write timeout when streaming HTTP/1.1 responses back to a Route 1 local client.
const ROUTE1_CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum number of PII rejection diagnostics retained in `ProxyState::pii_errors`.
const MAX_RECORDED_PII_ERRORS: usize = 64;

/// Saturating overflow marker written once when `MAX_RECORDED_PII_ERRORS` is exceeded.
const PII_ERRORS_OVERFLOW_MARKER: &str = "direct_control_plane_pii_errors_truncated";

/// Shared Google API origin terminated locally and strictly restricted to read-only OAuth
/// `userinfo` / `tokeninfo` GET endpoints (never blind TLS passthrough, blocking Drive/Gmail/etc.).
const INSPECTED_OAUTH_HOST: &str = "www.googleapis.com";

/// Dedicated Google OAuth2 token-exchange/revocation/cert origin terminated locally so clients
/// sending TLS 1.3 GREASE ECH (`0xfe0d`, e.g. `agy 1.6.1+`) complete token refresh cleanly while
/// `noldor` enforces strict SNI, `Host`, and OAuth2 path allowlisting before opening a fresh
/// non-ECH verified upstream `rustls` TLS connection to `oauth2.googleapis.com:443`.
const INSPECTED_OAUTH_TOKEN_HOST: &str = "oauth2.googleapis.com";

/// Maximum HTTP/1.1 request body size allowed on `POST /token` / `POST /revoke` to
/// `oauth2.googleapis.com` (16 KiB).
const MAX_OAUTH_TOKEN_REQUEST_BODY_BYTES: usize = 16 * 1024;

/// Strict allowlist of dedicated Google Account auth endpoints permitted for direct
/// port-443 TLS passthrough (subject to TLS `ClientHello` SNI == `CONNECT` host verification).
const ALLOWED_PASSTHROUGH_HOSTS: &[&str] = &["accounts.google.com"];

/// Candidate host OS system root CA bundle paths.
#[cfg(target_os = "macos")]
const SYSTEM_CA_BUNDLE_PATHS: &[&str] = &["/etc/ssl/cert.pem"];

/// Candidate host OS system root CA bundle paths.
#[cfg(not(target_os = "macos"))]
const SYSTEM_CA_BUNDLE_PATHS: &[&str] = &[
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/pki/tls/cacert.pem",
    "/etc/ssl/cert.pem",
];

/// Callback invoked with raw HTTP/1.1 head bytes (`raw_head`) and direction flag
/// (`is_response`: `false` for client request heads, `true` for upstream response heads)
/// so callers (such as `cmd_run`'s `RunCredentialTracker`) can record all observed
/// credential headers across direct control-plane, inspected OAuth, and relayed requests
/// before routing or forwarding (`[R12-SC-H4]`).
///
/// Returning `Err(_)` fails closed: the proxy records a sanitized diagnostic into `pii_errors`
/// and rejects/aborts forwarding without transmitting unrecorded traffic.
pub type CredentialHeadRecorder = Arc<dyn Fn(&[u8], bool) -> Result<()> + Send + Sync>;

/// Callback invoked with `(final_forwarded_raw_head, final_forwarded_body)` AFTER PII scrubbing
/// and hop-by-hop filtering and IMMEDIATELY BEFORE opening or writing to a direct upstream TLS
/// connection (both direct control-plane RPCs on `target_host` and inspected OAuth GET requests
/// on `www.googleapis.com`) (`[R13-SC-H3]`).
///
/// Returning `Err(_)` fails closed: the proxy records a sanitized diagnostic into `pii_errors`,
/// rejects the request with `403 Forbidden`, and NEVER dials or forwards upstream.
pub type DirectRequestValidator = Arc<dyn Fn(&[u8], &[u8]) -> Result<()> + Send + Sync>;

/// Pure-Rust ephemeral loopback HTTPS `CONNECT` shim for `noldor run --provider agy`.
///
/// Terminates only the local `127.0.0.1` TLS hop for `target_host:443` — locally refusing
/// telemetry RPCs (404), bypassing `noldor relay` for non-inference control-plane RPCs over
/// direct validated TLS, and forwarding inference RPCs (and all unknown/non-canonical paths,
/// fail-closed) to `noldor relay` — while transparently tunneling strictly allowlisted Google
/// OAuth/Account endpoints on port 443 after enforcing TLS `ClientHello` SNI == `CONNECT` host.
///
/// Dropping or calling [`AgyLoopbackProxy::shutdown`] signals shutdown to active connections and
/// aborts the accept task.
#[derive(Debug)]
pub struct AgyLoopbackProxy {
    proxy_addr: SocketAddr,
    ca_bundle_path: PathBuf,
    ca_bundle_cleanup: Option<CaBundleCleanupGuard>,
    target_host: String,
    shutdown_tx: watch::Sender<bool>,
    accept_task: Option<JoinHandle<()>>,
    active_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
    any_handler_failed: Arc<AtomicBool>,
    delivery_failed: CancellationToken,
}

impl AgyLoopbackProxy {
    /// Starts an ephemeral loopback HTTPS `CONNECT` proxy bound to `127.0.0.1:0`.
    ///
    /// - Generates an in-memory ephemeral ECDSA P-256 Root CA (`CN=noldor-local-loopback-ca`,
    ///   `BasicConstraints::Constrained(0)`, `KeyUsagePurpose::KeyCertSign`) and leaf certificate
    ///   (`SAN = DNS:<target_host>`, `ExtendedKeyUsagePurpose::ServerAuth`).
    /// - Writes `ca-bundle.pem` (`0o600`) inside `cert_dir` concatenating the host OS system root
    ///   CAs with the ephemeral loopback CA PEM. Private keys are never written to disk.
    /// - Configures `tokio_rustls::TlsAcceptor` with ALPN pinned to `["http/1.1"]`, and a
    ///   `tokio_rustls::TlsConnector` trusting ONLY the host OS system root CAs for direct
    ///   non-inference control-plane RPC forwarding.
    /// - Binds `127.0.0.1:0` and spawns the connection accept loop.
    pub async fn start(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
    ) -> Result<Self> {
        Self::start_with_pii_guard(
            target_host,
            relay_addr,
            cert_dir,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
        )
        .await
    }

    /// Starts an ephemeral loopback HTTPS `CONNECT` proxy bound to `127.0.0.1:0`, enforcing
    /// `pii_guard` on all direct control-plane RPC request heads and bodies (`:countTokens`, etc.)
    /// before forwarding upstream.
    pub async fn start_with_pii_guard(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        pii_guard: Arc<PiiGuard>,
    ) -> Result<Self> {
        Self::start_with_pii_guard_and_errors(target_host, relay_addr, cert_dir, pii_guard, None)
            .await
    }

    /// Starts an ephemeral loopback HTTPS `CONNECT` proxy bound to `127.0.0.1:0`, enforcing
    /// `pii_guard` on all direct control-plane RPC request heads and bodies and recording any
    /// fail-closed PII blocks into `pii_errors`.
    pub async fn start_with_pii_guard_and_errors(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
    ) -> Result<Self> {
        Self::start_with_pii_guard_and_credentials(
            target_host,
            relay_addr,
            cert_dir,
            pii_guard,
            pii_errors,
            None,
        )
        .await
    }

    /// Starts an ephemeral loopback HTTPS `CONNECT` proxy bound to `127.0.0.1:0`, enforcing
    /// `pii_guard` on all direct control-plane RPC request heads and bodies, recording fail-closed
    /// PII/credential diagnostics into `pii_errors`, and invoking `credential_recorder` on every
    /// inspected HTTP/1.1 request and response head before routing or forwarding (`[R12-SC-H4]`).
    pub async fn start_with_pii_guard_and_credentials(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
        credential_recorder: Option<CredentialHeadRecorder>,
    ) -> Result<Self> {
        Self::start_with_full_guards(
            target_host,
            relay_addr,
            cert_dir,
            pii_guard,
            pii_errors,
            credential_recorder,
            None,
        )
        .await
    }

    /// Starts an ephemeral loopback HTTPS `CONNECT` proxy bound to `127.0.0.1:0`, enforcing
    /// `pii_guard`, recording fail-closed diagnostics into `pii_errors`, invoking
    /// `credential_recorder` immediately on every raw HTTP/1.1 request head, response head, and
    /// chunked response trailer (`[R12-SC-H4 / R13-H1 / R13-H2]`), and invoking
    /// `direct_request_validator` on every final direct control-plane and inspected OAuth request
    /// immediately before opening/writing to the direct upstream (`[R13-SC-H3]`).
    #[allow(clippy::too_many_arguments)]
    pub async fn start_with_full_guards(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
        credential_recorder: Option<CredentialHeadRecorder>,
        direct_request_validator: Option<DirectRequestValidator>,
    ) -> Result<Self> {
        let (bundle, guard, state) = Self::prepare_state(
            target_host,
            relay_addr,
            cert_dir,
            pii_guard,
            pii_errors,
            credential_recorder,
            direct_request_validator,
        )
        .await?;
        Self::start_with_state(bundle, guard, state).await
    }

    async fn prepare_state(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
        credential_recorder: Option<CredentialHeadRecorder>,
        direct_request_validator: Option<DirectRequestValidator>,
    ) -> Result<(PathBuf, CaBundleCleanupGuard, ProxyState)> {
        let normalized_target = validate_target_host(target_host)?;
        let _ = ServerName::try_from(normalized_target.clone()).map_err(|_| {
            anyhow::anyhow!("invalid TLS ServerName for target_host '{normalized_target}'")
        })?;
        let cert_dir = cert_dir.to_owned();
        tokio::task::spawn_blocking(move || -> Result<_> {
            let pki = generate_ephemeral_pki(&normalized_target)?;
            // [R8-Proxy-L1] Install the RAII CA-bundle cleanup guard immediately after writing the
            // file so any subsequent TLS setup or listener-bind error unlinks it cleanly.
            let (ca_bundle_path, system_ca_pem, ca_bundle_guard) =
                write_ca_bundle(&cert_dir, &pki.ca_pem)?;
            let tls_acceptor = build_tls_acceptor(pki.leaf_cert_der, pki.leaf_key_der)?;
            let oauth_tls_acceptor =
                build_tls_acceptor(pki.oauth_leaf_cert_der, pki.oauth_leaf_key_der)?;
            let oauth2_token_tls_acceptor = build_tls_acceptor(
                pki.oauth2_token_leaf_cert_der,
                pki.oauth2_token_leaf_key_der,
            )?;
            let upstream_tls_connector = build_upstream_tls_connector(&system_ca_pem)?;

            let state = ProxyState {
                target_host: normalized_target,
                relay_addr,
                tls_acceptor,
                oauth_tls_acceptor,
                oauth2_token_tls_acceptor,
                upstream_tls_connector,
                pii_guard,
                pii_errors,
                credential_recorder,
                direct_request_validator,
                route1_idle_read_timeout: ROUTE1_IDLE_READ_TIMEOUT,
                relay_response_timeout: crate::sandbox::VERIFIED_RESPONSE_TIMEOUT,
                route1_client_write_timeout: ROUTE1_CLIENT_WRITE_TIMEOUT,
                conn_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS)),
                reject_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_REJECTS)),
                active_tasks: Arc::new(Mutex::new(Vec::new())),
                any_handler_failed: Arc::new(AtomicBool::new(false)),
                delivery_failed: CancellationToken::new(),
                #[cfg(test)]
                test_direct_upstream_addr: None,
                #[cfg(test)]
                test_oauth_upstream_addr: None,
                #[cfg(test)]
                test_passthrough_addr: None,
            };
            Ok((ca_bundle_path, ca_bundle_guard, state))
        })
        .await
        .context("prepare AGY loopback proxy TLS state")?
    }

    async fn start_with_state(
        ca_bundle_path: PathBuf,
        ca_bundle_cleanup: CaBundleCleanupGuard,
        state: ProxyState,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind AGY loopback proxy listener on 127.0.0.1:0")?;
        let proxy_addr = listener
            .local_addr()
            .context("read local address of AGY loopback proxy listener")?;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let active_tasks = Arc::clone(&state.active_tasks);
        let any_handler_failed = Arc::clone(&state.any_handler_failed);
        let delivery_failed = state.delivery_failed.clone();
        let target_host = state.target_host.clone();
        let state = Arc::new(state);
        let accept_task = tokio::spawn(run_accept_loop(listener, state, shutdown_rx));

        Ok(Self {
            proxy_addr,
            ca_bundle_path,
            ca_bundle_cleanup: Some(ca_bundle_cleanup),
            target_host,
            shutdown_tx,
            accept_task: Some(accept_task),
            active_tasks,
            any_handler_failed,
            delivery_failed,
        })
    }

    #[cfg(test)]
    async fn start_with_test_overrides(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        upstream_tls_connector: Option<TlsConnector>,
        test_direct_upstream_addr: Option<SocketAddr>,
        test_passthrough_addr: Option<SocketAddr>,
    ) -> Result<Self> {
        Self::start_with_test_config(
            target_host,
            relay_addr,
            cert_dir,
            upstream_tls_connector,
            test_direct_upstream_addr,
            test_passthrough_addr,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    async fn start_with_test_config(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        upstream_tls_connector: Option<TlsConnector>,
        test_direct_upstream_addr: Option<SocketAddr>,
        test_passthrough_addr: Option<SocketAddr>,
        pii_guard: Arc<PiiGuard>,
        route1_idle_read_timeout: Duration,
        route1_client_write_timeout: Duration,
    ) -> Result<Self> {
        Self::start_with_test_config_and_errors(
            target_host,
            relay_addr,
            cert_dir,
            upstream_tls_connector,
            test_direct_upstream_addr,
            test_passthrough_addr,
            pii_guard,
            None,
            route1_idle_read_timeout,
            route1_client_write_timeout,
        )
        .await
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    async fn start_with_test_config_and_errors(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        upstream_tls_connector: Option<TlsConnector>,
        test_direct_upstream_addr: Option<SocketAddr>,
        test_passthrough_addr: Option<SocketAddr>,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
        route1_idle_read_timeout: Duration,
        route1_client_write_timeout: Duration,
    ) -> Result<Self> {
        Self::start_with_test_config_errors_and_credentials(
            target_host,
            relay_addr,
            cert_dir,
            upstream_tls_connector,
            test_direct_upstream_addr,
            None,
            test_passthrough_addr,
            pii_guard,
            pii_errors,
            None,
            route1_idle_read_timeout,
            route1_client_write_timeout,
        )
        .await
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    async fn start_with_test_config_errors_and_credentials(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        upstream_tls_connector: Option<TlsConnector>,
        test_direct_upstream_addr: Option<SocketAddr>,
        test_oauth_upstream_addr: Option<SocketAddr>,
        test_passthrough_addr: Option<SocketAddr>,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
        credential_recorder: Option<CredentialHeadRecorder>,
        route1_idle_read_timeout: Duration,
        route1_client_write_timeout: Duration,
    ) -> Result<Self> {
        Self::start_with_test_full_guards(
            target_host,
            relay_addr,
            cert_dir,
            upstream_tls_connector,
            test_direct_upstream_addr,
            test_oauth_upstream_addr,
            test_passthrough_addr,
            pii_guard,
            pii_errors,
            credential_recorder,
            None,
            route1_idle_read_timeout,
            route1_client_write_timeout,
        )
        .await
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    async fn start_with_test_full_guards(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        upstream_tls_connector: Option<TlsConnector>,
        test_direct_upstream_addr: Option<SocketAddr>,
        test_oauth_upstream_addr: Option<SocketAddr>,
        test_passthrough_addr: Option<SocketAddr>,
        pii_guard: Arc<PiiGuard>,
        pii_errors: Option<Arc<Mutex<Vec<String>>>>,
        credential_recorder: Option<CredentialHeadRecorder>,
        direct_request_validator: Option<DirectRequestValidator>,
        route1_idle_read_timeout: Duration,
        route1_client_write_timeout: Duration,
    ) -> Result<Self> {
        let (bundle, guard, mut state) = Self::prepare_state(
            target_host,
            relay_addr,
            cert_dir,
            pii_guard,
            pii_errors,
            credential_recorder,
            direct_request_validator,
        )
        .await?;
        if let Some(connector) = upstream_tls_connector {
            state.upstream_tls_connector = connector;
        }
        state.test_direct_upstream_addr = test_direct_upstream_addr;
        state.test_oauth_upstream_addr = test_oauth_upstream_addr;
        state.test_passthrough_addr = test_passthrough_addr;
        state.route1_idle_read_timeout = route1_idle_read_timeout;
        state.route1_client_write_timeout = route1_client_write_timeout;
        Self::start_with_state(bundle, guard, state).await
    }

    #[cfg(test)]
    async fn start_with_test_oauth_upstream(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
        upstream_tls_connector: TlsConnector,
        test_oauth_upstream_addr: SocketAddr,
    ) -> Result<Self> {
        Self::start_with_test_config_errors_and_credentials(
            target_host,
            relay_addr,
            cert_dir,
            Some(upstream_tls_connector),
            None,
            Some(test_oauth_upstream_addr),
            None,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
            None,
            None,
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await
    }

    /// Cancelled if forwarding an attested response to the local client fails.
    /// The relay may have completed its own write into this proxy successfully.
    pub fn delivery_failure(&self) -> CancellationToken {
        self.delivery_failed.child_token()
    }

    /// Returns the local `127.0.0.1:<port>` address the proxy is listening on.
    pub fn proxy_addr(&self) -> SocketAddr {
        self.proxy_addr
    }

    /// Returns the proxy URL suitable for `HTTPS_PROXY` (`http://127.0.0.1:<port>`).
    pub fn proxy_url(&self) -> String {
        format!("http://{}", self.proxy_addr())
    }

    /// Returns the path to the generated `ca-bundle.pem` (`SSL_CERT_FILE`).
    pub fn ca_bundle_path(&self) -> &Path {
        &self.ca_bundle_path
    }

    /// Returns the normalized DNS hostname intercepted and forwarded to the local relay.
    pub fn target_host(&self) -> &str {
        &self.target_host
    }

    /// Signals graceful shutdown to active connections and aborts the accept loop.
    pub fn shutdown(mut self) {
        self.signal_shutdown();
    }

    /// Signals shutdown, awaits the accept loop and all spawned proxy connection tasks up to
    /// `drain_timeout` (aborting and awaiting any stragglers that time out), cleans up the
    /// ephemeral CA bundle, and returns `true` iff every handler drained cleanly (`[R10-SC-M1]`).
    pub async fn shutdown_and_drain(mut self, drain_timeout: Duration) -> bool {
        let deadline = Instant::now() + drain_timeout;
        let _ = self.shutdown_tx.send(true);
        let mut all_clean = true;

        if let Some(mut accept_handle) = self.accept_task.take() {
            if accept_handle.is_finished() {
                if let Err(join_err) = accept_handle.await
                    && !join_err.is_cancelled()
                {
                    all_clean = false;
                }
            } else {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    all_clean = false;
                    accept_handle.abort();
                    let _ = accept_handle.await;
                } else {
                    match timeout(remaining, &mut accept_handle).await {
                        Ok(Ok(())) => {}
                        Ok(Err(join_err)) => {
                            if !join_err.is_cancelled() {
                                all_clean = false;
                            }
                        }
                        Err(_) => {
                            all_clean = false;
                            accept_handle.abort();
                            let _ = accept_handle.await;
                        }
                    }
                }
            }
        }

        // `accept_task` has terminated, so no new connection tasks can be spawned or pushed, and
        // any failure latched while pruning finished tasks is now visible via `Acquire`.
        if self.any_handler_failed.load(Ordering::Acquire) {
            all_clean = false;
        }
        let mut pending = match self.active_tasks.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(poisoned) => {
                all_clean = false;
                std::mem::take(&mut *poisoned.into_inner())
            }
        };

        while let Some(mut handle) = pending.pop() {
            if handle.is_finished() {
                if handle.await.is_err() {
                    all_clean = false;
                }
                continue;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                all_clean = false;
                handle.abort();
                let _ = handle.await;
                for rest in pending {
                    rest.abort();
                    let _ = rest.await;
                }
                break;
            }
            match timeout(remaining, &mut handle).await {
                Ok(Ok(())) => {}
                Ok(Err(_)) => {
                    all_clean = false;
                }
                Err(_) => {
                    all_clean = false;
                    handle.abort();
                    let _ = handle.await;
                    for rest in pending {
                        rest.abort();
                        let _ = rest.await;
                    }
                    break;
                }
            }
        }

        if let Some(mut guard) = self.ca_bundle_cleanup.take() {
            guard.cleanup_now();
        }
        all_clean
    }

    fn signal_shutdown(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.accept_task.take() {
            handle.abort();
        }
        if let Some(mut guard) = self.ca_bundle_cleanup.take() {
            guard.cleanup_now();
        }
    }
}

impl Drop for AgyLoopbackProxy {
    fn drop(&mut self) {
        self.signal_shutdown();
    }
}

// ============================================================================
// Ephemeral PKI Generation, System CA Bundle Composition & TLS Acceptor Setup
// ============================================================================

struct EphemeralCertMaterial {
    ca_pem: String,
    leaf_cert_der: CertificateDer<'static>,
    leaf_key_der: PrivateKeyDer<'static>,
    oauth_leaf_cert_der: CertificateDer<'static>,
    oauth_leaf_key_der: PrivateKeyDer<'static>,
    oauth2_token_leaf_cert_der: CertificateDer<'static>,
    oauth2_token_leaf_key_der: PrivateKeyDer<'static>,
}

fn generate_ephemeral_pki(target_host: &str) -> Result<EphemeralCertMaterial> {
    let now = Utc::now();
    let not_before_dt = now - ChronoDuration::days(1);
    let ca_not_after_dt = now + ChronoDuration::days(7);
    let leaf_not_after_dt = now + ChronoDuration::days(2);

    let not_before = date_time_ymd(
        not_before_dt.year(),
        not_before_dt.month() as u8,
        not_before_dt.day() as u8,
    );
    let ca_not_after = date_time_ymd(
        ca_not_after_dt.year(),
        ca_not_after_dt.month() as u8,
        ca_not_after_dt.day() as u8,
    );
    let leaf_not_after = date_time_ymd(
        leaf_not_after_dt.year(),
        leaf_not_after_dt.month() as u8,
        leaf_not_after_dt.day() as u8,
    );

    // 1. Ephemeral ECDSA P-256 Root CA (pathLenConstraint = 0, keyCertSign).
    let ca_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256)
        .context("generate ephemeral ECDSA P-256 CA keypair")?;
    let mut ca_params = CertificateParams::default();
    ca_params.distinguished_name = DistinguishedName::new();
    ca_params
        .distinguished_name
        .push(DnType::CommonName, LOOPBACK_CA_COMMON_NAME);
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
    ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
    ca_params.not_before = not_before;
    ca_params.not_after = ca_not_after;

    let ca_issuer = CertifiedIssuer::self_signed(ca_params, ca_key)
        .context("self-sign ephemeral loopback CA certificate")?;
    let ca_pem = ca_issuer.pem();

    // 2. Separate ephemeral ECDSA P-256 leaf certs scoped strictly to `DNS:<target_host>` and
    //    `DNS:www.googleapis.com` (for the inspected OAuth-only route), signed by the same CA.
    let sign_leaf = |dns_host: &str| -> Result<(CertificateDer<'static>, PrivateKeyDer<'static>)> {
        let leaf_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256)
            .with_context(|| {
                format!("generate ephemeral ECDSA P-256 leaf keypair for '{dns_host}'")
            })?;
        let dns_san = Ia5String::try_from(dns_host.to_string())
            .with_context(|| format!("encode DNS SAN for host '{dns_host}'"))?;

        let mut leaf_params = CertificateParams::default();
        leaf_params.distinguished_name = DistinguishedName::new();
        leaf_params
            .distinguished_name
            .push(DnType::CommonName, dns_host);
        leaf_params.subject_alt_names = vec![SanType::DnsName(dns_san)];
        leaf_params.is_ca = IsCa::ExplicitNoCa;
        leaf_params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        leaf_params.use_authority_key_identifier_extension = true;
        leaf_params.not_before = not_before;
        leaf_params.not_after = leaf_not_after;

        let leaf_cert = leaf_params
            .signed_by(&leaf_key, &ca_issuer)
            .with_context(|| format!("sign ephemeral leaf cert for '{dns_host}'"))?;

        let leaf_cert_der = CertificateDer::from(leaf_cert.der().as_ref().to_vec());
        let leaf_key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key.serialize_der()));
        Ok((leaf_cert_der, leaf_key_der))
    };

    let (leaf_cert_der, leaf_key_der) = sign_leaf(target_host)?;
    let (oauth_leaf_cert_der, oauth_leaf_key_der) = sign_leaf(INSPECTED_OAUTH_HOST)?;
    let (oauth2_token_leaf_cert_der, oauth2_token_leaf_key_der) =
        sign_leaf(INSPECTED_OAUTH_TOKEN_HOST)?;

    // Drop the CA issuer (and its private key) immediately after signing the leaf certs.
    drop(ca_issuer);

    Ok(EphemeralCertMaterial {
        ca_pem,
        leaf_cert_der,
        leaf_key_der,
        oauth_leaf_cert_der,
        oauth_leaf_key_der,
        oauth2_token_leaf_cert_der,
        oauth2_token_leaf_key_der,
    })
}

fn read_system_ca_bundle(output_path: &Path) -> Result<String> {
    for candidate in SYSTEM_CA_BUNDLE_PATHS {
        let path = Path::new(candidate);
        if path.is_file() {
            let contents = fs::read_to_string(path)
                .with_context(|| format!("read host system CA bundle at {}", path.display()))?;
            if !contents.trim().is_empty() {
                return Ok(contents);
            }
        }
    }

    if let Some(env_path) = std::env::var_os("SSL_CERT_FILE") {
        let path = PathBuf::from(env_path);
        if path != output_path && path.is_file() {
            let contents = fs::read_to_string(&path).with_context(|| {
                format!(
                    "read system CA bundle from SSL_CERT_FILE at {}",
                    path.display()
                )
            })?;
            if !contents.trim().is_empty() {
                return Ok(contents);
            }
        }
    }

    bail!(
        "could not locate host OS system CA bundle (checked: {})",
        SYSTEM_CA_BUNDLE_PATHS.join(", ")
    );
}

/// Verified directory handle returned by [`ensure_cert_dir`] so subsequent CA-bundle inspection,
/// creation, atomic replacement, and shutdown cleanup stay pinned to the verified directory
/// identity (`OwnedFd` on Unix) and its verified canonical path (R6-H-L8, R7-H-M9).
#[derive(Debug)]
struct VerifiedCertDir {
    #[cfg(unix)]
    fd: OwnedFd,
    canonical_path: PathBuf,
}

/// RAII drop guard owning cleanup of a per-instance CA bundle file inside its pinned
/// [`VerifiedCertDir`]. Installed immediately upon writing the CA bundle so any startup error
/// (TLS setup, listener bind, etc.) or proxy drop/shutdown unlinks the file cleanly without
/// leaving orphaned CA bundles on disk (R8-Proxy-L1).
#[derive(Debug)]
struct CaBundleCleanupGuard {
    verified_dir: VerifiedCertDir,
    bundle_filename: String,
    active: bool,
}

impl CaBundleCleanupGuard {
    fn disarmed(verified_dir: VerifiedCertDir, bundle_filename: String) -> Self {
        Self {
            verified_dir,
            bundle_filename,
            active: false,
        }
    }

    fn arm(&mut self) {
        self.active = true;
    }

    fn cleanup_now(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        #[cfg(unix)]
        {
            if let Ok(c_name) = CString::new(self.bundle_filename.as_str()) {
                // SAFETY: `verified_dir.fd` is an open pinned directory fd and `c_name` is
                // a single NUL-terminated filename belonging solely to this proxy instance.
                unsafe {
                    let _ = libc::unlinkat(self.verified_dir.fd.as_raw_fd(), c_name.as_ptr(), 0);
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = fs::remove_file(
                self.verified_dir
                    .canonical_path
                    .join(&self.bundle_filename),
            );
        }
    }
}

impl Drop for CaBundleCleanupGuard {
    fn drop(&mut self) {
        self.cleanup_now();
    }
}

#[cfg(unix)]
fn fstatat_nofollow(dir_fd: BorrowedFd<'_>, name: &CString) -> io::Result<Option<libc::stat>> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is an open directory descriptor, `name` is NUL-terminated, and `st` is valid.
    let rc = unsafe {
        libc::fstatat(
            dir_fd.as_raw_fd(),
            name.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc == 0 {
        Ok(Some(st))
    } else {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            Ok(None)
        } else {
            Err(err)
        }
    }
}

#[cfg(unix)]
fn inspect_target_entry_in_dir(
    dir_fd: BorrowedFd<'_>,
    name: &CString,
    display_label: &str,
) -> io::Result<()> {
    if let Some(st) = fstatat_nofollow(dir_fd, name)? {
        let ftype = st.st_mode & libc::S_IFMT;
        if ftype == libc::S_IFLNK {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing to write private file through symlink {display_label}"),
            ));
        }
        if ftype != libc::S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing to overwrite non-regular file {display_label}"),
            ));
        }
    }
    Ok(())
}

/// Atomically writes a private `0o600` file strictly relative to `dir_fd` (`fstatat` + `openat` +
/// `fchmod` + `renameat` + `unlinkat` on error), never following symlinks or re-resolving parent
/// pathnames (R6-H-L8).
#[cfg(unix)]
fn write_private_file_in_dir(
    dir_fd: BorrowedFd<'_>,
    filename: &str,
    data: &[u8],
) -> io::Result<()> {
    if filename.is_empty() || filename == "." || filename == ".." || filename.contains('/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid private filename for dirfd-relative write",
        ));
    }
    let dst_name = CString::new(filename).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "private filename contains interior NUL byte",
        )
    })?;

    inspect_target_entry_in_dir(dir_fd, &dst_name, filename)?;

    let rng = SystemRandom::new();
    let pid = std::process::id();
    let mut created: Option<(fs::File, CString)> = None;
    for _attempt in 0..8 {
        let mut nonce = [0u8; 8];
        rng.fill(&mut nonce).map_err(|_| {
            io::Error::other("system CSPRNG failure generating temporary CA bundle filename")
        })?;
        let tmp_str = format!(".{filename}.tmp.{pid}.{}", hex::encode(nonce));
        let tmp_name = CString::new(tmp_str).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "invalid temp filename")
        })?;
        // SAFETY: `dir_fd` is an open directory fd, `tmp_name` is NUL-terminated, and variadic
        // `mode` is promoted to `libc::c_uint`.
        let fd = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                tmp_name.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd >= 0 {
            // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
            let file = unsafe { fs::File::from_raw_fd(fd) };
            created = Some((file, tmp_name));
            break;
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EEXIST) {
            continue;
        }
        return Err(err);
    }

    let (mut tmp_file, tmp_name) = created.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary file in verified cert_dir",
        )
    })?;

    let cleanup_tmp = |name: &CString| {
        // SAFETY: `dir_fd` is an open directory fd and `name` is NUL-terminated.
        unsafe {
            let _ = libc::unlinkat(dir_fd.as_raw_fd(), name.as_ptr(), 0);
        }
    };

    // Enforce strict 0o600 on the open fd itself (immune to umask/pathname races).
    let fchmod_rc = unsafe { libc::fchmod(tmp_file.as_raw_fd(), 0o600 as libc::mode_t) };
    if fchmod_rc != 0 {
        let err = io::Error::last_os_error();
        drop(tmp_file);
        cleanup_tmp(&tmp_name);
        return Err(err);
    }

    if let Err(err) = tmp_file.write_all(data).and_then(|()| tmp_file.flush()) {
        drop(tmp_file);
        cleanup_tmp(&tmp_name);
        return Err(err);
    }
    drop(tmp_file);

    // Re-verify destination entry immediately before atomic `renameat` relative to `dir_fd`.
    if let Err(err) = inspect_target_entry_in_dir(dir_fd, &dst_name, filename) {
        cleanup_tmp(&tmp_name);
        return Err(err);
    }

    // SAFETY: `dir_fd` is an open directory fd and both names are NUL-terminated single components.
    let rename_rc = unsafe {
        libc::renameat(
            dir_fd.as_raw_fd(),
            tmp_name.as_ptr(),
            dir_fd.as_raw_fd(),
            dst_name.as_ptr(),
        )
    };
    if rename_rc != 0 {
        let err = io::Error::last_os_error();
        cleanup_tmp(&tmp_name);
        return Err(err);
    }

    Ok(())
}

fn generate_ca_bundle_filename() -> Result<String> {
    let mut nonce = [0u8; 8];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| anyhow::anyhow!("system CSPRNG failure generating CA bundle filename"))?;
    Ok(format!(
        "ca-bundle-{}-{}.pem",
        std::process::id(),
        hex::encode(nonce)
    ))
}

fn write_ca_bundle(
    cert_dir: &Path,
    ephemeral_ca_pem: &str,
) -> Result<(PathBuf, String, CaBundleCleanupGuard)> {
    let filename = generate_ca_bundle_filename()?;
    write_ca_bundle_with_filename(cert_dir, &filename, ephemeral_ca_pem)
}

fn write_ca_bundle_with_filename(
    cert_dir: &Path,
    bundle_filename: &str,
    ephemeral_ca_pem: &str,
) -> Result<(PathBuf, String, CaBundleCleanupGuard)> {
    let verified_dir = ensure_cert_dir(cert_dir)?;
    let ca_bundle_path = verified_dir.canonical_path.join(bundle_filename);

    #[cfg(unix)]
    {
        let bundle_name = CString::new(bundle_filename)
            .map_err(|_| anyhow::anyhow!("CA bundle filename contains interior NUL byte"))?;
        if let Some(st) = fstatat_nofollow(verified_dir.fd.as_fd(), &bundle_name)
            .with_context(|| format!("inspect CA bundle path {}", ca_bundle_path.display()))?
        {
            let ftype = st.st_mode & libc::S_IFMT;
            if ftype == libc::S_IFLNK {
                bail!(
                    "refusing to write CA bundle through symlink {}",
                    ca_bundle_path.display()
                );
            }
            if ftype != libc::S_IFREG {
                bail!(
                    "CA bundle path {} exists and is not a regular file",
                    ca_bundle_path.display()
                );
            }
        }
    }

    #[cfg(not(unix))]
    {
        match fs::symlink_metadata(&ca_bundle_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!(
                    "refusing to write CA bundle through symlink {}",
                    ca_bundle_path.display()
                );
            }
            Ok(meta) if !meta.file_type().is_file() => {
                bail!(
                    "CA bundle path {} exists and is not a regular file",
                    ca_bundle_path.display()
                );
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("inspect CA bundle path {}", ca_bundle_path.display())
                });
            }
        }
    }

    let system_ca_pem = read_system_ca_bundle(&ca_bundle_path)?;

    let mut combined = String::with_capacity(system_ca_pem.len() + ephemeral_ca_pem.len() + 2);
    combined.push_str(&system_ca_pem);
    if !combined.ends_with('\n') {
        combined.push('\n');
    }
    combined.push('\n');
    combined.push_str(ephemeral_ca_pem);
    if !combined.ends_with('\n') {
        combined.push('\n');
    }

    // [R9-Proxy-L2] Construct the RAII cleanup guard BEFORE writing and arm it immediately once
    // the destination file is created (after atomic `renameat` on Unix, or immediately after
    // `create_new` on non-Unix) so any write/flush or subsequent startup failure unlinks it cleanly.
    let mut cleanup_guard =
        CaBundleCleanupGuard::disarmed(verified_dir, bundle_filename.to_string());

    #[cfg(unix)]
    {
        write_private_file_in_dir(
            cleanup_guard.verified_dir.fd.as_fd(),
            bundle_filename,
            combined.as_bytes(),
        )
        .with_context(|| {
            format!(
                "write combined CA bundle to {}",
                ca_bundle_path.display()
            )
        })?;
        cleanup_guard.arm();
    }

    #[cfg(not(unix))]
    {
        write_private_file_with_guard(
            &ca_bundle_path,
            combined.as_bytes(),
            &mut cleanup_guard,
        )
        .with_context(|| {
            format!(
                "write combined CA bundle to {}",
                ca_bundle_path.display()
            )
        })?;
    }

    Ok((ca_bundle_path, system_ca_pem, cleanup_guard))
}

#[cfg(unix)]
fn verify_trusted_ancestor_meta(anc: &Path, meta: &fs::Metadata) -> Result<()> {
    let expected_uid = unsafe { libc::geteuid() };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        bail!(
            "refusing to use cert_dir under non-directory or symlink ancestor {}",
            anc.display()
        );
    }
    if meta.uid() != 0 && meta.uid() != expected_uid {
        bail!(
            "refusing to use cert_dir under untrusted ancestor {} owned by uid {} (expected root or euid {})",
            anc.display(),
            meta.uid(),
            expected_uid
        );
    }
    let mode = meta.permissions().mode() & 0o7777;
    if (mode & 0o022) != 0 && (mode & 0o1000) == 0 {
        bail!(
            "refusing to use cert_dir under replaceable group/world-writable non-sticky ancestor {} (mode {:04o})",
            anc.display(),
            mode
        );
    }
    Ok(())
}

/// Verifies on Unix that every ancestor directory of `canonical_dir` (from parent up to `/`)
/// is a real directory owned by `root` (uid 0) or the current `euid`, and is NOT group- or
/// world-writable without the sticky bit (`S_ISVTX`), preventing unprivileged local users from
/// swapping an ancestor component of the exported `SSL_CERT_FILE` pathname (R7-H-M9).
#[cfg(unix)]
fn verify_trusted_ancestors(canonical_dir: &Path) -> Result<()> {
    for anc in canonical_dir.ancestors().skip(1) {
        let meta = fs::symlink_metadata(anc).with_context(|| {
            format!("inspect ancestor directory {} of cert_dir", anc.display())
        })?;
        verify_trusted_ancestor_meta(anc, &meta)?;
    }
    Ok(())
}

/// Verifies on Unix that `canonical_dir` itself AND every ancestor up to `/` satisfy trusted
/// ancestor invariants (called BEFORE creating any child directory inside `canonical_dir`).
#[cfg(unix)]
fn verify_trusted_dir_and_ancestors(canonical_dir: &Path) -> Result<()> {
    for anc in canonical_dir.ancestors() {
        let meta = fs::symlink_metadata(anc).with_context(|| {
            format!("inspect ancestor directory {} of cert_dir", anc.display())
        })?;
        verify_trusted_ancestor_meta(anc, &meta)?;
    }
    Ok(())
}

#[cfg(unix)]
fn verify_existing_cert_dir_unix(cert_dir: &Path, target: &Path) -> Result<VerifiedCertDir> {
    // [R6-H-L8] Open existing cert_dir with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`,
    // re-verify ownership and permissions on the opened fd via `fstat`, and retain
    // the verified `OwnedFd` for all subsequent CA-bundle operations (never calling `fchmod`).
    let dir_file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(target)
        .with_context(|| format!("open existing cert_dir {}", cert_dir.display()))?;
    let fd_meta = dir_file
        .metadata()
        .with_context(|| format!("fstat existing cert_dir {}", cert_dir.display()))?;
    verify_cert_dir_metadata(cert_dir, &fd_meta)?;
    let canonical_path = fs::canonicalize(target)
        .with_context(|| format!("canonicalize cert_dir {}", cert_dir.display()))?;
    let canon_meta = fs::symlink_metadata(&canonical_path)
        .with_context(|| format!("stat canonical cert_dir {}", canonical_path.display()))?;
    if canon_meta.dev() != fd_meta.dev() || canon_meta.ino() != fd_meta.ino() {
        bail!(
            "cert_dir {} changed identity during verification (concurrent directory swap)",
            cert_dir.display()
        );
    }
    verify_trusted_ancestors(&canonical_path)?;
    Ok(VerifiedCertDir {
        fd: OwnedFd::from(dir_file),
        canonical_path,
    })
}

/// Creates or opens a single child directory strictly relative to an already-verified parent
/// directory descriptor (`mkdirat` + `openat(O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`).
///
/// [R8-Proxy-M8] Applies `fchmod(0o700)` ONLY when `mkdirat` succeeded in creating the directory
/// during THIS call — if `mkdirat` reports `EEXIST` (a pre-existing or concurrently created
/// directory), permissions are NEVER mutated and the directory is strictly verified as-is.
#[cfg(unix)]
fn open_or_create_dir_at(
    parent_fd: BorrowedFd<'_>,
    name: &CString,
    display: &Path,
    is_leaf: bool,
) -> Result<(fs::File, bool)> {
    // SAFETY: `parent_fd` is an open verified directory fd and `name` is a single NUL-terminated
    // path component.
    let mk_rc = unsafe { libc::mkdirat(parent_fd.as_raw_fd(), name.as_ptr(), 0o700 as libc::mode_t) };
    let created_by_us = if mk_rc == 0 {
        true
    } else {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EEXIST) {
            false
        } else {
            return Err(err).with_context(|| format!("create cert_dir {}", display.display()));
        }
    };

    // SAFETY: `parent_fd` is an open verified directory fd and `name` is a single NUL-terminated
    // path component. `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` prevents symlink traversal.
    let raw_fd = unsafe {
        libc::openat(
            parent_fd.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("open cert_dir {}", display.display()));
    }
    // SAFETY: `raw_fd` was just returned by `openat` and is exclusively owned here.
    let dir_file = unsafe { fs::File::from_raw_fd(raw_fd) };
    let meta = dir_file
        .metadata()
        .with_context(|| format!("fstat cert_dir {}", display.display()))?;
    if !meta.file_type().is_dir() {
        bail!("cert_dir {} exists but is not a directory", display.display());
    }

    if created_by_us {
        let expected_uid = unsafe { libc::geteuid() };
        if meta.uid() != expected_uid {
            bail!(
                "refusing to use cert_dir {} owned by uid {} (expected euid {})",
                display.display(),
                meta.uid(),
                expected_uid
            );
        }
        // SAFETY: `dir_file` is an open directory fd created by this call under a verified
        // trusted parent and owned by `euid`.
        let rc = unsafe { libc::fchmod(dir_file.as_raw_fd(), 0o700 as libc::mode_t) };
        if rc != 0 {
            return Err(io::Error::last_os_error())
                .with_context(|| format!("fchmod 0700 cert_dir {}", display.display()));
        }
        let post_meta = dir_file
            .metadata()
            .with_context(|| format!("re-fstat created cert_dir {}", display.display()))?;
        verify_cert_dir_metadata(display, &post_meta)?;
    } else if is_leaf {
        verify_cert_dir_metadata(display, &meta)?;
    } else {
        verify_trusted_ancestor_meta(display, &meta)?;
    }

    Ok((dir_file, created_by_us))
}

fn verify_cert_dir_metadata(cert_dir: &Path, meta: &fs::Metadata) -> Result<()> {
    if meta.file_type().is_symlink() {
        bail!("refusing to use symlinked cert_dir {}", cert_dir.display());
    }
    if !meta.file_type().is_dir() {
        bail!(
            "cert_dir {} exists but is not a directory",
            cert_dir.display()
        );
    }
    #[cfg(unix)]
    {
        let expected_uid = unsafe { libc::geteuid() };
        if meta.uid() != expected_uid {
            bail!(
                "refusing to use cert_dir {} owned by uid {} (expected euid {})",
                cert_dir.display(),
                meta.uid(),
                expected_uid
            );
        }
        let mode = meta.permissions().mode() & 0o777;
        if (mode & 0o077) != 0 {
            bail!(
                "refusing to use cert_dir {} with insecure permissions {:04o} (group/world access prohibited)",
                cert_dir.display(),
                mode
            );
        }
    }
    Ok(())
}

fn ensure_cert_dir(cert_dir: &Path) -> Result<VerifiedCertDir> {
    // Strip any trailing path separator so POSIX lstat inspects the final component itself
    // rather than following a symlinked directory.
    let normalized: PathBuf = cert_dir.components().collect();
    let target = if normalized.as_os_str().is_empty() {
        cert_dir
    } else {
        normalized.as_path()
    };

    match fs::symlink_metadata(target) {
        Ok(meta) => {
            verify_cert_dir_metadata(cert_dir, &meta)?;
            #[cfg(unix)]
            {
                return verify_existing_cert_dir_unix(cert_dir, target);
            }
            #[cfg(not(unix))]
            {
                let canonical_path =
                    fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
                return Ok(VerifiedCertDir { canonical_path });
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err)
                .with_context(|| format!("inspect cert_dir {}", cert_dir.display()));
        }
    }

    #[cfg(unix)]
    {
        // [R8-Proxy-M8] Resolve the deepest existing ancestor, verify its entire trusted ancestry
        // BEFORE creating any directory, pin the verified parent descriptor, and step through each
        // missing component with `mkdirat` + `openat`, applying `fchmod(0o700)` ONLY to directories
        // created by this call.
        let abs_target = if target.is_absolute() {
            target.to_path_buf()
        } else {
            std::env::current_dir()
                .context("resolve current directory for relative cert_dir")?
                .join(target)
        };

        let mut existing_prefix = abs_target.clone();
        let mut missing_components: Vec<OsString> = Vec::new();
        loop {
            match fs::symlink_metadata(&existing_prefix) {
                Ok(_) => break,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    let Some(name) = existing_prefix.file_name() else {
                        bail!(
                            "cannot resolve existing ancestor directory for cert_dir {}",
                            cert_dir.display()
                        );
                    };
                    missing_components.push(name.to_os_string());
                    if !existing_prefix.pop() {
                        bail!(
                            "cannot resolve parent directory for cert_dir {}",
                            cert_dir.display()
                        );
                    }
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "inspect ancestor {} of cert_dir {}",
                            existing_prefix.display(),
                            cert_dir.display()
                        )
                    });
                }
            }
        }
        missing_components.reverse();

        if missing_components.is_empty() {
            return verify_existing_cert_dir_unix(cert_dir, target);
        }

        let expected_uid = unsafe { libc::geteuid() };
        let existing_meta = fs::symlink_metadata(&existing_prefix).with_context(|| {
            format!(
                "inspect existing parent {} of cert_dir {}",
                existing_prefix.display(),
                cert_dir.display()
            )
        })?;
        if existing_meta.file_type().is_symlink()
            && existing_meta.uid() != 0
            && existing_meta.uid() != expected_uid
        {
            bail!(
                "refusing to create cert_dir under untrusted symlink ancestor {} owned by uid {}",
                existing_prefix.display(),
                existing_meta.uid()
            );
        }

        let canonical_parent = fs::canonicalize(&existing_prefix).with_context(|| {
            format!(
                "canonicalize parent {} of cert_dir {}",
                existing_prefix.display(),
                cert_dir.display()
            )
        })?;
        verify_trusted_dir_and_ancestors(&canonical_parent)?;

        let mut cur_file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&canonical_parent)
            .with_context(|| {
                format!(
                    "open verified parent {} of cert_dir {}",
                    canonical_parent.display(),
                    cert_dir.display()
                )
            })?;
        let parent_fd_meta = cur_file.metadata().with_context(|| {
            format!("fstat verified parent {}", canonical_parent.display())
        })?;
        verify_trusted_ancestor_meta(&canonical_parent, &parent_fd_meta)?;
        let parent_canon_meta = fs::symlink_metadata(&canonical_parent).with_context(|| {
            format!("stat verified parent {}", canonical_parent.display())
        })?;
        if parent_canon_meta.dev() != parent_fd_meta.dev()
            || parent_canon_meta.ino() != parent_fd_meta.ino()
        {
            bail!(
                "parent {} of cert_dir {} changed identity during verification",
                canonical_parent.display(),
                cert_dir.display()
            );
        }

        let mut cur_canonical = canonical_parent;
        let total = missing_components.len();
        for (idx, comp) in missing_components.into_iter().enumerate() {
            let comp_bytes = comp.as_bytes();
            if comp_bytes.is_empty()
                || comp_bytes == b"."
                || comp_bytes == b".."
                || comp_bytes.contains(&b'/')
            {
                bail!("invalid path component in cert_dir {}", cert_dir.display());
            }
            let c_name = CString::new(comp_bytes).map_err(|_| {
                anyhow::anyhow!(
                    "cert_dir {} path component contains interior NUL byte",
                    cert_dir.display()
                )
            })?;
            cur_canonical.push(&comp);
            let is_leaf = idx + 1 == total;
            let (child_file, _) =
                open_or_create_dir_at(cur_file.as_fd(), &c_name, &cur_canonical, is_leaf)?;
            cur_file = child_file;
        }

        let leaf_meta = cur_file
            .metadata()
            .with_context(|| format!("fstat created cert_dir {}", cert_dir.display()))?;
        verify_cert_dir_metadata(cert_dir, &leaf_meta)?;
        let canon_meta = fs::symlink_metadata(&cur_canonical).with_context(|| {
            format!("stat canonical created cert_dir {}", cur_canonical.display())
        })?;
        if canon_meta.dev() != leaf_meta.dev() || canon_meta.ino() != leaf_meta.ino() {
            bail!(
                "created cert_dir {} changed identity during verification (concurrent directory swap)",
                cert_dir.display()
            );
        }
        verify_trusted_ancestors(&cur_canonical)?;
        Ok(VerifiedCertDir {
            fd: OwnedFd::from(cur_file),
            canonical_path: cur_canonical,
        })
    }

    #[cfg(not(unix))]
    {
        fs::create_dir_all(target)
            .with_context(|| format!("create cert_dir {}", cert_dir.display()))?;
        let meta = fs::symlink_metadata(target)
            .with_context(|| format!("re-inspect created cert_dir {}", cert_dir.display()))?;
        verify_cert_dir_metadata(cert_dir, &meta)?;
        let canonical_path = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
        Ok(VerifiedCertDir { canonical_path })
    }
}

/// Validates the destination path (refusing symlinks and non-regular files), creates the new
/// destination file via `create_new(true)`, arms `cleanup_guard` immediately once creation
/// succeeds, invokes `write_fn`, explicitly closes the file handle, and removes the partial file
/// on write/flush failure when no external `cleanup_guard` owns cleanup (`[R9-Proxy-L2]`).
#[cfg(any(test, not(unix)))]
fn create_new_private_file_guarded<F>(
    path: &Path,
    cleanup_guard: Option<&mut CaBundleCleanupGuard>,
    write_fn: F,
) -> io::Result<()>
where
    F: FnOnce(&mut fs::File) -> io::Result<()>,
{
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "refusing to write private file through symlink {}",
                        path.display()
                    ),
                ));
            }
            if !meta.file_type().is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to overwrite non-regular file {}", path.display()),
                ));
            }
            fs::remove_file(path)?;
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    let mut file = opts.open(path)?;
    let has_external_guard = if let Some(guard) = cleanup_guard {
        guard.arm();
        true
    } else {
        false
    };
    let res = write_fn(&mut file);
    drop(file);
    if res.is_err() && !has_external_guard {
        let _ = fs::remove_file(path);
    }
    res
}

#[cfg(not(unix))]
fn write_private_file_with_guard(
    path: &Path,
    data: &[u8],
    cleanup_guard: &mut CaBundleCleanupGuard,
) -> io::Result<()> {
    create_new_private_file_guarded(path, Some(cleanup_guard), |file| {
        file.write_all(data)?;
        file.flush()
    })
}

#[cfg(any(test, not(unix)))]
fn write_private_file(path: &Path, data: &[u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        let parent = path.parent().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "private file path has no parent directory",
            )
        })?;
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "private file path has invalid filename",
                )
            })?;
        let dir_file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(parent)?;
        write_private_file_in_dir(dir_file.as_fd(), file_name, data)
    }

    #[cfg(not(unix))]
    {
        create_new_private_file_guarded(path, None, |file| {
            file.write_all(data)?;
            file.flush()
        })
    }
}

fn build_tls_acceptor(
    leaf_cert_der: CertificateDer<'static>,
    leaf_key_der: PrivateKeyDer<'static>,
) -> Result<TlsAcceptor> {
    #[allow(deprecated)]
    let crypto_provider = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());

    let mut server_config = ServerConfig::builder_with_provider(crypto_provider)
        .with_safe_default_protocol_versions()
        .context("configure rustls protocol versions for AGY loopback proxy")?
        .with_no_client_auth()
        .with_single_cert(vec![leaf_cert_der], leaf_key_der)
        .context("configure ephemeral leaf cert for AGY loopback proxy")?;

    // Pin ALPN to HTTP/1.1 so Go clients (`agy`) speak HTTP/1.1 into `noldor relay`.
    server_config.alpn_protocols = vec![b"http/1.1".to_vec()];

    Ok(TlsAcceptor::from(Arc::new(server_config)))
}

fn build_upstream_tls_connector(system_ca_pem: &str) -> Result<TlsConnector> {
    let mut root_store = RootCertStore::empty();
    let certs: Vec<CertificateDer<'static>> =
        CertificateDer::pem_slice_iter(system_ca_pem.as_bytes())
            .filter_map(|item| item.ok())
            .collect();
    let (added, _ignored) = root_store.add_parsable_certificates(certs);
    if added == 0 {
        bail!("host OS system CA bundle contained no parsable root certificates");
    }

    #[allow(deprecated)]
    let crypto_provider = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());

    let mut client_config = ClientConfig::builder_with_provider(crypto_provider)
        .with_safe_default_protocol_versions()
        .context("configure rustls protocol versions for AGY direct upstream client")?
        .with_root_certificates(root_store)
        .with_no_client_auth();

    // Pin ALPN to HTTP/1.1 so direct control-plane upstream responses stream cleanly back to `agy`.
    client_config.alpn_protocols = vec![b"http/1.1".to_vec()];

    Ok(TlsConnector::from(Arc::new(client_config)))
}

// ============================================================================
// Accept Loop & Per-Connection CONNECT State Machine
// ============================================================================

struct ProxyState {
    target_host: String,
    relay_addr: SocketAddr,
    tls_acceptor: TlsAcceptor,
    oauth_tls_acceptor: TlsAcceptor,
    oauth2_token_tls_acceptor: TlsAcceptor,
    upstream_tls_connector: TlsConnector,
    pii_guard: Arc<PiiGuard>,
    pii_errors: Option<Arc<Mutex<Vec<String>>>>,
    credential_recorder: Option<CredentialHeadRecorder>,
    direct_request_validator: Option<DirectRequestValidator>,
    route1_idle_read_timeout: Duration,
    relay_response_timeout: Duration,
    route1_client_write_timeout: Duration,
    conn_limit: Arc<Semaphore>,
    reject_limit: Arc<Semaphore>,
    active_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
    any_handler_failed: Arc<AtomicBool>,
    delivery_failed: CancellationToken,
    #[cfg(test)]
    test_direct_upstream_addr: Option<SocketAddr>,
    #[cfg(test)]
    test_oauth_upstream_addr: Option<SocketAddr>,
    #[cfg(test)]
    test_passthrough_addr: Option<SocketAddr>,
}

fn push_bounded_pii_error(errors: &mut Vec<String>, message: &str) {
    if errors.len() < MAX_RECORDED_PII_ERRORS {
        errors.push(message.to_string());
        return;
    }
    if errors.last().map(String::as_str) != Some(PII_ERRORS_OVERFLOW_MARKER)
        && let Some(last) = errors.last_mut()
    {
        *last = PII_ERRORS_OVERFLOW_MARKER.to_string();
    }
}

fn record_pii_error(state: &ProxyState, message: &str) {
    if let Some(pii_list) = &state.pii_errors
        && let Ok(mut g) = pii_list.lock()
    {
        push_bounded_pii_error(&mut g, message);
    }
}

fn record_credential_head(state: &ProxyState, raw_head: &[u8], is_response: bool) -> Result<()> {
    if let Some(recorder) = &state.credential_recorder
        && let Err(err) = recorder(raw_head, is_response)
    {
        let direction = if is_response { "response" } else { "request" };
        record_pii_error(
            state,
            &format!("agy_proxy_credential_{direction}_record_failed"),
        );
        return Err(err);
    }
    Ok(())
}

fn validate_direct_request(
    state: &ProxyState,
    forwarded_head: &[u8],
    forwarded_body: &[u8],
    path_label: &str,
) -> Result<()> {
    if let Some(validator) = &state.direct_request_validator
        && let Err(err) = validator(forwarded_head, forwarded_body)
    {
        record_pii_error(
            state,
            &format!("direct_request_validator_blocked ({path_label})"),
        );
        return Err(err);
    }
    Ok(())
}

/// Strips any query string (`?...`) and fragment (`#...`) from an HTTP request target so logs and
/// PII rejection diagnostics record ONLY the fixed RPC path and never raw query parameters.
fn redacted_rpc_path(target: &str) -> &str {
    target.split(['?', '#']).next().unwrap_or_default()
}

/// Reaps all finished `JoinHandle`s from `active_tasks`, pushes `new_handle`, and awaits every
/// finished handle outside the mutex so task panics or unexpected cancellations are latched into
/// `any_handler_failed` instead of being silently discarded (`[R11-Proxy-M7]`).
async fn reap_finished_and_push_task(
    active_tasks: &Mutex<Vec<JoinHandle<()>>>,
    any_handler_failed: &AtomicBool,
    new_handle: JoinHandle<()>,
) {
    let finished = {
        let mut finished = Vec::new();
        let mut guard = match active_tasks.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                any_handler_failed.store(true, Ordering::Release);
                poisoned.into_inner()
            }
        };
        let mut idx = 0;
        while idx < guard.len() {
            if guard[idx].is_finished() {
                finished.push(guard.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        guard.push(new_handle);
        finished
    };

    for handle in finished {
        if let Err(join_err) = handle.await {
            warn!(error = %join_err, "AGY loopback proxy handler exited abnormally");
            any_handler_failed.store(true, Ordering::Release);
        }
    }
}

async fn run_accept_loop(
    listener: TcpListener,
    state: Arc<ProxyState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            biased;
            () = wait_for_shutdown(&mut shutdown_rx) => {
                break;
            }
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((mut stream, peer_addr)) => {
                        let permit = match state.conn_limit.clone().try_acquire_owned() {
                            Ok(permit) => permit,
                            Err(_) => {
                                warn!(%peer_addr, "AGY loopback proxy reached max concurrent connections");
                                // Never block the accept loop on a slow peer during 503 overflow.
                                if let Ok(reject_permit) = state.reject_limit.clone().try_acquire_owned() {
                                    let mut reject_shutdown = shutdown_rx.clone();
                                    let handle = tokio::spawn(async move {
                                        let _reject_permit = reject_permit;
                                        tokio::select! {
                                            biased;
                                            () = wait_for_shutdown(&mut reject_shutdown) => {}
                                            _ = timeout(
                                                ERROR_WRITE_TIMEOUT,
                                                write_error_and_close(
                                                    &mut stream,
                                                    HttpError::ServiceUnavailable,
                                                ),
                                            ) => {}
                                        }
                                    });
                                    reap_finished_and_push_task(
                                        &state.active_tasks,
                                        &state.any_handler_failed,
                                        handle,
                                    )
                                    .await;
                                }
                                continue;
                            }
                        };

                        let conn_state = Arc::clone(&state);
                        let conn_shutdown = shutdown_rx.clone();
                        let handle = tokio::spawn(async move {
                            let _permit = permit;
                            if let Err(err) = handle_client(stream, peer_addr, conn_state, conn_shutdown).await {
                                debug!(%peer_addr, error = %err, "AGY loopback proxy connection closed with error");
                            }
                        });
                        reap_finished_and_push_task(
                            &state.active_tasks,
                            &state.any_handler_failed,
                            handle,
                        )
                        .await;
                    }
                    Err(err) => {
                        warn!(error = %err, "AGY loopback proxy accept error");
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                }
            }
        }
    }
}

async fn handle_client(
    mut client_tcp: TcpStream,
    peer_addr: SocketAddr,
    state: Arc<ProxyState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    let _ = client_tcp.set_nodelay(true);

    let mut partial_connect = Zeroizing::new(Vec::with_capacity(MAX_CONNECT_HEADER_BYTES));
    let (header_bytes, mut leftover) =
        match read_connect_header_into(&mut client_tcp, &mut partial_connect, &mut shutdown_rx)
            .await
        {
            Ok(pair) => pair,
            Err(ConnectHeaderReadError::EmptyEof) => {
                return Ok(());
            }
            Err(ConnectHeaderReadError::Shutdown) => {
                if !partial_connect.is_empty() {
                    let _ = record_credential_head(&state, &partial_connect, false);
                }
                partial_connect.zeroize();
                partial_connect.clear();
                return Ok(());
            }
            Err(ConnectHeaderReadError::TooLarge) => {
                let _ = record_credential_head(&state, &[], false);
                partial_connect.zeroize();
                partial_connect.clear();
                write_error_and_close(&mut client_tcp, HttpError::HeaderFieldsTooLarge).await;
                return Ok(());
            }
            Err(ConnectHeaderReadError::Truncated) => {
                let _ = record_credential_head(&state, &partial_connect, false);
                partial_connect.zeroize();
                partial_connect.clear();
                write_error_and_close(&mut client_tcp, HttpError::BadRequest).await;
                return Ok(());
            }
            Err(ConnectHeaderReadError::Timeout) => {
                if !partial_connect.is_empty() {
                    let _ = record_credential_head(&state, &partial_connect, false);
                }
                partial_connect.zeroize();
                partial_connect.clear();
                write_error_and_close(&mut client_tcp, HttpError::RequestTimeout).await;
                return Ok(());
            }
            Err(ConnectHeaderReadError::Io(err)) => {
                if !partial_connect.is_empty() {
                    let _ = record_credential_head(&state, &partial_connect, false);
                }
                partial_connect.zeroize();
                partial_connect.clear();
                return Err(err.into());
            }
        };

    // [R14-Proxy-M2] Record outer HTTP CONNECT request head credentials (e.g.
    // `Proxy-Authorization`) BEFORE parsing `parse_connect_request` or acknowledging the tunnel;
    // fail closed (403 Forbidden) if credential recording fails.
    if record_credential_head(&state, &header_bytes, false).is_err() {
        warn!(
            %peer_addr,
            reason = "credential_head_record_failed",
            "AGY loopback proxy rejected HTTP CONNECT request: credential capture failed (fail-closed 403)"
        );
        drop(header_bytes);
        write_error_and_close(&mut client_tcp, HttpError::Forbidden).await;
        return Ok(());
    }

    let req = match parse_connect_request(&header_bytes) {
        Ok(req) => req,
        Err(http_err) => {
            drop(header_bytes);
            leftover.zeroize();
            write_error_and_close(&mut client_tcp, http_err).await;
            return Ok(());
        }
    };
    drop(header_bytes);

    // Route 1: Target model host on port 443 -> terminate ONLY local 127.0.0.1 TLS hop and
    // route HTTP/1.1 requests per RPC path:
    //   - Case A (telemetry): local 404 (zero bytes leave the machine)
    //   - Case B (non-inference control plane): direct validated upstream TLS (bypassing relay/Verifier)
    //   - Case C (inference & fail-closed default): attested forwarding to `noldor relay`
    if !req.is_ip_literal && req.port == 443 && req.host.eq_ignore_ascii_case(&state.target_host) {
        write_http_response(&mut client_tcp, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .context("write 200 Connection Established for intercepted target")?;

        let client_stream = PrefixedStream::new(leftover, client_tcp);
        let Some(tls_client) =
            accept_tls_with_shutdown(&state.tls_acceptor, client_stream, &mut shutdown_rx).await?
        else {
            return Ok(());
        };

        handle_target_tls_connection(tls_client, peer_addr, state, &mut shutdown_rx).await?;
        return Ok(());
    }

    // Route 1b [R7-H-H3]: Inspected OAuth-only route for `www.googleapis.com:443`.
    // Terminate ONLY local 127.0.0.1 TLS with the ephemeral `www.googleapis.com` leaf cert and
    // permit strictly GET `/oauth2/v{1,2,3}/userinfo` and `/oauth2/v1/tokeninfo` (returning 403
    // Forbidden for Drive, Gmail, upload, POST, and every other path on this shared origin).
    if !req.is_ip_literal && req.port == 443 && req.host.eq_ignore_ascii_case(INSPECTED_OAUTH_HOST)
    {
        write_http_response(&mut client_tcp, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .context("write 200 Connection Established for inspected OAuth host")?;

        let client_stream = PrefixedStream::new(leftover, client_tcp);
        let Some(mut tls_client) =
            accept_tls_with_shutdown(&state.oauth_tls_acceptor, client_stream, &mut shutdown_rx)
                .await?
        else {
            return Ok(());
        };
        if let Some(sni) = tls_client.get_ref().1.server_name()
            && !sni.eq_ignore_ascii_case(INSPECTED_OAUTH_HOST)
        {
            warn!(
                %peer_addr,
                host = INSPECTED_OAUTH_HOST,
                "blocked inspected OAuth TLS stream: ClientHello SNI mismatch"
            );
            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
            return Ok(());
        }

        handle_oauth_tls_connection(tls_client, peer_addr, state, &mut shutdown_rx).await?;
        return Ok(());
    }

    // Route 1c: Inspected OAuth2 token-service route for `oauth2.googleapis.com:443`.
    // Terminates local 127.0.0.1 TLS (accepting modern Go/BoringSSL GREASE ECH `0xfe0d` cleanly)
    // and enforces strict SNI, `Host`, and OAuth2 token/cert path allowlisting before opening a
    // fresh verified upstream `rustls` TLS connection strictly to `oauth2.googleapis.com:443`.
    if !req.is_ip_literal
        && req.port == 443
        && req.host.eq_ignore_ascii_case(INSPECTED_OAUTH_TOKEN_HOST)
    {
        write_http_response(&mut client_tcp, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .context("write 200 Connection Established for inspected OAuth2 token host")?;

        let client_stream = PrefixedStream::new(leftover, client_tcp);
        let Some(mut tls_client) = accept_tls_with_shutdown(
            &state.oauth2_token_tls_acceptor,
            client_stream,
            &mut shutdown_rx,
        )
        .await?
        else {
            return Ok(());
        };
        if let Some(sni) = tls_client.get_ref().1.server_name()
            && !sni.eq_ignore_ascii_case(INSPECTED_OAUTH_TOKEN_HOST)
        {
            warn!(
                %peer_addr,
                host = INSPECTED_OAUTH_TOKEN_HOST,
                "blocked inspected OAuth2 token TLS stream: ClientHello SNI mismatch"
            );
            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
            return Ok(());
        }

        handle_oauth2_token_tls_connection(tls_client, peer_addr, state, &mut shutdown_rx).await?;
        return Ok(());
    }

    // Route 2: Passthrough ONLY for port 443 + strictly allowlisted Google OAuth/Account auth
    // hosts (`oauth2.googleapis.com`, `accounts.google.com`). Before dialing upstream, inspect
    // the initial TLS ClientHello and require SNI == `req.host` (closing GFE IP-coalescing bypass).
    if !req.is_ip_literal && req.port == 443 && is_allowed_passthrough_host(&req.host) {
        write_http_response(&mut client_tcp, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .context("write 200 Connection Established for passthrough upstream")?;

        let mut client_stream = PrefixedStream::new(leftover, client_tcp);
        let peeked_client_hello = match read_and_validate_passthrough_client_hello(
            &mut client_stream,
            &req.host,
            &mut shutdown_rx,
        )
        .await
        {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Ok(()),
            Err(err) => {
                warn!(
                    %peer_addr,
                    host = %req.host,
                    port = req.port,
                    error = %err,
                    "blocked passthrough CONNECT: TLS ClientHello SNI validation failed"
                );
                let _ = timeout(ERROR_WRITE_TIMEOUT, client_stream.shutdown()).await;
                return Ok(());
            }
        };

        let mut upstream_tcp = match dial_passthrough_upstream(
            &state,
            &req.host,
            req.port,
            &mut shutdown_rx,
        )
        .await
        {
            Ok(Some(stream)) => stream,
            Ok(None) => return Ok(()),
            Err(PassthroughError::Forbidden(reason)) => {
                warn!(%peer_addr, host = %req.host, port = req.port, reason, "blocked passthrough CONNECT");
                let _ = timeout(ERROR_WRITE_TIMEOUT, client_stream.shutdown()).await;
                return Ok(());
            }
            Err(PassthroughError::BadGateway(err)) => {
                debug!(%peer_addr, host = %req.host, port = req.port, error = %err, "passthrough CONNECT upstream failed");
                let _ = timeout(ERROR_WRITE_TIMEOUT, client_stream.shutdown()).await;
                return Ok(());
            }
        };
        let _ = upstream_tcp.set_nodelay(true);

        if !write_all_with_shutdown(
            &mut upstream_tcp,
            &peeked_client_hello,
            UPSTREAM_CONNECT_TIMEOUT,
            &mut shutdown_rx,
        )
        .await?
        {
            let _ = timeout(ERROR_WRITE_TIMEOUT, client_stream.shutdown()).await;
            let _ = timeout(ERROR_WRITE_TIMEOUT, upstream_tcp.shutdown()).await;
            return Ok(());
        }

        copy_bidirectional_until_shutdown(
            &mut client_stream,
            &mut upstream_tcp,
            &mut shutdown_rx,
            Some(PASSTHROUGH_IDLE_TIMEOUT),
        )
        .await?;
        return Ok(());
    }

    // Route 3: Reject all other hosts/ports/IPs to prevent SSRF or arbitrary LAN tunneling.
    const REASON: &str = "agy_proxy intentionally blocks non-allowlisted CONNECT hosts in attested mode (use noldor relay or local allowlisted tooling if general outbound HTTPS is required)";
    warn!(%peer_addr, port = req.port, "{REASON}");
    let response = format!(
        "HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{REASON}",
        REASON.len()
    );
    write_error_response_and_close(&mut client_tcp, response.as_bytes()).await;
    Ok(())
}

async fn wait_for_shutdown(shutdown_rx: &mut watch::Receiver<bool>) {
    let _ = shutdown_rx.wait_for(|v| *v).await;
}

async fn write_http_response(stream: &mut TcpStream, bytes: &[u8]) -> io::Result<()> {
    stream.write_all(bytes).await?;
    stream.flush().await
}

async fn write_error_and_close(stream: &mut TcpStream, err: HttpError) {
    write_error_response_and_close(stream, err.response_bytes()).await;
}

async fn write_error_response_and_close(stream: &mut TcpStream, response: &[u8]) {
    let _ = timeout(ERROR_WRITE_TIMEOUT, write_http_response(stream, response)).await;
    let _ = timeout(ERROR_WRITE_TIMEOUT, stream.shutdown()).await;
    // Drain any already-buffered unread request bytes (e.g. tail of an oversized >16 KiB header)
    // so closing the socket does not emit a TCP RST that truncates the HTTP error response.
    let mut discard = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 64 * 1024 {
        match stream.try_read(&mut discard) {
            Ok(0) => break,
            Ok(n) => drained += n,
            Err(_) => break,
        }
    }
}

async fn write_tls_error_and_close<S: AsyncWrite + Unpin>(stream: &mut S, err: HttpError) {
    let _ = timeout(ERROR_WRITE_TIMEOUT, async {
        stream.write_all(err.response_bytes()).await?;
        stream.flush().await
    })
    .await;
    let _ = timeout(ERROR_WRITE_TIMEOUT, stream.shutdown()).await;
}

async fn write_all_with_shutdown<S: AsyncWrite + Unpin>(
    stream: &mut S,
    bytes: &[u8],
    write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<bool> {
    tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => Ok(false),
        res = timeout(write_timeout, async {
            stream.write_all(bytes).await?;
            stream.flush().await
        }) => {
            match res {
                Ok(Ok(())) => Ok(true),
                Ok(Err(err)) => Err(err).context("write bytes to stream"),
                Err(_) => bail!("timed out writing bytes to stream"),
            }
        }
    }
}

async fn write_request_with_shutdown<S: AsyncWrite + Unpin>(
    stream: &mut S,
    head: &[u8],
    body: &[u8],
    write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<bool> {
    tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => Ok(false),
        res = timeout(write_timeout, async {
            stream.write_all(head).await?;
            if !body.is_empty() {
                stream.write_all(body).await?;
            }
            stream.flush().await
        }) => {
            match res {
                Ok(Ok(())) => Ok(true),
                Ok(Err(err)) => Err(err).context("write HTTP/1.1 request to upstream"),
                Err(_) => bail!("timed out writing HTTP/1.1 request to upstream"),
            }
        }
    }
}

// ============================================================================
// Route 1: Target HTTP/1.1 Request Router (Telemetry 404 / Direct Control Plane / Attested Relay)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetRoute {
    /// Antigravity telemetry RPC: refuse locally with HTTP 404 (zero bytes leave the machine).
    RefuseTelemetry,
    /// Non-inference Antigravity control-plane RPC: forward directly over validated upstream TLS,
    /// bypassing `noldor relay` and the Verifier.
    DirectControlPlane,
    /// Inference RPC or any unknown/non-canonical path (fail-closed): forward to `noldor relay`.
    AttestedRelay,
}

fn is_canonical_rpc_path(path: &str) -> bool {
    path.starts_with('/')
        && path.bytes().all(|b| b.is_ascii_graphic())
        && !path.contains("//")
        && !path.contains(['\\', ';', '%'])
        && !path.split('/').any(|seg| seg == "." || seg == "..")
}

fn classify_target_request_path(target: &str) -> TargetRoute {
    let path = redacted_rpc_path(target);
    // Fail closed to `AttestedRelay` on any non-canonical, traversal, or encoded path.
    if !is_canonical_rpc_path(path) {
        return TargetRoute::AttestedRelay;
    }

    let lower = path.to_ascii_lowercase();
    match lower.as_str() {
        // Case A: Telemetry RPCs -> refuse locally with 404 (zero bytes leave the laptop).
        "/v1internal:recordtrajectoryanalytics" | "/v1internal:recordcodeassistmetrics" => {
            TargetRoute::RefuseTelemetry
        }
        // Case B: Non-inference control-plane RPCs -> direct validated upstream TLS (bypass relay/Verifier).
        "/v1internal:fetchuserinfo"
        | "/v1internal:retrieveuserquotasummary"
        | "/v1internal:fetchavailablemodels"
        | "/v1internal:fetchadmincontrols"
        | "/v1internal:listexperiments"
        | "/v1internal:writetrajectoryacls"
        | "/v1internal:counttokens" => TargetRoute::DirectControlPlane,
        // Case C: Inference RPCs (`:streamGenerateContent`, `:generateContent`, `:loadCodeAssist`)
        // and any other/unknown path -> fail closed to attested `noldor relay`.
        _ => TargetRoute::AttestedRelay,
    }
}

#[cfg(test)]
fn extract_request_method_and_target(raw_head: &[u8]) -> Option<(&str, &str)> {
    let parsed = parse_request_head_for_read(raw_head).ok()?;
    Some((parsed.method, parsed.target))
}

// Only needed on shutdown when strict parsing failed and no framing metadata is available.
fn raw_head_has_transfer_encoding(raw_head: &[u8]) -> bool {
    let Ok(head) = std::str::from_utf8(raw_head) else {
        return false;
    };
    for line in head.split("\r\n").skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((name, _)) = line.split_once(':')
            && trim_http_ows(name).eq_ignore_ascii_case("transfer-encoding")
        {
            return true;
        }
    }
    false
}

/// Routing and forwarding share the strict parser's borrowed view of the request.
struct ProxyRequestHead<'a> {
    parsed: ParsedRequestHead<'a>,
    nominated: HashSet<String>,
}

impl<'a> ProxyRequestHead<'a> {
    fn new(parsed: ParsedRequestHead<'a>) -> Self {
        let nominated = collect_connection_nominated_headers(parsed.headers.iter().copied());
        Self { parsed, nominated }
    }

    fn has_header(&self, name: &str) -> bool {
        self.parsed
            .headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case(name))
    }

    fn nominates_encoding(&self) -> bool {
        self.nominated.contains("content-encoding") && self.has_header("content-encoding")
    }

    fn host_matches(&self, target: &str) -> bool {
        // The strict parser has already rejected duplicate Host fields.
        self.parsed.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("host")
                && value
                    .strip_suffix(":443")
                    .unwrap_or(value)
                    .eq_ignore_ascii_case(target)
        })
    }

    fn forwarded(&self, body_len: usize, upgrade: bool, keep_alive: bool) -> Zeroizing<Vec<u8>> {
        build_filtered_forwarded_head(
            self.parsed.request_line,
            &self.parsed.headers,
            &self.nominated,
            body_len,
            None,
            false,
            upgrade,
            keep_alive,
        )
    }
}

struct ZeroizingHeaders(Vec<(String, String)>);

impl Deref for ZeroizingHeaders {
    type Target = Vec<(String, String)>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for ZeroizingHeaders {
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

#[cfg(test)]
fn parse_control_plane_request_head(raw_head: &[u8]) -> Result<(&str, ZeroizingHeaders)> {
    let parsed = parse_request_head_for_read(raw_head)?;
    let headers = parsed
        .headers
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    Ok((parsed.request_line, ZeroizingHeaders(headers)))
}

fn extract_content_encoding_from_headers(headers: &[(String, String)]) -> Option<String> {
    let parts: Vec<&str> = headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
        .map(|(_, v)| trim_http_ows(v))
        .filter(|v| !v.is_empty())
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

#[cfg(test)]
fn extract_content_encoding(raw_head: &[u8]) -> Option<String> {
    let head = std::str::from_utf8(raw_head).ok()?;
    let mut parts = Vec::new();
    for line in head.split("\r\n").skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((name, val)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-encoding")
        {
            let trimmed = trim_http_ows(val);
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

/// Parses all incoming `Connection:` header values (RFC 9110 §7.6.1) and returns the unique
/// lowercased nominated hop-by-hop header names in a `HashSet` for O(1) insertion and lookup.
fn collect_connection_nominated_headers<'a>(
    headers: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> HashSet<String> {
    let mut nominated = HashSet::new();
    for (name, val) in headers {
        if !name.eq_ignore_ascii_case("connection") {
            continue;
        }
        for token in val.split(',') {
            let trimmed = trim_http_ows(token);
            if !trimmed.is_empty() {
                nominated.insert(trimmed.to_ascii_lowercase());
            }
        }
    }
    nominated
}

/// Returns `true` if `name` is an RFC 9110 §7.6.1 hop-by-hop header (or locally handled `Expect`)
/// that MUST NOT cross proxy hops.
///
/// - Always strips `Connection`, `Proxy-Connection`, `Proxy-Authorization`, `Keep-Alive`, `TE`,
///   `Trailer`, `Trailers`, `Expect`, and every header token nominated by incoming `Connection:`.
/// - Preserves `Upgrade` ONLY when `preserve_ws_upgrade == true` (verified WebSocket upgrade).
/// - Never strips `Host` or `Content-Encoding` as hop-by-hop headers (requests with
///   `Connection: Host` or `Connection: Content-Encoding` on a present `Content-Encoding` are
///   rejected with 400 before routing/filtering; `Content-Encoding` is only rewritten when the
///   body/encoding actually changes).
fn is_hop_by_hop_request_header(
    name: &str,
    nominated: &HashSet<String>,
    preserve_ws_upgrade: bool,
) -> bool {
    if name.eq_ignore_ascii_case("host") || name.eq_ignore_ascii_case("content-encoding") {
        return false;
    }
    if preserve_ws_upgrade && name.eq_ignore_ascii_case("upgrade") {
        return false;
    }
    if name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("proxy-connection")
        || name.eq_ignore_ascii_case("proxy-authorization")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("te")
        || name.eq_ignore_ascii_case("trailer")
        || name.eq_ignore_ascii_case("trailers")
        || name.eq_ignore_ascii_case("expect")
        || name.eq_ignore_ascii_case("upgrade")
    {
        return true;
    }
    !nominated.is_empty() && nominated.contains(&name.to_ascii_lowercase())
}

/// Unified RFC 9110 §7.6.1 hop-by-hop header filter and outbound HTTP/1.1 request head builder
/// shared across Route 1 (`AttestedRelay`) and `DirectControlPlane` forwarding paths (R6-H-M6).
///
/// Always rebuilds the outbound head (no unfiltered raw-head bypass), consumes all incoming
/// `Connection:` options, strips hop-by-hop headers (preserving origin `Authorization` unless
/// explicitly nominated, and preserving `Upgrade` ONLY for WebSocket upgrades), and emits local
/// framing (`Content-Length`) and connection (`Connection: Upgrade` or `Connection: keep-alive`)
/// headers.
#[allow(clippy::too_many_arguments)]
fn build_filtered_forwarded_head<'a>(
    request_line: &str,
    headers: &[(&'a str, &'a str)],
    nominated: &HashSet<String>,
    body_len: usize,
    new_encoding: Option<&str>,
    rewrite_content_encoding: bool,
    preserve_ws_upgrade: bool,
    upstream_keep_alive: bool,
) -> Zeroizing<Vec<u8>> {
    let has_te = headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"));
    let had_cl = headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("content-length"));
    let cl_nominated = nominated.contains("content-length");
    let rewrite_framing = rewrite_content_encoding || has_te || cl_nominated;

    let keep_header = |name: &str| -> bool {
        if is_hop_by_hop_request_header(name, nominated, preserve_ws_upgrade) {
            return false;
        }
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return false;
        }
        if rewrite_framing && name.eq_ignore_ascii_case("content-length") {
            return false;
        }
        if rewrite_content_encoding
            && (name.eq_ignore_ascii_case("content-encoding")
                || name.eq_ignore_ascii_case("content-digest")
                || name.eq_ignore_ascii_case("repr-digest")
                || name.eq_ignore_ascii_case("digest")
                || name.eq_ignore_ascii_case("content-md5"))
        {
            // [R11-Proxy-M8 / R12-Proxy-L3] Strip stale RFC 9530 (`Content-Digest`,
            // `Repr-Digest`) and legacy RFC 3230 / RFC 1864 (`Digest`, `Content-MD5`)
            // integrity digest headers whenever PII scrubbing modifies the request body or its
            // encoding so upstream integrity validation does not reject the sanitized request,
            // while preserving them untouched when unmodified.
            return false;
        }
        true
    };

    // [R12-Proxy-L4] Compute the exact serialized outbound head byte length BEFORE allocating
    // the `Zeroizing` buffer so copying credential-bearing headers (`Authorization`, `Cookie`,
    // etc.) can never trigger a reallocating move that frees unwiped bytes.
    let mut emitted_cl = false;
    let mut exact_len = request_line.len().saturating_add(2);
    for &(name, val) in headers {
        if !keep_header(name) {
            continue;
        }
        if name.eq_ignore_ascii_case("content-length") {
            emitted_cl = true;
        }
        exact_len = exact_len
            .saturating_add(name.len())
            .saturating_add(2)
            .saturating_add(val.len())
            .saturating_add(2);
    }

    let cl_line = if (rewrite_framing
        && (had_cl || has_te || body_len > 0 || rewrite_content_encoding))
        || (!emitted_cl && body_len > 0)
    {
        let line = format!("Content-Length: {body_len}\r\n");
        exact_len = exact_len.saturating_add(line.len());
        Some(line)
    } else {
        None
    };
    let ce_line = if rewrite_content_encoding
        && let Some(enc) = new_encoding
    {
        let line = format!("Content-Encoding: {enc}\r\n");
        exact_len = exact_len.saturating_add(line.len());
        Some(line)
    } else {
        None
    };
    let conn_line: &[u8] = if preserve_ws_upgrade {
        b"Connection: Upgrade\r\n"
    } else if upstream_keep_alive {
        b"Connection: keep-alive\r\n"
    } else {
        b"Connection: close\r\n"
    };
    exact_len = exact_len.saturating_add(conn_line.len()).saturating_add(2);

    let mut rebuilt = Zeroizing::new(Vec::with_capacity(exact_len));
    rebuilt.extend_from_slice(request_line.as_bytes());
    rebuilt.extend_from_slice(b"\r\n");

    for &(name, val) in headers {
        if !keep_header(name) {
            continue;
        }
        rebuilt.extend_from_slice(name.as_bytes());
        rebuilt.extend_from_slice(b": ");
        rebuilt.extend_from_slice(val.as_bytes());
        rebuilt.extend_from_slice(b"\r\n");
    }

    if let Some(ref line) = cl_line {
        rebuilt.extend_from_slice(line.as_bytes());
    }
    if let Some(ref line) = ce_line {
        rebuilt.extend_from_slice(line.as_bytes());
    }
    rebuilt.extend_from_slice(conn_line);
    rebuilt.extend_from_slice(b"\r\n");
    debug_assert_eq!(rebuilt.len(), exact_len);
    rebuilt
}

#[cfg(test)]
fn try_prepare_forwarded_raw_head(
    raw_head: &[u8],
    body_len: usize,
    preserve_ws_upgrade: bool,
    upstream_keep_alive: bool,
) -> Result<Zeroizing<Vec<u8>>> {
    let head = ProxyRequestHead::new(parse_request_head_for_read(raw_head)?);
    if head.nominates_encoding() {
        bail!("Connection header must not nominate a present Content-Encoding header");
    }
    Ok(head.forwarded(body_len, preserve_ws_upgrade, upstream_keep_alive))
}

/// Rebuilds the HTTP/1.1 request header block for `DirectControlPlane` forwarding using the
/// unified RFC 9110 §7.6.1 hop-by-hop header filter (no raw-head fast-path bypass), always
/// emitting `Connection: close` since direct upstream TLS connections are never pooled (`[R13-M1]`).
fn prepare_forwarded_control_plane_head_with_nominated(
    request_line: &str,
    headers: &[(String, String)],
    nominated: &HashSet<String>,
    body_len: usize,
    new_encoding: Option<&str>,
    body_or_encoding_changed: bool,
) -> Zeroizing<Vec<u8>> {
    let borrowed: Vec<(&str, &str)> = headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    build_filtered_forwarded_head(
        request_line,
        &borrowed,
        nominated,
        body_len,
        new_encoding,
        body_or_encoding_changed,
        false,
        false,
    )
}

#[cfg(test)]
fn prepare_forwarded_control_plane_head(
    _raw_head: &[u8],
    request_line: &str,
    headers: &[(String, String)],
    body_len: usize,
    new_encoding: Option<&str>,
    _headers_changed: bool,
    body_or_encoding_changed: bool,
) -> Zeroizing<Vec<u8>> {
    let nominated =
        collect_connection_nominated_headers(headers.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    prepare_forwarded_control_plane_head_with_nominated(
        request_line,
        headers,
        &nominated,
        body_len,
        new_encoding,
        body_or_encoding_changed,
    )
}

/// Prepares a raw HTTP/1.1 request header block for direct upstream `DirectControlPlane`
/// forwarding (`PiiMode::Off`) through the unified RFC 9110 §7.6.1 hop-by-hop filter.
#[cfg(test)]
fn prepare_forwarded_direct_raw_head(raw_head: &[u8], body_len: usize) -> Zeroizing<Vec<u8>> {
    try_prepare_forwarded_raw_head(raw_head, body_len, false, false)
        .unwrap_or_else(|_| Zeroizing::new(Vec::new()))
}

/// Prepares the HTTP/1.1 request header block for Route 1 (`AttestedRelay`) forwarding through the
/// unified RFC 9110 §7.6.1 hop-by-hop filter, preserving `Upgrade: websocket` + `Connection:
/// Upgrade` only for WebSocket upgrades.
#[cfg(test)]
fn prepare_forwarded_request_head(raw_head: &[u8], body_len: usize) -> Zeroizing<Vec<u8>> {
    let preserve_ws_upgrade = crate::ws::is_websocket_upgrade_request(raw_head);
    try_prepare_forwarded_raw_head(raw_head, body_len, preserve_ws_upgrade, true)
        .unwrap_or_else(|_| Zeroizing::new(Vec::new()))
}

#[derive(Debug)]
struct StreamResponseOutcome {
    /// Whether the upstream transport may remain open for HTTP/1.1 keep-alive (used only for the
    /// local plaintext `relay_conn`; direct upstream TLS connections are never pooled).
    keep_alive: bool,
    /// Whether the downstream local loopback TLS connection may remain open for keep-alive
    /// (`downstream_keep_alive_allowed && !tracker.is_until_eof()`).
    downstream_keep_alive: bool,
}

async fn handle_target_tls_connection<S>(
    mut tls_client: tokio_rustls::server::TlsStream<S>,
    peer_addr: SocketAddr,
    state: Arc<ProxyState>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut relay_conn: Option<TcpStream> = None;
    let mut partial_head = Zeroizing::new(Vec::with_capacity(MAX_CONNECT_HEADER_BYTES));

    loop {
        partial_head.zeroize();
        partial_head.clear();
        let head_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                // [R13-H1] If shutdown interrupted a partially received request head, notify the
                // credential recorder so incomplete capture latches fail-closed.
                if !partial_head.is_empty() {
                    let _ = record_credential_head(&state, &partial_head, false);
                    partial_head.zeroize();
                    partial_head.clear();
                }
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            // [R13-H1] Read ONLY the raw HTTP/1.1 request head first so credentials are recorded
            // IMMEDIATELY upon `\r\n\r\n` terminator arrival — BEFORE Expect validation, `100
            // Continue`, or reading any body bytes.
            res = read_http_head_into_with_timeout(
                &mut tls_client,
                &mut partial_head,
                Some(state.route1_idle_read_timeout),
            ) => res,
        };

        match head_res {
            Ok(true) => {}
            Ok(false) => break,
            Err(err) => {
                if !partial_head.is_empty() || matches!(err, HttpRequestReadError::Malformed(_)) {
                    let _ = record_credential_head(&state, &partial_head, false);
                }
                partial_head.zeroize();
                partial_head.clear();
                match err {
                    HttpRequestReadError::IdleTimeout => {
                        debug!(
                            %peer_addr,
                            limit = ?state.route1_idle_read_timeout,
                            "AGY loopback proxy Route 1 connection closed after idle timeout"
                        );
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    }
                    HttpRequestReadError::ExpectationFailed => {
                        warn!(
                            %peer_addr,
                            reason = HttpRequestReadError::ExpectationFailed.reason_code(),
                            "AGY loopback proxy rejected unsupported Expect header on target TLS stream"
                        );
                        write_tls_error_and_close(&mut tls_client, HttpError::ExpectationFailed)
                            .await;
                    }
                    HttpRequestReadError::Io(ref io_err) if is_benign_disconnect(io_err) => {}
                    _ => {
                        // [R6-H-H2] Log ONLY fixed static diagnostic reason codes — NEVER raw
                        // parser errors, request lines, request targets, or query strings.
                        warn!(
                            %peer_addr,
                            reason = err.reason_code(),
                            "AGY loopback proxy rejected malformed HTTP/1.1 request on target TLS stream"
                        );
                        write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                    }
                }
                break;
            }
        }

        let raw_head = Zeroizing::new(std::mem::take(&mut *partial_head));
        // [R12-SC-H4 / R13-H1] Register credential headers from EVERY inspected Route 1 request
        // IMMEDIATELY upon receiving the `\r\n\r\n` head terminator — BEFORE Expect validation,
        // `100 Continue`, body I/O, or routing; fail closed (403) if credential capture fails.
        if record_credential_head(&state, &raw_head, false).is_err() {
            warn!(
                %peer_addr,
                reason = "credential_head_record_failed",
                "AGY loopback proxy rejected HTTP/1.1 request: credential capture failed (fail-closed 403)"
            );
            drop(raw_head);
            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
            break;
        }

        let parsed = parse_request_head_for_read(&raw_head);
        let is_chunked_request = match &parsed {
            Ok(head) => head.is_chunked,
            Err(_) => raw_head_has_transfer_encoding(&raw_head),
        };
        let mut trailer_record_failed = false;
        let read_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                // [R14-HTTP-H1] If shutdown interrupts an in-flight chunked request whose trailer
                // section has not yet completed, notify incomplete capture fail-closed.
                if is_chunked_request {
                    let _ = record_credential_head(&state, &[], false);
                }
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            // Keep shutdown biased ahead of Expect handling and trailer callbacks.
            res = async {
                let parsed = parsed?;
                let body = read_parsed_request_body_with_trailer_hook(
                    &mut tls_client,
                    &parsed,
                    Some(state.route1_idle_read_timeout),
                    Some(ERROR_WRITE_TIMEOUT),
                    |trailer_head: &[u8]| {
                        let rec_res = record_credential_head(&state, trailer_head, false);
                        if rec_res.is_err() && !trailer_head.is_empty() {
                            trailer_record_failed = true;
                        }
                        rec_res
                    },
                ).await?;
                Ok((parsed, body))
            } => res,
        };

        let (head, body) = match read_res {
            Ok((parsed, body)) => (ProxyRequestHead::new(parsed), Zeroizing::new(body)),
            Err(_) if trailer_record_failed => {
                warn!(
                    %peer_addr,
                    reason = "credential_trailer_record_failed",
                    "AGY loopback proxy rejected chunked HTTP/1.1 request: trailer credential capture failed (fail-closed 403)"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                break;
            }
            Err(HttpRequestReadError::IdleTimeout) => {
                debug!(
                    %peer_addr,
                    limit = ?state.route1_idle_read_timeout,
                    "AGY loopback proxy Route 1 connection closed after idle timeout"
                );
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            Err(HttpRequestReadError::ExpectationFailed) => {
                warn!(
                    %peer_addr,
                    reason = HttpRequestReadError::ExpectationFailed.reason_code(),
                    "AGY loopback proxy rejected unsupported Expect header on target TLS stream"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::ExpectationFailed).await;
                break;
            }
            Err(HttpRequestReadError::Io(ref io_err)) if is_benign_disconnect(io_err) => {
                break;
            }
            Err(err) => {
                // [R6-H-H2] Log ONLY fixed static diagnostic reason codes — NEVER raw parser
                // errors, request lines, request targets, or query strings.
                warn!(
                    %peer_addr,
                    reason = err.reason_code(),
                    "AGY loopback proxy rejected malformed HTTP/1.1 request on target TLS stream"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                break;
            }
        };

        let target = head.parsed.target;
        if head.nominated.contains("host") {
            warn!(
                %peer_addr,
                reason = "connection_nominates_host",
                "AGY loopback proxy rejected HTTP/1.1 request whose Connection header nominates Host"
            );
            write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
            break;
        }
        // [R12-Proxy-M4] Reject requests whose `Connection` header nominates a present
        // `Content-Encoding` header BEFORE filtering or sanitizing so an unchanged compressed
        // body can never be forwarded without its representation coding metadata.
        if head.nominates_encoding() {
            warn!(
                %peer_addr,
                reason = "connection_nominates_content_encoding",
                "AGY loopback proxy rejected HTTP/1.1 request whose Connection header nominates a present Content-Encoding"
            );
            write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
            break;
        }
        let method = head.parsed.method.to_owned();
        let client_wants_close = head.nominated.contains("close");

        let mut route = classify_target_request_path(target);
        // Fail closed to `AttestedRelay` if the request attempts an HTTP Upgrade or carries a
        // Host header that does not match `state.target_host` (blocks Host-header domain fronting
        // on direct control-plane upstream connections).
        if route == TargetRoute::DirectControlPlane
            && (head.has_header("upgrade") || !head.host_matches(&state.target_host))
        {
            route = TargetRoute::AttestedRelay;
        }

        match route {
            TargetRoute::RefuseTelemetry => {
                let rpc_path = redacted_rpc_path(target);
                debug!(%peer_addr, path = rpc_path, "refused AGY telemetry RPC locally with 404");
                drop(raw_head);
                drop(body);
                let resp: &[u8] = if client_wants_close {
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                } else {
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                };
                if !write_all_with_shutdown(&mut tls_client, resp, ERROR_WRITE_TIMEOUT, shutdown_rx)
                    .await
                    .unwrap_or(false)
                {
                    break;
                }
                if client_wants_close {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    break;
                }
            }

            TargetRoute::DirectControlPlane => {
                let rpc_path = redacted_rpc_path(target).to_string();
                debug!(
                    %peer_addr,
                    path = %rpc_path,
                    "forwarding non-inference AGY control-plane RPC directly to upstream TLS"
                );
                let (forwarded_head, sanitized_body) = if state.pii_guard.mode() == PiiMode::Off {
                    let forwarded_head = head.forwarded(body.len(), false, false);
                    drop(raw_head);
                    (forwarded_head, body)
                } else {
                    // Only copy headers that need mutable PII inspection. Keep framing fields for
                    // regeneration and drop hop-by-hop fields before handing them to the guard.
                    let request_line = head.parsed.request_line;
                    let mut headers = ZeroizingHeaders(
                        head.parsed
                            .headers
                            .iter()
                            .copied()
                            .filter(|(name, _)| {
                                name.eq_ignore_ascii_case("content-length")
                                    || name.eq_ignore_ascii_case("transfer-encoding")
                                    || !is_hop_by_hop_request_header(name, &head.nominated, false)
                            })
                            .map(|(name, val)| (name.to_owned(), val.to_owned()))
                            .collect(),
                    );
                    let orig_encoding = extract_content_encoding_from_headers(&headers);
                    let sanitized_headers = state.pii_guard.sanitize_request_headers(&mut headers);
                    if state.pii_guard.mode() == PiiMode::Block && !sanitized_headers.is_empty() {
                        let reason = "direct_control_plane_header_pii_blocked";
                        record_pii_error(&state, &format!("{reason} ({rpc_path})"));
                        warn!(
                            %peer_addr,
                            path = %rpc_path,
                            reason,
                            "PII guard (Block mode) blocked direct control-plane request headers (fail-closed 403)"
                        );
                        drop(headers);
                        drop(raw_head);
                        drop(body);
                        write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                        break;
                    }
                    if !sanitized_headers.is_empty() {
                        debug!(
                            %peer_addr,
                            path = %rpc_path,
                            count = sanitized_headers.len(),
                            "sanitized tracking headers on direct control-plane request"
                        );
                    }

                    if state
                        .pii_guard
                        .audit_request_head(request_line, &headers)
                        .is_err()
                    {
                        let reason = "direct_control_plane_head_pii_blocked";
                        record_pii_error(&state, &format!("{reason} ({rpc_path})"));
                        warn!(
                            %peer_addr,
                            path = %rpc_path,
                            reason,
                            "PII guard blocked direct control-plane request head (fail-closed 403)"
                        );
                        drop(headers);
                        drop(raw_head);
                        drop(body);
                        write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                        break;
                    }

                    let (sanitized_body, sanitized_encoding) = match state
                        .pii_guard
                        .sanitize_request_body(&body, orig_encoding.as_deref())
                    {
                        Ok((new_body, new_enc, report)) => {
                            if !report.scrubbed_fields.is_empty() {
                                debug!(
                                    %peer_addr,
                                    path = %rpc_path,
                                    scrubbed_count = report.scrubbed_fields.len(),
                                    "scrubbed PII from direct control-plane request body"
                                );
                            }
                            (Zeroizing::new(new_body), new_enc)
                        }
                        Err(_) => {
                            let reason = "direct_control_plane_body_pii_blocked";
                            record_pii_error(&state, &format!("{reason} ({rpc_path})"));
                            warn!(
                                %peer_addr,
                                path = %rpc_path,
                                reason,
                                "PII guard blocked direct control-plane request body (fail-closed 403)"
                            );
                            drop(headers);
                            drop(raw_head);
                            drop(body);
                            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                            break;
                        }
                    };
                    let body_or_encoding_changed = sanitized_body.as_slice() != body.as_slice()
                        || orig_encoding != sanitized_encoding;
                    let forwarded_head = prepare_forwarded_control_plane_head_with_nominated(
                        request_line,
                        &headers,
                        &head.nominated,
                        sanitized_body.len(),
                        sanitized_encoding.as_deref(),
                        body_or_encoding_changed,
                    );
                    drop(headers);
                    drop(raw_head);
                    drop(body);
                    (forwarded_head, sanitized_body)
                };

                // [R13-SC-H3] Run outbound historical-credential + incomplete-audit validator on
                // the final scrubbed direct control-plane request IMMEDIATELY BEFORE opening or
                // writing to a direct upstream TLS connection.
                if validate_direct_request(&state, &forwarded_head, &sanitized_body, &rpc_path)
                    .is_err()
                {
                    warn!(
                        %peer_addr,
                        path = %rpc_path,
                        reason = "direct_request_validator_blocked",
                        "AGY loopback proxy blocked direct control-plane request via direct_request_validator (fail-closed 403)"
                    );
                    drop(forwarded_head);
                    drop(sanitized_body);
                    write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                    break;
                }

                let outcome = forward_via_direct_upstream(
                    &state,
                    &forwarded_head,
                    &sanitized_body,
                    &method,
                    &rpc_path,
                    !client_wants_close,
                    &mut tls_client,
                    shutdown_rx,
                )
                .await;
                drop(forwarded_head);
                drop(sanitized_body);

                match outcome {
                    Ok(Some(res)) => {
                        if client_wants_close || !res.downstream_keep_alive {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        break;
                    }
                    Err(fwd_err) => {
                        warn!(
                            %peer_addr,
                            host = %state.target_host,
                            error = %fwd_err.err,
                            "direct control-plane upstream request failed"
                        );
                        if !fwd_err.blocks_gateway_error {
                            let err_resp = if fwd_err.credential_record_failed {
                                HttpError::Forbidden
                            } else {
                                HttpError::BadGateway
                            };
                            write_tls_error_and_close(&mut tls_client, err_resp).await;
                        } else if !fwd_err.abort_without_close_notify {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        }
                        // [R10-Proxy-M9] On committed close-delimited failure, drop `tls_client`
                        // directly without `shutdown()` / TLS `close_notify` (RFC 9112 §8).
                        break;
                    }
                }
            }

            TargetRoute::AttestedRelay => {
                let preserve_ws_upgrade = head.nominated.contains("upgrade")
                    && crate::ws::is_websocket_upgrade_request(&raw_head);
                if preserve_ws_upgrade {
                    if !body.is_empty() {
                        drop(raw_head);
                        drop(body);
                        write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                        break;
                    }
                    let forwarded_head = head.forwarded(0, true, true);
                    let Ok((ws_key, offered_protocol_sha384s)) =
                        crate::ws::extract_ws_key_and_protocol_digests_from_raw_head(
                            &forwarded_head,
                        )
                    else {
                        drop(forwarded_head);
                        drop(raw_head);
                        drop(body);
                        write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                        break;
                    };
                    drop(raw_head);
                    drop(body);

                    let outcome = forward_ws_upgrade_via_relay(
                        &state,
                        &mut relay_conn,
                        &forwarded_head,
                        &ws_key,
                        &offered_protocol_sha384s,
                        !client_wants_close,
                        &mut tls_client,
                        shutdown_rx,
                    )
                    .await;
                    drop(forwarded_head);

                    match outcome {
                        Ok(Some(WsUpgradeOutcome::UpgradedAndClosed)) => {
                            break;
                        }
                        Ok(Some(WsUpgradeOutcome::HttpResponse(res))) => {
                            if client_wants_close || !res.downstream_keep_alive {
                                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                                break;
                            }
                        }
                        Ok(None) => {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                            break;
                        }
                        Err(fwd_err) => {
                            fwd_err.record_delivery_failure(&state.delivery_failed);
                            debug!(%peer_addr, error = %fwd_err.err, "attested relay WebSocket upgrade failed");
                            if !fwd_err.blocks_gateway_error {
                                let err_resp = if fwd_err.credential_record_failed {
                                    HttpError::Forbidden
                                } else {
                                    HttpError::BadGateway
                                };
                                write_tls_error_and_close(&mut tls_client, err_resp).await;
                            } else if !fwd_err.abort_without_close_notify {
                                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                            }
                            break;
                        }
                    }
                    continue;
                }

                let timeouts = ResponseReadTimeouts::relay(&state, &head);
                let forwarded_head = head.forwarded(body.len(), false, true);
                drop(raw_head);

                let outcome = forward_via_relay(
                    &state,
                    &mut relay_conn,
                    &forwarded_head,
                    &body,
                    &method,
                    !client_wants_close,
                    timeouts,
                    &mut tls_client,
                    shutdown_rx,
                )
                .await;
                drop(forwarded_head);
                drop(body);

                match outcome {
                    Ok(Some(res)) => {
                        if client_wants_close || !res.downstream_keep_alive {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        break;
                    }
                    Err(fwd_err) => {
                        fwd_err.record_delivery_failure(&state.delivery_failed);
                        debug!(%peer_addr, error = %fwd_err.err, "attested relay forwarding failed");
                        if !fwd_err.blocks_gateway_error {
                            let err_resp = if fwd_err.credential_record_failed {
                                HttpError::Forbidden
                            } else {
                                HttpError::BadGateway
                            };
                            write_tls_error_and_close(&mut tls_client, err_resp).await;
                        } else if !fwd_err.abort_without_close_notify {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        }
                        // [R10-Proxy-M9] On committed close-delimited failure, drop `tls_client`
                        // directly without `shutdown()` / TLS `close_notify` (RFC 9112 §8).
                        break;
                    }
                }
            }
        }
    }

    if let Some(mut relay) = relay_conn {
        let _ = timeout(ERROR_WRITE_TIMEOUT, relay.shutdown()).await;
    }
    Ok(())
}

/// Strict canonical path allowlist for the inspected `www.googleapis.com` OAuth-only route
/// (R7-H-H3). Permits ONLY `/oauth2/v1/userinfo`, `/oauth2/v2/userinfo`, `/oauth2/v3/userinfo`,
/// and `/oauth2/v1/tokeninfo` with zero traversal, percent-encoding, or fragment ambiguity.
/// Fixed placeholder logged for unrecognized/rejected OAuth paths so arbitrary denied path
/// segments (document IDs, account identifiers, etc.) NEVER reach warning logs (R8-Proxy-M6).
const REJECTED_OAUTH_PATH_LOG_LABEL: &str = "<rejected_oauth_path>";

/// Returns the fixed static path label if `target` matches one of the strictly allowlisted
/// read-only OAuth endpoints on `www.googleapis.com`, or `None` for any other path.
fn allowed_inspected_oauth_path_label(target: &str) -> Option<&'static str> {
    if target.contains('#') {
        return None;
    }
    let path = target.split_once('?').map_or(target, |(p, _)| p);
    if !is_canonical_rpc_path(path) {
        return None;
    }
    match path {
        "/oauth2/v1/userinfo" => Some("/oauth2/v1/userinfo"),
        "/oauth2/v2/userinfo" => Some("/oauth2/v2/userinfo"),
        "/oauth2/v3/userinfo" => Some("/oauth2/v3/userinfo"),
        "/oauth2/v1/tokeninfo" => Some("/oauth2/v1/tokeninfo"),
        _ => None,
    }
}

#[cfg(test)]
fn is_allowed_inspected_oauth_path(target: &str) -> bool {
    allowed_inspected_oauth_path_label(target).is_some()
}

/// Evaluates inspected OAuth head policy strictly from the parsed HTTP/1.1 request head BEFORE
/// acknowledging `100 Continue` or reading any upload body (R8-Proxy-M5 / R8-Proxy-M6).
///
/// Returns `Ok(static_path_label)` for permitted requests, or `Err((fixed_reason, static_path_label))`
/// where any unrecognized path maps to [`REJECTED_OAUTH_PATH_LOG_LABEL`] (never raw path text).
fn inspect_oauth_request_head_policy(
    head: &ProxyRequestHead<'_>,
) -> std::result::Result<&'static str, (&'static str, &'static str)> {
    let allowed_path_label = allowed_inspected_oauth_path_label(head.parsed.target);
    let safe_path_label = allowed_path_label.unwrap_or(REJECTED_OAUTH_PATH_LOG_LABEL);
    if head.parsed.method != "GET" {
        return Err(("disallowed_method", safe_path_label));
    }
    if head.parsed.is_chunked || head.parsed.content_length.is_some_and(|cl| cl > 0) {
        return Err(("disallowed_request_body", safe_path_label));
    }
    if head.has_header("upgrade") {
        return Err(("disallowed_upgrade", safe_path_label));
    }
    if !head.host_matches(INSPECTED_OAUTH_HOST) {
        return Err(("disallowed_host", safe_path_label));
    }
    let Some(path_label) = allowed_path_label else {
        return Err(("disallowed_path", REJECTED_OAUTH_PATH_LOG_LABEL));
    };
    Ok(path_label)
}

/// Inspected TLS HTTP/1.1 handler for `CONNECT www.googleapis.com:443` (R7-H-H3, R8-Proxy-M5/M6).
/// Inspects the request head BEFORE sending `100 Continue` or reading any body bytes; permits
/// strictly bodyless `GET` requests to `/oauth2/v{1,2,3}/userinfo` and `/oauth2/v1/tokeninfo`
/// with matching `Host: www.googleapis.com`, no `Upgrade`, no `Transfer-Encoding`, and no
/// `Content-Length > 0`; returns `403 Forbidden` with only fixed static rejection reasons in logs.
async fn handle_oauth_tls_connection<S>(
    mut tls_client: tokio_rustls::server::TlsStream<S>,
    peer_addr: SocketAddr,
    state: Arc<ProxyState>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut partial_head = Zeroizing::new(Vec::with_capacity(MAX_CONNECT_HEADER_BYTES));

    loop {
        partial_head.zeroize();
        partial_head.clear();
        let head_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                // [R13-H1] Signal incomplete capture if shutdown interrupted a partial OAuth head.
                if !partial_head.is_empty() {
                    let _ = record_credential_head(&state, &partial_head, false);
                    partial_head.zeroize();
                    partial_head.clear();
                }
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            // [R13-H1 / R13-M3] Read the exact unredacted raw head (retaining any query string
            // such as `?access_token=...`) FIRST so credentials are recorded immediately upon
            // `\r\n\r\n` arrival — BEFORE Expect validation or policy evaluation.
            res = read_http_head_into_with_timeout(
                &mut tls_client,
                &mut partial_head,
                Some(state.route1_idle_read_timeout),
            ) => res,
        };

        match head_res {
            Ok(true) => {}
            Ok(false) => break,
            Err(err) => {
                if !partial_head.is_empty() || matches!(err, HttpRequestReadError::Malformed(_)) {
                    let _ = record_credential_head(&state, &partial_head, false);
                }
                partial_head.zeroize();
                partial_head.clear();
                match err {
                    HttpRequestReadError::IdleTimeout => {
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    }
                    HttpRequestReadError::ExpectationFailed => {
                        write_tls_error_and_close(&mut tls_client, HttpError::ExpectationFailed)
                            .await;
                    }
                    HttpRequestReadError::Io(ref io_err) if is_benign_disconnect(io_err) => {}
                    _ => {
                        warn!(
                            %peer_addr,
                            host = INSPECTED_OAUTH_HOST,
                            reason = err.reason_code(),
                            "AGY loopback proxy rejected malformed HTTP/1.1 request on inspected OAuth stream"
                        );
                        write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                    }
                }
                break;
            }
        }

        let raw_head_only = Zeroizing::new(std::mem::take(&mut *partial_head));
        // [R12-SC-H4 / R13-H1 / R13-M3] Register credential headers AND unredacted OAuth query
        // parameters from EVERY inspected `www.googleapis.com` request IMMEDIATELY upon `\r\n\r\n`
        // arrival — BEFORE Expect validation, policy evaluation, or upstream forwarding.
        if record_credential_head(&state, &raw_head_only, false).is_err() {
            warn!(
                %peer_addr,
                host = INSPECTED_OAUTH_HOST,
                reason = "credential_head_record_failed",
                "AGY loopback proxy rejected inspected OAuth request: credential capture failed (fail-closed 403)"
            );
            drop(raw_head_only);
            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
            break;
        }

        let head = match parse_request_head_for_read(&raw_head_only) {
            Ok(parsed) => ProxyRequestHead::new(parsed),
            Err(HttpRequestReadError::ExpectationFailed) => {
                write_tls_error_and_close(&mut tls_client, HttpError::ExpectationFailed).await;
                break;
            }
            Err(err) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_HOST,
                    reason = err.reason_code(),
                    "AGY loopback proxy rejected malformed HTTP/1.1 request on inspected OAuth stream"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                break;
            }
        };

        if head.nominated.contains("host") || head.nominates_encoding() {
            drop(raw_head_only);
            write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
            break;
        }
        let client_wants_close = head.nominated.contains("close");

        // [R8-Proxy-M5 / R14-HTTP-H1] Inspected OAuth enforces head-only bodyless GETs and rejects
        // all `Transfer-Encoding: chunked` / `Content-Length > 0` requests with 403 before reading
        // any body or trailer bytes.
        let path_label = match inspect_oauth_request_head_policy(&head) {
            Ok(label) => label,
            Err((reason, path_label)) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_HOST,
                    reason,
                    path = path_label,
                    "blocked disallowed request on inspected OAuth host (403 Forbidden)"
                );
                drop(raw_head_only);
                write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                break;
            }
        };

        let forwarded_head = head.forwarded(0, false, false);
        drop(raw_head_only);

        // [R13-SC-H3] Run outbound historical-credential + incomplete-audit validator on EVERY
        // inspected OAuth request IMMEDIATELY BEFORE opening/writing to the direct upstream TLS.
        if validate_direct_request(&state, &forwarded_head, &[], path_label).is_err() {
            warn!(
                %peer_addr,
                host = INSPECTED_OAUTH_HOST,
                path = path_label,
                reason = "direct_request_validator_blocked",
                "AGY loopback proxy blocked inspected OAuth request via direct_request_validator (fail-closed 403)"
            );
            drop(forwarded_head);
            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
            break;
        }

        let outcome = forward_via_direct_upstream_for_host(
            &state,
            INSPECTED_OAUTH_HOST,
            &forwarded_head,
            &[],
            "GET",
            path_label,
            !client_wants_close,
            &mut tls_client,
            shutdown_rx,
        )
        .await;
        drop(forwarded_head);

        match outcome {
            Ok(Some(res)) => {
                if client_wants_close || !res.downstream_keep_alive {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    break;
                }
            }
            Ok(None) => {
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            Err(fwd_err) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_HOST,
                    error = %fwd_err.err,
                    "inspected OAuth upstream request failed"
                );
                if !fwd_err.blocks_gateway_error {
                    let err_resp = if fwd_err.credential_record_failed {
                        HttpError::Forbidden
                    } else {
                        HttpError::BadGateway
                    };
                    write_tls_error_and_close(&mut tls_client, err_resp).await;
                } else if !fwd_err.abort_without_close_notify {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                }
                break;
            }
        }
    }

    Ok(())
}

/// Returns the fixed static path label if `(method, target)` matches one of the strictly
/// allowlisted OAuth2 token-exchange / revocation / cert endpoints on `oauth2.googleapis.com`.
fn allowed_oauth2_token_path_label(method: &str, target: &str) -> Option<&'static str> {
    if target.contains('#') {
        return None;
    }
    let path = target.split_once('?').map_or(target, |(p, _)| p);
    if !is_canonical_rpc_path(path) {
        return None;
    }
    match (method, path) {
        ("POST", "/token") => Some("/token"),
        ("POST", "/o/oauth2/token") => Some("/o/oauth2/token"),
        ("POST", "/revoke") => Some("/revoke"),
        ("GET", "/tokeninfo") => Some("/tokeninfo"),
        ("GET", "/v1/certs") => Some("/v1/certs"),
        ("GET", "/v3/certs") => Some("/v3/certs"),
        _ => None,
    }
}

fn inspect_oauth2_token_request_head_policy(
    head: &ProxyRequestHead<'_>,
) -> std::result::Result<&'static str, (&'static str, &'static str)> {
    let allowed_path_label = allowed_oauth2_token_path_label(head.parsed.method, head.parsed.target);
    let safe_path_label = allowed_path_label.unwrap_or(REJECTED_OAUTH_PATH_LOG_LABEL);
    if !matches!(head.parsed.method, "GET" | "POST") {
        return Err(("disallowed_method", safe_path_label));
    }
    if head.parsed.is_chunked {
        return Err(("disallowed_chunked_body", safe_path_label));
    }
    if head.parsed.method == "GET" && head.parsed.content_length.is_some_and(|cl| cl > 0) {
        return Err(("disallowed_request_body", safe_path_label));
    }
    if head
        .parsed
        .content_length
        .is_some_and(|cl| cl > MAX_OAUTH_TOKEN_REQUEST_BODY_BYTES)
    {
        return Err(("request_body_too_large", safe_path_label));
    }
    if head.has_header("upgrade") {
        return Err(("disallowed_upgrade", safe_path_label));
    }
    if !head.host_matches(INSPECTED_OAUTH_TOKEN_HOST) {
        return Err(("disallowed_host", safe_path_label));
    }
    let Some(path_label) = allowed_path_label else {
        return Err(("disallowed_path", REJECTED_OAUTH_PATH_LOG_LABEL));
    };
    Ok(path_label)
}

/// Inspected TLS HTTP/1.1 handler for `CONNECT oauth2.googleapis.com:443`.
/// Terminates local TLS (accepting modern Go/BoringSSL GREASE ECH `0xfe0d`), enforces strict
/// `Host: oauth2.googleapis.com` and OAuth2 token/cert endpoint allowlisting, and forwards over a
/// fresh verified non-ECH `rustls` upstream TLS connection to `oauth2.googleapis.com:443`.
async fn handle_oauth2_token_tls_connection<S>(
    mut tls_client: tokio_rustls::server::TlsStream<S>,
    peer_addr: SocketAddr,
    state: Arc<ProxyState>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut partial_head = Zeroizing::new(Vec::with_capacity(MAX_CONNECT_HEADER_BYTES));

    loop {
        partial_head.zeroize();
        partial_head.clear();
        let head_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                if !partial_head.is_empty() {
                    let _ = record_credential_head(&state, &partial_head, false);
                    partial_head.zeroize();
                    partial_head.clear();
                }
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            res = read_http_head_into_with_timeout(
                &mut tls_client,
                &mut partial_head,
                Some(state.route1_idle_read_timeout),
            ) => res,
        };

        match head_res {
            Ok(true) => {}
            Ok(false) => break,
            Err(err) => {
                if !partial_head.is_empty() || matches!(err, HttpRequestReadError::Malformed(_)) {
                    let _ = record_credential_head(&state, &partial_head, false);
                }
                partial_head.zeroize();
                partial_head.clear();
                match err {
                    HttpRequestReadError::IdleTimeout => {
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    }
                    HttpRequestReadError::ExpectationFailed => {
                        write_tls_error_and_close(&mut tls_client, HttpError::ExpectationFailed)
                            .await;
                    }
                    HttpRequestReadError::Io(ref io_err) if is_benign_disconnect(io_err) => {}
                    _ => {
                        warn!(
                            %peer_addr,
                            host = INSPECTED_OAUTH_TOKEN_HOST,
                            reason = err.reason_code(),
                            "AGY loopback proxy rejected malformed HTTP/1.1 request on inspected OAuth2 token stream"
                        );
                        write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                    }
                }
                break;
            }
        }

        let raw_head_only = Zeroizing::new(std::mem::take(&mut *partial_head));
        if record_credential_head(&state, &raw_head_only, false).is_err() {
            warn!(
                %peer_addr,
                host = INSPECTED_OAUTH_TOKEN_HOST,
                reason = "credential_head_record_failed",
                "AGY loopback proxy rejected inspected OAuth2 token request: credential capture failed (fail-closed 403)"
            );
            drop(raw_head_only);
            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
            break;
        }

        let parsed = match parse_request_head_for_read(&raw_head_only) {
            Ok(p) => p,
            Err(HttpRequestReadError::ExpectationFailed) => {
                write_tls_error_and_close(&mut tls_client, HttpError::ExpectationFailed).await;
                break;
            }
            Err(err) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_TOKEN_HOST,
                    reason = err.reason_code(),
                    "AGY loopback proxy rejected malformed HTTP/1.1 request on inspected OAuth2 token stream"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                break;
            }
        };
        let head = ProxyRequestHead::new(parsed);
        if head.nominated.contains("host") || head.nominates_encoding() {
            drop(raw_head_only);
            write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
            break;
        }
        let client_wants_close = head.nominated.contains("close");

        if let Err((reason, path_label)) = inspect_oauth2_token_request_head_policy(&head) {
            warn!(
                %peer_addr,
                host = INSPECTED_OAUTH_TOKEN_HOST,
                reason,
                path = path_label,
                "blocked disallowed request on inspected OAuth2 token host (403 Forbidden)"
            );
            drop(raw_head_only);
            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
            break;
        }

        let body = if head.parsed.content_length.is_some_and(|cl| cl > 0) {
            let body_res = tokio::select! {
                biased;
                () = wait_for_shutdown(shutdown_rx) => {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    break;
                }
                res = read_parsed_request_body_with_trailer_hook(
                    &mut tls_client,
                    &head.parsed,
                    Some(state.route1_idle_read_timeout),
                    Some(ERROR_WRITE_TIMEOUT),
                    |_| Ok(()),
                ) => res,
            };
            match body_res {
                Ok(b) => Zeroizing::new(b),
                Err(HttpRequestReadError::IdleTimeout) => {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    break;
                }
                Err(HttpRequestReadError::Io(ref io_err)) if is_benign_disconnect(io_err) => break,
                Err(_) => {
                    write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                    break;
                }
            }
        } else {
            Zeroizing::new(Vec::new())
        };

        let method = head.parsed.method.to_owned();
        let forwarded_head = head.forwarded(body.len(), false, false);
        drop(raw_head_only);

        let mut upstream = match connect_direct_upstream_tls_for_host(
            &state,
            INSPECTED_OAUTH_TOKEN_HOST,
            shutdown_rx,
        )
        .await
        {
            Ok(Some(s)) => s,
            Ok(None) => {
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            Err(err) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_TOKEN_HOST,
                    error = %err,
                    "inspected OAuth2 token upstream connect failed"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::BadGateway).await;
                break;
            }
        };

        let write_ok = match write_request_with_shutdown(
            &mut upstream,
            &forwarded_head,
            &body,
            DIRECT_UPSTREAM_READ_TIMEOUT,
            shutdown_rx,
        )
        .await
        {
            Ok(true) => true,
            Ok(false) => {
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                false
            }
            Err(err) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_TOKEN_HOST,
                    error = %err,
                    "inspected OAuth2 token upstream write failed"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::BadGateway).await;
                false
            }
        };
        drop(forwarded_head);
        drop(body);
        if !write_ok {
            break;
        }

        let res = forward_http_response_streaming_with_keep_alive_and_credentials(
            &mut upstream,
            &mut tls_client,
            &method,
            !client_wants_close,
            ResponseReadTimeouts::uniform(DIRECT_UPSTREAM_READ_TIMEOUT),
            state.route1_client_write_timeout,
            shutdown_rx,
            state.credential_recorder.as_ref(),
            state.pii_errors.as_ref(),
        )
        .await;
        let _ = timeout(ERROR_WRITE_TIMEOUT, upstream.shutdown()).await;

        match res {
            Ok(Some(outcome)) => {
                if client_wants_close || !outcome.downstream_keep_alive {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                    break;
                }
            }
            Ok(None) => {
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            Err(fwd_err) => {
                warn!(
                    %peer_addr,
                    host = INSPECTED_OAUTH_TOKEN_HOST,
                    error = %fwd_err.err,
                    "inspected OAuth2 token upstream response failed"
                );
                if !fwd_err.blocks_gateway_error {
                    let err_resp = if fwd_err.credential_record_failed {
                        HttpError::Forbidden
                    } else {
                        HttpError::BadGateway
                    };
                    write_tls_error_and_close(&mut tls_client, err_resp).await;
                } else if !fwd_err.abort_without_close_notify {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                }
                break;
            }
        }
    }

    Ok(())
}

async fn connect_direct_upstream_tls_for_host(
    state: &ProxyState,
    upstream_host: &str,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<Option<tokio_rustls::client::TlsStream<TcpStream>>> {
    let tcp_stream = {
        #[cfg(test)]
        let test_override = if upstream_host.eq_ignore_ascii_case(INSPECTED_OAUTH_HOST)
            || upstream_host.eq_ignore_ascii_case(INSPECTED_OAUTH_TOKEN_HOST)
        {
            state.test_oauth_upstream_addr
        } else {
            state.test_direct_upstream_addr
        };
        #[cfg(not(test))]
        let test_override: Option<SocketAddr> = None;

        if let Some(addr) = test_override {
            let Some(stream) =
                connect_addr_with_shutdown(addr, UPSTREAM_CONNECT_TIMEOUT, shutdown_rx).await?
            else {
                return Ok(None);
            };
            stream
        } else {
            match connect_validated_passthrough(upstream_host, 443, shutdown_rx).await {
                Ok(Some(stream)) => stream,
                Ok(None) => return Ok(None),
                Err(PassthroughError::Forbidden(reason)) => {
                    bail!("blocked direct upstream connection to '{upstream_host}': {reason}");
                }
                Err(PassthroughError::BadGateway(err)) => return Err(err),
            }
        }
    };
    let _ = tcp_stream.set_nodelay(true);

    let server_name = ServerName::try_from(upstream_host.to_string()).map_err(|_| {
        anyhow::anyhow!("invalid TLS ServerName for direct upstream host '{upstream_host}'")
    })?;

    tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => Ok(None),
        res = timeout(
            TLS_HANDSHAKE_TIMEOUT,
            state.upstream_tls_connector.connect(server_name, tcp_stream),
        ) => {
            match res {
                Ok(Ok(tls_stream)) => Ok(Some(tls_stream)),
                Ok(Err(err)) => Err(err).with_context(|| {
                    format!("direct upstream TLS handshake failed for '{upstream_host}'")
                }),
                Err(_) => bail!("direct upstream TLS handshake timed out for '{upstream_host}'"),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn forward_via_direct_upstream<C>(
    state: &ProxyState,
    forwarded_head: &[u8],
    body: &[u8],
    method: &str,
    path_label: &str,
    downstream_keep_alive_allowed: bool,
    tls_client: &mut C,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, StreamForwardError>
where
    C: AsyncWrite + Unpin,
{
    forward_via_direct_upstream_for_host(
        state,
        &state.target_host,
        forwarded_head,
        body,
        method,
        path_label,
        downstream_keep_alive_allowed,
        tls_client,
        shutdown_rx,
    )
    .await
}

/// Forwards a direct control-plane or inspected OAuth request over a freshly dialed, single-use
/// upstream TLS stream (`Connection: close`, dropped immediately after the response completes).
///
/// Direct upstream TLS streams are NEVER pooled or reused across requests (`[R13-Proxy-M1]`),
/// eliminating partial-TLS-record misattribution across sequential requests on the same
/// downstream loopback connection.
#[allow(clippy::too_many_arguments)]
async fn forward_via_direct_upstream_for_host<C>(
    state: &ProxyState,
    upstream_host: &str,
    forwarded_head: &[u8],
    body: &[u8],
    method: &str,
    path_label: &str,
    downstream_keep_alive_allowed: bool,
    tls_client: &mut C,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, StreamForwardError>
where
    C: AsyncWrite + Unpin,
{
    let Some(mut stream) =
        connect_direct_upstream_tls_for_host(state, upstream_host, shutdown_rx)
            .await
            .map_err(StreamForwardError::unwritten)?
    else {
        return Ok(None);
    };

    // [R14-Proxy-M1] Revalidate the final head and body AFTER asynchronous DNS + TCP + TLS
    // handshake setup completes and IMMEDIATELY BEFORE the first HTTP write, closing the TLS
    // stream without sending any HTTP bytes if a concurrent handler recorded a new credential or
    // latched an incomplete audit during connection setup.
    if let Err(err) = validate_direct_request(state, forwarded_head, body, path_label) {
        let _ = timeout(ERROR_WRITE_TIMEOUT, stream.shutdown()).await;
        drop(stream);
        return Err(StreamForwardError::unwritten_forbidden(err));
    }

    match write_request_with_shutdown(
        &mut stream,
        forwarded_head,
        body,
        DIRECT_UPSTREAM_READ_TIMEOUT,
        shutdown_rx,
    )
    .await
    {
        Ok(false) => return Ok(None),
        Err(err) => return Err(StreamForwardError::unwritten(err)),
        Ok(true) => {}
    }

    let res = forward_http_response_streaming_with_keep_alive_and_credentials(
        &mut stream,
        tls_client,
        method,
        downstream_keep_alive_allowed,
        ResponseReadTimeouts::uniform(DIRECT_UPSTREAM_READ_TIMEOUT),
        state.route1_client_write_timeout,
        shutdown_rx,
        state.credential_recorder.as_ref(),
        state.pii_errors.as_ref(),
    )
    .await;

    // Best-effort TLS close_notify and immediate drop: never pool or reuse direct TLS streams.
    let _ = timeout(ERROR_WRITE_TIMEOUT, stream.shutdown()).await;
    drop(stream);

    res
}

#[allow(clippy::too_many_arguments)]
async fn forward_via_relay<C>(
    state: &ProxyState,
    relay_conn: &mut Option<TcpStream>,
    forwarded_head: &[u8],
    body: &[u8],
    method: &str,
    downstream_keep_alive_allowed: bool,
    timeouts: ResponseReadTimeouts,
    tls_client: &mut C,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, StreamForwardError>
where
    C: AsyncWrite + Unpin,
{
    if let Some(conn) = relay_conn.as_mut() {
        let mut probe = [0u8; 1];
        match conn.try_read(&mut probe) {
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
            _ => {
                *relay_conn = None;
            }
        }
    }

    if relay_conn.is_none() {
        let Some(stream) =
            connect_addr_with_shutdown(state.relay_addr, UPSTREAM_CONNECT_TIMEOUT, shutdown_rx)
                .await
                .map_err(StreamForwardError::unwritten)?
        else {
            return Ok(None);
        };
        let _ = stream.set_nodelay(true);
        *relay_conn = Some(stream);
    }

    let conn = relay_conn.as_mut().expect("relay_conn initialized");
    match write_request_with_shutdown(
        conn,
        forwarded_head,
        body,
        DIRECT_UPSTREAM_READ_TIMEOUT,
        shutdown_rx,
    )
    .await
    {
        Ok(false) => {
            *relay_conn = None;
            return Ok(None);
        }
        Err(err) => {
            *relay_conn = None;
            return Err(StreamForwardError::unwritten(err));
        }
        Ok(true) => {}
    }

    match forward_http_response_streaming_with_keep_alive_and_credentials(
        conn,
        tls_client,
        method,
        downstream_keep_alive_allowed,
        timeouts,
        state.route1_client_write_timeout,
        shutdown_rx,
        state.credential_recorder.as_ref(),
        state.pii_errors.as_ref(),
    )
    .await
    {
        Ok(Some(res)) => {
            if !res.keep_alive {
                *relay_conn = None;
            }
            Ok(Some(res))
        }
        Ok(None) => {
            *relay_conn = None;
            Ok(None)
        }
        Err(fwd_err) => {
            *relay_conn = None;
            Err(fwd_err)
        }
    }
}

#[derive(Debug)]
enum WsUpgradeOutcome {
    /// Upstream replied `101 Switching Protocols`, verified cleanly, and bidirectional WebSocket
    /// forwarding ran to EOF/shutdown.
    UpgradedAndClosed,
    /// Upstream rejected the upgrade with a non-101 HTTP response that was forwarded cleanly.
    HttpResponse(StreamResponseOutcome),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WsResponseHeadKind {
    Interim1xx,
    Switch101,
    NonUpgradeHttp,
}

/// Classifies a response head received during a WebSocket upgrade handshake (`101`, non-101 `1xx`
/// informational response, or final non-101 HTTP response) and strictly validates every interim
/// `1xx` header block before forwarding any bytes downstream (R8-Proxy-M4).
fn classify_ws_response_head(head: &[u8]) -> Result<WsResponseHeadKind> {
    let first_line_end = head
        .windows(2)
        .position(|w| w == b"\r\n")
        .unwrap_or(head.len());
    let sl_bytes = &head[..first_line_end];

    if !sl_bytes.starts_with(b"HTTP/1.1 ") || sl_bytes.len() < 12 {
        return Ok(WsResponseHeadKind::NonUpgradeHttp);
    }
    let code_bytes = &sl_bytes[9..12];
    if !code_bytes.iter().all(|b| b.is_ascii_digit()) {
        return Ok(WsResponseHeadKind::NonUpgradeHttp);
    }
    if sl_bytes.len() > 12 && sl_bytes[12] != b' ' {
        return Ok(WsResponseHeadKind::NonUpgradeHttp);
    }
    let code = (code_bytes[0] - b'0') as u16 * 100
        + (code_bytes[1] - b'0') as u16 * 10
        + (code_bytes[2] - b'0') as u16;
    if code == 101 {
        return Ok(WsResponseHeadKind::Switch101);
    }
    if !(100..200).contains(&code) {
        return Ok(WsResponseHeadKind::NonUpgradeHttp);
    }

    if !sl_bytes
        .iter()
        .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
    {
        bail!("interim {code} HTTP status line contains invalid non-ASCII or control byte");
    }

    let mut pos = 0usize;
    let mut line_idx = 0usize;
    while pos <= head.len() {
        let mut end = pos;
        while end < head.len() {
            if head[end] == b'\r' {
                if end + 1 < head.len() && head[end + 1] == b'\n' {
                    break;
                }
                bail!("bare CR in interim {code} HTTP response header block");
            }
            if head[end] == b'\n' {
                bail!("bare LF in interim {code} HTTP response header block");
            }
            end += 1;
        }
        let line = &head[pos..end];
        if line_idx > 0 {
            if line.is_empty() {
                bail!("empty line inside interim {code} HTTP response header block");
            }
            if line[0] == b' ' || line[0] == b'\t' {
                bail!("obs-fold continuation header is forbidden in interim {code} HTTP response");
            }
            let Some(colon) = line.iter().position(|&b| b == b':') else {
                bail!("malformed header line (missing ':') in interim {code} HTTP response");
            };
            let name_bytes = &line[..colon];
            if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
                bail!("invalid header name in interim {code} HTTP response");
            }
            let val_bytes = &line[colon + 1..];
            if val_bytes
                .iter()
                .any(|&b| b == 0 || (b < 0x20 && b != 0x09) || b == 0x7f)
            {
                bail!("control/NUL byte in interim {code} HTTP response header value");
            }
            let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");
            if name.eq_ignore_ascii_case("transfer-encoding")
                || name.eq_ignore_ascii_case("content-length")
            {
                bail!(
                    "interim {code} HTTP response must not carry Transfer-Encoding or Content-Length"
                );
            }
        }
        line_idx += 1;
        if end == head.len() {
            break;
        }
        pos = end + 2;
    }

    Ok(WsResponseHeadKind::Interim1xx)
}

/// Structured error returned when forwarding an HTTP/1.1 or WebSocket response to a local
/// downstream client fails (`[R10-Proxy-M9 / R10-Proxy-L1]`).
#[derive(Debug)]
struct StreamForwardError {
    err: anyhow::Error,
    /// `true` if ANY byte (including a completed `1xx` interim head) was written downstream;
    /// strictly disables idempotent upstream retries once any byte was transmitted.
    wrote_any: bool,
    /// `true` if a partial downstream write failed OR final-response head/body bytes were
    /// committed downstream, blocking callers from appending a `502 Bad Gateway` response.
    /// Remains `false` after clean completed `1xx` interim heads at a valid HTTP/1.1 boundary.
    blocks_gateway_error: bool,
    /// `true` if a close-delimited (`UntilEof`) final response was committed downstream before
    /// upstream failed/timed out/errored; callers MUST drop downstream TLS without calling
    /// `shutdown()` / sending TLS `close_notify` (RFC 9112 §8, `[R10-Proxy-M9]`).
    abort_without_close_notify: bool,
    /// `true` if `credential_recorder` failed closed on an upstream response head (`[R12-SC-H4]`);
    /// disables idempotent retries and maps unwritten errors to `403 Forbidden`.
    credential_record_failed: bool,
}

impl StreamForwardError {
    fn record_delivery_failure(&self, signal: &CancellationToken) {
        if self.err.is::<ClientResponseWrite>() {
            signal.cancel();
        }
    }

    fn unwritten(err: anyhow::Error) -> Self {
        Self {
            err,
            wrote_any: false,
            blocks_gateway_error: false,
            abort_without_close_notify: false,
            credential_record_failed: false,
        }
    }

    fn unwritten_forbidden(err: anyhow::Error) -> Self {
        Self {
            err,
            wrote_any: false,
            blocks_gateway_error: false,
            abort_without_close_notify: false,
            credential_record_failed: true,
        }
    }
}

/// Tracks completed clean `1xx` interim writes separately from partial downstream writes,
/// final-response commitment, and close-delimited (`UntilEof`) commitment during HTTP/1.1 and
/// WebSocket response forwarding (`[R9-Proxy-L1 / R10-Proxy-M9 / R10-Proxy-L1]`).
#[derive(Debug, Default, Clone, Copy)]
struct DownstreamWriteState {
    completed_interim_heads: usize,
    wrote_any: bool,
    partial_or_final_committed: bool,
    committed_close_delimited: bool,
}

impl DownstreamWriteState {
    fn into_error(self, err: anyhow::Error) -> StreamForwardError {
        StreamForwardError {
            err,
            wrote_any: self.wrote_any,
            blocks_gateway_error: self.partial_or_final_committed,
            abort_without_close_notify: self.committed_close_delimited,
            credential_record_failed: false,
        }
    }

    fn into_credential_error(self, err: anyhow::Error) -> StreamForwardError {
        StreamForwardError {
            err,
            wrote_any: self.wrote_any,
            blocks_gateway_error: self.partial_or_final_committed,
            abort_without_close_notify: self.committed_close_delimited,
            credential_record_failed: true,
        }
    }
}

/// Forwards a verified Route 1 WebSocket upgrade request to `noldor relay`, filtering and
/// forwarding bounded `1xx` informational responses (`100`, `102`, `103`, etc., up to
/// [`MAX_WS_INTERIM_RESPONSES`]) before dispatching on `101 Switching Protocols` vs non-101 HTTP
/// responses, validating any `101` response via
/// [`crate::ws::parse_and_verify_ws_101_with_protocol_digests`], preserving any coalesced trailing
/// bytes, and switching to bidirectional forwarding until EOF or shutdown (R7-H-M1, R8-Proxy-M4,
/// R9-Proxy-L1).
#[allow(clippy::too_many_arguments)]
async fn forward_ws_upgrade_via_relay<C>(
    state: &ProxyState,
    relay_conn: &mut Option<TcpStream>,
    forwarded_head: &[u8],
    ws_key: &str,
    offered_protocol_sha384s: &[[u8; 48]],
    downstream_keep_alive_allowed: bool,
    tls_client: &mut C,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<WsUpgradeOutcome>, StreamForwardError>
where
    C: AsyncRead + AsyncWrite + Unpin,
{
    if let Some(conn) = relay_conn.as_mut() {
        let mut probe = [0u8; 1];
        match conn.try_read(&mut probe) {
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
            _ => {
                *relay_conn = None;
            }
        }
    }

    if relay_conn.is_none() {
        let Some(stream) =
            connect_addr_with_shutdown(state.relay_addr, UPSTREAM_CONNECT_TIMEOUT, shutdown_rx)
                .await
                .map_err(StreamForwardError::unwritten)?
        else {
            return Ok(None);
        };
        let _ = stream.set_nodelay(true);
        *relay_conn = Some(stream);
    }

    match write_request_with_shutdown(
        relay_conn.as_mut().expect("relay_conn initialized"),
        forwarded_head,
        &[],
        DIRECT_UPSTREAM_READ_TIMEOUT,
        shutdown_rx,
    )
    .await
    {
        Ok(false) => {
            *relay_conn = None;
            return Ok(None);
        }
        Err(err) => {
            *relay_conn = None;
            return Err(StreamForwardError::unwritten(err));
        }
        Ok(true) => {}
    }

    // [R8-Proxy-M4 / R9-Proxy-L1] Filter and forward bounded interim 1xx informational heads
    // before dispatching on `101 Switching Protocols` vs a non-101 HTTP response, preserving any
    // coalesced trailing bytes across reads and tracking completed clean 1xx writes separately
    // from partial downstream writes and final-response commitment.
    let mut resp_buf = Zeroizing::new(Vec::with_capacity(1024));
    let mut chunk = Zeroizing::new([0u8; 4096]);
    let mut write_state = DownstreamWriteState::default();
    let mut interim_count = 0usize;

    loop {
        let mut scan_offset = 0usize;
        let head_end = loop {
            if let Some(rel) = resp_buf[scan_offset..]
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
            {
                let pos = scan_offset + rel;
                if pos + 4 > MAX_WS_101_HEADER_BYTES {
                    *relay_conn = None;
                    return Err(write_state.into_error(anyhow::anyhow!(
                        "WebSocket upgrade response headers exceed {MAX_WS_101_HEADER_BYTES} bytes"
                    )));
                }
                break pos;
            }
            // [R13-Proxy-L2] Reject immediately once an unterminated upgrade response head reaches
            // the cap (`>=`) instead of waiting for one additional read.
            if resp_buf.len() >= MAX_WS_101_HEADER_BYTES {
                *relay_conn = None;
                return Err(write_state.into_error(anyhow::anyhow!(
                    "WebSocket upgrade response headers exceed {MAX_WS_101_HEADER_BYTES} bytes"
                )));
            }
            scan_offset = resp_buf.len().saturating_sub(3);

            let read_res = tokio::select! {
                biased;
                () = wait_for_shutdown(shutdown_rx) => {
                    *relay_conn = None;
                    return Ok(None);
                }
                res = timeout(
                    state.route1_idle_read_timeout,
                    relay_conn
                        .as_mut()
                        .expect("relay_conn initialized")
                        .read(&mut chunk[..]),
                ) => {
                    match res {
                        Ok(r) => r,
                        Err(_) => {
                            *relay_conn = None;
                            return Err(write_state.into_error(anyhow::anyhow!(
                                "timed out reading WebSocket upgrade response from relay"
                            )));
                        }
                    }
                }
            };

            let n = match read_res {
                Ok(n) => n,
                Err(err) => {
                    *relay_conn = None;
                    return Err(write_state.into_error(
                        anyhow::Error::new(err)
                            .context("read WebSocket upgrade response from relay"),
                    ));
                }
            };
            if n == 0 {
                *relay_conn = None;
                let msg = if write_state.completed_interim_heads > 0 {
                    format!(
                        "unexpected EOF from relay after {} completed interim 1xx head(s) before WebSocket upgrade response completed",
                        write_state.completed_interim_heads
                    )
                } else {
                    "unexpected EOF from relay before WebSocket upgrade response completed"
                        .to_string()
                };
                return Err(write_state.into_error(anyhow::anyhow!(msg)));
            }

            resp_buf.extend_from_slice(&chunk[..n]);
        };

        let head_kind = match classify_ws_response_head(&resp_buf[..head_end]) {
            Ok(kind) => kind,
            Err(err) => {
                *relay_conn = None;
                return Err(write_state.into_error(
                    err.context("invalid interim HTTP 1xx response before WebSocket upgrade"),
                ));
            }
        };

        match head_kind {
            WsResponseHeadKind::Interim1xx => {
                interim_count += 1;
                if interim_count > MAX_WS_INTERIM_RESPONSES {
                    *relay_conn = None;
                    return Err(write_state.into_error(anyhow::anyhow!(
                        "too many interim 1xx HTTP responses before WebSocket upgrade (exceeded {MAX_WS_INTERIM_RESPONSES})"
                    )));
                }
                if let Err(err) = record_credential_head(state, &resp_buf[..head_end + 4], true) {
                    *relay_conn = None;
                    return Err(write_state.into_credential_error(
                        err.context("credential recorder rejected interim 1xx WS response head"),
                    ));
                }
                let (filtered_1xx, _) =
                    match filter_http_response_head(&resp_buf[..head_end + 4], false, false, false)
                    {
                        Ok(res) => res,
                        Err(err) => {
                            *relay_conn = None;
                            return Err(write_state.into_error(err));
                        }
                    };
                let mut interim_write_started = false;
                match write_downstream_response_bytes(
                    tls_client,
                    &filtered_1xx,
                    &mut interim_write_started,
                    state.route1_client_write_timeout,
                    shutdown_rx,
                )
                .await
                {
                    Ok(false) => {
                        *relay_conn = None;
                        return Ok(None);
                    }
                    Ok(true) => {
                        // Complete 1xx head written and flushed cleanly: client remains at a valid
                        // HTTP/1.1 response boundary, so `partial_or_final_committed` stays false.
                        write_state.wrote_any = true;
                        write_state.completed_interim_heads += 1;
                    }
                    Err((err, started)) => {
                        // Partial write/flush error leaves downstream stream mid-head; block 502.
                        *relay_conn = None;
                        if started {
                            write_state.wrote_any = true;
                            write_state.partial_or_final_committed = true;
                        }
                        return Err(write_state.into_error(err));
                    }
                }
                drop(filtered_1xx);
                resp_buf[..head_end + 4].zeroize();
                resp_buf.drain(..head_end + 4);
                continue;
            }
            WsResponseHeadKind::NonUpgradeHttp => {
                let initial_bytes = std::mem::take(&mut *resp_buf);
                let conn = relay_conn.as_mut().expect("relay_conn initialized");
                let mut prefixed = PrefixedStream::new(initial_bytes, conn);
                let res = forward_http_response_streaming_with_keep_alive_and_credentials(
                    &mut prefixed,
                    tls_client,
                    "GET",
                    downstream_keep_alive_allowed,
                    ResponseReadTimeouts::uniform(state.route1_idle_read_timeout),
                    state.route1_client_write_timeout,
                    shutdown_rx,
                    state.credential_recorder.as_ref(),
                    state.pii_errors.as_ref(),
                )
                .await;
                return match res {
                    Ok(Some(outcome)) => {
                        if !outcome.keep_alive {
                            *relay_conn = None;
                        }
                        Ok(Some(WsUpgradeOutcome::HttpResponse(outcome)))
                    }
                    Ok(None) => {
                        *relay_conn = None;
                        Ok(None)
                    }
                    Err(stream_err) => {
                        *relay_conn = None;
                        Err(StreamForwardError {
                            err: stream_err.err,
                            wrote_any: write_state.wrote_any || stream_err.wrote_any,
                            blocks_gateway_error: write_state.partial_or_final_committed
                                || stream_err.blocks_gateway_error,
                            abort_without_close_notify: write_state.committed_close_delimited
                                || stream_err.abort_without_close_notify,
                            credential_record_failed: stream_err.credential_record_failed,
                        })
                    }
                };
            }
            WsResponseHeadKind::Switch101 => break,
        }
    }

    // Validate the HTTP 101 Switching Protocols response strictly against `ws_key` & offered
    // `Sec-WebSocket-Protocol` digests before releasing a single byte to the local client!
    let ws_101 = match crate::ws::parse_and_verify_ws_101_with_protocol_digests(
        &resp_buf,
        ws_key,
        offered_protocol_sha384s,
    ) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            *relay_conn = None;
            return Err(write_state.into_error(anyhow::anyhow!(
                "incomplete WebSocket 101 response after header terminator"
            )));
        }
        Err(err) => {
            *relay_conn = None;
            return Err(write_state.into_error(
                err.context("invalid WebSocket 101 Switching Protocols response from relay"),
            ));
        }
    };
    drop(resp_buf);

    if let Err(err) = record_credential_head(state, &ws_101.raw_head, true) {
        *relay_conn = None;
        return Err(write_state.into_credential_error(
            err.context("credential recorder rejected WebSocket 101 response head"),
        ));
    }

    let (filtered_101_head, _) = match filter_http_response_head(&ws_101.raw_head, true, false, true)
    {
        Ok(res) => res,
        Err(err) => {
            *relay_conn = None;
            return Err(write_state.into_error(err));
        }
    };
    if !write_committed_body_bytes(
        tls_client,
        &filtered_101_head,
        &mut write_state,
        state.route1_client_write_timeout,
        shutdown_rx,
    )
    .await?
    {
        *relay_conn = None;
        return Ok(None);
    }
    drop(filtered_101_head);

    if !ws_101.leftover.is_empty()
        && !write_committed_body_bytes(
            tls_client,
            &ws_101.leftover,
            &mut write_state,
            state.route1_client_write_timeout,
            shutdown_rx,
        )
        .await?
    {
        *relay_conn = None;
        return Ok(None);
    }

    // Detach the upgraded socket from the HTTP keep-alive pool and tunnel WebSocket frames
    // bidirectionally until EOF or shutdown.
    let mut ws_relay = relay_conn.take().expect("relay_conn initialized");
    copy_bidirectional_until_shutdown(
        tls_client,
        &mut ws_relay,
        shutdown_rx,
        Some(state.route1_idle_read_timeout),
    )
    .await
    .map_err(|err| write_state.into_error(err))?;
    let _ = timeout(ERROR_WRITE_TIMEOUT, ws_relay.shutdown()).await;

    Ok(Some(WsUpgradeOutcome::UpgradedAndClosed))
}

/// Returns `true` if response header or chunked trailer `name` is an RFC 9110 §7.6.1 hop-by-hop
/// field that MUST NOT cross the proxy hop (R7-H-M2).
///
/// - On final response heads (`!is_trailer`), NEVER strips `Transfer-Encoding` or `Content-Length`
///   so downstream framing stays synchronized with the validated body bytes forwarded.
/// - On chunked trailers (`is_trailer`), also strips forbidden framing/routing headers
///   (`Transfer-Encoding`, `Content-Length`, `Host`).
/// - On verified WebSocket `101` responses (`preserve_ws_upgrade`), preserves `Upgrade`,
///   `Sec-WebSocket-Accept`, and `Sec-WebSocket-Protocol`.
/// - Always strips `Connection`, `Keep-Alive`, `Proxy-Authenticate`, `Proxy-Authorization`,
///   `Proxy-Connection`, `TE`, `Trailer`, `Trailers`, `Upgrade` (unless `preserve_ws_upgrade`),
///   and every header token nominated by the response's `Connection:` header(s).
fn is_hop_by_hop_response_header(
    name: &str,
    nominated: &HashSet<String>,
    is_trailer: bool,
    preserve_ws_upgrade: bool,
) -> bool {
    if !is_trailer
        && (name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding"))
    {
        return false;
    }
    if is_trailer
        && (name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding")
            || name.eq_ignore_ascii_case("host"))
    {
        return true;
    }
    if preserve_ws_upgrade
        && (name.eq_ignore_ascii_case("upgrade")
            || name.eq_ignore_ascii_case("sec-websocket-accept")
            || name.eq_ignore_ascii_case("sec-websocket-protocol"))
    {
        return false;
    }
    if name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("proxy-authenticate")
        || name.eq_ignore_ascii_case("proxy-authorization")
        || name.eq_ignore_ascii_case("proxy-connection")
        || name.eq_ignore_ascii_case("te")
        || name.eq_ignore_ascii_case("trailer")
        || name.eq_ignore_ascii_case("trailers")
        || name.eq_ignore_ascii_case("upgrade")
    {
        return true;
    }
    !nominated.is_empty() && nominated.contains(&name.to_ascii_lowercase())
}

/// Filters a validated HTTP/1.1 response header block (`status-line\r\nheaders...\r\n\r\n`) per
/// RFC 9110 §7.6.1, consuming incoming `Connection:` tokens, rejecting any response whose
/// `Connection` header nominates a present `Content-Encoding` (`[R13-Proxy-M2]`), stripping
/// hop-by-hop and nominated headers in O(1) via `HashSet`, preserving framing (`Transfer-Encoding`
/// / `Content-Length`) and any `obs-text` bytes in end-to-end values, and emitting local
/// `Connection: Upgrade` / `keep-alive` / `close` when appropriate. Returns
/// `Ok((filtered_wire_bytes, connection_nominated_names))`.
fn filter_http_response_head(
    raw_block: &[u8],
    is_final: bool,
    downstream_keep_alive: bool,
    preserve_ws_upgrade: bool,
) -> Result<(Zeroizing<Vec<u8>>, HashSet<String>)> {
    let body = raw_block
        .strip_suffix(b"\r\n\r\n")
        .or_else(|| raw_block.strip_suffix(b"\r\n"))
        .unwrap_or(raw_block);

    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= body.len() {
        if let Some(rel) = body[start..].windows(2).position(|w| w == b"\r\n") {
            lines.push(&body[start..start + rel]);
            start += rel + 2;
        } else {
            lines.push(&body[start..]);
            break;
        }
    }

    let mut nominated: HashSet<String> = HashSet::new();
    let mut has_content_encoding = false;
    for &line in lines.iter().skip(1) {
        if let Some(colon) = line.iter().position(|&b| b == b':')
            && let Ok(name) = std::str::from_utf8(trim_ascii_ows_bytes(&line[..colon]))
        {
            if name.eq_ignore_ascii_case("content-encoding") {
                has_content_encoding = true;
            } else if name.eq_ignore_ascii_case("connection") {
                let val = String::from_utf8_lossy(&line[colon + 1..]);
                for token in val.split(',') {
                    let trimmed = trim_http_ows(token);
                    if !trimmed.is_empty() {
                        nominated.insert(trimmed.to_ascii_lowercase());
                    }
                }
            }
        }
    }

    // [R13-Proxy-M2] Reject any upstream response whose `Connection` header nominates a present
    // `Content-Encoding` header BEFORE committing the final response head downstream, matching
    // the request-side guard so compressed body bytes are never forwarded without coding metadata.
    if has_content_encoding && nominated.contains("content-encoding") {
        bail!("upstream HTTP response Connection header nominates present Content-Encoding");
    }

    let mut out = Vec::with_capacity(raw_block.len().saturating_add(32));
    if let Some(&status_line) = lines.first() {
        out.extend_from_slice(status_line);
        out.extend_from_slice(b"\r\n");
    }
    for &line in lines.iter().skip(1) {
        if line.is_empty() {
            continue;
        }
        if let Some(colon) = line.iter().position(|&b| b == b':')
            && let Ok(name) = std::str::from_utf8(trim_ascii_ows_bytes(&line[..colon]))
            && is_hop_by_hop_response_header(name, &nominated, false, preserve_ws_upgrade)
        {
            continue;
        }
        out.extend_from_slice(line);
        out.extend_from_slice(b"\r\n");
    }

    if preserve_ws_upgrade {
        out.extend_from_slice(b"Connection: Upgrade\r\n");
    } else if is_final {
        if downstream_keep_alive {
            out.extend_from_slice(b"Connection: keep-alive\r\n");
        } else {
            out.extend_from_slice(b"Connection: close\r\n");
        }
    }
    out.extend_from_slice(b"\r\n");

    Ok((Zeroizing::new(out), nominated))
}

/// Filters validated chunked response trailer lines (`name: value\r\n...\r\n`) per RFC 9110 §7.6.1,
/// stripping hop-by-hop headers, framing headers, and any header nominated by the final response's
/// `Connection:` header(s), while preserving the terminal blank `\r\n`.
fn filter_http_chunked_trailers(
    raw_trailers: &[u8],
    final_nominated: &HashSet<String>,
) -> Zeroizing<Vec<u8>> {
    let mut out = Vec::with_capacity(raw_trailers.len());
    let mut pos = 0usize;
    while pos < raw_trailers.len() {
        let Some(rel) = raw_trailers[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = &raw_trailers[pos..pos + rel];
        pos += rel + 2;
        if line.is_empty() {
            out.extend_from_slice(b"\r\n");
            continue;
        }
        if let Some(colon) = line.iter().position(|&b| b == b':')
            && let Ok(name) = std::str::from_utf8(trim_ascii_ows_bytes(&line[..colon]))
            && is_hop_by_hop_response_header(name, final_nominated, true, false)
        {
            continue;
        }
        out.extend_from_slice(line);
        out.extend_from_slice(b"\r\n");
    }
    Zeroizing::new(out)
}

#[derive(Debug)]
struct ClientResponseWrite(&'static str);

impl std::fmt::Display for ClientResponseWrite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

async fn write_downstream_response_bytes<C>(
    client: &mut C,
    bytes: &[u8],
    wrote_any: &mut bool,
    client_write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<bool, (anyhow::Error, bool)>
where
    C: AsyncWrite + Unpin,
{
    if bytes.is_empty() {
        return Ok(true);
    }
    // [A5-M5] Mark `wrote_any = true` BEFORE executing the first non-empty downstream
    // `write_all` so partial write / flush errors or timeouts NEVER append a second HTTP
    // response or retry onto the client stream.
    *wrote_any = true;
    let write_res = tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => return Ok(false),
        res = timeout(client_write_timeout, async {
            client.write_all(bytes).await?;
            client.flush().await
        }) => {
            match res {
                Ok(r) => r,
                Err(err) => {
                    return Err((
                        anyhow::Error::new(err).context(ClientResponseWrite(
                            "timed out writing HTTP response chunk to local client",
                        )),
                        *wrote_any,
                    ));
                }
            }
        }
    };
    if let Err(err) = write_res {
        return Err((
            anyhow::Error::new(err).context(ClientResponseWrite(
                "write HTTP response chunk to local client",
            )),
            *wrote_any,
        ));
    }
    Ok(true)
}

/// Writes committed final-response head/body/trailer bytes to the local client, updating
/// [`DownstreamWriteState`] and escalating mid-close-delimited shutdown into an abort error so
/// callers never emit TLS `close_notify` after truncating an EOF-framed response (`[R10-Proxy-M9]`).
async fn write_committed_body_bytes<C>(
    client: &mut C,
    bytes: &[u8],
    write_state: &mut DownstreamWriteState,
    client_write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<bool, StreamForwardError>
where
    C: AsyncWrite + Unpin,
{
    let mut started = false;
    match write_downstream_response_bytes(
        client,
        bytes,
        &mut started,
        client_write_timeout,
        shutdown_rx,
    )
    .await
    {
        Ok(true) => {
            if started {
                write_state.wrote_any = true;
                write_state.partial_or_final_committed = true;
            }
            Ok(true)
        }
        Ok(false) => {
            if started {
                write_state.wrote_any = true;
                write_state.partial_or_final_committed = true;
            }
            if write_state.committed_close_delimited {
                Err(write_state.into_error(anyhow::anyhow!(
                    "proxy shutdown interrupted close-delimited HTTP response"
                )))
            } else {
                Ok(false)
            }
        }
        Err((err, err_started)) => {
            if err_started {
                write_state.wrote_any = true;
                write_state.partial_or_final_committed = true;
            }
            Err(write_state.into_error(err))
        }
    }
}

#[cfg(test)]
async fn forward_http_response_streaming<U, C>(
    upstream: &mut U,
    client: &mut C,
    request_method: &str,
    read_timeout: Duration,
    client_write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, StreamForwardError>
where
    U: AsyncRead + Unpin,
    C: AsyncWrite + Unpin,
{
    forward_http_response_streaming_with_keep_alive(
        upstream,
        client,
        request_method,
        true,
        read_timeout,
        client_write_timeout,
        shutdown_rx,
    )
    .await
}

#[cfg(test)]
async fn forward_http_response_streaming_with_keep_alive<U, C>(
    upstream: &mut U,
    client: &mut C,
    request_method: &str,
    downstream_keep_alive_allowed: bool,
    read_timeout: Duration,
    client_write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, StreamForwardError>
where
    U: AsyncRead + Unpin,
    C: AsyncWrite + Unpin,
{
    forward_http_response_streaming_with_keep_alive_and_credentials(
        upstream,
        client,
        request_method,
        downstream_keep_alive_allowed,
        ResponseReadTimeouts::uniform(read_timeout),
        client_write_timeout,
        shutdown_rx,
        None,
        None,
    )
    .await
}

fn push_response_credential_pii_error(pii_errors: Option<&Arc<Mutex<Vec<String>>>>) {
    if let Some(pii_list) = pii_errors
        && let Ok(mut g) = pii_list.lock()
    {
        push_bounded_pii_error(&mut g, "agy_proxy_credential_response_record_failed");
    }
}

fn record_unrecorded_response_heads(
    tracker: &HttpResponseStreamTracker,
    recorded_head_count: &mut usize,
    credential_recorder: Option<&CredentialHeadRecorder>,
    pii_errors: Option<&Arc<Mutex<Vec<String>>>>,
) -> Result<()> {
    let ranges = tracker.completed_head_ranges();
    while *recorded_head_count < ranges.len() {
        let (abs_start, abs_end) = ranges[*recorded_head_count];
        *recorded_head_count += 1;
        let Some(recorder) = credential_recorder else {
            continue;
        };
        let raw_block = match tracker.wire_slice(abs_start, abs_end) {
            Some(slice) => slice,
            None => {
                let _ = recorder(&[], true);
                push_response_credential_pii_error(pii_errors);
                anyhow::bail!(
                    "internal framing buffer underflow while recording HTTP response head"
                );
            }
        };
        if let Err(err) = recorder(raw_block, true) {
            push_response_credential_pii_error(pii_errors);
            return Err(err.context("credential recorder rejected upstream HTTP response head"));
        }
    }
    Ok(())
}

fn record_validated_response_trailers(
    tracker: &mut HttpResponseStreamTracker,
    credential_recorder: Option<&CredentialHeadRecorder>,
    pii_errors: Option<&Arc<Mutex<Vec<String>>>>,
) -> Result<()> {
    let Some(trailer_head) = tracker.take_validated_trailer_head() else {
        return Ok(());
    };
    if let Some(recorder) = credential_recorder
        && let Err(err) = recorder(&trailer_head, true)
    {
        push_response_credential_pii_error(pii_errors);
        return Err(err.context("credential recorder rejected upstream HTTP chunked trailers"));
    }
    Ok(())
}

/// Flushes every completed HTTP response head and validated chunked trailer line parsed so far
/// into `credential_recorder`, and signals incomplete capture (`recorder(&[], true)`) whenever an
/// error, EOF, timeout, or shutdown interrupts a pending response section (`[R15-Proxy-M2]`).
fn flush_interrupted_response_credentials(
    tracker: &mut HttpResponseStreamTracker,
    recorded_head_count: &mut usize,
    credential_recorder: Option<&CredentialHeadRecorder>,
    pii_errors: Option<&Arc<Mutex<Vec<String>>>>,
    force_signal_incomplete: bool,
) -> Option<anyhow::Error> {
    let mut first_rec_err: Option<anyhow::Error> = None;
    let total_heads = tracker.completed_head_ranges().len();
    while *recorded_head_count < total_heads {
        let (abs_start, abs_end) = tracker.completed_head_ranges()[*recorded_head_count];
        *recorded_head_count += 1;
        let Some(recorder) = credential_recorder else {
            continue;
        };
        if let Some(raw_block) = tracker.wire_slice(abs_start, abs_end) {
            if let Err(err) = recorder(raw_block, true) {
                push_response_credential_pii_error(pii_errors);
                if first_rec_err.is_none() {
                    first_rec_err = Some(
                        err.context("credential recorder rejected upstream HTTP response head"),
                    );
                }
            }
        } else if first_rec_err.is_none() {
            push_response_credential_pii_error(pii_errors);
            first_rec_err = Some(anyhow::anyhow!(
                "internal framing buffer underflow while recording HTTP response head"
            ));
        }
    }
    if let Err(err) = record_validated_response_trailers(tracker, credential_recorder, pii_errors)
        && first_rec_err.is_none()
    {
        first_rec_err = Some(err);
    }
    let needs_incomplete_signal =
        force_signal_incomplete || (!tracker.is_complete() && tracker.total_wire_bytes() > 0);
    if needs_incomplete_signal
        && let Some(recorder) = credential_recorder
        && recorder(&[], true).is_err()
    {
        push_response_credential_pii_error(pii_errors);
    }
    first_rec_err
}

// Antigravity cancels a silent stream after five minutes, even in print mode.
// Open a local SSE stream only for a slow streaming RPC. Comments contain no
// events or upstream bytes and never enter the attested transcript.
const SSE_KEEPALIVE: Duration = Duration::from_secs(120);
const SSE_COMMENT: &[u8] = b"3\r\n:\n\n\r\n";
const SSE_OPEN: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nCache-Control: no-store\r\n\r\n3\r\n:\n\n\r\n";

struct ResponseReadTimeouts {
    first_byte: Duration,
    idle: Duration,
    sse_keepalive: bool,
}

impl ResponseReadTimeouts {
    fn uniform(limit: Duration) -> Self {
        Self {
            first_byte: limit,
            idle: limit,
            sse_keepalive: false,
        }
    }

    fn relay(state: &ProxyState, request: &ProxyRequestHead<'_>) -> Self {
        let sse = state.target_host == DEFAULT_AGY_UPSTREAM_HOST
            && request.parsed.method == "POST"
            && request.parsed.target == crate::gemini::STREAM
            && request.host_matches(&state.target_host)
            && !request.has_header("upgrade");
        Self {
            first_byte: state.relay_response_timeout,
            idle: state.route1_idle_read_timeout,
            sse_keepalive: sse,
        }
    }
}

// The relay validates HTTP framing before this check. Only a matching
// uncompressed 200 stream may finish the chunked response opened locally.
fn accepts_sse_body(tracker: &HttpResponseStreamTracker, filtered: &[u8]) -> bool {
    if tracker.status_code() != Some(200) || !tracker.is_chunked() {
        return false;
    }
    let mut sse = false;
    for line in filtered.split(|&b| b == b'\n').skip(1) {
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            continue;
        };
        let name = &line[..colon];
        if name.eq_ignore_ascii_case(b"content-encoding") {
            return false;
        }
        if name.eq_ignore_ascii_case(b"content-type") {
            let media = line[colon + 1..]
                .split(|&b| b == b';')
                .next()
                .unwrap_or_default();
            if sse || !media.trim_ascii().eq_ignore_ascii_case(b"text/event-stream") {
                return false;
            }
            sse = true;
        }
    }
    sse
}

#[allow(clippy::too_many_arguments)]
async fn forward_http_response_streaming_with_keep_alive_and_credentials<U, C>(
    upstream: &mut U,
    client: &mut C,
    request_method: &str,
    downstream_keep_alive_allowed: bool,
    timeouts: ResponseReadTimeouts,
    client_write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
    credential_recorder: Option<&CredentialHeadRecorder>,
    pii_errors: Option<&Arc<Mutex<Vec<String>>>>,
) -> std::result::Result<Option<StreamResponseOutcome>, StreamForwardError>
where
    U: AsyncRead + Unpin,
    C: AsyncWrite + Unpin,
{
    // [R8-Proxy-M9] Use framing-only mode so streaming proxy responses never retain accumulated
    // wire history or duplicate decoded chunked body buffers in memory.
    let mut tracker = HttpResponseStreamTracker::new_framing_only(request_method);
    let mut buf = Zeroizing::new([0u8; 16 * 1024]);
    let mut forwarded_len = 0usize;
    let mut recorded_head_count = 0usize;
    let mut final_head_forwarded = false;
    let mut final_connection_nominated: HashSet<String> = HashSet::new();
    let mut write_state = DownstreamWriteState::default();

    let started = Instant::now();
    let mut sse_open = false;
    loop {
        let first = tracker.total_wire_bytes() == 0;
        let limit = if first {
            timeouts.first_byte.saturating_sub(started.elapsed())
        } else {
            timeouts.idle
        };
        let read_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                let _ = flush_interrupted_response_credentials(
                    &mut tracker,
                    &mut recorded_head_count,
                    credential_recorder,
                    pii_errors,
                    false,
                );
                if write_state.committed_close_delimited {
                    return Err(write_state.into_error(anyhow::anyhow!(
                        "proxy shutdown interrupted close-delimited HTTP response"
                    )));
                }
                return Ok(None);
            }
            res = timeout(limit, upstream.read(&mut buf[..])) => {
                match res {
                    Ok(r) => r,
                    Err(_) => {
                        let _ = flush_interrupted_response_credentials(
                            &mut tracker,
                            &mut recorded_head_count,
                            credential_recorder,
                            pii_errors,
                            false,
                        );
                        return Err(write_state.into_error(anyhow::anyhow!(
                            "timed out reading HTTP response from upstream"
                        )));
                    }
                }
            }
            () = tokio::time::sleep(SSE_KEEPALIVE), if first && timeouts.sse_keepalive => {
                let bytes = if sse_open { SSE_COMMENT } else { SSE_OPEN };
                if !write_committed_body_bytes(
                    client, bytes, &mut write_state, client_write_timeout, shutdown_rx,
                ).await? {
                    return Ok(None);
                }
                sse_open = true;
                continue;
            }
        };

        let n = match read_res {
            Ok(n) => n,
            Err(err) => {
                let _ = flush_interrupted_response_credentials(
                    &mut tracker,
                    &mut recorded_head_count,
                    credential_recorder,
                    pii_errors,
                    false,
                );
                return Err(write_state.into_error(
                    anyhow::Error::new(err).context("read HTTP response from upstream"),
                ));
            }
        };

        if n == 0 {
            tracker.mark_eof();
            if tracker.is_complete() {
                if let Err(err) = record_unrecorded_response_heads(
                    &tracker,
                    &mut recorded_head_count,
                    credential_recorder,
                    pii_errors,
                ) {
                    return Err(write_state.into_credential_error(err));
                }
                if let Err(err) = record_validated_response_trailers(
                    &mut tracker,
                    credential_recorder,
                    pii_errors,
                ) {
                    return Err(write_state.into_credential_error(err));
                }
                return Ok(Some(StreamResponseOutcome {
                    keep_alive: false,
                    downstream_keep_alive: false,
                }));
            }
            // [R15-Proxy-M2] Flush any completed head(s) and validated chunked trailer line(s)
            // parsed prior to EOF AND signal incomplete capture so the run-wide latch trips.
            if let Some(rec_err) = flush_interrupted_response_credentials(
                &mut tracker,
                &mut recorded_head_count,
                credential_recorder,
                pii_errors,
                false,
            ) {
                return Err(write_state.into_credential_error(rec_err));
            }
            let msg = if write_state.completed_interim_heads > 0
                && !write_state.partial_or_final_committed
            {
                format!(
                    "unexpected EOF from upstream after {} completed interim 1xx head(s) before final HTTP response",
                    write_state.completed_interim_heads
                )
            } else {
                "unexpected EOF from upstream before HTTP response completed".to_string()
            };
            return Err(write_state.into_error(anyhow::anyhow!(msg)));
        }

        if let Err(err) = tracker.feed(&buf[..n]) {
            // [R15-Proxy-M2] Even when a framing/body/trailer error occurs in the SAME read after
            // a completed credential-bearing head or validated trailer line, record every parsed
            // section immediately AND signal incomplete capture before returning the error.
            if let Some(rec_err) = flush_interrupted_response_credentials(
                &mut tracker,
                &mut recorded_head_count,
                credential_recorder,
                pii_errors,
                true,
            ) {
                return Err(write_state.into_credential_error(rec_err));
            }
            return Err(write_state.into_error(
                err.context("invalid HTTP/1.1 response framing from upstream"),
            ));
        }

        // [R12-SC-H4 / R13-H2 / R15-Proxy-M2] Record EVERY newly completed interim 1xx head and
        // final response head IMMEDIATELY as soon as parsed — BEFORE filtering or forwarding ANY
        // bytes downstream — and once a chunked response completes, record its validated trailer
        // block BEFORE forwarding ANY trailer bytes downstream.
        if let Err(err) = record_unrecorded_response_heads(
            &tracker,
            &mut recorded_head_count,
            credential_recorder,
            pii_errors,
        ) {
            return Err(write_state.into_credential_error(err));
        }
        if tracker.is_complete()
            && let Err(err) =
                record_validated_response_trailers(&mut tracker, credential_recorder, pii_errors)
        {
            return Err(write_state.into_credential_error(err));
        }

        // [A5-M6 / R7-H-M2 / R8-Proxy-M9 / R10-Proxy-M9 / R10-Proxy-L1] Buffer each interim (1xx)
        // and final HTTP response head until `HttpResponseStreamTracker` validates the complete
        // head; filter RFC 9110 §7.6.1 hop-by-hop headers (and any chunked trailers) before
        // forwarding, while streaming validated body bytes live and tracking clean 1xx heads vs
        // partial/final and close-delimited (`UntilEof`) commitment separately.
        let validated_len = tracker.validated_wire_len();

        // 1. Forward any newly completed interim 1xx block(s) and/or the final response head.
        if !final_head_forwarded {
            let head_ready_end = match tracker.body_start() {
                Some(body_start) => body_start,
                None => validated_len,
            };
            if head_ready_end > forwarded_len {
                let is_final_ready = tracker.body_start().is_some();
                let is_final_close_delimited = is_final_ready && tracker.is_until_eof();
                let downstream_keep_alive =
                    downstream_keep_alive_allowed && !tracker.is_until_eof();
                let mut head_pos = forwarded_len;
                while head_pos < head_ready_end {
                    let filter_res = {
                        let slice = tracker.wire_slice(head_pos, head_ready_end).ok_or_else(
                            || {
                                anyhow::anyhow!(
                                    "internal framing buffer underflow while reading HTTP response head"
                                )
                            },
                        );
                        slice.and_then(|slice| {
                            let rel_next = slice
                                .windows(4)
                                .position(|w| w == b"\r\n\r\n")
                                .map(|p| p + 4)
                                .unwrap_or(slice.len());
                            let next_abs = head_pos + rel_next;
                            let is_final_block = is_final_ready && next_abs == head_ready_end;
                            let raw_block = &slice[..rel_next];
                            // [R13-Proxy-M2] Reject responses whose `Connection` header nominates a
                            // present `Content-Encoding` BEFORE committing the final response head.
                            let (filtered, nominated) = filter_http_response_head(
                                raw_block,
                                is_final_block,
                                downstream_keep_alive,
                                false,
                            )?;
                            if sse_open && is_final_block && !accepts_sse_body(&tracker, &filtered) {
                                return Err(anyhow::Error::msg(ClientResponseWrite(
                                    "incompatible relay response for the open event stream",
                                )));
                            }
                            Ok((filtered, nominated, next_abs, is_final_block))
                        })
                    };
                    let (filtered, nominated, next_abs, is_final_block) = match filter_res {
                        Ok(tuple) => tuple,
                        Err(err) => {
                            let _ = flush_interrupted_response_credentials(
                                &mut tracker,
                                &mut recorded_head_count,
                                credential_recorder,
                                pii_errors,
                                false,
                            );
                            return Err(write_state.into_error(err));
                        }
                    };
                    if is_final_block {
                        final_connection_nominated = nominated;
                    }
                    if sse_open {
                        // Capture and validate every relay head above. Only the
                        // verified body and its terminating chunk remain to send.
                        head_pos = next_abs;
                        continue;
                    }
                    let mut write_started = false;
                    match write_downstream_response_bytes(
                        client,
                        &filtered,
                        &mut write_started,
                        client_write_timeout,
                        shutdown_rx,
                    )
                    .await
                    {
                        Ok(true) => {
                            if write_started {
                                write_state.wrote_any = true;
                                if is_final_block {
                                    write_state.partial_or_final_committed = true;
                                    if is_final_close_delimited {
                                        write_state.committed_close_delimited = true;
                                    }
                                } else {
                                    // [R10-Proxy-L1] Complete 1xx head written and flushed cleanly:
                                    // `wrote_any` disables retries, while `partial_or_final_committed`
                                    // stays false so upstream EOF/error before final head can still
                                    // return `502 Bad Gateway`.
                                    write_state.completed_interim_heads += 1;
                                }
                            }
                        }
                        Ok(false) => {
                            let _ = flush_interrupted_response_credentials(
                                &mut tracker,
                                &mut recorded_head_count,
                                credential_recorder,
                                pii_errors,
                                false,
                            );
                            if write_started {
                                write_state.wrote_any = true;
                                if is_final_block {
                                    write_state.partial_or_final_committed = true;
                                    if is_final_close_delimited {
                                        write_state.committed_close_delimited = true;
                                        return Err(write_state.into_error(anyhow::anyhow!(
                                            "proxy shutdown interrupted close-delimited HTTP response"
                                        )));
                                    }
                                }
                            }
                            return Ok(None);
                        }
                        Err((err, started)) => {
                            let _ = flush_interrupted_response_credentials(
                                &mut tracker,
                                &mut recorded_head_count,
                                credential_recorder,
                                pii_errors,
                                false,
                            );
                            if started {
                                write_state.wrote_any = true;
                                write_state.partial_or_final_committed = true;
                                if is_final_block && is_final_close_delimited {
                                    write_state.committed_close_delimited = true;
                                }
                            }
                            return Err(write_state.into_error(err));
                        }
                    }
                    head_pos = next_abs;
                }
                forwarded_len = head_ready_end;
                tracker.release_forwarded_wire(forwarded_len);
                if is_final_ready {
                    final_head_forwarded = true;
                }
            }
        }

        // 2. Stream validated body bytes live (and filter any validated chunked trailer lines).
        if final_head_forwarded && validated_len > forwarded_len {
            if tracker.is_chunked()
                && let Some(trailers_start) = tracker.chunked_trailers_start()
            {
                if trailers_start > forwarded_len {
                    let body_end = trailers_start.min(validated_len);
                    let write_res = {
                        let body_slice = tracker.wire_slice(forwarded_len, body_end).ok_or_else(
                            || {
                                write_state.into_error(anyhow::anyhow!(
                                    "internal framing buffer underflow while streaming chunked response body"
                                ))
                            },
                        );
                        match body_slice {
                            Ok(slice) => {
                                write_committed_body_bytes(
                                    client,
                                    slice,
                                    &mut write_state,
                                    client_write_timeout,
                                    shutdown_rx,
                                )
                                .await
                            }
                            Err(err) => Err(err),
                        }
                    };
                    match write_res {
                        Ok(true) => {}
                        Ok(false) => {
                            let _ = flush_interrupted_response_credentials(
                                &mut tracker,
                                &mut recorded_head_count,
                                credential_recorder,
                                pii_errors,
                                false,
                            );
                            return Ok(None);
                        }
                        Err(err) => {
                            let _ = flush_interrupted_response_credentials(
                                &mut tracker,
                                &mut recorded_head_count,
                                credential_recorder,
                                pii_errors,
                                false,
                            );
                            return Err(err);
                        }
                    }
                    forwarded_len = body_end;
                    tracker.release_forwarded_wire(forwarded_len);
                }
                // [R13-H2 / R15-Proxy-M2] Withhold ALL chunked trailer bytes until the trailer
                // section completes (`tracker.is_complete()`). Validated trailers were already
                // recorded above BEFORE reaching this forwarding step.
                if tracker.is_complete() && validated_len > forwarded_len {
                    if let Err(err) = record_validated_response_trailers(
                        &mut tracker,
                        credential_recorder,
                        pii_errors,
                    ) {
                        return Err(write_state.into_credential_error(err));
                    }
                    let filtered_trailers = {
                        let trailer_slice = tracker
                            .wire_slice(forwarded_len, validated_len)
                            .ok_or_else(|| {
                                write_state.into_error(anyhow::anyhow!(
                                    "internal framing buffer underflow while reading chunked trailers"
                                ))
                            })?;
                        filter_http_chunked_trailers(trailer_slice, &final_connection_nominated)
                    };
                    if !write_committed_body_bytes(
                        client,
                        &filtered_trailers,
                        &mut write_state,
                        client_write_timeout,
                        shutdown_rx,
                    )
                    .await?
                    {
                        return Ok(None);
                    }
                    forwarded_len = validated_len;
                    tracker.release_forwarded_wire(forwarded_len);
                }
            } else {
                let write_res = {
                    let body_slice = tracker
                        .wire_slice(forwarded_len, validated_len)
                        .ok_or_else(|| {
                            write_state.into_error(anyhow::anyhow!(
                                "internal framing buffer underflow while streaming response body"
                            ))
                        });
                    match body_slice {
                        Ok(slice) => {
                            write_committed_body_bytes(
                                client,
                                slice,
                                &mut write_state,
                                client_write_timeout,
                                shutdown_rx,
                            )
                            .await
                        }
                        Err(err) => Err(err),
                    }
                };
                match write_res {
                    Ok(true) => {}
                    Ok(false) => {
                        let _ = flush_interrupted_response_credentials(
                            &mut tracker,
                            &mut recorded_head_count,
                            credential_recorder,
                            pii_errors,
                            false,
                        );
                        return Ok(None);
                    }
                    Err(err) => {
                        let _ = flush_interrupted_response_credentials(
                            &mut tracker,
                            &mut recorded_head_count,
                            credential_recorder,
                            pii_errors,
                            false,
                        );
                        return Err(err);
                    }
                }
                forwarded_len = validated_len;
                tracker.release_forwarded_wire(forwarded_len);
            }
        }

        if tracker.is_complete() {
            return Ok(Some(StreamResponseOutcome {
                keep_alive: tracker.is_keep_alive(),
                downstream_keep_alive: downstream_keep_alive_allowed && !tracker.is_until_eof(),
            }));
        }
    }
}

// ============================================================================
// Route 2: TLS ClientHello SNI Inspection (GFE Shared-IP Coalescing Defense)
// ============================================================================

async fn dial_passthrough_upstream(
    state: &ProxyState,
    host: &str,
    port: u16,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<TcpStream>, PassthroughError> {
    #[cfg(test)]
    if let Some(addr) = state.test_passthrough_addr {
        return connect_addr_with_shutdown(addr, UPSTREAM_CONNECT_TIMEOUT, shutdown_rx)
            .await
            .map_err(PassthroughError::BadGateway);
    }
    #[cfg(not(test))]
    let _ = state;

    connect_validated_passthrough(host, port, shutdown_rx).await
}

async fn read_exact_deadline_with_shutdown<S: AsyncRead + Unpin>(
    stream: &mut S,
    mut dst: &mut [u8],
    deadline: Instant,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<bool> {
    while !dst.is_empty() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            bail!("timed out reading TLS ClientHello on passthrough tunnel");
        }
        let read_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => return Ok(false),
            res = timeout(remaining, stream.read(dst)) => res,
        };
        let n = match read_res {
            Ok(Ok(n)) => n,
            Ok(Err(err)) => return Err(err).context("read TLS ClientHello on passthrough tunnel"),
            Err(_) => bail!("timed out reading TLS ClientHello on passthrough tunnel"),
        };
        if n == 0 {
            bail!("unexpected EOF while reading TLS ClientHello on passthrough tunnel");
        }
        dst = &mut dst[n..];
    }
    Ok(true)
}

/// Reads the initial TLS `ClientHello` record(s) from a Route 2 passthrough client stream
/// (bounded to 16 KiB / 16 records / 10 seconds), parses the TLS 1.2/1.3 `server_name` (SNI)
/// extension, and fails closed unless the extracted `host_name` matches `expected_host`
/// (case-insensitive). Returns the exact raw wire bytes to forward verbatim to upstream.
async fn read_and_validate_passthrough_client_hello<S: AsyncRead + Unpin>(
    stream: &mut S,
    expected_host: &str,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<Option<Vec<u8>>> {
    let deadline = Instant::now() + PASSTHROUGH_CLIENT_HELLO_TIMEOUT;
    let mut raw_peeked = Vec::with_capacity(1024);
    let mut handshake_buf = Vec::with_capacity(1024);
    let mut record_count = 0usize;

    loop {
        record_count += 1;
        if record_count > MAX_PASSTHROUGH_CLIENT_HELLO_RECORDS {
            bail!("passthrough TLS ClientHello split across too many records");
        }

        let mut hdr = [0u8; 5];
        if !read_exact_deadline_with_shutdown(stream, &mut hdr, deadline, shutdown_rx).await? {
            return Ok(None);
        }

        // TLS plaintext record: ContentType::Handshake (0x16), legacy version 0x0301..=0x0303.
        if hdr[0] != 0x16 {
            bail!(
                "passthrough stream does not begin with TLS Handshake record (got content type 0x{:02x})",
                hdr[0]
            );
        }
        if hdr[1] != 0x03 || !(0x01..=0x03).contains(&hdr[2]) {
            bail!(
                "unsupported TLS record version 0x{:02x}{:02x} in passthrough ClientHello",
                hdr[1],
                hdr[2]
            );
        }

        let record_len = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
        if record_len == 0 || record_len > 16384 {
            bail!("invalid TLS Handshake record length ({record_len} B)");
        }
        let next_raw_len = raw_peeked
            .len()
            .checked_add(5)
            .and_then(|n| n.checked_add(record_len))
            .ok_or_else(|| anyhow::anyhow!("TLS ClientHello record length overflow"))?;
        if next_raw_len > MAX_PASSTHROUGH_CLIENT_HELLO_BYTES {
            bail!(
                "passthrough TLS ClientHello ({next_raw_len} B) exceeds {MAX_PASSTHROUGH_CLIENT_HELLO_BYTES} B limit"
            );
        }

        raw_peeked.extend_from_slice(&hdr);
        let payload_start = raw_peeked.len();
        raw_peeked.resize(payload_start + record_len, 0);
        if !read_exact_deadline_with_shutdown(
            stream,
            &mut raw_peeked[payload_start..],
            deadline,
            shutdown_rx,
        )
        .await?
        {
            return Ok(None);
        }

        handshake_buf.extend_from_slice(&raw_peeked[payload_start..]);

        if handshake_buf.len() >= 4 {
            if handshake_buf[0] != 0x01 {
                bail!(
                    "first TLS handshake message is not ClientHello (got type 0x{:02x})",
                    handshake_buf[0]
                );
            }
            let hs_len = ((handshake_buf[1] as usize) << 16)
                | ((handshake_buf[2] as usize) << 8)
                | (handshake_buf[3] as usize);
            let total_hs = 4usize
                .checked_add(hs_len)
                .ok_or_else(|| anyhow::anyhow!("TLS ClientHello handshake length overflow"))?;
            if total_hs > MAX_PASSTHROUGH_CLIENT_HELLO_BYTES {
                bail!(
                    "TLS ClientHello handshake body ({total_hs} B) exceeds {MAX_PASSTHROUGH_CLIENT_HELLO_BYTES} B limit"
                );
            }
            if handshake_buf.len() > total_hs {
                bail!("unexpected trailing handshake bytes after TLS ClientHello");
            }
            if handshake_buf.len() == total_hs {
                let sni = parse_client_hello_sni(&handshake_buf[4..total_hs])?;
                if !sni.eq_ignore_ascii_case(expected_host) {
                    bail!(
                        "TLS ClientHello SNI '{sni}' does not match CONNECT host '{expected_host}'"
                    );
                }
                return Ok(Some(raw_peeked));
            }
        }
    }
}

/// Parses a TLS 1.2 / TLS 1.3 `ClientHello` handshake body (bytes after the 4-byte Handshake
/// header) and extracts the single RFC 6066 `server_name` (`0x0000`) `host_name` (`0x00`).
/// Fails closed if the `ClientHello` is malformed, lacks SNI, or carries duplicate/invalid SNI.
fn parse_client_hello_sni(body: &[u8]) -> Result<String> {
    let mut pos = 0usize;

    // 1. client_version (2 bytes): TLS 1.0..=1.2 legacy version (TLS 1.3 uses 0x0303).
    if body.len().saturating_sub(pos) < 2 {
        bail!("truncated ClientHello client_version");
    }
    if body[pos] != 0x03 || !(0x01..=0x03).contains(&body[pos + 1]) {
        bail!(
            "unsupported ClientHello version 0x{:02x}{:02x}",
            body[pos],
            body[pos + 1]
        );
    }
    pos += 2;

    // 2. random (32 bytes).
    if body.len().saturating_sub(pos) < 32 {
        bail!("truncated ClientHello random");
    }
    pos += 32;

    // 3. legacy_session_id (1-byte length <= 32 + bytes).
    if body.len().saturating_sub(pos) < 1 {
        bail!("truncated ClientHello session_id length");
    }
    let sid_len = body[pos] as usize;
    pos += 1;
    if sid_len > 32 || body.len().saturating_sub(pos) < sid_len {
        bail!("invalid or truncated ClientHello session_id");
    }
    pos += sid_len;

    // 4. cipher_suites (2-byte length >= 2, even + bytes).
    if body.len().saturating_sub(pos) < 2 {
        bail!("truncated ClientHello cipher_suites length");
    }
    let cs_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
    pos += 2;
    if cs_len < 2 || cs_len % 2 != 0 || body.len().saturating_sub(pos) < cs_len {
        bail!("invalid or truncated ClientHello cipher_suites");
    }
    pos += cs_len;

    // 5. legacy_compression_methods (1-byte length >= 1 + bytes).
    if body.len().saturating_sub(pos) < 1 {
        bail!("truncated ClientHello compression_methods length");
    }
    let cm_len = body[pos] as usize;
    pos += 1;
    if cm_len < 1 || body.len().saturating_sub(pos) < cm_len {
        bail!("invalid or truncated ClientHello compression_methods");
    }
    pos += cm_len;

    // 6. extensions (2-byte total length + exact extension list).
    if pos == body.len() {
        bail!("TLS ClientHello contains no extensions (missing SNI)");
    }
    if body.len().saturating_sub(pos) < 2 {
        bail!("truncated ClientHello extensions length");
    }
    let ext_total_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
    pos += 2;
    if body.len().saturating_sub(pos) != ext_total_len {
        bail!("TLS ClientHello extensions length mismatch");
    }

    let mut sni: Option<String> = None;
    let mut saw_sni_ext = false;

    while pos < body.len() {
        if body.len().saturating_sub(pos) < 4 {
            bail!("truncated ClientHello extension header");
        }
        let ext_type = u16::from_be_bytes([body[pos], body[pos + 1]]);
        let ext_len = u16::from_be_bytes([body[pos + 2], body[pos + 3]]) as usize;
        pos += 4;
        if body.len().saturating_sub(pos) < ext_len {
            bail!("truncated ClientHello extension payload");
        }
        let ext_data = &body[pos..pos + ext_len];
        pos += ext_len;

        // Extension 0xfe0d: TLS 1.3 encrypted_client_hello (ECH).
        // Reject fail-closed so an inner ClientHello cannot smuggle a disallowed SNI past
        // Route 2's outer SNI allowlist check.
        if ext_type == 0xfe0d {
            bail!(
                "TLS 1.3 encrypted_client_hello (ECH, 0xfe0d) extension is not permitted on passthrough tunnels"
            );
        }

        // Extension 0x0000: server_name (RFC 6066 §3).
        if ext_type == 0x0000 {
            if saw_sni_ext {
                bail!("duplicate TLS server_name extension in ClientHello");
            }
            saw_sni_ext = true;

            if ext_data.len() < 2 {
                bail!("truncated server_name extension list length");
            }
            let list_len = u16::from_be_bytes([ext_data[0], ext_data[1]]) as usize;
            if list_len == 0 || ext_data.len().saturating_sub(2) != list_len {
                bail!("invalid server_name extension list length");
            }

            let mut list_pos = 2usize;
            while list_pos < ext_data.len() {
                if ext_data.len().saturating_sub(list_pos) < 3 {
                    bail!("truncated ServerName entry in server_name extension");
                }
                let name_type = ext_data[list_pos];
                let name_len =
                    u16::from_be_bytes([ext_data[list_pos + 1], ext_data[list_pos + 2]]) as usize;
                list_pos += 3;
                if ext_data.len().saturating_sub(list_pos) < name_len {
                    bail!("truncated ServerName value in server_name extension");
                }
                let name_bytes = &ext_data[list_pos..list_pos + name_len];
                list_pos += name_len;

                if name_type == 0x00 {
                    if sni.is_some() {
                        bail!("duplicate host_name entry in TLS server_name extension");
                    }
                    let host = std::str::from_utf8(name_bytes)
                        .context("TLS SNI host_name is not valid UTF-8")?;
                    if host.parse::<IpAddr>().is_ok() || !is_valid_dns_hostname(host) {
                        bail!("TLS SNI host_name is not a valid DNS hostname");
                    }
                    sni = Some(host.to_string());
                }
            }
        }
    }

    sni.ok_or_else(|| anyhow::anyhow!("TLS ClientHello missing host_name in server_name extension"))
}

async fn accept_tls_with_shutdown<S>(
    acceptor: &TlsAcceptor,
    stream: S,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<Option<tokio_rustls::server::TlsStream<S>>>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => Ok(None),
        res = timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream)) => {
            match res {
                Ok(Ok(tls_stream)) => Ok(Some(tls_stream)),
                Ok(Err(err)) => Err(err).context("local loopback TLS handshake failed"),
                Err(_) => bail!("local loopback TLS handshake timed out"),
            }
        }
    }
}

async fn connect_addr_with_shutdown(
    addr: SocketAddr,
    connect_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<Option<TcpStream>> {
    tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => Ok(None),
        res = timeout(connect_timeout, TcpStream::connect(addr)) => {
            match res {
                Ok(Ok(stream)) => Ok(Some(stream)),
                Ok(Err(err)) => Err(err).with_context(|| format!("connect to relay at {addr}")),
                Err(_) => bail!("timed out connecting to relay at {addr}"),
            }
        }
    }
}

enum PassthroughError {
    Forbidden(&'static str),
    BadGateway(anyhow::Error),
}

async fn connect_validated_passthrough(
    host: &str,
    port: u16,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<TcpStream>, PassthroughError> {
    let deadline = Instant::now() + UPSTREAM_CONNECT_TIMEOUT;

    let resolved: Vec<SocketAddr> = tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown_rx) => {
            return Ok(None);
        }
        res = timeout(UPSTREAM_CONNECT_TIMEOUT, tokio::net::lookup_host((host, port))) => {
            match res {
                Ok(Ok(iter)) => iter.collect(),
                Ok(Err(err)) => {
                    return Err(PassthroughError::BadGateway(
                        anyhow::Error::new(err).context(format!("resolve passthrough host '{host}'")),
                    ));
                }
                Err(_) => {
                    return Err(PassthroughError::BadGateway(anyhow::anyhow!(
                        "timed out resolving passthrough host '{host}'"
                    )));
                }
            }
        }
    };

    if resolved.is_empty() {
        return Err(PassthroughError::BadGateway(anyhow::anyhow!(
            "DNS returned no addresses for '{host}'"
        )));
    }

    // Refuse the entire request if DNS returns any loopback, RFC 1918, link-local, or reserved IP.
    if resolved.iter().any(|addr| !is_globally_routable_ip(addr.ip())) {
        return Err(PassthroughError::Forbidden(
            "DNS resolved to non-globally-routable IP address",
        ));
    }

    let mut last_err: Option<io::Error> = None;
    for addr in resolved {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(PassthroughError::BadGateway(anyhow::anyhow!(
                "timed out connecting to passthrough upstream '{host}:{port}'"
            )));
        }

        let attempt = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                return Ok(None);
            }
            res = timeout(remaining, TcpStream::connect(addr)) => res,
        };

        match attempt {
            Ok(Ok(stream)) => return Ok(Some(stream)),
            Ok(Err(err)) => last_err = Some(err),
            Err(_) => {
                return Err(PassthroughError::BadGateway(anyhow::anyhow!(
                    "timed out connecting to passthrough upstream '{host}:{port}'"
                )));
            }
        }
    }

    let err = last_err
        .map(anyhow::Error::new)
        .unwrap_or_else(|| anyhow::anyhow!("failed connecting to '{host}:{port}'"));
    Err(PassthroughError::BadGateway(err))
}

struct ActivityTracker {
    started: Instant,
    last_activity_ms: AtomicU64,
}

impl ActivityTracker {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            last_activity_ms: AtomicU64::new(0),
        }
    }

    fn touch(&self) {
        let elapsed_ms = self
            .started
            .elapsed()
            .as_millis()
            .min(u64::MAX as u128) as u64;
        self.last_activity_ms.store(elapsed_ms, Ordering::Relaxed);
    }

    fn idle_duration(&self) -> Duration {
        let last = Duration::from_millis(self.last_activity_ms.load(Ordering::Relaxed));
        self.started.elapsed().saturating_sub(last)
    }
}

struct ActivityStream<'a, S> {
    inner: &'a mut S,
    tracker: Arc<ActivityTracker>,
}

impl<S: AsyncRead + Unpin> AsyncRead for ActivityStream<'_, S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let before = buf.filled().len();
        let poll = Pin::new(&mut *this.inner).poll_read(cx, buf);
        if let Poll::Ready(Ok(())) = &poll {
            if buf.filled().len() > before {
                this.tracker.touch();
            }
        }
        poll
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for ActivityStream<'_, S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let poll = Pin::new(&mut *this.inner).poll_write(cx, buf);
        if let Poll::Ready(Ok(n)) = &poll {
            if *n > 0 {
                this.tracker.touch();
            }
        }
        poll
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut *self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut *self.get_mut().inner).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let poll = Pin::new(&mut *this.inner).poll_write_vectored(cx, bufs);
        if let Poll::Ready(Ok(n)) = &poll {
            if *n > 0 {
                this.tracker.touch();
            }
        }
        poll
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

async fn wait_for_idle_timeout(tracker: Arc<ActivityTracker>, idle_timeout: Duration) {
    loop {
        let idle = tracker.idle_duration();
        if idle >= idle_timeout {
            return;
        }
        tokio::time::sleep(idle_timeout - idle).await;
    }
}

async fn copy_bidirectional_until_shutdown<A, B>(
    a: &mut A,
    b: &mut B,
    shutdown_rx: &mut watch::Receiver<bool>,
    idle_timeout: Option<Duration>,
) -> Result<()>
where
    A: AsyncRead + AsyncWrite + Unpin,
    B: AsyncRead + AsyncWrite + Unpin,
{
    match idle_timeout {
        Some(limit) => {
            let tracker = Arc::new(ActivityTracker::new());
            let mut tracked_a = ActivityStream {
                inner: a,
                tracker: Arc::clone(&tracker),
            };
            let mut tracked_b = ActivityStream {
                inner: b,
                tracker: Arc::clone(&tracker),
            };
            let timed_out = tokio::select! {
                biased;
                () = wait_for_shutdown(shutdown_rx) => true,
                () = wait_for_idle_timeout(tracker, limit) => {
                    debug!(?limit, "AGY loopback proxy passthrough tunnel closed after idle timeout");
                    true
                }
                res = tokio::io::copy_bidirectional(&mut tracked_a, &mut tracked_b) => {
                    return match res {
                        Ok(_) => Ok(()),
                        Err(err) if is_benign_disconnect(&err) => Ok(()),
                        Err(err) => Err(err.into()),
                    };
                }
            };
            if timed_out {
                let _ = timeout(ERROR_WRITE_TIMEOUT, tracked_a.shutdown()).await;
                let _ = timeout(ERROR_WRITE_TIMEOUT, tracked_b.shutdown()).await;
            }
            Ok(())
        }
        None => {
            tokio::select! {
                biased;
                () = wait_for_shutdown(shutdown_rx) => {
                    let _ = timeout(ERROR_WRITE_TIMEOUT, a.shutdown()).await;
                    let _ = timeout(ERROR_WRITE_TIMEOUT, b.shutdown()).await;
                    Ok(())
                }
                res = tokio::io::copy_bidirectional(a, b) => {
                    match res {
                        Ok(_) => Ok(()),
                        Err(err) if is_benign_disconnect(&err) => Ok(()),
                        Err(err) => Err(err.into()),
                    }
                }
            }
        }
    }
}

fn is_benign_disconnect(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::UnexpectedEof
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::NotConnected
            | io::ErrorKind::ConnectionAborted
    )
}

// ============================================================================
// HTTP CONNECT Request Reader, Parser & Host/IP Policy Guards
// ============================================================================

#[derive(Debug)]
enum ConnectHeaderReadError {
    EmptyEof,
    Truncated,
    TooLarge,
    Timeout,
    Shutdown,
    Io(io::Error),
}

async fn read_connect_header_into(
    stream: &mut TcpStream,
    buf: &mut Zeroizing<Vec<u8>>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<(Zeroizing<Vec<u8>>, Vec<u8>), ConnectHeaderReadError> {
    let deadline = Instant::now() + CONNECT_HEADER_TIMEOUT;
    buf.zeroize();
    buf.clear();
    if buf.capacity() < MAX_CONNECT_HEADER_BYTES {
        buf.reserve(MAX_CONNECT_HEADER_BYTES);
    }
    let mut chunk = Zeroizing::new([0u8; 1024]);

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ConnectHeaderReadError::Timeout);
        }

        let read_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                return Err(ConnectHeaderReadError::Shutdown);
            }
            res = timeout(remaining, stream.read(&mut chunk[..])) => res,
        };

        let n = match read_res {
            Ok(Ok(n)) => n,
            Ok(Err(err)) => return Err(ConnectHeaderReadError::Io(err)),
            Err(_) => return Err(ConnectHeaderReadError::Timeout),
        };

        if n == 0 {
            return if buf.is_empty() {
                Err(ConnectHeaderReadError::EmptyEof)
            } else {
                Err(ConnectHeaderReadError::Truncated)
            };
        }

        let search_start = buf.len().saturating_sub(3);
        buf.extend_from_slice(&chunk[..n]);

        if let Some(rel) = buf[search_start..].windows(4).position(|w| w == b"\r\n\r\n") {
            let header_end = search_start + rel + 4;
            if header_end > MAX_CONNECT_HEADER_BYTES {
                return Err(ConnectHeaderReadError::TooLarge);
            }
            let leftover = buf.split_off(header_end);
            return Ok((Zeroizing::new(std::mem::take(&mut **buf)), leftover));
        }

        if buf.len() >= MAX_CONNECT_HEADER_BYTES {
            return Err(ConnectHeaderReadError::TooLarge);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConnectRequest {
    host: String,
    port: u16,
    is_ip_literal: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpError {
    BadRequest,
    Forbidden,
    MethodNotAllowed,
    RequestTimeout,
    ExpectationFailed,
    HeaderFieldsTooLarge,
    BadGateway,
    ServiceUnavailable,
    VersionNotSupported,
}

impl HttpError {
    fn response_bytes(self) -> &'static [u8] {
        match self {
            Self::BadRequest => {
                b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::Forbidden => {
                b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::MethodNotAllowed => {
                b"HTTP/1.1 405 Method Not Allowed\r\nAllow: CONNECT\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::RequestTimeout => {
                b"HTTP/1.1 408 Request Timeout\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::ExpectationFailed => {
                b"HTTP/1.1 417 Expectation Failed\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::HeaderFieldsTooLarge => {
                b"HTTP/1.1 431 Request Header Fields Too Large\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::BadGateway => {
                b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::ServiceUnavailable => {
                b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
            Self::VersionNotSupported => {
                b"HTTP/1.1 505 HTTP Version Not Supported\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            }
        }
    }
}

fn parse_connect_request(header_bytes: &[u8]) -> std::result::Result<ConnectRequest, HttpError> {
    let raw = header_bytes
        .strip_suffix(b"\r\n\r\n")
        .ok_or(HttpError::BadRequest)?;
    let text = std::str::from_utf8(raw).map_err(|_| HttpError::BadRequest)?;

    let mut lines = text.split("\r\n");
    let request_line = lines.next().ok_or(HttpError::BadRequest)?;
    if request_line.is_empty()
        || request_line
            .bytes()
            .any(|b| b == b'\r' || b == b'\n' || b == 0)
    {
        return Err(HttpError::BadRequest);
    }

    // Validate header lines strictly (no bare CR/LF/NUL, valid token header names), validate
    // `Host` cardinality/syntax per RFC 9112 §3.2 (`[R14-Proxy-L3]`), and reject any
    // `Transfer-Encoding` or malformed, conflicting, or nonzero `Content-Length` on outer CONNECT
    // per RFC 9110 §9.3.6 & RFC 9112 §6.3 (`[R15-Proxy-M5]`).
    let mut host_count = 0usize;
    for line in lines {
        if line.is_empty()
            || line
                .bytes()
                .any(|b| b == b'\r' || b == b'\n' || b == 0)
        {
            return Err(HttpError::BadRequest);
        }
        let (name, value) = line.split_once(':').ok_or(HttpError::BadRequest)?;
        if name.is_empty() || !name.bytes().all(is_http_tchar) {
            return Err(HttpError::BadRequest);
        }
        if value
            .bytes()
            .any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return Err(HttpError::BadRequest);
        }
        if name.eq_ignore_ascii_case("host") {
            host_count += 1;
            if host_count > 1 {
                return Err(HttpError::BadRequest);
            }
            crate::http::parse_host_port(trim_http_ows(value)).map_err(|_| HttpError::BadRequest)?;
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpError::BadRequest);
        } else if name.eq_ignore_ascii_case("content-length") {
            let trimmed = trim_http_ows(value);
            if trimmed.is_empty() {
                return Err(HttpError::BadRequest);
            }
            for part in trimmed.split(',') {
                let item = trim_http_ows(part);
                if item.is_empty() || !item.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(HttpError::BadRequest);
                }
                let parsed = item.parse::<usize>().map_err(|_| HttpError::BadRequest)?;
                if parsed != 0 {
                    return Err(HttpError::BadRequest);
                }
            }
        }
    }

    let mut parts = request_line.split(' ');
    let method = parts.next().ok_or(HttpError::BadRequest)?;
    let target = parts.next().ok_or(HttpError::BadRequest)?;
    let version = parts.next().ok_or(HttpError::BadRequest)?;
    if parts.next().is_some() || method.is_empty() || target.is_empty() || version.is_empty() {
        return Err(HttpError::BadRequest);
    }

    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return if version.starts_with("HTTP/") {
            Err(HttpError::VersionNotSupported)
        } else {
            Err(HttpError::BadRequest)
        };
    }

    if version == "HTTP/1.1" && host_count != 1 {
        return Err(HttpError::BadRequest);
    }

    if method != "CONNECT" {
        return Err(HttpError::MethodNotAllowed);
    }

    parse_connect_authority(target)
}

fn parse_connect_authority(target: &str) -> std::result::Result<ConnectRequest, HttpError> {
    if target.is_empty()
        || target.bytes().any(|b| {
            b <= 0x20
                || b >= 0x7f
                || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#')
        })
    {
        return Err(HttpError::BadRequest);
    }

    if let Some(rest) = target.strip_prefix('[') {
        let (host_inner, port_part) = rest.split_once("]:").ok_or(HttpError::BadRequest)?;
        let port = parse_strict_port(port_part)?;
        if host_inner.parse::<Ipv6Addr>().is_err() {
            return Err(HttpError::BadRequest);
        }
        return Ok(ConnectRequest {
            host: host_inner.to_string(),
            port,
            is_ip_literal: true,
        });
    }

    let (host, port_part) = target.rsplit_once(':').ok_or(HttpError::BadRequest)?;
    if host.is_empty() || host.contains(':') || host.contains('[') || host.contains(']') {
        return Err(HttpError::BadRequest);
    }
    let port = parse_strict_port(port_part)?;

    if host.parse::<Ipv4Addr>().is_ok() {
        return Ok(ConnectRequest {
            host: host.to_string(),
            port,
            is_ip_literal: true,
        });
    }

    if !is_valid_dns_hostname(host) {
        return Err(HttpError::BadRequest);
    }

    Ok(ConnectRequest {
        host: host.to_ascii_lowercase(),
        port,
        is_ip_literal: false,
    })
}

fn parse_strict_port(raw: &str) -> std::result::Result<u16, HttpError> {
    if raw.is_empty() || raw.len() > 5 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(HttpError::BadRequest);
    }
    let port = raw.parse::<u16>().map_err(|_| HttpError::BadRequest)?;
    if port == 0 {
        return Err(HttpError::BadRequest);
    }
    Ok(port)
}

fn validate_target_host(target_host: &str) -> Result<String> {
    if target_host.parse::<IpAddr>().is_ok() || !is_valid_dns_hostname(target_host) {
        bail!("invalid target_host '{target_host}': expected a valid ASCII DNS hostname");
    }
    Ok(target_host.to_ascii_lowercase())
}

fn is_valid_dns_hostname(host: &str) -> bool {
    if host.is_empty()
        || host.len() > 253
        || host.starts_with('.')
        || host.ends_with('.')
    {
        return false;
    }

    host.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

fn is_denied_inference_passthrough_host(lower: &str) -> bool {
    const DENIED_SUBSTRINGS: &[&str] = &[
        "cloudcode-pa",
        "generativelanguage",
        "aiplatform",
        "cloudaicompanion",
        "gemini",
        "aistudio",
        "clients6",
        ".rep.",
        ".mtls.",
        ".sandbox.",
    ];
    DENIED_SUBSTRINGS.iter().any(|needle| lower.contains(needle))
}

fn is_allowed_passthrough_host(host: &str) -> bool {
    if host.parse::<IpAddr>().is_ok() || !is_valid_dns_hostname(host) {
        return false;
    }
    let lower = host.to_ascii_lowercase();
    if is_denied_inference_passthrough_host(&lower) {
        return false;
    }
    ALLOWED_PASSTHROUGH_HOSTS.contains(&lower.as_str())
}

pub(crate) fn is_globally_routable_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_globally_routable_v4(v4),
        IpAddr::V6(v6) => is_globally_routable_v6(v6),
    }
}

fn is_globally_routable_v4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    // 0.0.0.0/8 (this network)
    if o[0] == 0 {
        return false;
    }
    // 10.0.0.0/8 (RFC 1918 private)
    if o[0] == 10 {
        return false;
    }
    // 100.64.0.0/10 (RFC 6598 CGNAT / shared address space)
    if o[0] == 100 && (o[1] & 0xc0) == 64 {
        return false;
    }
    // 127.0.0.0/8 (loopback)
    if o[0] == 127 {
        return false;
    }
    // 169.254.0.0/16 (link-local & cloud metadata 169.254.169.254)
    if o[0] == 169 && o[1] == 254 {
        return false;
    }
    // 172.16.0.0/12 (RFC 1918 private)
    if o[0] == 172 && (o[1] & 0xf0) == 16 {
        return false;
    }
    // 192.0.0.0/24 (IETF protocol assignments) & 192.0.2.0/24 (TEST-NET-1)
    if o[0] == 192 && o[1] == 0 && (o[2] == 0 || o[2] == 2) {
        return false;
    }
    // 192.88.99.0/24 (RFC 7526 deprecated 6to4 relay anycast)
    if o[0] == 192 && o[1] == 88 && o[2] == 99 {
        return false;
    }
    // 192.168.0.0/16 (RFC 1918 private)
    if o[0] == 192 && o[1] == 168 {
        return false;
    }
    // 198.18.0.0/15 (benchmarking) & 198.51.100.0/24 (TEST-NET-2)
    if o[0] == 198 && ((o[1] & 0xfe) == 18 || (o[1] == 51 && o[2] == 100)) {
        return false;
    }
    // 203.0.113.0/24 (TEST-NET-3)
    if o[0] == 203 && o[1] == 0 && o[2] == 113 {
        return false;
    }
    // 224.0.0.0/4 (multicast) & 240.0.0.0/4 (reserved + 255.255.255.255 broadcast)
    if o[0] >= 224 {
        return false;
    }
    true
}

fn is_globally_routable_v6(v6: Ipv6Addr) -> bool {
    let segs = v6.segments();
    // Only allow IANA Global Unicast range (2000::/3). This automatically rejects ::, ::1,
    // IPv4-mapped ::ffff:0:0/96, NAT64 64:ff9b::/96, ULA fc00::/7, link-local fe80::/10,
    // and multicast ff00::/8.
    if (segs[0] & 0xe000) != 0x2000 {
        return false;
    }
    // Exclude 2002::/16 (RFC 3056 / RFC 6890 6to4 embedded IPv4 addresses).
    if segs[0] == 0x2002 {
        return false;
    }
    // Exclude 2001::/23 (IETF protocol assignments: Teredo 2001::/32, benchmarking 2001:2::/48,
    // ORCHID 2001:10::/28, ORCHIDv2 2001:20::/28, etc.).
    if segs[0] == 0x2001 && segs[1] <= 0x01ff {
        return false;
    }
    // Exclude 2001:db8::/32 (RFC 3849 documentation).
    if segs[0] == 0x2001 && segs[1] == 0x0db8 {
        return false;
    }
    // Exclude 3fff::/20 (RFC 9637 documentation).
    if segs[0] == 0x3fff && (segs[1] & 0xf000) == 0 {
        return false;
    }
    true
}

// ============================================================================
// Prefixed Async Stream (preserves any pipelined bytes read past `\r\n\r\n`)
// ============================================================================

struct PrefixedStream<S> {
    prefix: Vec<u8>,
    offset: usize,
    inner: S,
}

impl<S> PrefixedStream<S> {
    fn new(prefix: Vec<u8>, inner: S) -> Self {
        Self {
            prefix,
            offset: 0,
            inner,
        }
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for PrefixedStream<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.offset < this.prefix.len() {
            let remaining = &this.prefix[this.offset..];
            let to_copy = remaining.len().min(buf.remaining());
            buf.put_slice(&remaining[..to_copy]);
            this.offset += to_copy;
            if this.offset == this.prefix.len() {
                this.prefix = Vec::new();
                this.offset = 0;
            }
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut this.inner).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for PrefixedStream<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use tokio::sync::Notify;

    use crate::http::read_http_request;

    use super::*;

    #[tokio::test]
    async fn parsed_head_survives_continue_and_trailers_for_forwarding() -> Result<()> {
        let raw = b"POST /v1internal:countTokens HTTP/1.1\r\nHost: demo.invalid:443\r\n\
            Expect: 100-continue\r\nTransfer-Encoding: chunked\r\nConnection: close, X-Hop\r\n\
            X-Hop: omit\r\nX-End: keep\r\n\r\n";
        let temp = TestTempDir::new("parsed-head")?;
        let addr = "127.0.0.1:0".parse()?;
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let events = recorded.clone();
        let recorder: CredentialHeadRecorder = Arc::new(move |head, response| {
            assert!(!response);
            events.lock().unwrap().push(head.to_vec());
            Ok(())
        });
        let events = recorded.clone();
        let validator: DirectRequestValidator = Arc::new(move |head, body| {
            assert_eq!(events.lock().unwrap().len(), 3);
            assert_eq!(body, b"{}");
            assert_eq!(
                head,
                b"POST /v1internal:countTokens HTTP/1.1\r\nHost: demo.invalid:443\r\n\
                X-End: keep\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"
            );
            events.lock().unwrap().push(head.to_vec());
            bail!("stop before upstream connection")
        });
        let (bundle, guard, state) = AgyLoopbackProxy::prepare_state(
            "demo.invalid",
            addr,
            &temp.path,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
            None,
            Some(recorder),
            Some(validator),
        )
        .await?;
        let connector = build_test_tls_connector(&fs::read_to_string(&bundle)?)?;
        let (client, server) = tokio::io::duplex(16 * 1024);
        let (mut client, server) = tokio::try_join!(
            connector.connect(ServerName::try_from("demo.invalid")?, client),
            state.tls_acceptor.accept(server),
        )?;
        let (_shutdown, mut rx) = watch::channel(false);
        let upload = async {
            client.write_all(raw).await?;
            let mut interim = [0; 25];
            client.read_exact(&mut interim).await?;
            assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
            assert_eq!(recorded.lock().unwrap().as_slice(), [raw.as_slice()]);
            client
                .write_all(b"2\r\n{}\r\n0\r\nX-First: a\r\nX-Last: b\r\n\r\n")
                .await?;
            let mut response = Vec::new();
            client.read_to_end(&mut response).await?;
            assert!(response.starts_with(b"HTTP/1.1 403 "));
            Ok::<_, anyhow::Error>(())
        };
        let serve = handle_target_tls_connection(server, addr, Arc::new(state), &mut rx);
        timeout(Duration::from_secs(5), async {
            tokio::try_join!(upload, serve)
        })
        .await??;
        let recorded = recorded.lock().unwrap();
        assert_eq!(
            recorded.len(),
            4,
            "expected head, two trailers, then validator"
        );
        assert_eq!(
            &recorded[1..3],
            [
                b"POST / HTTP/1.1\r\nX-First: a\r\n\r\n".as_slice(),
                b"POST / HTTP/1.1\r\nX-Last: b\r\n\r\n".as_slice(),
            ]
        );
        drop(guard);
        assert!(!bundle.exists());
        Ok(())
    }

    struct TestTempDir {
        path: PathBuf,
    }

    impl TestTempDir {
        fn new(label: &str) -> Result<Self> {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "noldor-{label}-{}-{nanos}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path)?;
            #[cfg(unix)]
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
            Ok(Self { path })
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    async fn read_http_headers(stream: &mut TcpStream) -> Result<String> {
        let mut buf = Vec::with_capacity(256);
        let mut byte = [0u8; 1];
        loop {
            let n = timeout(Duration::from_secs(5), stream.read(&mut byte))
                .await
                .context("timed out reading HTTP proxy response")??;
            if n == 0 {
                break;
            }
            buf.push(byte[0]);
            if buf.ends_with(b"\r\n\r\n") {
                break;
            }
            if buf.len() > 8192 {
                bail!("proxy response headers unexpectedly large");
            }
        }
        Ok(String::from_utf8(buf)?)
    }

    async fn send_raw_and_read_status_line(addr: SocketAddr, request: &[u8]) -> Result<String> {
        let mut stream = TcpStream::connect(addr).await?;
        stream.write_all(request).await?;
        stream.flush().await?;
        let headers = read_http_headers(&mut stream).await?;
        let first_line = headers.lines().next().unwrap_or_default().to_string();
        Ok(first_line)
    }

    #[tokio::test]
    async fn test_agy_loopback_proxy_terminates_target_and_forwards_to_relay() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-e2e")?;

        let client_request = concat!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Content-Type: application/json\r\n",
            "Content-Length: 17\r\n",
            "Connection: close\r\n",
            "\r\n",
            "{\"prompt\":\"ping\"}",
        );
        // [R6-H-M6] Route 1 consumes incoming hop-by-hop `Connection` options and emits local
        // `Connection: keep-alive` toward the local relay.
        let expected_request = concat!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Content-Type: application/json\r\n",
            "Content-Length: 17\r\n",
            "Connection: keep-alive\r\n",
            "\r\n",
            "{\"prompt\":\"ping\"}",
        );
        let expected_response = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: application/json\r\n",
            "Content-Length: 16\r\n",
            "Connection: close\r\n",
            "\r\n",
            "{\"reply\":\"pong\"}",
        );

        // Start a dummy plaintext HTTP/1.1 relay on 127.0.0.1:0.
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let expected_req_len = expected_request.len();
        let relay_task = tokio::spawn(async move {
            let (mut relay_conn, _) = relay_listener.accept().await?;
            let mut received = vec![0u8; expected_req_len];
            relay_conn.read_exact(&mut received).await?;
            relay_conn.write_all(expected_response.as_bytes()).await?;
            relay_conn.flush().await?;
            relay_conn.shutdown().await?;
            Ok::<Vec<u8>, anyhow::Error>(received)
        });

        // Start AgyLoopbackProxy targeting daily-cloudcode-pa.googleapis.com.
        let proxy =
            AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, relay_addr, temp_dir.path()).await?;

        assert_eq!(proxy.target_host(), DEFAULT_AGY_UPSTREAM_HOST);
        assert_eq!(proxy.proxy_url(), format!("http://{}", proxy.proxy_addr()));
        assert!(proxy.ca_bundle_path().is_file());

        #[cfg(unix)]
        {
            let mode = fs::metadata(proxy.ca_bundle_path())?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "ca-bundle.pem must have 0o600 permissions");
        }

        // 1. Establish HTTP CONNECT tunnel to daily-cloudcode-pa.googleapis.com:443.
        let mut client_tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        let connect_req = format!(
            "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\
             \r\n"
        );
        client_tcp.write_all(connect_req.as_bytes()).await?;
        client_tcp.flush().await?;

        let connect_resp = read_http_headers(&mut client_tcp).await?;
        assert!(
            connect_resp.starts_with("HTTP/1.1 200 Connection Established\r\n"),
            "unexpected CONNECT response: {connect_resp:?}"
        );

        // 2. Build a real tokio_rustls::TlsConnector trusting ONLY proxy.ca_bundle_path().
        let mut root_store = RootCertStore::empty();
        let bundle_certs: Vec<CertificateDer<'static>> =
            CertificateDer::pem_file_iter(proxy.ca_bundle_path())
                .context("open generated ca-bundle.pem")?
                .filter_map(|item| item.ok())
                .collect();
        let (added_roots, _ignored) = root_store.add_parsable_certificates(bundle_certs);
        assert!(
            added_roots >= 1,
            "ca-bundle.pem must contain at least the ephemeral loopback CA"
        );

        #[allow(deprecated)]
        let client_provider = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());
        let mut client_config = ClientConfig::builder_with_provider(client_provider)
            .with_safe_default_protocol_versions()?
            .with_root_certificates(root_store)
            .with_no_client_auth();
        // Offer h2 + http/1.1 to prove the loopback terminator pins ALPN to http/1.1.
        client_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let connector = TlsConnector::from(Arc::new(client_config));

        let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string())
            .map_err(|_| anyhow::anyhow!("invalid test server name"))?;
        let mut tls_stream = connector
            .connect(server_name, client_tcp)
            .await
            .context("TLS handshake with AgyLoopbackProxy failed")?;

        assert_eq!(
            tls_stream.get_ref().1.alpn_protocol(),
            Some(b"http/1.1".as_slice()),
            "loopback proxy must negotiate http/1.1 ALPN"
        );

        // 3. Send an HTTP/1.1 request over the loopback TLS tunnel and verify exact round-trip.
        tls_stream.write_all(client_request.as_bytes()).await?;
        tls_stream.flush().await?;

        let mut received_response = Vec::new();
        timeout(
            Duration::from_secs(5),
            tls_stream.read_to_end(&mut received_response),
        )
        .await
        .context("timed out reading relayed HTTP/1.1 response")??;
        let _ = tls_stream.shutdown().await;

        assert_eq!(
            String::from_utf8(received_response)?,
            expected_response,
            "client must receive exact HTTP/1.1 response from relay"
        );

        let received_at_relay = timeout(Duration::from_secs(5), relay_task)
            .await
            .context("timed out waiting for dummy relay task")?
            .context("dummy relay task panicked")??;
        assert_eq!(
            String::from_utf8(received_at_relay)?,
            expected_request,
            "relay must receive exact decrypted HTTP/1.1 request"
        );

        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_agy_loopback_proxy_rejects_ssrf_and_non_connect() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-reject")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;
        let proxy = AgyLoopbackProxy::start(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
        )
        .await?;

        let mut blocked = TcpStream::connect(proxy.proxy_addr()).await?;
        blocked
            .write_all(b"CONNECT assets.invalid:443 HTTP/1.1\r\nHost: assets.invalid:443\r\n\r\n")
            .await?;
        let headers = read_http_headers(&mut blocked).await?;
        assert!(headers.starts_with("HTTP/1.1 403 Forbidden\r\n"));
        let mut body = String::new();
        timeout(Duration::from_secs(5), blocked.read_to_string(&mut body)).await??;
        assert!(headers.contains(&format!("Content-Length: {}\r\n", body.len())));
        assert!(
            body.contains("intentionally blocks non-allowlisted CONNECT hosts in attested mode")
        );
        assert!(body.contains("use noldor relay or local allowlisted tooling"));
        assert!(!body.contains("assets.invalid"));

        // Cloud metadata SSRF on port 80 -> 403 Forbidden.
        let status = send_raw_and_read_status_line(
            proxy.proxy_addr(),
            b"CONNECT 169.254.169.254:80 HTTP/1.1\r\nHost: 169.254.169.254:80\r\n\r\n",
        )
        .await?;
        assert!(
            status.starts_with("HTTP/1.1 403 "),
            "expected 403 for SSRF IP/port, got: {status:?}"
        );

        // Non-CONNECT HTTP method -> 405 Method Not Allowed.
        let status = send_raw_and_read_status_line(
            proxy.proxy_addr(),
            b"GET / HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com\r\n\r\n",
        )
        .await?;
        assert!(
            status.starts_with("HTTP/1.1 405 "),
            "expected 405 for GET /, got: {status:?}"
        );

        // Loopback IPv4 & IPv6 literals on port 443, non-allowlisted / removed Google hosts
        // (exfil/telemetry surface), and sibling Google inference endpoints -> 403 Forbidden.
        for bad_target in [
            "127.0.0.1:443",
            "[::1]:443",
            "evil.example.com:443",
            "evilgoogle.com:443",
            "daily-cloudcode-pa.googleapis.com:80",
            "www.googleapis.com:8443",
            "play.googleapis.com:443",
            "clientservices.googleapis.com:443",
            "firebaseinstallations.googleapis.com:443",
            "sts.googleapis.com:443",
            "iamcredentials.googleapis.com:443",
            "openidconnect.googleapis.com:443",
            "cloudcode-pa.googleapis.com:443",
            "generativelanguage.googleapis.com:443",
            "us-central1-aiplatform.googleapis.com:443",
            "aiplatform.us-central1.rep.googleapis.com:443",
            "generativelanguage.mtls.googleapis.com:443",
            "drive.googleapis.com:443",
            "autopush-cloudcode-pa.googleapis.com:443",
        ] {
            let req = format!("CONNECT {bad_target} HTTP/1.1\r\nHost: {bad_target}\r\n\r\n");
            let status = send_raw_and_read_status_line(proxy.proxy_addr(), req.as_bytes()).await?;
            assert!(
                status.starts_with("HTTP/1.1 403 "),
                "expected 403 for CONNECT {bad_target}, got: {status:?}"
            );
        }

        // Missing port -> 400 Bad Request.
        let status = send_raw_and_read_status_line(
            proxy.proxy_addr(),
            b"CONNECT daily-cloudcode-pa.googleapis.com HTTP/1.1\r\n\r\n",
        )
        .await?;
        assert!(
            status.starts_with("HTTP/1.1 400 "),
            "expected 400 for missing port, got: {status:?}"
        );

        // Oversized header (> 16 KiB) -> 431 Request Header Fields Too Large.
        let padding = "a".repeat(MAX_CONNECT_HEADER_BYTES + 64);
        let oversized = format!(
            "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nX-Pad: {padding}\r\n\r\n"
        );
        let status = send_raw_and_read_status_line(proxy.proxy_addr(), oversized.as_bytes()).await?;
        assert!(
            status.starts_with("HTTP/1.1 431 "),
            "expected 431 for >16 KiB header, got: {status:?}"
        );

        proxy.shutdown();
        Ok(())
    }

    #[test]
    fn test_passthrough_allowlist_and_ip_ssrf_guards() {
        assert_eq!(
            ALLOWED_PASSTHROUGH_HOSTS,
            &["accounts.google.com"],
            "passthrough allowlist must stay minimized strictly to dedicated Google Account auth origins (www.googleapis.com and oauth2.googleapis.com use inspected OAuth routes)"
        );

        for allowed in [
            "accounts.google.com",
            "ACCOUNTS.GOOGLE.COM",
        ] {
            assert!(
                is_allowed_passthrough_host(allowed),
                "expected allowlisted host {allowed} to be allowed"
            );
        }

        for blocked_host in [
            // OAuth origins handled via inspected TLS routes (never blind passthrough):
            "www.googleapis.com",
            "WWW.GOOGLEAPIS.COM",
            "oauth2.googleapis.com",
            "OAUTH2.GOOGLEAPIS.COM",
            // Removed non-OAuth / telemetry / broad-API Google hosts:
            "play.googleapis.com",
            "clientservices.googleapis.com",
            "firebaseinstallations.googleapis.com",
            "sts.googleapis.com",
            "iamcredentials.googleapis.com",
            "openidconnect.googleapis.com",
            // Other disallowed hosts & malformed names:
            "api.googleapis.com",
            "drive.googleapis.com",
            "storage.googleapis.com",
            "mail.google.com",
            "evilgoogle.com",
            "evil-googleapis.com",
            ".googleapis.com",
            "oauth2.googleapis.com.",
            "www.googleapis.com.",
            "169.254.169.254",
            "127.0.0.1",
            "localhost",
        ] {
            assert!(
                !is_allowed_passthrough_host(blocked_host),
                "expected non-allowlisted host {blocked_host} to be rejected"
            );
        }

        assert!(is_globally_routable_ip("142.250.190.78".parse().unwrap()));
        assert!(is_globally_routable_ip(
            "2607:f8b0:4005:80b::200e".parse().unwrap()
        ));
        assert!(is_globally_routable_ip(
            "2001:4860:4860::8888".parse().unwrap()
        ));
        assert!(is_globally_routable_ip("2001:200::1".parse().unwrap()));
        assert!(is_globally_routable_ip("3fff:1000::1".parse().unwrap()));

        for blocked in [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "192.0.0.1",
            "192.0.2.1",
            "192.88.99.1",
            "192.88.99.254",
            "192.168.1.1",
            "198.18.0.1",
            "198.51.100.1",
            "203.0.113.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "64:ff9b::127.0.0.1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
            // 2002::/16 (6to4)
            "2002::1",
            "2002:7f00:1::1",
            "2002:a9fe:a9fe::1",
            // 2001::/23 (Teredo, benchmarking, ORCHID/ORCHIDv2)
            "2001::1",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "2001:2::1",
            "2001:10::1",
            "2001:20::1",
            "2001:1ff:ffff::1",
            // 2001:db8::/32 & 3fff::/20 (documentation)
            "2001:db8::1",
            "3fff::1",
            "3fff:fff::1",
        ] {
            assert!(
                !is_globally_routable_ip(blocked.parse().unwrap()),
                "expected {blocked} to be rejected as non-globally-routable"
            );
        }
    }

    #[test]
    fn test_passthrough_denies_sibling_inference_endpoints() {
        // Strictly minimized Google Account auth host remains allowed in raw passthrough
        // (oauth2.googleapis.com and www.googleapis.com use inspected TLS routes).
        for allowed in ["accounts.google.com"] {
            assert!(
                is_allowed_passthrough_host(allowed),
                "expected {allowed} to remain allowed for passthrough"
            );
        }

        // Previously allowed non-OAuth / telemetry / broad-API Google hosts, plus sibling Google
        // model-inference, regional/rep/mtls/sandbox, and unrelated Google APIs MUST be denied
        // in passthrough so `agy` cannot exfiltrate data or silently bypass attestation.
        for denied in [
            "play.googleapis.com",
            "clientservices.googleapis.com",
            "firebaseinstallations.googleapis.com",
            "sts.googleapis.com",
            "iamcredentials.googleapis.com",
            "openidconnect.googleapis.com",
            "cloudcode-pa.googleapis.com",
            "CLOUDCODE-PA.GOOGLEAPIS.COM",
            "daily-cloudcode-pa.googleapis.com",
            "autopush-cloudcode-pa.googleapis.com",
            "sub.cloudcode-pa.googleapis.com",
            "generativelanguage.googleapis.com",
            "GENERATIVELANGUAGE.GOOGLEAPIS.COM",
            "staging-generativelanguage.googleapis.com",
            "sub.generativelanguage.googleapis.com",
            "aiplatform.googleapis.com",
            "us-central1-aiplatform.googleapis.com",
            "europe-west4-aiplatform.googleapis.com",
            "global.aiplatform.googleapis.com",
            "aiplatform.us-central1.rep.googleapis.com",
            "aiplatform.googleapis.com.mtls.googleapis.com",
            "oauth2.mtls.googleapis.com",
            "foo.sandbox.googleapis.com",
            "cloudaicompanion.googleapis.com",
            "gemini.google.com",
            "aistudio.google.com",
            "clients6.google.com",
            "drive.googleapis.com",
        ] {
            assert!(
                !is_allowed_passthrough_host(denied),
                "expected host {denied} to be rejected by passthrough"
            );
        }

        // Verify defense-in-depth substring denylist independently.
        for denied_sub in [
            "aiplatform.us-central1.rep.googleapis.com",
            "oauth2.mtls.googleapis.com",
            "foo.sandbox.googleapis.com",
            "cloudaicompanion.googleapis.com",
            "gemini.google.com",
            "aistudio.google.com",
            "clients6.google.com",
        ] {
            assert!(
                is_denied_inference_passthrough_host(&denied_sub.to_ascii_lowercase()),
                "expected {denied_sub} to match defense-in-depth denylist"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_ca_bundle_and_cert_dir_reject_symlinks() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = TestTempDir::new("agy-proxy-symlink")?;
        let real_dir = root.path().join("real-certs");
        fs::create_dir_all(&real_dir)?;
        fs::set_permissions(&real_dir, fs::Permissions::from_mode(0o700))?;

        // 1. Symlinked cert_dir (both to existing dir and trailing-slash form) MUST be rejected.
        let dir_link = root.path().join("cert-dir-link");
        symlink(&real_dir, &dir_link)?;
        assert!(
            write_ca_bundle(&dir_link, "-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----\n")
                .is_err(),
            "write_ca_bundle must reject symlinked cert_dir"
        );
        let dir_link_trailing = PathBuf::from(format!("{}/", dir_link.display()));
        assert!(
            ensure_cert_dir(&dir_link_trailing).is_err(),
            "ensure_cert_dir must reject symlinked cert_dir even with trailing slash"
        );

        // 2. Dangling symlinked cert_dir MUST be rejected.
        let dangling_dir_link = root.path().join("dangling-cert-dir-link");
        symlink(root.path().join("does-not-exist"), &dangling_dir_link)?;
        assert!(
            ensure_cert_dir(&dangling_dir_link).is_err(),
            "ensure_cert_dir must reject dangling symlinked cert_dir"
        );

        // 3. Symlinked ca-bundle.pem pointing to an existing sentinel file MUST be rejected
        //    without modifying the sentinel target!
        let sentinel = root.path().join("sentinel.txt");
        fs::write(&sentinel, b"DO_NOT_OVERWRITE")?;
        let bundle_dir = root.path().join("bundle-dir");
        fs::create_dir_all(&bundle_dir)?;
        fs::set_permissions(&bundle_dir, fs::Permissions::from_mode(0o700))?;
        let bundle_link = bundle_dir.join(CA_BUNDLE_FILENAME);
        symlink(&sentinel, &bundle_link)?;

        assert!(
            write_ca_bundle_with_filename(
                &bundle_dir,
                CA_BUNDLE_FILENAME,
                "-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----\n"
            )
            .is_err(),
            "write_ca_bundle_with_filename must reject symlinked destination CA bundle"
        );
        assert!(
            write_private_file(&bundle_link, b"evil").is_err(),
            "write_private_file must reject symlink target"
        );
        assert_eq!(
            fs::read(&sentinel)?,
            b"DO_NOT_OVERWRITE",
            "symlink target file must remain completely untouched"
        );

        // 4. Dangling symlinked ca-bundle.pem MUST also be rejected.
        let dangling_dir = root.path().join("dangling-bundle-dir");
        fs::create_dir_all(&dangling_dir)?;
        let dangling_target = root.path().join("never-created.txt");
        let dangling_bundle = dangling_dir.join(CA_BUNDLE_FILENAME);
        symlink(&dangling_target, &dangling_bundle)?;
        assert!(
            write_private_file(&dangling_bundle, b"evil").is_err(),
            "write_private_file must reject dangling symlink"
        );
        assert!(!dangling_target.exists());

        // 5. Regular existing ca-bundle.pem is cleanly replaced with 0o600 permissions.
        let regular_dir = root.path().join("regular-dir");
        fs::create_dir_all(&regular_dir)?;
        let regular_file = regular_dir.join(CA_BUNDLE_FILENAME);
        write_private_file(&regular_file, b"first")?;
        write_private_file(&regular_file, b"second")?;
        assert_eq!(fs::read(&regular_file)?, b"second");
        let mode = fs::symlink_metadata(&regular_file)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_ensure_cert_dir_rejects_insecure_permissions() -> Result<()> {
        let root = TestTempDir::new("agy-proxy-perms")?;

        for bad_mode in [0o777, 0o770, 0o755, 0o750, 0o707, 0o705] {
            let dir = root.path().join(format!("dir-{bad_mode:o}"));
            fs::create_dir(&dir)?;
            fs::set_permissions(&dir, fs::Permissions::from_mode(bad_mode))?;
            let err = ensure_cert_dir(&dir)
                .err()
                .expect("insecure cert_dir mode must be rejected");
            assert!(
                err.to_string().contains("insecure permissions"),
                "unexpected error for mode {bad_mode:04o}: {err}"
            );
        }

        // Strict 0o700 owned by current user succeeds.
        let ok_dir = root.path().join("dir-0700");
        fs::create_dir(&ok_dir)?;
        fs::set_permissions(&ok_dir, fs::Permissions::from_mode(0o700))?;
        ensure_cert_dir(&ok_dir)?;

        // Freshly created cert_dir receives strict 0o700 and passes verification.
        let created_dir = root.path().join("fresh-cert-dir");
        ensure_cert_dir(&created_dir)?;
        let mode = fs::symlink_metadata(&created_dir)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);

        Ok(())
    }

    #[tokio::test]
    async fn test_passthrough_idle_timeout_closes_stalled_tunnel() -> Result<()> {
        let (mut a_local, _a_remote) = tokio::io::duplex(1024);
        let (mut b_local, _b_remote) = tokio::io::duplex(1024);
        let (_shutdown_tx, mut shutdown_rx) = watch::channel(false);

        // Neither peer sends bytes: idle timeout MUST terminate the tunnel promptly.
        let start = Instant::now();
        timeout(
            Duration::from_secs(2),
            copy_bidirectional_until_shutdown(
                &mut a_local,
                &mut b_local,
                &mut shutdown_rx,
                Some(Duration::from_millis(80)),
            ),
        )
        .await
        .context("idle tunnel must close before outer test deadline")??;
        assert!(
            start.elapsed() >= Duration::from_millis(60),
            "idle tunnel closed too early: {:?}",
            start.elapsed()
        );
        Ok(())
    }

    fn build_synthetic_sni_ext(host_names: &[&str]) -> Vec<u8> {
        let mut entries = Vec::new();
        for host in host_names {
            entries.push(0x00u8); // host_name
            entries.extend_from_slice(&(host.len() as u16).to_be_bytes());
            entries.extend_from_slice(host.as_bytes());
        }
        let mut ext_data = Vec::with_capacity(2 + entries.len());
        ext_data.extend_from_slice(&(entries.len() as u16).to_be_bytes());
        ext_data.extend_from_slice(&entries);
        ext_data
    }

    fn build_synthetic_client_hello_body(extensions: &[(u16, Vec<u8>)], include_ext_block: bool) -> Vec<u8> {
        let mut body = Vec::new();
        // client_version = TLS 1.2 (0x0303)
        body.extend_from_slice(&[0x03, 0x03]);
        // random (32 bytes)
        body.extend_from_slice(&[0x42; 32]);
        // session_id (0 bytes)
        body.push(0x00);
        // cipher_suites: TLS_AES_256_GCM_SHA384 (0x1302)
        body.extend_from_slice(&[0x00, 0x02, 0x13, 0x02]);
        // compression_methods: null (0x00)
        body.extend_from_slice(&[0x01, 0x00]);

        if include_ext_block {
            let mut ext_buf = Vec::new();
            for (ext_type, ext_data) in extensions {
                ext_buf.extend_from_slice(&ext_type.to_be_bytes());
                ext_buf.extend_from_slice(&(ext_data.len() as u16).to_be_bytes());
                ext_buf.extend_from_slice(ext_data);
            }
            body.extend_from_slice(&(ext_buf.len() as u16).to_be_bytes());
            body.extend_from_slice(&ext_buf);
        }
        body
    }

    fn wrap_client_hello_in_tls_records(ch_body: &[u8], split_at: Option<usize>) -> Vec<u8> {
        let mut hs = Vec::with_capacity(4 + ch_body.len());
        hs.push(0x01); // HandshakeType::ClientHello
        let len = ch_body.len();
        hs.push(((len >> 16) & 0xff) as u8);
        hs.push(((len >> 8) & 0xff) as u8);
        hs.push((len & 0xff) as u8);
        hs.extend_from_slice(ch_body);

        let mut records = Vec::new();
        let chunks: Vec<&[u8]> = match split_at {
            Some(idx) if idx > 0 && idx < hs.len() => vec![&hs[..idx], &hs[idx..]],
            _ => vec![&hs[..]],
        };
        for chunk in chunks {
            records.push(0x16); // ContentType::Handshake
            records.extend_from_slice(&[0x03, 0x01]); // legacy record version TLS 1.0
            records.extend_from_slice(&(chunk.len() as u16).to_be_bytes());
            records.extend_from_slice(chunk);
        }
        records
    }

    fn build_test_tls_connector(ca_pem: &str) -> Result<TlsConnector> {
        let mut root_store = RootCertStore::empty();
        let certs: Vec<CertificateDer<'static>> =
            CertificateDer::pem_slice_iter(ca_pem.as_bytes())
                .filter_map(|item| item.ok())
                .collect();
        let (added, _) = root_store.add_parsable_certificates(certs);
        assert!(added >= 1, "test CA PEM must contain at least one cert");

        #[allow(deprecated)]
        let provider = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());
        let mut client_config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()?
            .with_root_certificates(root_store)
            .with_no_client_auth();
        client_config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(TlsConnector::from(Arc::new(client_config)))
    }

    #[tokio::test]
    async fn test_client_hello_sni_parser_valid_and_adversarial() -> Result<()> {
        // 1. Valid synthetic TLS 1.2/1.3 ClientHello with extra extensions around SNI.
        let ch_body = build_synthetic_client_hello_body(
            &[
                (0x0017, vec![]), // extended_master_secret
                (0x0000, build_synthetic_sni_ext(&["oauth2.googleapis.com"])),
                (0x002b, vec![0x02, 0x03, 0x04]), // supported_versions = TLS 1.3
            ],
            true,
        );
        assert_eq!(parse_client_hello_sni(&ch_body)?, "oauth2.googleapis.com");

        // 2. Real tokio_rustls ClientHello generated over an in-memory duplex stream.
        let pki = generate_ephemeral_pki("accounts.google.com")?;
        let connector = build_test_tls_connector(&pki.ca_pem)?;
        let (client_io, mut server_io) = tokio::io::duplex(16 * 1024);
        let hs_task = tokio::spawn(async move {
            let sni = ServerName::try_from("accounts.google.com".to_string()).unwrap();
            let _ = connector.connect(sni, client_io).await;
        });
        let (_tx, mut rx) = watch::channel(false);
        let peeked = read_and_validate_passthrough_client_hello(
            &mut server_io,
            "accounts.google.com",
            &mut rx,
        )
        .await?
        .expect("real tokio_rustls ClientHello must validate");
        assert!(peeked.len() > 40);
        drop(server_io);
        let _ = hs_task.await;

        // 3. Fragmented 2-record ClientHello succeeds when SNI matches and fails when mismatched.
        let frag = wrap_client_hello_in_tls_records(&ch_body, Some(19));
        let (mut c_ok, mut s_ok) = tokio::io::duplex(4096);
        c_ok.write_all(&frag).await?;
        let got = read_and_validate_passthrough_client_hello(
            &mut s_ok,
            "OAUTH2.GOOGLEAPIS.COM",
            &mut rx,
        )
        .await?
        .expect("fragmented ClientHello with matching SNI must succeed");
        assert_eq!(got, frag);

        let (mut c_bad, mut s_bad) = tokio::io::duplex(4096);
        c_bad.write_all(&frag).await?;
        assert!(
            read_and_validate_passthrough_client_hello(
                &mut s_bad,
                "accounts.google.com",
                &mut rx,
            )
            .await
            .is_err(),
            "mismatched SNI must fail closed"
        );

        // 4. Adversarial/malformed ClientHello bodies MUST all fail closed.
        // No extensions at all:
        let no_ext = build_synthetic_client_hello_body(&[], false);
        assert!(parse_client_hello_sni(&no_ext).is_err());

        // Extensions present but no SNI extension:
        let no_sni = build_synthetic_client_hello_body(&[(0x002b, vec![0x02, 0x03, 0x04])], true);
        assert!(parse_client_hello_sni(&no_sni).is_err());

        // Duplicate server_name extension (0x0000):
        let dup_ext = build_synthetic_client_hello_body(
            &[
                (0x0000, build_synthetic_sni_ext(&["oauth2.googleapis.com"])),
                (
                    0x0000,
                    build_synthetic_sni_ext(&["daily-cloudcode-pa.googleapis.com"]),
                ),
            ],
            true,
        );
        assert!(parse_client_hello_sni(&dup_ext).is_err());

        // Duplicate host_name entry inside single server_name extension:
        let dup_name = build_synthetic_client_hello_body(
            &[(
                0x0000,
                build_synthetic_sni_ext(&[
                    "oauth2.googleapis.com",
                    "daily-cloudcode-pa.googleapis.com",
                ]),
            )],
            true,
        );
        assert!(parse_client_hello_sni(&dup_name).is_err());

        // IP literal in SNI:
        let ip_sni = build_synthetic_client_hello_body(
            &[(0x0000, build_synthetic_sni_ext(&["142.250.190.78"]))],
            true,
        );
        assert!(parse_client_hello_sni(&ip_sni).is_err());

        // Trailing dot / invalid DNS name in SNI:
        let dot_sni = build_synthetic_client_hello_body(
            &[(0x0000, build_synthetic_sni_ext(&["oauth2.googleapis.com."]))],
            true,
        );
        assert!(parse_client_hello_sni(&dot_sni).is_err());

        // Trailing garbage after extensions:
        let mut trailing = ch_body.clone();
        trailing.push(0x00);
        assert!(parse_client_hello_sni(&trailing).is_err());

        // Non-TLS plaintext bytes on passthrough stream:
        let (mut c_plain, mut s_plain) = tokio::io::duplex(256);
        c_plain
            .write_all(b"GET / HTTP/1.1\r\nHost: oauth2.googleapis.com\r\n\r\n")
            .await?;
        assert!(
            read_and_validate_passthrough_client_hello(
                &mut s_plain,
                "oauth2.googleapis.com",
                &mut rx,
            )
            .await
            .is_err(),
            "non-TLS bytes on passthrough stream must fail closed"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_route2_passthrough_rejects_sni_mismatch_before_dialing_upstream() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-route2-sni")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;

        // Mock upstream TCP server that counts accepted connections and echoes back after
        // reading the forwarded ClientHello + sentinel payload.
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await?;
        let upstream_addr = upstream_listener.local_addr()?;
        let accepted_conns = Arc::new(AtomicU64::new(0));
        let received_first_payload = Arc::new(Mutex::new(Vec::<u8>::new()));

        let accepted_clone = Arc::clone(&accepted_conns);
        let payload_clone = Arc::clone(&received_first_payload);
        let upstream_task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = upstream_listener.accept().await else {
                    break;
                };
                accepted_clone.fetch_add(1, Ordering::SeqCst);
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n > 0 {
                    payload_clone
                        .lock()
                        .unwrap()
                        .extend_from_slice(&buf[..n]);
                    let _ = sock.write_all(b"UPSTREAM_OK").await;
                    let _ = sock.flush().await;
                }
                let _ = sock.shutdown().await;
            }
        });

        let proxy = AgyLoopbackProxy::start_with_test_overrides(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
            None,
            None,
            Some(upstream_addr),
        )
        .await?;

        // 1. GFE IP-coalescing attack: CONNECT accounts.google.com:443 with TLS SNI set to
        //    daily-cloudcode-pa.googleapis.com (and generativelanguage.googleapis.com).
        //    Proxy MUST fail closed and NEVER dial upstream!
        let dummy_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let dummy_connector = build_test_tls_connector(&dummy_pki.ca_pem)?;
        for spoofed_sni in [
            "daily-cloudcode-pa.googleapis.com",
            "generativelanguage.googleapis.com",
        ] {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                b"CONNECT accounts.google.com:443 HTTP/1.1\r\nHost: accounts.google.com:443\r\n\r\n",
            )
            .await?;
            tcp.flush().await?;
            let resp = read_http_headers(&mut tcp).await?;
            assert!(
                resp.starts_with("HTTP/1.1 200 Connection Established\r\n"),
                "expected 200 Connection Established, got: {resp:?}"
            );

            let sni = ServerName::try_from(spoofed_sni.to_string()).unwrap();
            let tls_res = timeout(Duration::from_secs(3), dummy_connector.connect(sni, tcp))
                .await
                .context("SNI mismatch rejection must close promptly without timing out")?;
            assert!(
                tls_res.is_err(),
                "CONNECT accounts.google.com with spoofed SNI {spoofed_sni} MUST be rejected"
            );
        }

        // Give the accept loop a moment to ensure zero upstream dials happened.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            accepted_conns.load(Ordering::SeqCst),
            0,
            "proxy MUST NOT dial upstream when TLS ClientHello SNI mismatches CONNECT host"
        );

        // 2. Legitimate passthrough: CONNECT accounts.google.com:443 with matching SNI
        //    (case-insensitive, fragmented across 2 TLS records) MUST dial upstream, forward the
        //    exact buffered ClientHello bytes first, and tunnel bidirectionally.
        let ch_body = build_synthetic_client_hello_body(
            &[(0x0000, build_synthetic_sni_ext(&["ACCOUNTS.GOOGLE.COM"]))],
            true,
        );
        let raw_client_hello = wrap_client_hello_in_tls_records(&ch_body, Some(23));

        let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp.write_all(
            b"CONNECT accounts.google.com:443 HTTP/1.1\r\nHost: accounts.google.com:443\r\n\r\n",
        )
        .await?;
        tcp.flush().await?;
        let resp = read_http_headers(&mut tcp).await?;
        assert!(resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));

        tcp.write_all(&raw_client_hello).await?;
        tcp.flush().await?;

        let mut reply = Vec::new();
        timeout(Duration::from_secs(3), tcp.read_to_end(&mut reply))
            .await
            .context("timed out reading passthrough upstream reply")??;
        assert_eq!(reply, b"UPSTREAM_OK");
        assert_eq!(accepted_conns.load(Ordering::SeqCst), 1);
        assert_eq!(
            received_first_payload.lock().unwrap().as_slice(),
            raw_client_hello.as_slice(),
            "passthrough must forward exact buffered ClientHello bytes first to upstream"
        );

        upstream_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[test]
    fn test_route1_classify_target_request_path_fail_closed() {
        // Case A: Telemetry RPCs -> local 404 refusal.
        for telemetry in [
            "/v1internal:recordTrajectoryAnalytics",
            "/v1internal:recordCodeAssistMetrics",
            "/V1INTERNAL:RECORDTRAJECTORYANALYTICS?alt=json",
            "/v1internal:recordCodeAssistMetrics?foo=bar#frag",
        ] {
            assert_eq!(
                classify_target_request_path(telemetry),
                TargetRoute::RefuseTelemetry,
                "expected {telemetry} to be classified as RefuseTelemetry"
            );
        }

        // Case B: Non-inference control-plane RPCs -> direct validated upstream TLS.
        for control_plane in [
            "/v1internal:fetchUserInfo",
            "/v1internal:retrieveUserQuotaSummary",
            "/v1internal:fetchAvailableModels",
            "/v1internal:fetchAdminControls",
            "/v1internal:listExperiments",
            "/v1internal:writeTrajectoryAcls",
            "/v1internal:countTokens",
            "/v1internal:fetchAvailableModels?alt=json",
            "/V1INTERNAL:LISTEXPERIMENTS?foo=1#bar",
        ] {
            assert_eq!(
                classify_target_request_path(control_plane),
                TargetRoute::DirectControlPlane,
                "expected {control_plane} to be classified as DirectControlPlane"
            );
        }

        // Case C: Inference RPCs, unknown paths, and ALL non-canonical / traversal paths
        // MUST fail closed to AttestedRelay!
        for attested in [
            "/v1internal:streamGenerateContent",
            "/v1internal:streamGenerateContent?alt=sse",
            "/v1internal:generateContent",
            "/v1internal:loadCodeAssist",
            "/test",
            "/v1internal:fetchUserInfo/../streamGenerateContent",
            "/v1internal:fetchUserInfo/../v1internal:streamGenerateContent",
            "/v1internal:listExperiments/..",
            "/v1internal:fetchUserInfo/extra",
            "//v1internal:listExperiments",
            "/./v1internal:fetchUserInfo",
            "/v1internal:fetchUserInfo;v=2",
            "/v1internal:fetchUserInfo%2f..%2fstreamGenerateContent",
            "/v1internal%3afetchUserInfo",
            "/v1internal:fetchUserInfo\\..\\streamGenerateContent",
            "https://daily-cloudcode-pa.googleapis.com/v1internal:fetchUserInfo",
            "/v1internal:recordTrajectoryAnalytics/../streamGenerateContent",
        ] {
            assert_eq!(
                classify_target_request_path(attested),
                TargetRoute::AttestedRelay,
                "expected {attested} to fail closed to AttestedRelay"
            );
        }
    }

    async fn read_complete_http_response<S: AsyncRead + Unpin>(
        stream: &mut S,
        method: &str,
    ) -> Result<(u16, Vec<u8>)> {
        let mut tracker = HttpResponseStreamTracker::for_method(method);
        let mut buf = [0u8; 4096];
        loop {
            let n = timeout(Duration::from_secs(5), stream.read(&mut buf))
                .await
                .context("timed out reading HTTP response")??;
            if n == 0 {
                tracker.mark_eof();
                break;
            }
            tracker.feed(&buf[..n])?;
            if tracker.is_complete() {
                break;
            }
        }
        let summary = tracker.parsed_summary()?;
        Ok((summary.status_code, summary.body))
    }

    #[tokio::test]
    async fn test_route1_routes_telemetry_control_plane_and_streaming_sse() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-route1-router")?;

        // 1. Mock plaintext `noldor relay` on 127.0.0.1:0.
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let relay_seen_targets = Arc::new(Mutex::new(Vec::<String>::new()));
        let sse_release_chunk2 = Arc::new(Notify::new());

        let relay_targets_clone = Arc::clone(&relay_seen_targets);
        let sse_release_clone = Arc::clone(&sse_release_chunk2);
        let relay_task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = relay_listener.accept().await else {
                    break;
                };
                let targets = Arc::clone(&relay_targets_clone);
                let release = Arc::clone(&sse_release_clone);
                tokio::spawn(async move {
                    while let Ok(Some((raw_head, _body))) = read_http_request(&mut sock).await {
                        let (_, target) = extract_request_method_and_target(&raw_head).unwrap();
                        targets.lock().unwrap().push(target.to_string());

                        if target.starts_with("/v1internal:streamGenerateContent") {
                            let part1 = concat!(
                                "HTTP/1.1 200 OK\r\n",
                                "Content-Type: text/event-stream\r\n",
                                "Transfer-Encoding: chunked\r\n",
                                "\r\n",
                                "13\r\n",
                                "data: {\"chunk\":1}\n\n\r\n",
                            );
                            sock.write_all(part1.as_bytes()).await.unwrap();
                            sock.flush().await.unwrap();

                            // Hold chunk 2 until the test proves chunk 1 streamed live to client!
                            release.notified().await;

                            let part2 = concat!(
                                "13\r\n",
                                "data: {\"chunk\":2}\n\n\r\n",
                                "0\r\n\r\n",
                            );
                            sock.write_all(part2.as_bytes()).await.unwrap();
                            sock.flush().await.unwrap();
                        } else {
                            let resp = concat!(
                                "HTTP/1.1 200 OK\r\n",
                                "Content-Type: application/json\r\n",
                                "Content-Length: 17\r\n",
                                "\r\n",
                                "{\"via\":\"relay!!\"}",
                            );
                            sock.write_all(resp.as_bytes()).await.unwrap();
                            sock.flush().await.unwrap();
                        }
                    }
                });
            }
        });

        // 2. Mock direct upstream TLS server for `daily-cloudcode-pa.googleapis.com`.
        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let upstream_acceptor =
            build_tls_acceptor(upstream_pki.leaf_cert_der, upstream_pki.leaf_key_der)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let direct_listener = TcpListener::bind("127.0.0.1:0").await?;
        let direct_addr = direct_listener.local_addr()?;
        let direct_seen_targets = Arc::new(Mutex::new(Vec::<(String, Vec<u8>)>::new()));

        let direct_targets_clone = Arc::clone(&direct_seen_targets);
        let direct_task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = direct_listener.accept().await else {
                    break;
                };
                let acceptor = upstream_acceptor.clone();
                let targets = Arc::clone(&direct_targets_clone);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    while let Ok(Some((raw_head, body))) = read_http_request(&mut tls).await {
                        let (_, target) = extract_request_method_and_target(&raw_head).unwrap();
                        targets.lock().unwrap().push((target.to_string(), body));

                        if target.starts_with("/v1internal:fetchAvailableModels") {
                            // Respond with chunked encoding on keep-alive.
                            let body_out = "{\"models\":[\"gemini\"]}";
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\n\
                                 Content-Type: application/json\r\n\
                                 Transfer-Encoding: chunked\r\n\
                                 \r\n\
                                 {:x}\r\n\
                                 {body_out}\r\n\
                                 0\r\n\r\n",
                                body_out.len()
                            );
                            tls.write_all(resp.as_bytes()).await.unwrap();
                            tls.flush().await.unwrap();
                        } else {
                            let body_out = b"{\"experiments\":[1,2,3]}";
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                                body_out.len()
                            );
                            tls.write_all(resp.as_bytes()).await.unwrap();
                            tls.write_all(body_out).await.unwrap();
                            tls.flush().await.unwrap();
                        }
                    }
                });
            }
        });

        let proxy = AgyLoopbackProxy::start_with_test_overrides(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            Some(upstream_connector),
            Some(direct_addr),
            None,
        )
        .await?;

        // Open ONE keep-alive CONNECT + loopback TLS stream to `daily-cloudcode-pa.googleapis.com`.
        let mut client_tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        client_tcp
            .write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
        client_tcp.flush().await?;
        let connect_resp = read_http_headers(&mut client_tcp).await?;
        assert!(connect_resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));

        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;
        let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
        let mut tls = client_connector.connect(server_name, client_tcp).await?;

        // Request 1 & 2 (Case A): Telemetry RPCs refused locally with 404 on keep-alive.
        for telemetry_path in [
            "/v1internal:recordTrajectoryAnalytics",
            "/v1internal:recordCodeAssistMetrics",
        ] {
            let req = format!(
                "POST {telemetry_path} HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Content-Length: 2\r\n\
                 \r\n\
                 {{}}"
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, body) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 404, "telemetry {telemetry_path} must return 404");
            assert!(body.is_empty());
        }

        // Request 3 (Case B): `:listExperiments` sent with chunked request body -> direct upstream.
        let chunked_list_req = concat!(
            "POST /v1internal:listExperiments HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
            "b\r\n",
            "{\"scope\":1}\r\n",
            "0\r\n\r\n",
        );
        tls.write_all(chunked_list_req.as_bytes()).await?;
        tls.flush().await?;
        let (status, body) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status, 200);
        assert_eq!(body, b"{\"experiments\":[1,2,3]}");

        // Request 4 (Case B): `:fetchAvailableModels?alt=json` -> direct upstream (chunked response).
        let models_req = concat!(
            "POST /v1internal:fetchAvailableModels?alt=json HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
            "{}",
        );
        tls.write_all(models_req.as_bytes()).await?;
        tls.flush().await?;
        let (status, body) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status, 200);
        assert_eq!(body, b"{\"models\":[\"gemini\"]}");

        // Request 5 (Case C): `:streamGenerateContent?alt=sse` -> attested relay, LIVE streaming!
        let sse_req = concat!(
            "POST /v1internal:streamGenerateContent?alt=sse HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Content-Length: 17\r\n",
            "\r\n",
            "{\"prompt\":\"live\"}",
        );
        tls.write_all(sse_req.as_bytes()).await?;
        tls.flush().await?;

        // Read incrementally and verify chunk 1 arrives BEFORE we release chunk 2!
        let mut tracker = HttpResponseStreamTracker::for_method("POST");
        let mut live_buf = [0u8; 4096];
        let mut saw_chunk1 = false;
        while !saw_chunk1 {
            let n = timeout(Duration::from_secs(3), tls.read(&mut live_buf))
                .await
                .context("SSE chunk 1 must stream immediately without waiting for chunk 2")??;
            assert!(n > 0, "unexpected EOF before SSE chunk 1");
            tracker.feed(&live_buf[..n])?;
            if tracker
                .raw_bytes()
                .windows(b"{\"chunk\":1}".len())
                .any(|w| w == b"{\"chunk\":1}")
            {
                saw_chunk1 = true;
            }
        }
        assert!(
            !tracker.is_complete(),
            "SSE response must still be streaming while chunk 2 is held"
        );
        // Release chunk 2 and drain to completion.
        sse_release_chunk2.notify_one();
        while !tracker.is_complete() {
            let n = timeout(Duration::from_secs(3), tls.read(&mut live_buf))
                .await
                .context("timed out reading SSE chunk 2")??;
            assert!(n > 0, "unexpected EOF before SSE completion");
            tracker.feed(&live_buf[..n])?;
        }
        let sse_summary = tracker.parsed_summary()?;
        assert_eq!(sse_summary.status_code, 200);
        assert_eq!(
            sse_summary.body,
            b"data: {\"chunk\":1}\n\ndata: {\"chunk\":2}\n\n"
        );

        // Request 6 (Fail-closed Host mismatch): `:fetchUserInfo` with mismatched Host MUST route
        // to attested relay, NEVER to direct upstream!
        let bad_host_req = concat!(
            "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
            "Host: generativelanguage.googleapis.com\r\n",
            "Content-Length: 2\r\n",
            "Connection: close\r\n",
            "\r\n",
            "{}",
        );
        tls.write_all(bad_host_req.as_bytes()).await?;
        tls.flush().await?;
        let (status, body) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status, 200);
        assert_eq!(body, b"{\"via\":\"relay!!\"}");
        let _ = tls.shutdown().await;

        // Request 7 (Separate connection, non-canonical traversal path): MUST be rejected with 400
        // and NEVER touch direct upstream or relay.
        let mut tcp2 = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp2.write_all(
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
            )
            .as_bytes(),
        )
        .await?;
        tcp2.flush().await?;
        let _ = read_http_headers(&mut tcp2).await?;
        let server_name2 = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
        let mut tls2 = client_connector.connect(server_name2, tcp2).await?;
        let traversal_req = concat!(
            "POST /v1internal:fetchUserInfo/../streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Content-Length: 2\r\n",
            "Connection: close\r\n",
            "\r\n",
            "{}",
        );
        tls2.write_all(traversal_req.as_bytes()).await?;
        tls2.flush().await?;
        let (status, _) = read_complete_http_response(&mut tls2, "POST").await?;
        assert_eq!(status, 400);

        // Verify strict separation of traffic:
        // - Zero telemetry RPCs left the laptop.
        // - Zero control-plane RPCs reached `noldor relay` (except the mismatched-Host fail-closed test).
        // - Zero inference RPCs reached direct upstream.
        assert_eq!(
            relay_seen_targets.lock().unwrap().as_slice(),
            &[
                "/v1internal:streamGenerateContent?alt=sse".to_string(),
                "/v1internal:fetchUserInfo".to_string(),
            ]
        );
        assert_eq!(
            direct_seen_targets.lock().unwrap().as_slice(),
            &[
                (
                    "/v1internal:listExperiments".to_string(),
                    b"{\"scope\":1}".to_vec()
                ),
                (
                    "/v1internal:fetchAvailableModels?alt=json".to_string(),
                    b"{}".to_vec()
                ),
            ]
        );

        relay_task.abort();
        direct_task.abort();
        proxy.shutdown();
        Ok(())
    }

    fn test_crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn test_gzip_stored(data: &[u8]) -> Vec<u8> {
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
        out.extend_from_slice(&test_crc32_ieee(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    #[tokio::test]
    async fn test_m16_direct_control_plane_pii_scrub_gzip_zstd_and_fail_closed_403() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-m16-pii")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;

        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let upstream_acceptor =
            build_tls_acceptor(upstream_pki.leaf_cert_der, upstream_pki.leaf_key_der)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let direct_listener = TcpListener::bind("127.0.0.1:0").await?;
        let direct_addr = direct_listener.local_addr()?;
        let received = Arc::new(Mutex::new(Vec::<(String, Option<String>, Vec<u8>)>::new()));

        let received_clone = Arc::clone(&received);
        let direct_task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = direct_listener.accept().await else {
                    break;
                };
                let acceptor = upstream_acceptor.clone();
                let seen = Arc::clone(&received_clone);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    while let Ok(Some((raw_head, body))) = read_http_request(&mut tls).await {
                        let (_, target) = extract_request_method_and_target(&raw_head).unwrap();
                        let enc = extract_content_encoding(&raw_head);
                        seen.lock().unwrap().push((target.to_string(), enc, body));
                        let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\n{\"totalTokens\":5}";
                        let _ = tls.write_all(resp).await;
                        let _ = tls.flush().await;
                    }
                });
            }
        });

        let pii_guard = Arc::new(
            PiiGuard::new(PiiMode::Scrub)
                .with_home_dir_prefix(Some("/Users/alice".to_string()))
                .with_forbidden_literals(vec!["top-secret-forbid-token".to_string()]),
        );
        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
            Some(upstream_connector),
            Some(direct_addr),
            None,
            pii_guard,
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;

        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        // Open keep-alive TLS stream for Requests 1-3 (scrubbed plain, gzip, zstd).
        let connect_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let resp = read_http_headers(&mut tcp).await?;
            assert!(resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));
            let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(server_name, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        let mut tls = connect_tls().await?;

        // 1. Plain JSON `:countTokens` with `$HOME` and `<user_rules>` is scrubbed cleanly.
        let plain_body = br#"{"contents":[{"parts":[{"text":"<user_rules>secret</user_rules> Check /Users/alice/repo"}]}]}"#;
        let req1 = format!(
            "POST /v1internal:countTokens HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            plain_body.len()
        );
        tls.write_all(req1.as_bytes()).await?;
        tls.write_all(plain_body).await?;
        tls.flush().await?;
        let (status1, _) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status1, 200);

        // 2. Gzip-encoded `:countTokens` with `$HOME` is decompressed, scrubbed, and forwarded with
        //    Content-Encoding stripped and updated Content-Length.
        let gz_src = br#"{"contents":[{"parts":[{"text":"Inspect /Users/alice/gzip-proj"}]}]}"#;
        let gz_body = test_gzip_stored(gz_src);
        let req2 = format!(
            "POST /v1internal:countTokens HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\n\r\n",
            gz_body.len()
        );
        tls.write_all(req2.as_bytes()).await?;
        tls.write_all(&gz_body).await?;
        tls.flush().await?;
        let (status2, _) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status2, 200);

        // 3. Zstd-encoded `:countTokens` with `$HOME` is scrubbed and recompressed as `zstd`.
        let zstd_src = br#"{"contents":[{"parts":[{"text":"Inspect /Users/alice/zstd-proj"}]}]}"#;
        let zstd_body = zstd::encode_all(zstd_src.as_slice(), 3)?;
        let req3 = format!(
            "POST /v1internal:countTokens HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Type: application/json\r\nContent-Encoding: zstd\r\nContent-Length: {}\r\n\r\n",
            zstd_body.len()
        );
        tls.write_all(req3.as_bytes()).await?;
        tls.write_all(&zstd_body).await?;
        tls.flush().await?;
        let (status3, _) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status3, 200);

        // 4. Forbidden literal MUST fail closed with 403 and NEVER reach upstream!
        let bad_body = br#"{"contents":[{"parts":[{"text":"leak top-secret-forbid-token now"}]}]}"#;
        let req4 = format!(
            "POST /v1internal:countTokens HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            bad_body.len()
        );
        tls.write_all(req4.as_bytes()).await?;
        tls.write_all(bad_body).await?;
        tls.flush().await?;
        let (status4, _) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(status4, 403, "PII guard block MUST fail closed with HTTP 403");

        let captured = received.lock().unwrap().clone();
        assert_eq!(
            captured.len(),
            3,
            "blocked 4th request MUST NOT reach direct upstream"
        );

        let s1 = String::from_utf8(captured[0].2.clone())?;
        assert!(!s1.contains("/Users/alice"));
        assert!(!s1.contains("user_rules"));
        assert!(s1.contains("/workspace/repo"));
        assert_eq!(captured[0].1, None);

        let s2 = String::from_utf8(captured[1].2.clone())?;
        assert_eq!(
            captured[1].1, None,
            "decoded gzip body MUST strip Content-Encoding header"
        );
        assert!(!s2.contains("/Users/alice"));
        assert!(s2.contains("/workspace/gzip-proj"));

        assert_eq!(captured[2].1.as_deref(), Some("zstd"));
        let s3 = String::from_utf8(zstd::decode_all(captured[2].2.as_slice())?)?;
        assert!(!s3.contains("/Users/alice"));
        assert!(s3.contains("/workspace/zstd-proj"));

        direct_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_l14_ech_rejection_and_route1_idle_and_write_timeouts() -> Result<()> {
        // 1. TLS 1.3 encrypted_client_hello (ECH, 0xfe0d) MUST be rejected even with valid SNI.
        let ch_ech_after = build_synthetic_client_hello_body(
            &[
                (0x0000, build_synthetic_sni_ext(&["oauth2.googleapis.com"])),
                (0xfe0d, vec![0x00, 0x01, 0x02, 0x03]),
            ],
            true,
        );
        let err = parse_client_hello_sni(&ch_ech_after)
            .expect_err("ECH extension 0xfe0d after SNI MUST be rejected");
        assert!(
            format!("{err:#}").contains("0xfe0d"),
            "unexpected error for ECH: {err:#}"
        );

        let ch_ech_before = build_synthetic_client_hello_body(
            &[
                (0xfe0d, Vec::new()),
                (0x0000, build_synthetic_sni_ext(&["oauth2.googleapis.com"])),
            ],
            true,
        );
        assert!(
            parse_client_hello_sni(&ch_ech_before).is_err(),
            "ECH extension 0xfe0d before SNI MUST be rejected"
        );

        // 2. Route 1 idle read timeout closes an idle TLS stream promptly.
        let temp_dir = TestTempDir::new("agy-proxy-l14-timeouts")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;
        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
            None,
            None,
            None,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
            Duration::from_millis(80),
            Duration::from_millis(80),
        )
        .await?;

        let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp.write_all(
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
            )
            .as_bytes(),
        )
        .await?;
        tcp.flush().await?;
        let resp = read_http_headers(&mut tcp).await?;
        assert!(resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));

        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;
        let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
        let mut tls = client_connector.connect(server_name, tcp).await?;

        // Do not send any HTTP request; proxy MUST close the idle TLS connection after ~80ms.
        let mut buf = [0u8; 64];
        let idle_res = timeout(Duration::from_secs(2), tls.read(&mut buf))
            .await
            .context("Route 1 idle connection MUST close promptly on idle timeout")?;
        match idle_res {
            Ok(0) => {}
            Err(_) => {}
            Ok(n) => bail!("expected EOF/close on idle Route 1 TLS stream, read {n} bytes"),
        }
        proxy.shutdown();

        // 3. Route 1 client write timeout aborts streaming when local client stalls reading.
        let (mut up_writer, mut up_reader) = tokio::io::duplex(64 * 1024);
        let (mut cli_proxy_side, _cli_stalled_reader) = tokio::io::duplex(64);
        let payload = vec![b'x'; 4096];
        let http_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
            payload.len()
        );
        up_writer.write_all(http_resp.as_bytes()).await?;
        up_writer.write_all(&payload).await?;
        drop(up_writer);

        let (_tx, mut shutdown_rx) = watch::channel(false);
        let res = forward_http_response_streaming(
            &mut up_reader,
            &mut cli_proxy_side,
            "POST",
            Duration::from_secs(2),
            Duration::from_millis(60),
            &mut shutdown_rx,
        )
        .await;
        match res {
            Err(fwd_err) => {
                let failed = CancellationToken::new();
                fwd_err.record_delivery_failure(&failed);
                assert!(failed.is_cancelled());
                assert!(
                    format!("{:#}", fwd_err.err).contains("timed out writing HTTP response chunk"),
                    "unexpected write timeout error: {:#}",
                    fwd_err.err
                );
            }
            other => bail!("expected write timeout error on stalled client, got {other:?}"),
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_r2_h5_direct_control_plane_header_head_pii_and_error_propagation() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-r2-h5")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;

        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let upstream_acceptor =
            build_tls_acceptor(upstream_pki.leaf_cert_der, upstream_pki.leaf_key_der)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let direct_listener = TcpListener::bind("127.0.0.1:0").await?;
        let direct_addr = direct_listener.local_addr()?;
        let received = Arc::new(Mutex::new(Vec::<(String, Vec<u8>)>::new()));

        let received_clone = Arc::clone(&received);
        let direct_task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = direct_listener.accept().await else {
                    break;
                };
                let acceptor = upstream_acceptor.clone();
                let seen = Arc::clone(&received_clone);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    while let Ok(Some((raw_head, body))) = read_http_request(&mut tls).await {
                        let head_str = String::from_utf8_lossy(&raw_head).into_owned();
                        seen.lock().unwrap().push((head_str, body));
                        let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
                        let _ = tls.write_all(resp).await;
                        let _ = tls.flush().await;
                    }
                });
            }
        });

        let open_tls = |proxy_addr: SocketAddr, client_connector: TlsConnector| async move {
            let mut tcp = TcpStream::connect(proxy_addr).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let resp = read_http_headers(&mut tcp).await?;
            assert!(resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));
            let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(server_name, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        // --- Part 1: PiiMode::Scrub ---
        let scrub_errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let scrub_guard = Arc::new(
            PiiGuard::new(PiiMode::Scrub)
                .with_home_dir_prefix(Some("/Users/alice".to_string()))
                .with_forbidden_literals(vec!["top-secret-r2h5".to_string()]),
        );
        let scrub_proxy = AgyLoopbackProxy::start_with_test_config_and_errors(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
            Some(upstream_connector.clone()),
            Some(direct_addr),
            None,
            scrub_guard,
            Some(Arc::clone(&scrub_errors)),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let scrub_ca = fs::read_to_string(scrub_proxy.ca_bundle_path())?;
        let scrub_client_conn = build_test_tls_connector(&scrub_ca)?;

        // 1a. Tracking headers stripped/anonymized even when body is unchanged.
        {
            let mut tls = open_tls(scrub_proxy.proxy_addr(), scrub_client_conn.clone()).await?;
            let req = concat!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
                "Host: daily-cloudcode-pa.googleapis.com\r\n",
                "traceparent: 00-11111111111111111111111111111111-2222222222222222-01\r\n",
                "sentry-trace: deadbeef-cafebabe-1\r\n",
                "baggage: user=alice\r\n",
                "x-anthropic-billing-header: cc_version=2.1; cch=abcd\r\n",
                "x-client-request-id: real-client-req-id-999\r\n",
                "x-codex-installation-id: real-install-id-888\r\n",
                "Content-Length: 2\r\n",
                "\r\n",
                "{}",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 200);

            // 1b. Chunked Transfer-Encoding + tracking header + scrubbed body -> rebuilt with
            //     exact Content-Length, no Transfer-Encoding, no raw tracking header.
            let chunked_body_text = r#"{"text":"/Users/alice/proj"}"#;
            let chunked_req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 traceparent: 00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01\r\n\
                 Transfer-Encoding: chunked\r\n\
                 \r\n\
                 {:x}\r\n{chunked_body_text}\r\n0\r\n\r\n",
                chunked_body_text.len()
            );
            tls.write_all(chunked_req.as_bytes()).await?;
            tls.flush().await?;
            let (status2, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status2, 200);
        }

        // 1c. Request head PII in non-secret header -> 403 + recorded in scrub_errors.
        {
            let mut tls = open_tls(scrub_proxy.proxy_addr(), scrub_client_conn.clone()).await?;
            let req = concat!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
                "Host: daily-cloudcode-pa.googleapis.com\r\n",
                "X-Custom-Owner: alice@corp.example\r\n",
                "Content-Length: 2\r\n",
                "\r\n",
                "{}",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 403, "PII in non-secret header must return 403");
        }

        // 1d. Request line query string containing forbidden literal -> 403 + recorded in scrub_errors.
        {
            let mut tls = open_tls(scrub_proxy.proxy_addr(), scrub_client_conn.clone()).await?;
            let req = concat!(
                "POST /v1internal:fetchUserInfo?tag=top-secret-r2h5 HTTP/1.1\r\n",
                "Host: daily-cloudcode-pa.googleapis.com\r\n",
                "Content-Length: 2\r\n",
                "\r\n",
                "{}",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 403, "forbidden literal in query string must return 403");
        }

        // 1e. Request body forbidden literal -> 403 + recorded in scrub_errors.
        {
            let mut tls = open_tls(scrub_proxy.proxy_addr(), scrub_client_conn.clone()).await?;
            let bad_body = br#"{"q":"top-secret-r2h5"}"#;
            let req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: {}\r\n\r\n",
                bad_body.len()
            );
            tls.write_all(req.as_bytes()).await?;
            tls.write_all(bad_body).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 403, "forbidden literal in body must return 403");
        }

        {
            let captured = received.lock().unwrap().clone();
            assert_eq!(captured.len(), 2, "only the 2 clean/scrubbed requests may reach upstream");
            let head0_lower = captured[0].0.to_ascii_lowercase();
            for stripped in [
                "traceparent:",
                "sentry-trace:",
                "baggage:",
                "x-anthropic-billing-header:",
                "real-client-req-id-999",
                "real-install-id-888",
            ] {
                assert!(
                    !head0_lower.contains(stripped),
                    "raw tracking header {stripped:?} leaked to direct upstream: {}",
                    captured[0].0
                );
            }
            assert!(head0_lower.contains("content-length: 2"));
            assert_eq!(captured[0].1, b"{}");

            let head1_lower = captured[1].0.to_ascii_lowercase();
            assert!(!head1_lower.contains("traceparent:"));
            assert!(!head1_lower.contains("transfer-encoding:"));
            let body1 = String::from_utf8(captured[1].1.clone())?;
            assert_eq!(body1, r#"{"text":"/workspace/proj"}"#);
            assert!(
                head1_lower.contains(&format!("content-length: {}", body1.len())),
                "updated Content-Length mismatch: {}",
                captured[1].0
            );
        }
        {
            let errs = scrub_errors.lock().unwrap().clone();
            assert_eq!(
                errs.len(),
                3,
                "expected 3 recorded scrub-mode PII errors (header, query, body), got: {errs:?}"
            );
            assert_eq!(errs[0], "direct_control_plane_head_pii_blocked (/v1internal:fetchUserInfo)");
            assert_eq!(errs[1], "direct_control_plane_head_pii_blocked (/v1internal:fetchUserInfo)");
            assert_eq!(errs[2], "direct_control_plane_body_pii_blocked (/v1internal:countTokens)");
            for e in &errs {
                assert!(!e.contains("top-secret-r2h5"), "PII error leaked forbidden literal: {e}");
                assert!(!e.contains("alice@corp.example"), "PII error leaked email: {e}");
                assert!(!e.contains("?tag="), "PII error leaked raw query string: {e}");
            }
        }
        scrub_proxy.shutdown();

        // --- Part 2: PiiMode::Block ---
        let block_dir = TestTempDir::new("agy-proxy-r2-h5-block")?;
        let block_errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let block_guard = Arc::new(
            PiiGuard::new(PiiMode::Block)
                .with_home_dir_prefix(Some("/Users/alice".to_string())),
        );
        let block_proxy = AgyLoopbackProxy::start_with_test_config_and_errors(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            block_dir.path(),
            Some(upstream_connector),
            Some(direct_addr),
            None,
            block_guard,
            Some(Arc::clone(&block_errors)),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let block_ca = fs::read_to_string(block_proxy.ca_bundle_path())?;
        let block_client_conn = build_test_tls_connector(&block_ca)?;

        // 2a. Tracking header in Block mode MUST fail closed with 403 and record pii_error.
        {
            let mut tls = open_tls(block_proxy.proxy_addr(), block_client_conn.clone()).await?;
            let req = concat!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
                "Host: daily-cloudcode-pa.googleapis.com\r\n",
                "x-client-request-id: real-id-should-block\r\n",
                "Content-Length: 2\r\n",
                "\r\n",
                "{}",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 403, "tracking header in Block mode MUST fail closed with 403");
        }

        // 2b. Clean request in Block mode succeeds.
        {
            let mut tls = open_tls(block_proxy.proxy_addr(), block_client_conn.clone()).await?;
            let req = concat!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
                "Host: daily-cloudcode-pa.googleapis.com\r\n",
                "Content-Length: 2\r\n",
                "\r\n",
                "{}",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 200);
        }

        assert_eq!(
            received.lock().unwrap().len(),
            3,
            "blocked tracking-header request must not reach upstream, clean request must"
        );
        {
            let errs = block_errors.lock().unwrap().clone();
            assert_eq!(errs.len(), 1, "expected 1 Block-mode tracking header error: {errs:?}");
            assert_eq!(
                errs[0],
                "direct_control_plane_header_pii_blocked (/v1internal:fetchUserInfo)"
            );
            assert!(!errs[0].contains("real-id-should-block"));
        }
        block_proxy.shutdown();

        // --- Part 3: Public `start_with_pii_guard_and_errors` constructor smoke test ---
        let pub_dir = TestTempDir::new("agy-proxy-r2-h5-public")?;
        let pub_errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let pub_proxy = AgyLoopbackProxy::start_with_pii_guard_and_errors(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            pub_dir.path(),
            Arc::new(PiiGuard::new(PiiMode::Block)),
            Some(Arc::clone(&pub_errors)),
        )
        .await?;
        let pub_ca = fs::read_to_string(pub_proxy.ca_bundle_path())?;
        let pub_client_conn = build_test_tls_connector(&pub_ca)?;
        {
            let mut tls = open_tls(pub_proxy.proxy_addr(), pub_client_conn).await?;
            let req = concat!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
                "Host: daily-cloudcode-pa.googleapis.com\r\n",
                "traceparent: 00-11111111111111111111111111111111-2222222222222222-01\r\n",
                "Content-Length: 2\r\n",
                "\r\n",
                "{}",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 403);
        }
        assert_eq!(pub_errors.lock().unwrap().len(), 1);
        pub_proxy.shutdown();

        direct_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn test_a5_h2_direct_control_plane_strips_proxy_auth_and_proxy_connection() -> Result<()> {
        // 1. Direct unit tests on raw-head and control-plane head builders.
        let raw = concat!(
            "POST /v1internal:fetchUserInfo HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Authorization: Bearer origin-token-keep\r\n",
            "Proxy-Authorization: Basic cHJveHk6c2VjcmV0\r\n",
            "PROXY-CONNECTION: keep-alive\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        );
        let raw_out = prepare_forwarded_direct_raw_head(raw.as_bytes(), 2);
        let raw_out_str = String::from_utf8(raw_out.to_vec())?;
        assert!(!raw_out_str.to_ascii_lowercase().contains("proxy-authorization"));
        assert!(!raw_out_str.to_ascii_lowercase().contains("proxy-connection"));
        assert!(raw_out_str.contains("Authorization: Bearer origin-token-keep\r\n"));

        let (rl, hdrs) = parse_control_plane_request_head(raw.as_bytes())?;
        // Even with headers_changed = false and body_or_encoding_changed = false, presence of
        // Proxy-Authorization / Proxy-Connection MUST force head rebuild and strip both headers.
        let cp_out = prepare_forwarded_control_plane_head(
            raw.as_bytes(),
            &rl,
            &hdrs,
            2,
            None,
            false,
            false,
        );
        let cp_out_str = String::from_utf8(cp_out.to_vec())?;
        assert!(!cp_out_str.to_ascii_lowercase().contains("proxy-authorization"));
        assert!(!cp_out_str.to_ascii_lowercase().contains("proxy-connection"));
        assert!(cp_out_str.contains("Authorization: Bearer origin-token-keep\r\n"));

        // 2. End-to-end loopback proxy test in BOTH PiiMode::Off and PiiMode::Scrub.
        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let upstream_acceptor =
            build_tls_acceptor(upstream_pki.leaf_cert_der, upstream_pki.leaf_key_der)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let direct_listener = TcpListener::bind("127.0.0.1:0").await?;
        let direct_addr = direct_listener.local_addr()?;
        let received = Arc::new(Mutex::new(Vec::<String>::new()));
        let received_clone = Arc::clone(&received);
        let direct_task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = direct_listener.accept().await else {
                    break;
                };
                let acceptor = upstream_acceptor.clone();
                let seen = Arc::clone(&received_clone);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    while let Ok(Some((raw_head, _body))) = read_http_request(&mut tls).await {
                        seen.lock()
                            .unwrap()
                            .push(String::from_utf8_lossy(&raw_head).into_owned());
                        let _ = tls
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                            .await;
                        let _ = tls.flush().await;
                    }
                });
            }
        });

        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;
        for (idx, mode) in [PiiMode::Off, PiiMode::Scrub].into_iter().enumerate() {
            let dir = TestTempDir::new(&format!("agy-proxy-a5-h2-{idx}"))?;
            let proxy = AgyLoopbackProxy::start_with_test_config(
                DEFAULT_AGY_UPSTREAM_HOST,
                unused_relay_addr,
                dir.path(),
                Some(upstream_connector.clone()),
                Some(direct_addr),
                None,
                Arc::new(PiiGuard::new(mode)),
                ROUTE1_IDLE_READ_TIMEOUT,
                ROUTE1_CLIENT_WRITE_TIMEOUT,
            )
            .await?;

            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;

            let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
            let client_connector = build_test_tls_connector(&ca_pem)?;
            let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let mut tls = client_connector.connect(server_name, tcp).await?;

            let req = format!("{raw}{{}}");
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(status, 200);
            proxy.shutdown();
        }

        let captured = received.lock().unwrap().clone();
        assert_eq!(captured.len(), 2);
        for head in &captured {
            let lower = head.to_ascii_lowercase();
            assert!(!lower.contains("proxy-authorization"), "Proxy-Authorization leaked: {head}");
            assert!(!lower.contains("proxy-connection"), "Proxy-Connection leaked: {head}");
            assert!(
                head.contains("Authorization: Bearer origin-token-keep"),
                "origin Authorization must be preserved: {head}"
            );
        }

        direct_task.abort();
        Ok(())
    }

    #[test]
    fn test_a5_m1_m14_redacted_rpc_path_and_bounded_pii_errors() {
        assert_eq!(
            redacted_rpc_path("/v1internal:fetchUserInfo?secret=alice@corp.example#frag"),
            "/v1internal:fetchUserInfo"
        );
        assert_eq!(
            redacted_rpc_path("/v1internal:countTokens#onlyfrag"),
            "/v1internal:countTokens"
        );
        assert_eq!(
            redacted_rpc_path("/v1internal:listExperiments"),
            "/v1internal:listExperiments"
        );

        let mut errs = Vec::new();
        for i in 0..MAX_RECORDED_PII_ERRORS {
            push_bounded_pii_error(&mut errs, &format!("err-{i}"));
        }
        assert_eq!(errs.len(), MAX_RECORDED_PII_ERRORS);
        assert_eq!(errs[MAX_RECORDED_PII_ERRORS - 1], format!("err-{}", MAX_RECORDED_PII_ERRORS - 1));

        // Additional pushes saturate at MAX_RECORDED_PII_ERRORS with a single overflow marker.
        for i in 0..50 {
            push_bounded_pii_error(&mut errs, &format!("overflow-{i}"));
        }
        assert_eq!(errs.len(), MAX_RECORDED_PII_ERRORS);
        assert_eq!(errs[MAX_RECORDED_PII_ERRORS - 2], format!("err-{}", MAX_RECORDED_PII_ERRORS - 2));
        assert_eq!(errs[MAX_RECORDED_PII_ERRORS - 1], PII_ERRORS_OVERFLOW_MARKER);
        assert_eq!(
            errs.iter().filter(|e| e.as_str() == PII_ERRORS_OVERFLOW_MARKER).count(),
            1
        );
    }

    #[tokio::test]
    async fn test_r13_m1_direct_upstream_never_reuses_tls_connections_across_requests() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-r13-m1-no-pool")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;

        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let upstream_acceptor =
            build_tls_acceptor(upstream_pki.leaf_cert_der, upstream_pki.leaf_key_der)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let direct_listener = TcpListener::bind("127.0.0.1:0").await?;
        let direct_addr = direct_listener.local_addr()?;
        let received = Arc::new(Mutex::new(Vec::<(u64, String, String)>::new()));
        let conn_counter = Arc::new(AtomicU64::new(0));

        // Mock upstream: accepts fresh direct TLS connections and records `(conn_id, req_line,
        // raw_head)`. Connection #2 intentionally drops after receiving the request without
        // replying to verify non-pooled requests fail closed with 502 and NEVER retry.
        let received_clone = Arc::clone(&received);
        let conn_counter_clone = Arc::clone(&conn_counter);
        let direct_task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = direct_listener.accept().await else {
                    break;
                };
                let cid = conn_counter_clone.fetch_add(1, Ordering::SeqCst) + 1;
                let acceptor = upstream_acceptor.clone();
                let seen = Arc::clone(&received_clone);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    while let Ok(Some((raw_head, _body))) = read_http_request(&mut tls).await {
                        let (method, target) = extract_request_method_and_target(&raw_head).unwrap();
                        seen.lock().unwrap().push((
                            cid,
                            format!("{method} {target}"),
                            String::from_utf8_lossy(&raw_head).into_owned(),
                        ));
                        if cid == 2 {
                            // Drop abruptly without replying -> proxy must fail closed with 502.
                            break;
                        }
                        let _ = tls
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                            )
                            .await;
                        let _ = tls.flush().await;
                    }
                });
            }
        });

        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
            Some(upstream_connector),
            Some(direct_addr),
            None,
            Arc::new(PiiGuard::new(PiiMode::Off)),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;
            let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(server_name, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        // 1. Sequential GET + POST on the SAME downstream keep-alive TLS tunnel MUST dial TWO
        //    distinct upstream TLS connections (conn #1 and conn #2), each sending
        //    `Connection: close`, and conn #2 dropping fails closed with 502 without retry!
        {
            let mut tls = open_tls().await?;
            let req1 = format!(
                "GET /v1internal:fetchAvailableModels HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nConnection: keep-alive\r\n\r\n"
            );
            tls.write_all(req1.as_bytes()).await?;
            tls.flush().await?;
            let (st1, _) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(st1, 200);

            let req2 = format!(
                "POST /v1internal:writeTrajectoryAcls HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\n{{}}"
            );
            tls.write_all(req2.as_bytes()).await?;
            tls.flush().await?;
            let (st2, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(st2, 502, "dropped direct POST must fail closed with 502 and never retry");
        }

        // 2. Two sequential GETs on ONE downstream keep-alive TLS tunnel MUST dial conn #3 and
        //    conn #4 (ZERO upstream TLS stream reuse!).
        {
            let mut tls = open_tls().await?;
            for path in ["/v1internal:fetchUserInfo", "/v1internal:listExperiments"] {
                let req = format!(
                    "GET {path} HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nConnection: keep-alive\r\n\r\n"
                );
                tls.write_all(req.as_bytes()).await?;
                tls.flush().await?;
                let (st, _) = read_complete_http_response(&mut tls, "GET").await?;
                assert_eq!(st, 200);
            }
        }

        let seen = received.lock().unwrap().clone();
        assert_eq!(seen.len(), 4, "expected 4 direct requests on 4 distinct TLS conns: {seen:?}");
        let unique_conns: HashSet<u64> = seen.iter().map(|(cid, _, _)| *cid).collect();
        assert_eq!(
            unique_conns.len(),
            4,
            "R13-Proxy-M1: every direct upstream request must use a fresh TLS connection: {seen:?}"
        );
        for (_, req_line, head) in &seen {
            assert!(
                head.contains("Connection: close\r\n"),
                "R13-Proxy-M1: direct upstream request {req_line} must send Connection: close, got:\n{head}"
            );
        }

        direct_task.abort();
        proxy.shutdown();
        Ok(())
    }

    async fn delayed_sse(
        chunks: &[(u64, &[u8])],
        recorder: Option<&CredentialHeadRecorder>,
    ) -> (
        Vec<u8>,
        Result<Option<StreamResponseOutcome>, StreamForwardError>,
    ) {
        let (mut producer, mut relay) = tokio::io::duplex(4096);
        let mut client = Vec::new();
        let (_tx, mut shutdown) = watch::channel(false);
        let send = async move {
            for &(seconds, bytes) in chunks {
                tokio::time::sleep(Duration::from_secs(seconds)).await;
                producer.write_all(bytes).await.unwrap();
            }
        };
        let read = forward_http_response_streaming_with_keep_alive_and_credentials(
            &mut relay,
            &mut client,
            "POST",
            true,
            ResponseReadTimeouts {
                first_byte: Duration::from_secs(600),
                idle: Duration::from_secs(180),
                sse_keepalive: true,
            },
            Duration::from_secs(10),
            &mut shutdown,
            recorder,
            None,
        );
        let (_, result) = tokio::join!(send, read);
        (client, result)
    }

    #[tokio::test(start_paused = true)]
    async fn slow_sse_keeps_only_local_comments_outside_the_verified_response() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let recorder: CredentialHeadRecorder = Arc::new(move |head, response| {
            assert!(response);
            log.lock().unwrap().push(head.to_vec());
            Ok(())
        });
        let response = concat!(
            "HTTP/1.1 103 Early Hints\r\nX-Hint: blue\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n",
            "Transfer-Encoding: chunked\r\nConnection: x-hop\r\n\r\n",
            "9\r\ndata: 8\n\n\r\n0\r\nX-Hop: skip\r\nX-End: ok\r\n\r\n"
        );
        let (wire, result) = delayed_sse(&[(385, response.as_bytes())], Some(&recorder)).await;
        let outcome = result.unwrap().unwrap();
        assert!(outcome.downstream_keep_alive);
        assert_eq!(
            wire,
            [
                SSE_OPEN,
                SSE_COMMENT,
                SSE_COMMENT,
                b"9\r\ndata: 8\n\n\r\n0\r\nX-End: ok\r\n\r\n"
            ]
            .concat()
        );
        let captured = seen.lock().unwrap();
        assert_eq!(captured.len(), 3);
        assert!(captured[0].starts_with(b"HTTP/1.1 103"));
        assert!(captured[1].starts_with(b"HTTP/1.1 200"));
        assert!(captured[2].windows(6).any(|part| part == b"X-Hop:"));
    }

    #[tokio::test(start_paused = true)]
    async fn slow_sse_never_finishes_an_incompatible_or_incomplete_stream() {
        for head in [
            "503 Unavailable\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked",
            "200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked",
            "200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 5",
            "200 OK\r\nContent-Type: text/event-stream\r\nContent-Encoding: gzip\r\nTransfer-Encoding: chunked",
            "200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nContent-Type: text/plain",
        ] {
            let response = format!("HTTP/1.1 {head}\r\n\r\n0\r\n\r\n");
            let (wire, result) = delayed_sse(&[(150, response.as_bytes())], None).await;
            let err = result.unwrap_err();
            assert!(err.blocks_gateway_error && err.wrote_any);
            let delivery = CancellationToken::new();
            err.record_delivery_failure(&delivery);
            assert!(delivery.is_cancelled());
            assert_eq!(wire, SSE_OPEN);
        }
        let (wire, result) = delayed_sse(&[(150, b"")], None).await;
        assert!(result.unwrap_err().blocks_gateway_error);
        assert_eq!(wire, SSE_OPEN);
    }

    #[tokio::test(start_paused = true)]
    async fn slow_sse_preserves_first_byte_deadline_and_immediate_errors() {
        let error =
            b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
        let (wire, result) = delayed_sse(&[(1, error)], None).await;
        assert_eq!(wire, error);
        assert!(result.is_ok());
        let (wire, result) = delayed_sse(&[(700, error)], None).await;
        let failure = result.unwrap_err();
        assert!(failure.blocks_gateway_error);
        assert!(failure.err.to_string().contains("timed out"));
        assert_eq!(
            wire,
            [SSE_OPEN, SSE_COMMENT, SSE_COMMENT, SSE_COMMENT].concat()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn slow_sse_stops_comments_at_the_first_relay_byte() {
        let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
        let body = b"9\r\ndata: 7\n\n\r\n0\r\n\r\n";
        let (wire, result) = delayed_sse(
            &[
                (125, &head[..2]),
                (130, &head[2..]),
                (130, &body[..6]),
                (130, &body[6..]),
            ],
            None,
        )
        .await;
        assert!(result.unwrap().is_some());
        assert_eq!(wire, [SSE_OPEN, body].concat());
    }

    #[tokio::test]
    async fn test_a5_m5_m6_response_head_buffering_and_wrote_any_before_write() -> Result<()> {
        // 1. [A5-M6] Split invalid final response head across two reads: ZERO bytes may reach
        //    client before the complete head is validated, and wrote_any MUST be false!
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            let writer = tokio::spawn(async move {
                up_w.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n")
                    .await
                    .unwrap();
                up_w.flush().await.unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
                up_w.write_all(b"Transfer-Encoding: chunked\r\n\r\n")
                    .await
                    .unwrap();
                up_w.flush().await.unwrap();
            });

            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "POST",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            writer.await.unwrap();
            drop(cli_w);

            match res {
                Err(fwd_err) => {
                    let failed = CancellationToken::new();
                    fwd_err.record_delivery_failure(&failed);
                    assert!(!failed.is_cancelled());
                    assert!(!fwd_err.wrote_any, "invalid split head must set wrote_any=false");
                    assert!(
                        !fwd_err.blocks_gateway_error,
                        "invalid split head must not block 502 gateway error"
                    );
                }
                other => bail!("expected framing error on TE+CL split head, got {other:?}"),
            }
            let mut client_seen = Vec::new();
            cli_r.read_to_end(&mut client_seen).await?;
            assert!(
                client_seen.is_empty(),
                "zero bytes may be written to client for unvalidated invalid head, got: {:?}",
                String::from_utf8_lossy(&client_seen)
            );
        }

        // 2. [A5-M6] Valid interim 100 Continue + split final 200 OK head + body releases each
        //    validated head once and delivers complete response cleanly.
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            let writer = tokio::spawn(async move {
                // Send complete 100 Continue + partial 200 OK head together.
                up_w.write_all(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-")
                    .await
                    .unwrap();
                up_w.flush().await.unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
                // Complete final head + body.
                up_w.write_all(b"Length: 5\r\n\r\nhello").await.unwrap();
                up_w.flush().await.unwrap();
            });

            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "POST",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            writer.await.unwrap();
            drop(cli_w);
            assert!(res.is_ok(), "100 Continue + split 200 OK must succeed: {res:?}");
            let mut client_seen = Vec::new();
            cli_r.read_to_end(&mut client_seen).await?;
            assert_eq!(
                client_seen,
                b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: keep-alive\r\n\r\nhello"
            );
        }

        // 3. [A5-M5] Partial write or flush failure on the VERY FIRST downstream write MUST still
        //    report `wrote_any == true` so callers never append a second HTTP error response!
        struct PartialFailWriter {
            allow_bytes: usize,
            written: Vec<u8>,
            fail_on_flush: bool,
        }

        impl AsyncWrite for PartialFailWriter {
            fn poll_write(
                mut self: Pin<&mut Self>,
                _cx: &mut TaskContext<'_>,
                buf: &[u8],
            ) -> Poll<io::Result<usize>> {
                if self.allow_bytes == 0 {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "simulated partial write failure",
                    )));
                }
                let n = buf.len().min(self.allow_bytes);
                self.written.extend_from_slice(&buf[..n]);
                self.allow_bytes -= n;
                Poll::Ready(Ok(n))
            }

            fn poll_flush(
                self: Pin<&mut Self>,
                _cx: &mut TaskContext<'_>,
            ) -> Poll<io::Result<()>> {
                if self.fail_on_flush {
                    Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "simulated flush failure",
                    )))
                } else {
                    Poll::Ready(Ok(()))
                }
            }

            fn poll_shutdown(
                self: Pin<&mut Self>,
                _cx: &mut TaskContext<'_>,
            ) -> Poll<io::Result<()>> {
                Poll::Ready(Ok(()))
            }
        }

        for (allow_bytes, fail_on_flush) in [(8usize, false), (41, false), (1024, true)] {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            up_w.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                .await?;
            drop(up_w);

            let mut cli = PartialFailWriter {
                allow_bytes,
                written: Vec::new(),
                fail_on_flush,
            };
            let (_tx, mut shutdown_rx) = watch::channel(false);
            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli,
                "POST",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            match res {
                Err(fwd_err) => {
                    let failed = CancellationToken::new();
                    fwd_err.record_delivery_failure(&failed);
                    assert!(failed.is_cancelled());
                    assert!(
                        fwd_err.wrote_any && fwd_err.blocks_gateway_error,
                        "A5-M5: partial write/flush failure MUST report wrote_any & blocks_gateway_error (written={} B)",
                        cli.written.len()
                    );
                }
                other => bail!("expected write/flush error, got {other:?}"),
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_a5_m13_relay_response_idle_timeout_unblocks_slot() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-a5-m13")?;
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;

        // Stalled relay: reads request and never writes a response byte.
        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                tokio::spawn(async move {
                    let _ = read_http_request(&mut sock).await;
                    tokio::time::sleep(Duration::from_secs(60)).await;
                });
            }
        });

        let (bundle, guard, mut state) = AgyLoopbackProxy::prepare_state(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            Arc::new(PiiGuard::new(PiiMode::Off)),
            None,
            None,
            None,
        )
        .await?;
        assert!(state.relay_response_timeout > state.route1_idle_read_timeout);
        // Change only the response deadline. Reusing the client idle timeout here
        // would leave the stalled request waiting beyond the test deadline.
        state.relay_response_timeout = Duration::from_millis(80);
        let proxy = AgyLoopbackProxy::start_with_state(bundle, guard, state).await?;

        let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp.write_all(
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
            )
            .as_bytes(),
        )
        .await?;
        tcp.flush().await?;
        let _ = read_http_headers(&mut tcp).await?;

        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;
        let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
        let mut tls = client_connector.connect(server_name, tcp).await?;

        let req = format!(
            "POST /v1internal:streamGenerateContent?alt=sse HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: 2\r\n\r\n{{}}"
        );
        tls.write_all(req.as_bytes()).await?;
        tls.flush().await?;

        let (status, _) = timeout(
            Duration::from_secs(2),
            read_complete_http_response(&mut tls, "POST"),
        )
        .await
        .context("A5-M13: stalled relay response MUST time out promptly instead of hanging")??;
        assert_eq!(status, 502, "stalled relay read timeout before head must return 502");

        relay_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_a5_l7_ensure_cert_dir_nested_fchmod_and_nofollow() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = TestTempDir::new("agy-proxy-a5-l7")?;
        let nested = root.path().join("deep").join("certs");
        ensure_cert_dir(&nested)?;
        let meta = fs::symlink_metadata(&nested)?;
        assert!(meta.file_type().is_dir());
        assert_eq!(meta.permissions().mode() & 0o777, 0o700);
        assert_eq!(meta.uid(), unsafe { libc::geteuid() });

        let link = root.path().join("link-certs");
        symlink(&nested, &link)?;
        assert!(ensure_cert_dir(&link).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_r6_m6_unified_hop_by_hop_filter_across_all_forwarding_paths() -> Result<()> {
        // 1. Unit tests across Route 1 (`prepare_forwarded_request_head`) AND direct forwarding
        //    (`prepare_forwarded_direct_raw_head`, `prepare_forwarded_control_plane_head`).
        let raw = concat!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Authorization: Bearer origin-keep-123\r\n",
            "Proxy-Authorization: Basic cHJveHk6bGVhaw==\r\n",
            "Proxy-Connection: keep-alive\r\n",
            "Keep-Alive: timeout=5, max=100\r\n",
            "TE: trailers\r\n",
            "Trailer: X-Checksum\r\n",
            "Trailers: X-Legacy\r\n",
            "Expect: 100-continue\r\n",
            "Upgrade: h2c\r\n",
            "Connection: close, X-Hop-Secret\r\n",
            "Connection: X-Hop-Two\r\n",
            "X-Hop-Secret: must-not-cross\r\n",
            "X-Hop-Two: also-stripped\r\n",
            "X-End-To-End: preserve-me\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        );

        let (rl, hdrs) = parse_control_plane_request_head(raw.as_bytes())?;
        let outputs = [
            (
                "route1",
                String::from_utf8(prepare_forwarded_request_head(raw.as_bytes(), 2).to_vec())?,
            ),
            (
                "direct_raw",
                String::from_utf8(prepare_forwarded_direct_raw_head(raw.as_bytes(), 2).to_vec())?,
            ),
            (
                "control_plane",
                String::from_utf8(
                    prepare_forwarded_control_plane_head(
                        raw.as_bytes(),
                        &rl,
                        &hdrs,
                        2,
                        None,
                        false,
                        false,
                    )
                    .to_vec(),
                )?,
            ),
        ];

        for (label, out) in &outputs {
            let lower = out.to_ascii_lowercase();
            for forbidden in [
                "proxy-authorization:",
                "proxy-connection:",
                "keep-alive:",
                "te:",
                "trailer:",
                "trailers:",
                "expect:",
                "upgrade:",
                "x-hop-secret:",
                "x-hop-two:",
            ] {
                assert!(
                    !lower.contains(forbidden),
                    "{label}: forbidden hop-by-hop header {forbidden:?} survived filter:\n{out}"
                );
            }
            assert!(
                out.contains("Authorization: Bearer origin-keep-123\r\n"),
                "{label}: origin Authorization must be preserved:\n{out}"
            );
            assert!(
                out.contains("X-End-To-End: preserve-me\r\n"),
                "{label}: end-to-end header must be preserved:\n{out}"
            );
            assert!(
                out.contains("Content-Length: 2\r\n"),
                "{label}: Content-Length must be preserved:\n{out}"
            );
            if *label == "route1" {
                assert!(
                    out.contains("Connection: keep-alive\r\n")
                        && !lower.contains("connection: close"),
                    "{label}: local relay hop Connection: keep-alive must be emitted:\n{out}"
                );
            } else {
                // [R13-Proxy-M1] Direct upstream TLS connections are never pooled and always send
                // `Connection: close`.
                assert!(
                    out.contains("Connection: close\r\n")
                        && !lower.contains("connection: keep-alive"),
                    "{label}: direct upstream Connection: close must be emitted:\n{out}"
                );
            }
        }

        // 2. WebSocket upgrade on Route 1 preserves `Upgrade: websocket` and emits
        //    `Connection: Upgrade`, while STILL stripping nominated hop headers and proxy headers.
        let ws_raw = concat!(
            "GET /v1/responses HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Upgrade: websocket\r\n",
            "Connection: Upgrade, X-Ws-Hop\r\n",
            "X-Ws-Hop: strip-this\r\n",
            "Proxy-Authorization: Basic secret\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "\r\n",
        );
        let ws_out =
            String::from_utf8(prepare_forwarded_request_head(ws_raw.as_bytes(), 0).to_vec())?;
        let ws_lower = ws_out.to_ascii_lowercase();
        assert!(ws_out.contains("Upgrade: websocket\r\n"));
        assert!(ws_out.contains("Connection: Upgrade\r\n"));
        assert!(!ws_lower.contains("x-ws-hop:"));
        assert!(!ws_lower.contains("proxy-authorization:"));

        // Direct path NEVER preserves `Upgrade` even on WS-shaped headers.
        let direct_ws_out =
            String::from_utf8(prepare_forwarded_direct_raw_head(ws_raw.as_bytes(), 0).to_vec())?;
        assert!(!direct_ws_out.to_ascii_lowercase().contains("upgrade:"));

        // 3. `Connection: Content-Length` attack cannot strip framing: local `Content-Length` is
        //    regenerated for the exact body length.
        let cl_attack = concat!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Connection: content-length\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        );
        let cl_out =
            String::from_utf8(prepare_forwarded_request_head(cl_attack.as_bytes(), 2).to_vec())?;
        assert!(
            cl_out.contains("Content-Length: 2\r\n"),
            "Content-Length must be locally regenerated if nominated in Connection:\n{cl_out}"
        );

        // 4. End-to-end Route 1 proxy test: verify hop-by-hop headers NEVER reach mock relay,
        //    and `Connection: Host` is rejected with 400 Bad Request before reaching relay.
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let relay_seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let relay_seen_clone = Arc::clone(&relay_seen);
        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                let seen = Arc::clone(&relay_seen_clone);
                tokio::spawn(async move {
                    while let Ok(Some((head, _body))) = read_http_request(&mut sock).await {
                        seen.lock()
                            .unwrap()
                            .push(String::from_utf8_lossy(&head).into_owned());
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                            .await;
                        let _ = sock.flush().await;
                    }
                });
            }
        });

        let temp_dir = TestTempDir::new("agy-proxy-r6-m6")?;
        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            None,
            None,
            None,
            Arc::new(PiiGuard::new(PiiMode::Off)),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp.write_all(
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
            )
            .as_bytes(),
        )
        .await?;
        tcp.flush().await?;
        let _ = read_http_headers(&mut tcp).await?;
        let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
        let mut tls = client_connector.connect(server_name.clone(), tcp).await?;

        let req_with_hops = concat!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Authorization: Bearer origin-tok\r\n",
            "Proxy-Authorization: Basic proxy-secret\r\n",
            "Proxy-Connection: keep-alive\r\n",
            "Keep-Alive: timeout=10\r\n",
            "TE: trailers\r\n",
            "Connection: keep-alive, X-First-Hop-Only\r\n",
            "X-First-Hop-Only: secret-hop-val\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
            "{}",
        );
        tls.write_all(req_with_hops.as_bytes()).await?;
        tls.flush().await?;
        let (st, _) = read_complete_http_response(&mut tls, "POST").await?;
        assert_eq!(st, 200);

        // Second request: `Connection: Host` MUST be rejected with 400.
        let mut tcp2 = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp2.write_all(
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
            )
            .as_bytes(),
        )
        .await?;
        tcp2.flush().await?;
        let _ = read_http_headers(&mut tcp2).await?;
        let mut tls2 = client_connector.connect(server_name, tcp2).await?;
        let host_hop_req = concat!(
            "GET /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Connection: Host\r\n",
            "\r\n",
        );
        tls2.write_all(host_hop_req.as_bytes()).await?;
        tls2.flush().await?;
        let (st2, _) = read_complete_http_response(&mut tls2, "GET").await?;
        assert_eq!(st2, 400);

        let seen = relay_seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let lower = seen[0].to_ascii_lowercase();
        for forbidden in [
            "proxy-authorization:",
            "proxy-connection:",
            "keep-alive:",
            "te:",
            "x-first-hop-only:",
        ] {
            assert!(
                !lower.contains(forbidden),
                "Route 1 leaked hop-by-hop header {forbidden:?} to relay:\n{}",
                seen[0]
            );
        }
        assert!(seen[0].contains("Authorization: Bearer origin-tok\r\n"));

        relay_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_r6_m5_m7_streaming_holds_back_unvalidated_chunk_syntax_and_rejects_http10_te()
    -> Result<()> {
        // 1. [R6-H-M5] Unvalidated partial chunk size line with invalid quoted extension MUST NOT
        //    reach the client before validation fails.
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            let writer_task = tokio::spawn(async move {
                let _ = up_w
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=\"unclosed",
                    )
                    .await;
                tokio::time::sleep(Duration::from_millis(20)).await;
                let _ = up_w.write_all(b"\r\nhello\r\n0\r\n\r\n").await;
            });

            let (_tx, mut shutdown_rx) = watch::channel(false);
            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "POST",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            drop(cli_w);
            let _ = writer_task.await;

            assert!(res.is_err(), "malformed chunk extension must fail streaming");
            let mut client_seen = Vec::new();
            let _ = cli_r.read_to_end(&mut client_seen).await;
            assert_eq!(
                client_seen,
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                "ZERO unvalidated chunk size-line bytes may be forwarded to client"
            );
        }

        // 2. [R6-H-M5] Invalid post-chunk CRLF split across reads MUST NOT be forwarded to client.
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            let writer_task = tokio::spawn(async move {
                let _ = up_w
                    .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloX")
                    .await;
                tokio::time::sleep(Duration::from_millis(20)).await;
                let _ = up_w.write_all(b"Y\r\n0\r\n\r\n").await;
            });

            let (_tx, mut shutdown_rx) = watch::channel(false);
            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "POST",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            drop(cli_w);
            let _ = writer_task.await;

            assert!(res.is_err(), "corrupted post-chunk CRLF must fail streaming");
            let mut client_seen = Vec::new();
            let _ = cli_r.read_to_end(&mut client_seen).await;
            assert_eq!(
                client_seen,
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n5\r\nhello",
                "unvalidated post-chunk bytes 'X'/'Y' must never reach client"
            );
        }

        // 3. [R6-H-M7] HTTP/1.0 response with Transfer-Encoding: chunked + Connection: keep-alive
        //    MUST be rejected with wrote_any=false and NEVER enter the direct connection pool.
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            up_w.write_all(
                b"HTTP/1.0 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
            )
            .await?;
            drop(up_w);

            let (_tx, mut shutdown_rx) = watch::channel(false);
            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "GET",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            drop(cli_w);

            match res {
                Err(fwd_err) => {
                    assert!(
                        !fwd_err.wrote_any && !fwd_err.blocks_gateway_error,
                        "HTTP/1.0+TE rejection must occur before forwarding any byte to client"
                    );
                }
                other => bail!("expected HTTP/1.0+TE error, got {other:?}"),
            }
            let mut client_seen = Vec::new();
            let _ = cli_r.read_to_end(&mut client_seen).await;
            assert!(client_seen.is_empty());
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_r6_h2_m12_l5_expect_100_continue_417_active_slow_upload_and_sanitized_reject()
    -> Result<()> {
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let relay_seen = Arc::new(Mutex::new(Vec::<(String, Vec<u8>)>::new()));
        let relay_seen_clone = Arc::clone(&relay_seen);
        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                let seen = Arc::clone(&relay_seen_clone);
                tokio::spawn(async move {
                    while let Ok(Some((head, body))) = read_http_request(&mut sock).await {
                        seen.lock()
                            .unwrap()
                            .push((String::from_utf8_lossy(&head).into_owned(), body));
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                            .await;
                        let _ = sock.flush().await;
                    }
                });
            }
        });

        let temp_dir = TestTempDir::new("agy-proxy-r6-m12-l5")?;
        // Short per-read idle timeout (120ms) to verify active slow uploads reset the timer.
        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            None,
            None,
            None,
            Arc::new(PiiGuard::new(PiiMode::Off)),
            Duration::from_millis(120),
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;
            let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(server_name, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        // 1. [R6-H-M12] Expect: 100-continue — client waits for `100 Continue` BEFORE sending body.
        {
            let mut tls = open_tls().await?;
            let body = b"{\"ok\":\"async\"}";
            let head = format!(
                "POST /v1internal:streamGenerateContent HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            tls.write_all(head.as_bytes()).await?;
            tls.flush().await?;

            // Read interim `HTTP/1.1 100 Continue\r\n\r\n` before uploading body!
            let mut interim = Vec::new();
            let mut byte = [0u8; 1];
            while !interim.ends_with(b"\r\n\r\n") {
                let n = timeout(Duration::from_secs(2), tls.read(&mut byte))
                    .await
                    .context("timed out waiting for HTTP/1.1 100 Continue from proxy")??;
                assert!(n > 0, "unexpected EOF waiting for 100 Continue");
                interim.push(byte[0]);
            }
            assert_eq!(interim, b"HTTP/1.1 100 Continue\r\n\r\n");

            tls.write_all(body).await?;
            tls.flush().await?;
            let (st, resp_body) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(st, 200);
            assert_eq!(resp_body, b"ok");
        }

        // 2. [R6-H-M12] Unsupported Expect value -> immediate `417 Expectation Failed`.
        {
            let mut tls = open_tls().await?;
            let req = format!(
                "POST /v1internal:streamGenerateContent HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nExpect: custom-unknown\r\nContent-Length: 4\r\n\r\n"
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let (st, _) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(st, 417);
        }

        // 3. [R6-H-L5] Active slow upload spanning 200ms (> 120ms idle timeout) succeeds because
        //    each chunk makes read progress within the per-read idle window.
        {
            let mut tls = open_tls().await?;
            let head = format!(
                "POST /v1internal:streamGenerateContent HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: 16\r\n\r\n"
            );
            tls.write_all(head.as_bytes()).await?;
            tls.flush().await?;
            for chunk in [b"aaaa", b"bbbb", b"cccc", b"dddd"] {
                tokio::time::sleep(Duration::from_millis(50)).await;
                tls.write_all(chunk).await?;
                tls.flush().await?;
            }
            let (st, resp_body) = read_complete_http_response(&mut tls, "POST").await?;
            assert_eq!(st, 200);
            assert_eq!(resp_body, b"ok");
        }

        // 4. [R6-H-H2] Malformed target carrying secret query string fails with 400 Bad Request
        //    and fixed reason code (never echoing secret query string).
        {
            let mut tls = open_tls().await?;
            let bad_req = format!(
                "GET /v1internal/../secret?api_key=sk-secret-r6-h2 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\r\n"
            );
            tls.write_all(bad_req.as_bytes()).await?;
            tls.flush().await?;
            let (st, _) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(st, 400);
            assert_eq!(
                HttpRequestReadError::Malformed(anyhow::anyhow!("x")).reason_code(),
                "malformed_http_request"
            );
        }

        let seen = relay_seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert!(
            !seen[0].0.to_ascii_lowercase().contains("expect:"),
            "proxy must strip Expect header after locally answering 100 Continue:\n{}",
            seen[0].0
        );
        assert_eq!(seen[0].1, b"{\"ok\":\"async\"}");
        assert_eq!(seen[1].1, b"aaaabbbbccccdddd");

        relay_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_r6_l8_ensure_cert_dir_retains_verified_fd_and_dirfd_relative_write() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = TestTempDir::new("agy-proxy-r6-l8")?;

        // 1. Newly created cert_dir retains verified OwnedFd; even if the path is moved away after
        //    `ensure_cert_dir`, dirfd-relative write targets the ORIGINAL verified directory inode!
        let orig_dir = root.path().join("orig-certs");
        let verified = ensure_cert_dir(&orig_dir)?;
        let moved_dir = root.path().join("moved-certs");
        let decoy_dir = root.path().join("decoy-certs");
        fs::create_dir(&decoy_dir)?;
        fs::set_permissions(&decoy_dir, fs::Permissions::from_mode(0o700))?;
        fs::rename(&orig_dir, &moved_dir)?;
        fs::rename(&decoy_dir, &orig_dir)?;

        write_private_file_in_dir(verified.fd.as_fd(), CA_BUNDLE_FILENAME, b"pinned-to-fd")?;
        assert_eq!(
            fs::read(moved_dir.join(CA_BUNDLE_FILENAME))?,
            b"pinned-to-fd",
            "write_private_file_in_dir must write strictly into the verified dirfd inode"
        );
        assert!(
            !orig_dir.join(CA_BUNDLE_FILENAME).exists(),
            "swapped decoy directory at original pathname must remain untouched"
        );
        let mode = fs::symlink_metadata(moved_dir.join(CA_BUNDLE_FILENAME))?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        // 2. Existing 0o700 cert_dir also retains verified OwnedFd and rejects symlinks & dirs.
        let verified_existing = ensure_cert_dir(&moved_dir)?;
        let sentinel = root.path().join("sentinel-l8.txt");
        fs::write(&sentinel, b"UNTOUCHED")?;
        let sym_name = "sym-bundle.pem";
        symlink(&sentinel, moved_dir.join(sym_name))?;
        assert!(write_private_file_in_dir(verified_existing.fd.as_fd(), sym_name, b"evil").is_err());
        assert_eq!(fs::read(&sentinel)?, b"UNTOUCHED");

        fs::create_dir(moved_dir.join("sub-dir"))?;
        assert!(
            write_private_file_in_dir(verified_existing.fd.as_fd(), "sub-dir", b"evil").is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_r7_h3_inspected_www_googleapis_oauth_only_route() -> Result<()> {
        // 1. Strict path predicate allows ONLY canonical OAuth userinfo/tokeninfo paths.
        for ok_path in [
            "/oauth2/v1/userinfo",
            "/oauth2/v2/userinfo",
            "/oauth2/v2/userinfo?alt=json",
            "/oauth2/v3/userinfo",
            "/oauth2/v1/tokeninfo",
            "/oauth2/v1/tokeninfo?access_token=abc",
        ] {
            assert!(
                is_allowed_inspected_oauth_path(ok_path),
                "expected OAuth path {ok_path:?} to be allowed"
            );
        }
        for bad_path in [
            "/drive/v3/files",
            "/upload/drive/v3/files",
            "/gmail/v1/users/me/messages",
            "/oauth2/v2/userinfo/../drive",
            "/oauth2//v2/userinfo",
            "/oauth2/v2/%75serinfo",
            "/oauth2/v2/userinfo#frag",
            "/oauth2/v2/userinfo;param",
            "/OAUTH2/v2/userinfo",
            "/oauth2/v4/userinfo",
            "/",
        ] {
            assert!(
                !is_allowed_inspected_oauth_path(bad_path),
                "expected non-allowlisted path {bad_path:?} to be blocked"
            );
        }

        // 2. End-to-end TLS test on CONNECT www.googleapis.com:443.
        let temp_dir = TestTempDir::new("agy-proxy-r7-h3")?;
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;

        let upstream_pki = generate_ephemeral_pki(INSPECTED_OAUTH_HOST)?;
        let upstream_acceptor =
            build_tls_acceptor(upstream_pki.leaf_cert_der, upstream_pki.leaf_key_der)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let oauth_listener = TcpListener::bind("127.0.0.1:0").await?;
        let oauth_addr = oauth_listener.local_addr()?;
        let seen_requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_clone = Arc::clone(&seen_requests);
        let oauth_task = tokio::spawn(async move {
            while let Ok((tcp, _)) = oauth_listener.accept().await {
                let acceptor = upstream_acceptor.clone();
                let seen = Arc::clone(&seen_clone);
                tokio::spawn(async move {
                    if let Ok(mut tls) = acceptor.accept(tcp).await {
                        while let Ok(Some((head, _body))) = read_http_request(&mut tls).await {
                            seen.lock()
                                .unwrap()
                                .push(String::from_utf8_lossy(&head).into_owned());
                            let resp = concat!(
                                "HTTP/1.1 200 OK\r\n",
                                "Content-Type: application/json\r\n",
                                "Connection: X-Up-Hop\r\n",
                                "X-Up-Hop: strip-me\r\n",
                                "Content-Length: 13\r\n",
                                "\r\n",
                                "{\"sub\":\"123\"}"
                            );
                            if tls.write_all(resp.as_bytes()).await.is_err()
                                || tls.flush().await.is_err()
                            {
                                break;
                            }
                        }
                    }
                });
            }
        });

        let proxy = AgyLoopbackProxy::start_with_test_oauth_upstream(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_relay_addr,
            temp_dir.path(),
            upstream_connector,
            oauth_addr,
        )
        .await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_oauth_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                b"CONNECT www.googleapis.com:443 HTTP/1.1\r\nHost: www.googleapis.com:443\r\n\r\n",
            )
            .await?;
            tcp.flush().await?;
            let resp = read_http_headers(&mut tcp).await?;
            assert!(resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));
            let sni = ServerName::try_from(INSPECTED_OAUTH_HOST.to_string()).unwrap();
            let tls = client_connector.connect(sni, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        // Allowed GET /oauth2/v2/userinfo succeeds and strips hop-by-hop headers in BOTH directions.
        {
            let mut tls = open_oauth_tls().await?;
            let req = concat!(
                "GET /oauth2/v2/userinfo HTTP/1.1\r\n",
                "Host: www.googleapis.com\r\n",
                "Authorization: Bearer ya29.test_oauth_tok\r\n",
                "Connection: close, X-Cli-Hop\r\n",
                "X-Cli-Hop: secret-hop\r\n",
                "\r\n",
            );
            tls.write_all(req.as_bytes()).await?;
            tls.flush().await?;
            let mut raw_resp = Vec::new();
            timeout(Duration::from_secs(3), tls.read_to_end(&mut raw_resp)).await??;
            let resp_str = String::from_utf8(raw_resp)?;
            assert!(resp_str.starts_with("HTTP/1.1 200 OK\r\n"), "got {resp_str:?}");
            assert!(resp_str.ends_with("{\"sub\":\"123\"}"));
            assert!(
                !resp_str.contains("X-Up-Hop"),
                "R7-H-M2: response nominated hop-by-hop header must be stripped: {resp_str:?}"
            );
            assert!(resp_str.contains("Connection: close\r\n"));
        }

        // Disallowed Drive/Gmail/upload/POST/Host-mismatch requests MUST receive 403 Forbidden
        // and NEVER reach the mock upstream!
        for bad_req in [
            "GET /drive/v3/files HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n",
            "POST /upload/drive/v3/files HTTP/1.1\r\nHost: www.googleapis.com\r\nContent-Length: 4\r\n\r\ndata",
            "GET /gmail/v1/users/me/messages HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n",
            "POST /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nContent-Length: 2\r\n\r\n{}",
            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: evil.example.com\r\n\r\n",
        ] {
            let mut tls = open_oauth_tls().await?;
            tls.write_all(bad_req.as_bytes()).await?;
            tls.flush().await?;
            let (status, _) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(status, 403, "expected 403 Forbidden for {bad_req:?}");
        }

        let seen = seen_requests.lock().unwrap().clone();
        assert_eq!(
            seen.len(),
            1,
            "ONLY the single allowed GET /oauth2/v2/userinfo may reach upstream, got {seen:?}"
        );
        assert!(
            !seen[0].contains("X-Cli-Hop"),
            "request hop-by-hop header must be stripped before reaching upstream: {:?}",
            seen[0]
        );

        oauth_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_r7_m1_route1_websocket_upgrade_101_coalesced_and_bidirectional() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-r7-m1")?;
        let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let expected_accept = crate::ws::compute_ws_accept_key(ws_key);

        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let mode = Arc::new(AtomicU64::new(0)); // 0=valid 101+coalesced, 1=bad accept, 2=401 reject
        let mode_clone = Arc::clone(&mode);
        let accept_clone = expected_accept.clone();

        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                let m = mode_clone.load(Ordering::SeqCst);
                let accept_val = accept_clone.clone();
                tokio::spawn(async move {
                    let Ok(Some((_head, _body))) = read_http_request(&mut sock).await else {
                        return;
                    };
                    if m == 0 {
                        // Reply 101 Switching Protocols + coalesced server WebSocket frame in ONE write!
                        let mut resp = format!(
                            "HTTP/1.1 101 Switching Protocols\r\n\
                             Upgrade: websocket\r\n\
                             Connection: Upgrade, X-Ws-Hop\r\n\
                             X-Ws-Hop: strip-me\r\n\
                             Keep-Alive: timeout=5\r\n\
                             Sec-WebSocket-Accept: {accept_val}\r\n\
                             Sec-WebSocket-Protocol: realtime\r\n\
                             \r\n"
                        )
                        .into_bytes();
                        let hello_frame =
                            crate::ws::encode_ws_message(&crate::ws::WsMessage::Text("server-hello".into()), false)
                                .unwrap();
                        resp.extend_from_slice(&hello_frame);
                        let _ = sock.write_all(&resp).await;
                        let _ = sock.flush().await;

                        // Read one masked client WS message and echo an unmasked server WS reply.
                        let mut dec = crate::ws::WsStreamDecoder::new(true);
                        if let Ok(Some(crate::ws::WsMessage::Text(msg))) =
                            dec.read_next_message(&mut sock).await
                        {
                            let reply = crate::ws::encode_ws_message(
                                &crate::ws::WsMessage::Text(format!("echo:{msg}")),
                                false,
                            )
                            .unwrap();
                            let _ = sock.write_all(&reply).await;
                            let _ = sock.flush().await;
                        }
                        let _ = sock.shutdown().await;
                    } else if m == 1 {
                        // Invalid Sec-WebSocket-Accept -> proxy must reject with 502!
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: AAAAAAAAAAAAAAAAAAAAAAAAAAAA\r\n\r\n",
                            )
                            .await;
                        let _ = sock.flush().await;
                    } else {
                        // Non-101 HTTP rejection (401) -> proxy forwards cleanly!
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndeni",
                            )
                            .await;
                        let _ = sock.flush().await;
                    }
                });
            }
        });

        let proxy =
            AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, relay_addr, temp_dir.path()).await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;
            let sni = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(sni, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        let upgrade_req = format!(
            "GET /v1internal:ws HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {ws_key}\r\n\
             Sec-WebSocket-Protocol: realtime\r\n\
             \r\n"
        );

        // Case 1: Successful 101 upgrade + filtered headers + coalesced frame + bidirectional echo.
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;

            let mut head_buf = Vec::new();
            let mut b = [0u8; 1];
            while !head_buf.ends_with(b"\r\n\r\n") {
                let n = timeout(Duration::from_secs(3), tls.read(&mut b)).await??;
                assert!(n > 0);
                head_buf.push(b[0]);
            }
            let head_str = String::from_utf8(head_buf)?;
            assert!(head_str.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
            assert!(head_str.contains(&format!("Sec-WebSocket-Accept: {expected_accept}\r\n")));
            assert!(head_str.contains("Sec-WebSocket-Protocol: realtime\r\n"));
            assert!(head_str.contains("Upgrade: websocket\r\n"));
            assert!(head_str.contains("Connection: Upgrade\r\n"));
            assert!(!head_str.contains("X-Ws-Hop"), "nominated hop header must be stripped");
            assert!(!head_str.contains("Keep-Alive"), "Keep-Alive must be stripped");

            let mut cli_dec = crate::ws::WsStreamDecoder::new(false);
            let m1 = timeout(Duration::from_secs(3), cli_dec.read_next_message(&mut tls)).await??;
            assert_eq!(m1, Some(crate::ws::WsMessage::Text("server-hello".into())));

            let cli_ping =
                crate::ws::encode_ws_message(&crate::ws::WsMessage::Text("client-ping".into()), true)?;
            tls.write_all(&cli_ping).await?;
            tls.flush().await?;

            let m2 = timeout(Duration::from_secs(3), cli_dec.read_next_message(&mut tls)).await??;
            assert_eq!(m2, Some(crate::ws::WsMessage::Text("echo:client-ping".into())));
        }

        // Case 2: Invalid Sec-WebSocket-Accept from relay -> 502 Bad Gateway.
        mode.store(1, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;
            let (st, _) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(st, 502, "R7-H-M1: invalid 101 accept key must fail closed with 502");
        }

        // Case 3: Non-101 HTTP rejection (401) from relay is forwarded cleanly.
        mode.store(2, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;
            let (st, body) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(st, 401);
            assert_eq!(body, b"deni");
        }

        relay_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_r7_m2_response_hop_by_hop_header_and_trailer_filtering() -> Result<()> {
        let (mut up_w, mut up_r) = tokio::io::duplex(8192);
        let (mut cli_w, mut cli_r) = tokio::io::duplex(8192);
        let (_tx, mut shutdown_rx) = watch::channel(false);

        let raw_upstream = concat!(
            "HTTP/1.1 103 Early Hints\r\n",
            "Link: </app.js>; rel=preload\r\n",
            "Connection: X-Interim-Hop\r\n",
            "X-Interim-Hop: drop-1xx\r\n",
            "\r\n",
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/plain\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Connection: keep-alive, X-Custom-Hop, X-Trailer-Hop, Transfer-Encoding\r\n",
            "X-Custom-Hop: drop-final\r\n",
            "Keep-Alive: timeout=5, max=100\r\n",
            "Proxy-Authenticate: Basic realm=\"proxy\"\r\n",
            "Proxy-Connection: keep-alive\r\n",
            "TE: trailers\r\n",
            "Trailer: X-Trailer-Hop, X-Keep-Trailer\r\n",
            "Upgrade: h2c\r\n",
            "\r\n",
            "5\r\nhello\r\n",
            "0\r\n",
            "X-Trailer-Hop: drop-trailer\r\n",
            "Keep-Alive: drop-trailer-ka\r\n",
            "X-Keep-Trailer: keep-me\r\n",
            "\r\n",
        );
        up_w.write_all(raw_upstream.as_bytes()).await?;
        drop(up_w);

        let res = forward_http_response_streaming_with_keep_alive(
            &mut up_r,
            &mut cli_w,
            "POST",
            false, // client asked for close -> local downstream emits Connection: close
            Duration::from_secs(2),
            Duration::from_secs(2),
            &mut shutdown_rx,
        )
        .await
        .expect("filtered response succeeds")
        .expect("not shut down");
        assert!(res.keep_alive, "upstream keep-alive remains true");
        drop(cli_w);

        let mut seen = Vec::new();
        cli_r.read_to_end(&mut seen).await?;
        let seen_str = String::from_utf8(seen)?;
        let expected = concat!(
            "HTTP/1.1 103 Early Hints\r\n",
            "Link: </app.js>; rel=preload\r\n",
            "\r\n",
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/plain\r\n",
            "Transfer-Encoding: chunked\r\n",
            "Connection: close\r\n",
            "\r\n",
            "5\r\nhello\r\n",
            "0\r\n",
            "X-Keep-Trailer: keep-me\r\n",
            "\r\n",
        );
        assert_eq!(seen_str, expected);
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_r7_m9_per_instance_ca_bundle_and_trusted_ancestor_check() -> Result<()> {
        let root = TestTempDir::new("agy-proxy-r7-m9")?;
        let shared_dir = root.path().join("shared-certs");
        let unused_relay_addr: SocketAddr = "127.0.0.1:9".parse()?;

        // 1. Two concurrent proxies sharing the SAME cert_dir get DISTINCT per-instance bundle
        //    filenames and NEVER overwrite each other's ephemeral trust root.
        let p1 = AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, unused_relay_addr, &shared_dir)
            .await?;
        let p2 = AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, unused_relay_addr, &shared_dir)
            .await?;
        let p1_path = p1.ca_bundle_path().to_path_buf();
        let p2_path = p2.ca_bundle_path().to_path_buf();
        assert_ne!(
            p1_path, p2_path,
            "R7-H-M9: concurrent proxies must have distinct per-instance CA bundle paths"
        );
        let p1_pem = fs::read_to_string(&p1_path)?;
        let p2_pem = fs::read_to_string(&p2_path)?;
        assert_ne!(
            p1_pem, p2_pem,
            "R7-H-M9: each proxy must preserve its own distinct ephemeral CA cert on disk"
        );

        // Shutting down p1 cleans up ONLY p1's bundle; p2's bundle remains intact!
        p1.shutdown();
        assert!(!p1_path.exists());
        assert!(p2_path.is_file());
        assert_eq!(fs::read_to_string(&p2_path)?, p2_pem);
        p2.shutdown();
        assert!(!p2_path.exists());

        // 2. Replaceable group/world-writable non-sticky ancestor directory MUST be rejected!
        for bad_ancestor_mode in [0o777, 0o775, 0o770, 0o757] {
            let bad_parent = root.path().join(format!("bad-anc-{bad_ancestor_mode:o}"));
            fs::create_dir(&bad_parent)?;
            let inner_certs = bad_parent.join("certs");
            fs::create_dir(&inner_certs)?;
            fs::set_permissions(&inner_certs, fs::Permissions::from_mode(0o700))?;
            fs::set_permissions(&bad_parent, fs::Permissions::from_mode(bad_ancestor_mode))?;

            let err = ensure_cert_dir(&inner_certs)
                .err()
                .expect("replaceable non-sticky group/world-writable ancestor must be rejected");
            assert!(
                err.to_string().contains("non-sticky ancestor"),
                "unexpected error for ancestor mode {bad_ancestor_mode:04o}: {err}"
            );
            // Restore safe permissions so TestTempDir Drop cleans up cleanly.
            fs::set_permissions(&bad_parent, fs::Permissions::from_mode(0o700))?;
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_r8_proxy_m4_ws_upgrade_handles_bounded_1xx_before_101_and_preserves_coalesced_frames()
    -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-r8-m4")?;
        let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let expected_accept = crate::ws::compute_ws_accept_key(ws_key);

        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        // 0 = 103 + 102 + 101 + coalesced frame
        // 1 = 103 + 401 non-upgrade rejection
        // 2 = 17x 103 (exceeds MAX_WS_INTERIM_RESPONSES = 16)
        // 3 = malformed 103 with Content-Length (must fail with 502 before forwarding 103)
        let mode = Arc::new(AtomicU64::new(0));
        let mode_clone = Arc::clone(&mode);
        let accept_clone = expected_accept.clone();

        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                let m = mode_clone.load(Ordering::SeqCst);
                let accept_val = accept_clone.clone();
                tokio::spawn(async move {
                    let Ok(Some((_head, _body))) = read_http_request(&mut sock).await else {
                        return;
                    };
                    match m {
                        0 => {
                            let mut resp = format!(
                                "HTTP/1.1 103 Early Hints\r\n\
                                 Link: </ws>; rel=preload\r\n\
                                 Connection: X-Interim-Hop\r\n\
                                 X-Interim-Hop: strip-1xx\r\n\
                                 \r\n\
                                 HTTP/1.1 102 Processing\r\n\
                                 \r\n\
                                 HTTP/1.1 101 Switching Protocols\r\n\
                                 Upgrade: websocket\r\n\
                                 Connection: Upgrade\r\n\
                                 Sec-WebSocket-Accept: {accept_val}\r\n\
                                 \r\n"
                            )
                            .into_bytes();
                            let hello_frame = crate::ws::encode_ws_message(
                                &crate::ws::WsMessage::Text("hello-after-1xx".into()),
                                false,
                            )
                            .unwrap();
                            resp.extend_from_slice(&hello_frame);
                            let _ = sock.write_all(&resp).await;
                            let _ = sock.flush().await;

                            let mut dec = crate::ws::WsStreamDecoder::new(true);
                            if let Ok(Some(crate::ws::WsMessage::Text(msg))) =
                                dec.read_next_message(&mut sock).await
                            {
                                let reply = crate::ws::encode_ws_message(
                                    &crate::ws::WsMessage::Text(format!("echo:{msg}")),
                                    false,
                                )
                                .unwrap();
                                let _ = sock.write_all(&reply).await;
                                let _ = sock.flush().await;
                            }
                            let _ = sock.shutdown().await;
                        }
                        1 => {
                            let resp = concat!(
                                "HTTP/1.1 103 Early Hints\r\n",
                                "Link: </login>; rel=preload\r\n",
                                "\r\n",
                                "HTTP/1.1 401 Unauthorized\r\n",
                                "Content-Length: 4\r\n",
                                "Connection: close\r\n",
                                "\r\n",
                                "deni"
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                            let _ = sock.flush().await;
                        }
                        2 => {
                            let mut flood = String::new();
                            for _ in 0..=MAX_WS_INTERIM_RESPONSES {
                                flood.push_str("HTTP/1.1 103 Early Hints\r\n\r\n");
                            }
                            flood.push_str(&format!(
                                "HTTP/1.1 101 Switching Protocols\r\n\
                                 Upgrade: websocket\r\n\
                                 Connection: Upgrade\r\n\
                                 Sec-WebSocket-Accept: {accept_val}\r\n\r\n"
                            ));
                            let _ = sock.write_all(flood.as_bytes()).await;
                            let _ = sock.flush().await;
                        }
                        _ => {
                            let bad = concat!(
                                "HTTP/1.1 103 Early Hints\r\n",
                                "Content-Length: 5\r\n",
                                "\r\n"
                            );
                            let _ = sock.write_all(bad.as_bytes()).await;
                            let _ = sock.flush().await;
                        }
                    }
                });
            }
        });

        let proxy =
            AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, relay_addr, temp_dir.path()).await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;
            let sni = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(sni, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        async fn read_one_head(
            stream: &mut tokio_rustls::client::TlsStream<TcpStream>,
        ) -> Result<Option<String>> {
            let mut buf = Vec::new();
            let mut b = [0u8; 1];
            while !buf.ends_with(b"\r\n\r\n") {
                let n = timeout(Duration::from_secs(3), stream.read(&mut b)).await??;
                if n == 0 {
                    return Ok(None);
                }
                buf.push(b[0]);
            }
            Ok(Some(String::from_utf8(buf)?))
        }

        let upgrade_req = format!(
            "GET /v1internal:ws HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {ws_key}\r\n\
             \r\n"
        );

        // Case 0: Coalesced 103 + 102 + 101 + WS frame all succeed with hop-by-hop filtering.
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;

            let h1 = read_one_head(&mut tls).await?.expect("103 head");
            assert!(h1.starts_with("HTTP/1.1 103 Early Hints\r\n"), "got {h1:?}");
            assert!(h1.contains("Link: </ws>; rel=preload\r\n"));
            assert!(!h1.contains("X-Interim-Hop"));

            let h2 = read_one_head(&mut tls).await?.expect("102 head");
            assert!(h2.starts_with("HTTP/1.1 102 Processing\r\n"), "got {h2:?}");

            let h3 = read_one_head(&mut tls).await?.expect("101 head");
            assert!(h3.starts_with("HTTP/1.1 101 Switching Protocols\r\n"), "got {h3:?}");

            let mut dec = crate::ws::WsStreamDecoder::new(false);
            let m1 = timeout(Duration::from_secs(3), dec.read_next_message(&mut tls)).await??;
            assert_eq!(m1, Some(crate::ws::WsMessage::Text("hello-after-1xx".into())));

            let ping = crate::ws::encode_ws_message(
                &crate::ws::WsMessage::Text("ping-1xx".into()),
                true,
            )?;
            tls.write_all(&ping).await?;
            tls.flush().await?;
            let m2 = timeout(Duration::from_secs(3), dec.read_next_message(&mut tls)).await??;
            assert_eq!(m2, Some(crate::ws::WsMessage::Text("echo:ping-1xx".into())));
        }

        // Case 1: 103 followed by 401 Unauthorized delegates cleanly to HTTP streaming.
        mode.store(1, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;

            let h1 = read_one_head(&mut tls).await?.expect("103 head");
            assert!(h1.starts_with("HTTP/1.1 103 Early Hints\r\n"));
            let (st, body) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(st, 401);
            assert_eq!(body, b"deni");
        }

        // Case 2: Exceeding MAX_WS_INTERIM_RESPONSES aborts before forwarding 101 and emits a
        // clean final 502 Bad Gateway after the 16 completed 103 heads (R9-Proxy-L1).
        mode.store(2, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;

            let mut received_heads = Vec::new();
            while let Some(h) = read_one_head(&mut tls).await? {
                received_heads.push(h);
            }
            assert_eq!(received_heads.len(), MAX_WS_INTERIM_RESPONSES + 1);
            assert!(
                received_heads[..MAX_WS_INTERIM_RESPONSES]
                    .iter()
                    .all(|h| h.starts_with("HTTP/1.1 103 "))
            );
            assert!(
                received_heads[MAX_WS_INTERIM_RESPONSES]
                    .starts_with("HTTP/1.1 502 Bad Gateway\r\n"),
                "R9-Proxy-L1: expected final 502 Bad Gateway after completed 1xx heads, got {:?}",
                received_heads[MAX_WS_INTERIM_RESPONSES]
            );
        }

        // Case 3: Malformed 103 carrying Content-Length fails closed with 502 before forwarding 103.
        mode.store(3, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;
            let (st, _) = read_complete_http_response(&mut tls, "GET").await?;
            assert_eq!(st, 502);
        }

        relay_task.abort();
        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_r8_proxy_m5_m6_oauth_head_rejection_no_100_continue_and_static_log_labels()
    -> Result<()> {
        let inspect = |raw: &[u8], is_chunked, content_length| {
            let mut parsed = parse_request_head_for_read(raw).unwrap();
            parsed.is_chunked = is_chunked;
            parsed.content_length = content_length;
            inspect_oauth_request_head_policy(&ProxyRequestHead::new(parsed))
        };
        // 1. [R8-Proxy-M6] Pure policy check exposes ONLY fixed static reasons and NEVER returns
        //    unrecognized path segments (document/account IDs) in log labels.
        let secret_drive_head =
            b"GET /drive/v3/files/secret-doc-id-999 HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n";
        let err = inspect(secret_drive_head, false, None).expect_err("Drive path must be rejected");
        assert_eq!(err, ("disallowed_path", REJECTED_OAUTH_PATH_LOG_LABEL));
        assert!(!err.1.contains("secret-doc-id-999"));
        assert!(!err.1.contains("drive"));

        let post_drive_head =
            b"POST /upload/drive/v3/files/acct-42 HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n";
        let err =
            inspect(post_drive_head, false, Some(1024)).expect_err("POST upload must be rejected");
        assert_eq!(err, ("disallowed_method", REJECTED_OAUTH_PATH_LOG_LABEL));
        assert!(!err.1.contains("acct-42"));

        let post_allowed_head =
            b"POST /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n";
        assert_eq!(
            inspect(post_allowed_head, false, Some(2)),
            Err(("disallowed_method", "/oauth2/v2/userinfo"))
        );

        let get_body_head =
            b"GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\n\r\n";
        assert_eq!(
            inspect(get_body_head, false, Some(16)),
            Err(("disallowed_request_body", "/oauth2/v2/userinfo"))
        );
        assert_eq!(
            inspect(get_body_head, true, None),
            Err(("disallowed_request_body", "/oauth2/v2/userinfo"))
        );
        assert_eq!(
            inspect(get_body_head, false, Some(0)),
            Ok("/oauth2/v2/userinfo")
        );

        let upgrade_head = b"GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nUpgrade: websocket\r\n\r\n";
        assert_eq!(
            inspect(upgrade_head, false, None),
            Err(("disallowed_upgrade", "/oauth2/v2/userinfo"))
        );

        let bad_host_head =
            b"GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: evil.example.com\r\n\r\n";
        assert_eq!(
            inspect(bad_host_head, false, None),
            Err(("disallowed_host", "/oauth2/v2/userinfo"))
        );

        // 2. [R8-Proxy-M5] End-to-end OAuth TLS connection rejects upload heads with `Expect:
        //    100-continue` and large `Content-Length` / `Transfer-Encoding: chunked` IMMEDIATELY
        //    with 403 Forbidden WITHOUT sending `100 Continue` or waiting for any body bytes!
        let temp_dir = TestTempDir::new("agy-proxy-r8-m5")?;
        let unused_addr: SocketAddr = "127.0.0.1:9".parse()?;
        let upstream_pki = generate_ephemeral_pki(INSPECTED_OAUTH_HOST)?;
        let upstream_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;
        let proxy = AgyLoopbackProxy::start_with_test_oauth_upstream(
            DEFAULT_AGY_UPSTREAM_HOST,
            unused_addr,
            temp_dir.path(),
            upstream_connector,
            unused_addr,
        )
        .await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        for head_only_upload in [
            "POST /upload/drive/v3/files/secret-file HTTP/1.1\r\nHost: www.googleapis.com\r\nContent-Length: 10485760\r\nExpect: 100-continue\r\n\r\n",
            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n",
            "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: www.googleapis.com\r\nContent-Length: 524288\r\nExpect: 100-continue\r\n\r\n",
        ] {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                b"CONNECT www.googleapis.com:443 HTTP/1.1\r\nHost: www.googleapis.com:443\r\n\r\n",
            )
            .await?;
            tcp.flush().await?;
            let connect_resp = read_http_headers(&mut tcp).await?;
            assert!(connect_resp.starts_with("HTTP/1.1 200 Connection Established\r\n"));
            let sni = ServerName::try_from(INSPECTED_OAUTH_HOST.to_string()).unwrap();
            let mut tls = client_connector.connect(sni, tcp).await?;

            // Send ONLY the request head (zero body bytes!) and expect immediate 403 without 100.
            tls.write_all(head_only_upload.as_bytes()).await?;
            tls.flush().await?;

            let mut raw_resp = Vec::new();
            timeout(Duration::from_secs(2), tls.read_to_end(&mut raw_resp)).await??;
            let resp_str = String::from_utf8(raw_resp)?;
            assert!(
                !resp_str.contains("100 Continue"),
                "R8-Proxy-M5: must NEVER send 100 Continue for rejected upload head: {resp_str:?}"
            );
            assert!(
                resp_str.starts_with("HTTP/1.1 403 Forbidden\r\n"),
                "R8-Proxy-M5: expected immediate 403 Forbidden from head, got {resp_str:?}"
            );
        }

        proxy.shutdown();
        Ok(())
    }

    #[tokio::test]
    async fn test_r8_proxy_m7_m8_m9_l1_hashset_cert_dir_framing_and_ca_guard() -> Result<()> {
        // 1. [R8-Proxy-M7] HashSet-backed hop-by-hop nomination handles many distinct tokens cleanly.
        let mut conn_tokens = Vec::with_capacity(200);
        let mut resp_head = String::from("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n");
        for i in 0..200 {
            let tok = format!("X-Nom-{i:03}");
            conn_tokens.push(tok.clone());
            resp_head.push_str(&format!("{tok}: drop-{i}\r\n"));
        }
        resp_head.push_str("X-Keep-End2End: ok\r\n");
        resp_head.push_str(&format!("Connection: {}\r\n\r\n", conn_tokens.join(", ")));

        let (filtered, nominated) =
            filter_http_response_head(resp_head.as_bytes(), true, true, false)?;
        assert_eq!(nominated.len(), 200);
        assert!(nominated.contains("x-nom-000"));
        assert!(nominated.contains("x-nom-199"));
        let filtered_str = String::from_utf8(filtered.to_vec())?;
        assert!(filtered_str.contains("X-Keep-End2End: ok\r\n"));
        assert!(!filtered_str.contains("X-Nom-000"));
        assert!(!filtered_str.contains("X-Nom-199"));

        // 2. [R8-Proxy-M8] Untrusted ancestor is rejected BEFORE leaf creation, and pre-existing
        //    concurrent directories (`EEXIST`) NEVER have their permissions mutated via `fchmod`.
        #[cfg(unix)]
        {
            let root = TestTempDir::new("agy-proxy-r8-m8")?;

            // Non-existent leaf under replaceable 0o777 non-sticky parent must NOT be created!
            let bad_parent = root.path().join("world-writable-parent");
            fs::create_dir(&bad_parent)?;
            fs::set_permissions(&bad_parent, fs::Permissions::from_mode(0o777))?;
            let never_created_leaf = bad_parent.join("new-certs");
            let err = ensure_cert_dir(&never_created_leaf)
                .err()
                .expect("R8-Proxy-M8: untrusted parent must fail before creating leaf");
            assert!(err.to_string().contains("non-sticky ancestor"));
            assert!(
                !never_created_leaf.exists(),
                "R8-Proxy-M8: leaf cert_dir must NEVER be created under untrusted parent"
            );
            fs::set_permissions(&bad_parent, fs::Permissions::from_mode(0o700))?;

            // Simulate concurrent `EEXIST` inside a trusted parent: pre-existing 0o755 leaf MUST
            // be rejected WITHOUT mutating its permissions to 0o700!
            let trusted_parent = root.path().join("trusted-parent");
            fs::create_dir(&trusted_parent)?;
            fs::set_permissions(&trusted_parent, fs::Permissions::from_mode(0o700))?;
            let preexisting_leaf = trusted_parent.join("existing-755");
            fs::create_dir(&preexisting_leaf)?;
            fs::set_permissions(&preexisting_leaf, fs::Permissions::from_mode(0o755))?;
            let parent_file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&trusted_parent)?;
            let leaf_cstr = CString::new("existing-755").unwrap();
            let err = open_or_create_dir_at(
                parent_file.as_fd(),
                &leaf_cstr,
                &preexisting_leaf,
                true,
            )
            .expect_err("R8-Proxy-M8: pre-existing 0o755 leaf must be rejected on EEXIST");
            assert!(err.to_string().contains("insecure permissions"));
            let mode_after =
                fs::symlink_metadata(&preexisting_leaf)?.permissions().mode() & 0o777;
            assert_eq!(
                mode_after, 0o755,
                "R8-Proxy-M8: rejected pre-existing directory permissions must NOT be mutated"
            );
        }

        // 3. [R8-Proxy-M9] Framing-only streaming forwards multi-chunk response + filtered trailers
        //    byte-for-byte cleanly.
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            let chunk_data = "M".repeat(2048);
            let mut wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive, X-Drop-Tr\r\n\r\n".to_vec();
            for _ in 0..32 {
                wire.extend_from_slice(
                    format!("{:x}\r\n{}\r\n", chunk_data.len(), chunk_data).as_bytes(),
                );
            }
            wire.extend_from_slice(b"0\r\nX-Drop-Tr: secret\r\nX-Keep-Tr: ok\r\n\r\n");

            let producer = tokio::spawn(async move {
                for piece in wire.chunks(777) {
                    up_w.write_all(piece).await.unwrap();
                }
            });
            let consumer = tokio::spawn(async move {
                let mut out = Vec::new();
                cli_r.read_to_end(&mut out).await.unwrap();
                out
            });

            let outcome = forward_http_response_streaming_with_keep_alive(
                &mut up_r,
                &mut cli_w,
                "POST",
                true,
                Duration::from_secs(5),
                Duration::from_secs(5),
                &mut shutdown_rx,
            )
            .await
            .expect("framing-only streaming succeeds")
            .expect("not shut down");
            assert!(outcome.keep_alive);
            drop(cli_w);
            producer.await?;
            let forwarded = consumer.await?;
            let mut verify_tracker = HttpResponseStreamTracker::for_method("POST");
            verify_tracker.feed(&forwarded)?;
            assert!(verify_tracker.is_complete());
            let parsed = verify_tracker.parsed_summary()?;
            assert_eq!(parsed.body.len(), 32 * 2048);
            assert!(forwarded.windows(13).any(|w| w == b"X-Keep-Tr: ok"));
            assert!(!forwarded.windows(9).any(|w| w == b"X-Drop-Tr"));
        }

        // 4. [R8-Proxy-L1] Dropping the RAII CaBundleCleanupGuard immediately unlinks the bundle
        //    file so failed proxy startup never leaves orphaned per-instance CA bundles behind.
        {
            let root = TestTempDir::new("agy-proxy-r8-l1")?;
            let pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
            let bundle_path = {
                let (path, _sys_pem, _guard) = write_ca_bundle(root.path(), &pki.ca_pem)?;
                assert!(path.is_file(), "CA bundle file should exist while guard is live");
                path
                // `_guard` drops here without transferring ownership to `AgyLoopbackProxy`.
            };
            assert!(
                !bundle_path.exists(),
                "R8-Proxy-L1: dropping CaBundleCleanupGuard on startup failure must unlink bundle"
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_r9_proxy_l1_l2_ws_1xx_eof_returns_502_and_ca_bundle_write_failure_cleanup()
    -> Result<()> {
        // 1. [R9-Proxy-L1] If the relay sends a complete 103 Early Hints head and then closes
        //    cleanly (EOF) or returns an invalid 101 before final commitment, the proxy MUST
        //    still send `502 Bad Gateway` cleanly after the completed 103 head!
        let temp_dir = TestTempDir::new("agy-proxy-r9-l1")?;
        let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        // 0 = 103 Early Hints then clean EOF before final head
        // 1 = 103 Early Hints then bad 101 (wrong Sec-WebSocket-Accept)
        // 2 = 103 Early Hints for direct partial-write failure test
        let mode = Arc::new(AtomicU64::new(0));
        let mode_clone = Arc::clone(&mode);

        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                let m = mode_clone.load(Ordering::SeqCst);
                tokio::spawn(async move {
                    let Ok(Some((_head, _body))) = read_http_request(&mut sock).await else {
                        return;
                    };
                    match m {
                        0 | 2 => {
                            let _ = sock
                                .write_all(
                                    b"HTTP/1.1 103 Early Hints\r\nLink: </pre>; rel=preload\r\n\r\n",
                                )
                                .await;
                            let _ = sock.flush().await;
                            let _ = sock.shutdown().await;
                        }
                        _ => {
                            let _ = sock
                                .write_all(
                                    b"HTTP/1.1 103 Early Hints\r\n\r\n\
                                      HTTP/1.1 101 Switching Protocols\r\n\
                                      Upgrade: websocket\r\n\
                                      Connection: Upgrade\r\n\
                                      Sec-WebSocket-Accept: WRONG_ACCEPT_VALUE\r\n\r\n",
                                )
                                .await;
                            let _ = sock.flush().await;
                            let _ = sock.shutdown().await;
                        }
                    }
                });
            }
        });

        let proxy =
            AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, relay_addr, temp_dir.path()).await?;
        let ca_pem = fs::read_to_string(proxy.ca_bundle_path())?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_tls = || async {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;
            let sni = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(sni, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        async fn read_head(
            stream: &mut tokio_rustls::client::TlsStream<TcpStream>,
        ) -> Result<Option<String>> {
            let mut buf = Vec::new();
            let mut b = [0u8; 1];
            while !buf.ends_with(b"\r\n\r\n") {
                let n = timeout(Duration::from_secs(3), stream.read(&mut b)).await??;
                if n == 0 {
                    return Ok(None);
                }
                buf.push(b[0]);
            }
            Ok(Some(String::from_utf8(buf)?))
        }

        let upgrade_req = format!(
            "GET /v1internal:ws HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {ws_key}\r\n\
             \r\n"
        );

        // 1a. Clean EOF after completed 103 Early Hints -> client receives 103 then 502 Bad Gateway.
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;
            let h1 = read_head(&mut tls).await?.expect("completed 103 head");
            assert!(h1.starts_with("HTTP/1.1 103 Early Hints\r\n"), "got {h1:?}");
            let h2 = read_head(&mut tls)
                .await?
                .expect("R9-Proxy-L1: 502 Bad Gateway must follow clean 103 + relay EOF");
            assert!(h2.starts_with("HTTP/1.1 502 Bad Gateway\r\n"), "got {h2:?}");
        }

        // 1b. Invalid 101 after completed 103 Early Hints -> client receives 103 then 502 Bad Gateway.
        mode.store(1, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(upgrade_req.as_bytes()).await?;
            tls.flush().await?;
            let h1 = read_head(&mut tls).await?.expect("completed 103 head");
            assert!(h1.starts_with("HTTP/1.1 103 Early Hints\r\n"), "got {h1:?}");
            let h2 = read_head(&mut tls)
                .await?
                .expect("R9-Proxy-L1: 502 Bad Gateway must follow clean 103 + invalid 101");
            assert!(h2.starts_with("HTTP/1.1 502 Bad Gateway\r\n"), "got {h2:?}");
        }

        // 1c. Partial downstream write failure mid-103 MUST report `blocks_gateway_error == true`
        //     so `handle_target_tls_connection` closes cleanly without appending 502 onto partial bytes.
        mode.store(2, Ordering::SeqCst);
        {
            struct PartialFailRw {
                allow_bytes: usize,
            }
            impl AsyncRead for PartialFailRw {
                fn poll_read(
                    self: Pin<&mut Self>,
                    _cx: &mut TaskContext<'_>,
                    _buf: &mut ReadBuf<'_>,
                ) -> Poll<io::Result<()>> {
                    Poll::Ready(Ok(()))
                }
            }
            impl AsyncWrite for PartialFailRw {
                fn poll_write(
                    mut self: Pin<&mut Self>,
                    _cx: &mut TaskContext<'_>,
                    buf: &[u8],
                ) -> Poll<io::Result<usize>> {
                    if self.allow_bytes == 0 {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "simulated partial 1xx write failure",
                        )));
                    }
                    let n = buf.len().min(self.allow_bytes);
                    self.allow_bytes -= n;
                    Poll::Ready(Ok(n))
                }
                fn poll_flush(
                    self: Pin<&mut Self>,
                    _cx: &mut TaskContext<'_>,
                ) -> Poll<io::Result<()>> {
                    Poll::Ready(Ok(()))
                }
                fn poll_shutdown(
                    self: Pin<&mut Self>,
                    _cx: &mut TaskContext<'_>,
                ) -> Poll<io::Result<()>> {
                    Poll::Ready(Ok(()))
                }
            }

            let pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
            let state = ProxyState {
                target_host: DEFAULT_AGY_UPSTREAM_HOST.to_string(),
                relay_addr,
                tls_acceptor: build_tls_acceptor(pki.leaf_cert_der, pki.leaf_key_der)?,
                oauth_tls_acceptor: build_tls_acceptor(
                    pki.oauth_leaf_cert_der,
                    pki.oauth_leaf_key_der,
                )?,
                oauth2_token_tls_acceptor: build_tls_acceptor(
                    pki.oauth2_token_leaf_cert_der,
                    pki.oauth2_token_leaf_key_der,
                )?,
                upstream_tls_connector: build_test_tls_connector(&pki.ca_pem)?,
                pii_guard: Arc::new(PiiGuard::new(PiiMode::Scrub)),
                pii_errors: None,
                credential_recorder: None,
                direct_request_validator: None,
                route1_idle_read_timeout: Duration::from_secs(5),
                relay_response_timeout: Duration::from_secs(5),
                route1_client_write_timeout: Duration::from_secs(5),
                conn_limit: Arc::new(Semaphore::new(4)),
                reject_limit: Arc::new(Semaphore::new(4)),
                active_tasks: Arc::new(Mutex::new(Vec::new())),
                any_handler_failed: Arc::new(AtomicBool::new(false)),
                delivery_failed: CancellationToken::new(),
                test_direct_upstream_addr: None,
                test_oauth_upstream_addr: None,
                test_passthrough_addr: None,
            };
            let mut relay_conn = None;
            let mut failing_client = PartialFailRw { allow_bytes: 10 };
            let (_tx, mut shutdown_rx) = watch::channel(false);
            let res = forward_ws_upgrade_via_relay(
                &state,
                &mut relay_conn,
                upgrade_req.as_bytes(),
                ws_key,
                &[],
                true,
                &mut failing_client,
                &mut shutdown_rx,
            )
            .await;
            match res {
                Err(fwd_err) => {
                    fwd_err.record_delivery_failure(&state.delivery_failed);
                    assert!(state.delivery_failed.is_cancelled());
                    assert!(
                        fwd_err.blocks_gateway_error,
                        "R9-Proxy-L1: partial 1xx write failure MUST block appending 502"
                    );
                }
                other => bail!("expected partial write error, got {other:?}"),
            }
        }

        relay_task.abort();
        proxy.shutdown();

        // 2. [R9-Proxy-L2] `create_new_private_file_guarded` arms `CaBundleCleanupGuard`
        //    immediately after `create_new` succeeds so a write or flush failure never leaves a
        //    partial CA bundle behind (both with a `CaBundleCleanupGuard` and standalone).
        {
            let root = TestTempDir::new("agy-proxy-r9-l2")?;
            let verified_dir = ensure_cert_dir(root.path())?;
            let partial_name = "ca-bundle-partial-guard.pem";
            let partial_path = verified_dir.canonical_path.join(partial_name);
            {
                let mut guard =
                    CaBundleCleanupGuard::disarmed(verified_dir, partial_name.to_string());
                let err = create_new_private_file_guarded(
                    &partial_path,
                    Some(&mut guard),
                    |file| {
                        file.write_all(b"-----BEGIN CERTIFICATE-----\nPARTIAL")?;
                        Err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            "simulated disk-full write failure",
                        ))
                    },
                )
                .expect_err("simulated write failure must return Err");
                assert_eq!(err.kind(), io::ErrorKind::WriteZero);
                assert!(
                    guard.active,
                    "R9-Proxy-L2: CaBundleCleanupGuard must be armed immediately after create_new"
                );
                // Dropping `guard` here simulates unwinding out of `write_ca_bundle_with_filename`.
            }
            assert!(
                !partial_path.exists(),
                "R9-Proxy-L2: armed CaBundleCleanupGuard must unlink partial CA bundle on write failure"
            );

            // Standalone path (no external guard) must also unlink immediately on write/flush failure.
            let standalone_path = root.path().join("standalone-partial.pem");
            let err2 = create_new_private_file_guarded(&standalone_path, None, |file| {
                file.write_all(b"partial-bytes")?;
                Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "simulated flush failure",
                ))
            })
            .expect_err("simulated flush failure must return Err");
            assert_eq!(err2.kind(), io::ErrorKind::Interrupted);
            assert!(
                !standalone_path.exists(),
                "R9-Proxy-L2: standalone write_private_file must unlink partial file on error"
            );

            #[cfg(unix)]
            {
                use std::os::unix::fs::symlink;
                let sentinel = root.path().join("sentinel-r9.txt");
                fs::write(&sentinel, b"KEEP_ME")?;
                let sym = root.path().join("ca-symlink.pem");
                symlink(&sentinel, &sym)?;
                let verified_sym_dir = ensure_cert_dir(root.path())?;
                let mut sym_guard =
                    CaBundleCleanupGuard::disarmed(verified_sym_dir, "ca-symlink.pem".to_string());
                assert!(
                    create_new_private_file_guarded(&sym, Some(&mut sym_guard), |file| {
                        file.write_all(b"never")
                    })
                    .is_err()
                );
                assert!(
                    !sym_guard.active,
                    "R9-Proxy-L2: symlink rejection must NOT arm cleanup guard"
                );
                drop(sym_guard);
                assert_eq!(fs::read(&sentinel)?, b"KEEP_ME");
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_r10_proxy_m9_l1_and_shutdown_and_drain() -> Result<()> {
        // 1. [R10-Proxy-M9] Unit check: committed close-delimited (UntilEof) failure sets
        //    `abort_without_close_notify = true`, while framed Content-Length failure keeps it false.
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nPARTIAL_EOF")
                .await?;
            up_w.flush().await?;
            // Keep `up_w` alive without closing so upstream read times out mid-EOF-body.
            let _hold_up = up_w;

            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "POST",
                Duration::from_millis(80),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            drop(cli_w);
            let mut seen = Vec::new();
            let _ = cli_r.read_to_end(&mut seen).await;
            assert!(seen.ends_with(b"PARTIAL_EOF"));
            match res {
                Err(fwd_err) => {
                    assert!(fwd_err.wrote_any);
                    assert!(fwd_err.blocks_gateway_error);
                    assert!(
                        fwd_err.abort_without_close_notify,
                        "R10-Proxy-M9: committed close-delimited timeout MUST set abort_without_close_notify"
                    );
                }
                other => bail!("expected timeout error on close-delimited body, got {other:?}"),
            }
        }
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, _cli_r) = tokio::io::duplex(4096);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nPARTIAL_CL")
                .await?;
            up_w.flush().await?;
            let _hold_up = up_w;

            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "POST",
                Duration::from_millis(80),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            match res {
                Err(fwd_err) => {
                    assert!(fwd_err.wrote_any);
                    assert!(fwd_err.blocks_gateway_error);
                    assert!(
                        !fwd_err.abort_without_close_notify,
                        "framed Content-Length timeout must NOT require abort_without_close_notify"
                    );
                }
                other => bail!("expected timeout error on Content-Length body, got {other:?}"),
            }
        }

        // 2. [R10-Proxy-L1] Unit check: clean completed `1xx` head followed by upstream EOF sets
        //    `wrote_any = true` (disabling pooled retries) while keeping `blocks_gateway_error = false`
        //    so `handle_target_tls_connection` can emit `502 Bad Gateway` cleanly!
        {
            let (mut up_w, mut up_r) = tokio::io::duplex(4096);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(4096);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(b"HTTP/1.1 103 Early Hints\r\nLink: </a.js>; rel=preload\r\n\r\n")
                .await?;
            up_w.flush().await?;
            drop(up_w);

            let res = forward_http_response_streaming(
                &mut up_r,
                &mut cli_w,
                "GET",
                Duration::from_secs(2),
                Duration::from_secs(2),
                &mut shutdown_rx,
            )
            .await;
            drop(cli_w);
            let mut seen = Vec::new();
            let _ = cli_r.read_to_end(&mut seen).await;
            assert!(seen.starts_with(b"HTTP/1.1 103 Early Hints\r\n"));
            match res {
                Err(fwd_err) => {
                    assert!(
                        fwd_err.wrote_any,
                        "R10-Proxy-L1: completed 1xx must set wrote_any=true to forbid retries"
                    );
                    assert!(
                        !fwd_err.blocks_gateway_error,
                        "R10-Proxy-L1: clean 1xx + EOF must keep blocks_gateway_error=false for 502"
                    );
                    assert!(!fwd_err.abort_without_close_notify);
                }
                other => bail!("expected EOF error after 103 Early Hints, got {other:?}"),
            }
        }

        // 3. End-to-end TLS verification through `AgyLoopbackProxy` for BOTH R10-Proxy-M9
        //    (close-delimited timeout aborts TLS WITHOUT `close_notify`, causing rustls
        //    `UnexpectedEof` instead of clean EOF) AND R10-Proxy-L1 (HTTP 103 + EOF -> 502),
        //    PLUS R10-SC-M1 `shutdown_and_drain`.
        let temp_dir = TestTempDir::new("agy-proxy-r10")?;
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        // 0 = close-delimited body prefix then stall (triggers timeout -> abort without close_notify)
        // 1 = close-delimited body prefix then clean EOF (triggers clean TLS close_notify)
        // 2 = clean 103 Early Hints then clean EOF (triggers 103 followed by 502 Bad Gateway)
        let mode = Arc::new(AtomicU64::new(0));
        let mode_clone = Arc::clone(&mode);

        let relay_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = relay_listener.accept().await {
                let m = mode_clone.load(Ordering::SeqCst);
                tokio::spawn(async move {
                    let Ok(Some((_head, _body))) = read_http_request(&mut sock).await else {
                        return;
                    };
                    match m {
                        0 => {
                            let _ = sock
                                .write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nTRUNCATED_PREFIX",
                                )
                                .await;
                            let _ = sock.flush().await;
                            // Stall past proxy idle read timeout so proxy aborts without close_notify.
                            tokio::time::sleep(Duration::from_secs(5)).await;
                        }
                        1 => {
                            let _ = sock
                                .write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nCOMPLETE_EOF_BODY",
                                )
                                .await;
                            let _ = sock.flush().await;
                            let _ = sock.shutdown().await;
                        }
                        _ => {
                            let _ = sock
                                .write_all(
                                    b"HTTP/1.1 103 Early Hints\r\nLink: </pre>; rel=preload\r\n\r\n",
                                )
                                .await;
                            let _ = sock.flush().await;
                            let _ = sock.shutdown().await;
                        }
                    }
                });
            }
        });

        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            None,
            None,
            None,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
            Duration::from_millis(180),
            Duration::from_secs(2),
        )
        .await?;
        let proxy_addr = proxy.proxy_addr();
        let ca_path = proxy.ca_bundle_path().to_path_buf();
        let ca_pem = fs::read_to_string(&ca_path)?;
        let client_connector = build_test_tls_connector(&ca_pem)?;

        let open_tls = || async {
            let mut tcp = TcpStream::connect(proxy_addr).await?;
            tcp.write_all(
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            tcp.flush().await?;
            let _ = read_http_headers(&mut tcp).await?;
            let sni = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string()).unwrap();
            let tls = client_connector.connect(sni, tcp).await?;
            Ok::<_, anyhow::Error>(tls)
        };

        let http_req = format!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
             Content-Length: 2\r\n\
             \r\n{{}}"
        );

        // 3a. [R10-Proxy-M9] Upstream timeout mid-close-delimited body -> rustls client MUST see
        //     UnexpectedEof (no TLS close_notify) rather than a clean EOF completion!
        {
            let mut tls = open_tls().await?;
            tls.write_all(http_req.as_bytes()).await?;
            tls.flush().await?;
            let mut raw = Vec::new();
            let read_res = timeout(Duration::from_secs(3), tls.read_to_end(&mut raw)).await?;
            let io_err = read_res.expect_err(
                "R10-Proxy-M9: close-delimited upstream timeout MUST abort TLS without close_notify",
            );
            assert_eq!(
                io_err.kind(),
                io::ErrorKind::UnexpectedEof,
                "expected TLS UnexpectedEof without close_notify, got: {io_err:?}"
            );
            assert!(
                raw.windows(16).any(|w| w == b"TRUNCATED_PREFIX"),
                "prefix should have streamed before abort"
            );
        }

        // 3b. Control: clean close-delimited upstream EOF -> client sees clean TLS close_notify.
        mode.store(1, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(http_req.as_bytes()).await?;
            tls.flush().await?;
            let mut raw = Vec::new();
            timeout(Duration::from_secs(3), tls.read_to_end(&mut raw)).await??;
            assert!(raw.ends_with(b"COMPLETE_EOF_BODY"));
        }

        // 3c. [R10-Proxy-L1] Ordinary HTTP clean `103 Early Hints` + relay EOF -> client receives
        //     `103 Early Hints` followed cleanly by `502 Bad Gateway`!
        mode.store(2, Ordering::SeqCst);
        {
            let mut tls = open_tls().await?;
            tls.write_all(http_req.as_bytes()).await?;
            tls.flush().await?;
            let mut raw = Vec::new();
            timeout(Duration::from_secs(3), tls.read_to_end(&mut raw)).await??;
            let s = String::from_utf8(raw)?;
            let idx_103 = s
                .find("HTTP/1.1 103 Early Hints\r\n")
                .expect("completed 103 head");
            let idx_502 = s
                .find("HTTP/1.1 502 Bad Gateway\r\n")
                .expect("R10-Proxy-L1: 502 Bad Gateway must follow clean HTTP 103 + relay EOF");
            assert!(idx_502 > idx_103);
        }

        // 4. [R10-SC-M1] `shutdown_and_drain` awaits active connection handlers cleanly and unlinks
        //    the CA bundle, returning `true`.
        let idle_conn = open_tls().await?;
        let drained_clean = proxy.shutdown_and_drain(Duration::from_secs(3)).await;
        drop(idle_conn);
        assert!(
            drained_clean,
            "R10-SC-M1: shutdown_and_drain must return true when active connections exit cleanly"
        );
        assert!(
            !ca_path.exists(),
            "R10-SC-M1: shutdown_and_drain must clean up CA bundle file"
        );

        // 5. [R10-SC-M1] `shutdown_and_drain` returns `false` and aborts/awaits straggler tasks
        //    when a tracked handler fails to finish before `drain_timeout`.
        {
            let proxy2 =
                AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, relay_addr, temp_dir.path())
                    .await?;
            let ca_path2 = proxy2.ca_bundle_path().to_path_buf();
            let dropped_flag = Arc::new(AtomicU64::new(0));
            let dropped_clone = Arc::clone(&dropped_flag);
            struct DropSignal(Arc<AtomicU64>);
            impl Drop for DropSignal {
                fn drop(&mut self) {
                    self.0.store(1, Ordering::SeqCst);
                }
            }
            let hung = tokio::spawn(async move {
                let _guard = DropSignal(dropped_clone);
                std::future::pending::<()>().await;
            });
            proxy2.active_tasks.lock().unwrap().push(hung);
            let drained_hung = proxy2.shutdown_and_drain(Duration::from_millis(60)).await;
            assert!(
                !drained_hung,
                "R10-SC-M1: shutdown_and_drain must return false when a tracked handler times out"
            );
            assert_eq!(
                dropped_flag.load(Ordering::SeqCst),
                1,
                "R10-SC-M1: timed-out straggler task must be aborted and awaited before return"
            );
            assert!(!ca_path2.exists());
        }

        relay_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn test_r11_proxy_m7_m8_reap_panicked_handlers_and_strip_digests_on_scrub() -> Result<()>
    {
        let temp_dir = TestTempDir::new("agy-proxy-r11")?;
        let dummy_relay: SocketAddr = "127.0.0.1:1".parse().unwrap();

        // 1. [R11-Proxy-M7] Pruning finished handlers on subsequent connections MUST reap and
        //    latch panics (and unexpected cancellations) so `shutdown_and_drain` returns `false`.
        {
            let proxy =
                AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, dummy_relay, temp_dir.path())
                    .await?;
            let panicking = tokio::spawn(async {
                panic!("synthetic handler panic for R11-Proxy-M7");
            });
            while !panicking.is_finished() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            proxy.active_tasks.lock().unwrap().push(panicking);

            // Open and immediately close a new TCP connection so `run_accept_loop` prunes finished
            // tasks from `active_tasks`.
            let conn = TcpStream::connect(proxy.proxy_addr()).await?;
            drop(conn);

            // Wait briefly for the accept loop to reap the panicked task.
            for _ in 0..40 {
                if proxy.any_handler_failed.load(Ordering::Acquire) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(
                proxy.any_handler_failed.load(Ordering::Acquire),
                "R11-Proxy-M7: pruning a finished panicked handler must latch any_handler_failed"
            );
            let drained = proxy.shutdown_and_drain(Duration::from_secs(3)).await;
            assert!(
                !drained,
                "R11-Proxy-M7: shutdown_and_drain must return false after a pruned handler panicked"
            );
        }

        // Unexpectedly cancelled handler pruned by a subsequent connection also latches failure.
        {
            let proxy =
                AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, dummy_relay, temp_dir.path())
                    .await?;
            let cancelled = tokio::spawn(async {
                std::future::pending::<()>().await;
            });
            cancelled.abort();
            while !cancelled.is_finished() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            proxy.active_tasks.lock().unwrap().push(cancelled);

            let conn = TcpStream::connect(proxy.proxy_addr()).await?;
            drop(conn);
            for _ in 0..40 {
                if proxy.any_handler_failed.load(Ordering::Acquire) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(proxy.any_handler_failed.load(Ordering::Acquire));
            assert!(!proxy.shutdown_and_drain(Duration::from_secs(3)).await);
        }

        // Cleanly finished handler pruned by a subsequent connection still drains cleanly (`true`).
        {
            let proxy =
                AgyLoopbackProxy::start(DEFAULT_AGY_UPSTREAM_HOST, dummy_relay, temp_dir.path())
                    .await?;
            let ok_task = tokio::spawn(async {});
            while !ok_task.is_finished() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            proxy.active_tasks.lock().unwrap().push(ok_task);

            let conn = TcpStream::connect(proxy.proxy_addr()).await?;
            drop(conn);
            tokio::time::sleep(Duration::from_millis(25)).await;
            assert!(!proxy.any_handler_failed.load(Ordering::Acquire));
            assert!(
                proxy.shutdown_and_drain(Duration::from_secs(3)).await,
                "R11-Proxy-M7: cleanly finished pruned tasks must still drain cleanly"
            );
        }

        // 2. [R11-Proxy-M8] Unit check: `Content-Digest` & `Repr-Digest` are stripped when
        //    `body_or_encoding_changed == true` and preserved untouched when `false`.
        let headers = vec![
            ("Host".to_string(), DEFAULT_AGY_UPSTREAM_HOST.to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Content-Length".to_string(), "100".to_string()),
            (
                "Content-Digest".to_string(),
                "sha-256=:47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=:".to_string(),
            ),
            (
                "Repr-Digest".to_string(),
                "sha-512=:z4PhNX7vuL3xVChQ1m2AB9Yg5AULVxXcg/SpIdNs6c5H0NE8XYXysP+DGNKHfuwvY7kxvUdBeoGlODJ6+SfaPg==:".to_string(),
            ),
        ];
        let modified_head = String::from_utf8(
            prepare_forwarded_control_plane_head(
                b"",
                "POST /v1internal:countTokens HTTP/1.1",
                &headers,
                42,
                None,
                false,
                true,
            )
            .to_vec(),
        )?;
        let modified_lower = modified_head.to_ascii_lowercase();
        assert!(
            !modified_lower.contains("content-digest:"),
            "R11-Proxy-M8: Content-Digest must be stripped when body was modified: {modified_head}"
        );
        assert!(
            !modified_lower.contains("repr-digest:"),
            "R11-Proxy-M8: Repr-Digest must be stripped when body was modified: {modified_head}"
        );
        assert!(modified_head.contains("Content-Length: 42\r\n"));

        let untouched_head = String::from_utf8(
            prepare_forwarded_control_plane_head(
                b"",
                "POST /v1internal:countTokens HTTP/1.1",
                &headers,
                100,
                None,
                false,
                false,
            )
            .to_vec(),
        )?;
        assert!(
            untouched_head.contains("Content-Digest: sha-256=:47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=:\r\n"),
            "R11-Proxy-M8: Content-Digest must be preserved when body was NOT modified"
        );
        assert!(
            untouched_head.contains("Repr-Digest: sha-512=:z4PhNX7vuL3xVChQ1m2AB9Yg5AULVxXcg/SpIdNs6c5H0NE8XYXysP+DGNKHfuwvY7kxvUdBeoGlODJ6+SfaPg==:\r\n"),
            "R11-Proxy-M8: Repr-Digest must be preserved when body was NOT modified"
        );

        // 3. [R11-Proxy-M8] End-to-end direct control-plane request through `AgyLoopbackProxy`:
        //    scrubbed PII body strips `Content-Digest` & `Repr-Digest`; clean body preserves both.
        let mock_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let mock_acceptor = build_tls_acceptor(mock_pki.leaf_cert_der, mock_pki.leaf_key_der)?;
        let mock_client_connector = build_test_tls_connector(&mock_pki.ca_pem)?;
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await?;
        let upstream_addr = upstream_listener.local_addr()?;

        let captured_heads = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_clone = Arc::clone(&captured_heads);
        let upstream_task = tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((tcp, _)) = upstream_listener.accept().await else {
                    break;
                };
                let Ok(mut tls) = mock_acceptor.accept(tcp).await else {
                    break;
                };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let head_end = loop {
                    let Ok(n) = tls.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head_str = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let cl: usize = head_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() < head_end + cl {
                    let Ok(n) = tls.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                captured_clone.lock().unwrap().push(head_str);
                let _ = tls
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await;
                let _ = tls.shutdown().await;
            }
        });

        let pii_guard = Arc::new(
            PiiGuard::new(PiiMode::Scrub).with_home_dir_prefix(Some("/Users/alice".to_string())),
        );
        let proxy = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            dummy_relay,
            temp_dir.path(),
            Some(mock_client_connector),
            Some(upstream_addr),
            None,
            pii_guard,
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let client_tls_connector = build_test_tls_connector(&fs::read_to_string(
            proxy.ca_bundle_path(),
        )?)?;

        let send_cp_req = |body: &str| {
            let proxy_addr = proxy.proxy_addr();
            let connector = client_tls_connector.clone();
            let body = body.to_string();
            async move {
                let mut tcp = TcpStream::connect(proxy_addr).await?;
                tcp.write_all(
                    format!(
                        "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\n\r\n"
                    )
                    .as_bytes(),
                )
                .await?;
                let mut resp = Vec::new();
                let mut b = [0u8; 1];
                while !resp.ends_with(b"\r\n\r\n") {
                    tcp.read_exact(&mut b).await?;
                    resp.push(b[0]);
                }
                let server_name = ServerName::try_from(DEFAULT_AGY_UPSTREAM_HOST.to_string())?;
                let mut tls = connector.connect(server_name, tcp).await?;
                let req = format!(
                    "POST /v1internal:countTokens HTTP/1.1\r\n\
                     Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                     Content-Type: application/json\r\n\
                     Content-Digest: sha-256=:YWJjZGVm:\r\n\
                     Repr-Digest: sha-256=:MTIzNDU2:\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n\
                     {body}",
                    body.len()
                );
                tls.write_all(req.as_bytes()).await?;
                let mut out = Vec::new();
                let _ = tls.read_to_end(&mut out).await;
                Ok::<Vec<u8>, anyhow::Error>(out)
            }
        };

        // Request 1: contains `$HOME` PII -> scrubbed -> digest headers stripped!
        let pii_resp =
            send_cp_req(r#"{"contents":[{"parts":[{"text":"Check /Users/alice/repo"}]}]}"#).await?;
        assert!(String::from_utf8_lossy(&pii_resp).starts_with("HTTP/1.1 200 OK"));

        // Request 2: clean JSON -> untouched -> digest headers preserved!
        let clean_resp =
            send_cp_req(r#"{"contents":[{"parts":[{"text":"hello world"}]}]}"#).await?;
        assert!(String::from_utf8_lossy(&clean_resp).starts_with("HTTP/1.1 200 OK"));

        let _ = timeout(Duration::from_secs(3), upstream_task).await;
        assert!(proxy.shutdown_and_drain(Duration::from_secs(3)).await);

        let heads = captured_heads.lock().unwrap();
        assert_eq!(heads.len(), 2);
        let head1_lower = heads[0].to_ascii_lowercase();
        assert!(
            !head1_lower.contains("content-digest:") && !head1_lower.contains("repr-digest:"),
            "R11-Proxy-M8: scrubbed direct control-plane request must strip Content-Digest & Repr-Digest, got: {}",
            heads[0]
        );
        assert!(
            heads[1].contains("Content-Digest: sha-256=:YWJjZGVm:\r\n")
                && heads[1].contains("Repr-Digest: sha-256=:MTIzNDU2:\r\n"),
            "R11-Proxy-M8: unmodified direct control-plane request must preserve Content-Digest & Repr-Digest, got: {}",
            heads[1]
        );
        Ok(())
    }

    #[test]
    fn test_r12_proxy_l3_l4_m4_legacy_digests_exact_capacity_and_connection_content_encoding() {
        // 1. [R12-Proxy-L3] Body/encoding rewrite strips legacy `Digest` & `Content-MD5`
        //    (case-insensitively) alongside `Content-Digest` & `Repr-Digest`, while preserving
        //    all four untouched when the body/encoding is unmodified.
        let req_line = "POST /v1internal:countTokens HTTP/1.1";
        let headers = vec![
            ("Host".to_string(), DEFAULT_AGY_UPSTREAM_HOST.to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Content-Digest".to_string(), "sha-256=:YWJj:".to_string()),
            ("Repr-Digest".to_string(), "sha-256=:ZGVm:".to_string()),
            ("digest".to_string(), "SHA-256=legacyDigestVal==".to_string()),
            (
                "CONTENT-MD5".to_string(),
                "1B2M2Y8AsgTpgAmY7PhCfg==".to_string(),
            ),
            ("Content-Length".to_string(), "18".to_string()),
        ];
        let rewritten = prepare_forwarded_control_plane_head(
            b"",
            req_line,
            &headers,
            24,
            None,
            false,
            true,
        );
        let rewritten_str = std::str::from_utf8(&rewritten).unwrap();
        let rewritten_lower = rewritten_str.to_ascii_lowercase();
        assert!(
            !rewritten_lower.contains("content-digest:")
                && !rewritten_lower.contains("repr-digest:")
                && !rewritten_lower.contains("\ndigest:")
                && !rewritten_lower.contains("content-md5:"),
            "R12-Proxy-L3: body rewrite must strip Digest and Content-MD5 too, got:\n{rewritten_str}"
        );

        let unchanged = prepare_forwarded_control_plane_head(
            b"",
            req_line,
            &headers,
            18,
            None,
            false,
            false,
        );
        let unchanged_str = std::str::from_utf8(&unchanged).unwrap();
        assert!(
            unchanged_str.contains("digest: SHA-256=legacyDigestVal==\r\n")
                && unchanged_str.contains("CONTENT-MD5: 1B2M2Y8AsgTpgAmY7PhCfg==\r\n")
                && unchanged_str.contains("Content-Digest: sha-256=:YWJj:\r\n")
                && unchanged_str.contains("Repr-Digest: sha-256=:ZGVm:\r\n"),
            "R12-Proxy-L3: unmodified body must preserve Digest and Content-MD5, got:\n{unchanged_str}"
        );

        // 2. [R12-Proxy-L4] `build_filtered_forwarded_head` pre-reserves exact serialized head
        //    capacity BEFORE copying credential-bearing headers so Zeroizing<Vec<u8>> never
        //    reallocates and releases unwiped bytes.
        let large_auth = format!("Bearer opaque-cred-{}", "X".repeat(8192));
        let large_cookie = format!("session={}", "Y".repeat(4096));
        let large_headers = [
            ("Host", DEFAULT_AGY_UPSTREAM_HOST),
            ("Authorization", large_auth.as_str()),
            ("Cookie", large_cookie.as_str()),
            ("Connection", "keep-alive, X-Hop"),
            ("X-Hop", "drop-me"),
            ("Content-Encoding", "gzip"),
            ("Content-Length", "10"),
        ];
        let rebuilt = build_filtered_forwarded_head(
            req_line,
            &large_headers,
            &collect_connection_nominated_headers(large_headers),
            42,
            Some("zstd"),
            true,
            false,
            false,
        );
        assert_eq!(
            rebuilt.capacity(),
            rebuilt.len(),
            "R12-Proxy-L4: rebuilt head must reserve exact serialized length without reallocation"
        );

        // 3. [R12-Proxy-M4] `Connection` nominating a present `Content-Encoding` is detected and
        //    rejected on `try_prepare_forwarded_raw_head`, while `Connection: Content-Encoding`
        //    without a `Content-Encoding` header is allowed.
        let bad_ce_nom = format!(
            "POST /v1internal:countTokens HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
             Connection: keep-alive, Content-Encoding\r\n\
             Content-Encoding: gzip\r\n\
             Content-Length: 4\r\n\r\n"
        );
        assert!(
            ProxyRequestHead::new(parse_request_head_for_read(bad_ce_nom.as_bytes()).unwrap())
                .nominates_encoding()
        );
        assert!(
            try_prepare_forwarded_raw_head(bad_ce_nom.as_bytes(), 4, false, false).is_err(),
            "R12-Proxy-M4: try_prepare_forwarded_raw_head must reject Connection nominating present Content-Encoding"
        );

        let no_ce_hdr = format!(
            "POST /v1internal:countTokens HTTP/1.1\r\n\
             Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
             Connection: Content-Encoding\r\n\
             Content-Length: 2\r\n\r\n"
        );
        assert!(
            !ProxyRequestHead::new(parse_request_head_for_read(no_ce_hdr.as_bytes()).unwrap())
                .nominates_encoding()
        );
        assert!(try_prepare_forwarded_raw_head(no_ce_hdr.as_bytes(), 2, false, false).is_ok());
    }

    #[tokio::test]
    async fn test_r12_proxy_m4_m5_and_h4_connection_ce_pooled_tls_quiescence_and_credential_recorder()
    -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-r12")?;
        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let mock_direct_acceptor = build_tls_acceptor(
            upstream_pki.leaf_cert_der.clone(),
            upstream_pki.leaf_key_der.clone_key(),
        )?;
        let mock_oauth_acceptor = build_tls_acceptor(
            upstream_pki.oauth_leaf_cert_der.clone(),
            upstream_pki.oauth_leaf_key_der.clone_key(),
        )?;
        let mock_client_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        // Helper to open a CONNECT + TLS tunnel through `proxy` for a given host.
        async fn open_tunnel(
            proxy_addr: SocketAddr,
            host: &str,
            connector: &TlsConnector,
        ) -> Result<tokio_rustls::client::TlsStream<TcpStream>> {
            let mut tcp = TcpStream::connect(proxy_addr).await?;
            tcp.write_all(
                format!("CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n").as_bytes(),
            )
            .await?;
            let mut resp = Vec::new();
            let mut b = [0u8; 1];
            while !resp.ends_with(b"\r\n\r\n") {
                tcp.read_exact(&mut b).await?;
                resp.push(b[0]);
            }
            assert!(
                String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 "),
                "expected 200 Connection Established, got: {}",
                String::from_utf8_lossy(&resp)
            );
            let server_name = ServerName::try_from(host.to_string())?;
            Ok(connector.connect(server_name, tcp).await?)
        }

        // Helper to read one Content-Length HTTP/1.1 response from an open TLS stream.
        async fn read_one_cl_response<S: AsyncRead + Unpin>(stream: &mut S) -> Result<(String, Vec<u8>)> {
            let mut head = Vec::new();
            let mut b = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                stream.read_exact(&mut b).await?;
                head.push(b[0]);
            }
            let head_str = String::from_utf8(head)?;
            let cl = head_str
                .lines()
                .skip(1)
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut body = vec![0u8; cl];
            if cl > 0 {
                stream.read_exact(&mut body).await?;
            }
            Ok((head_str, body))
        }

        // =====================================================================
        // Part A: [R12-Proxy-M5] Pooled direct upstream TLS quiescence check:
        //   (1) Unsolicited bytes queued after response #1 -> discard & re-dial!
        //   (2) Server close_notify (EOF) while idle -> discard before non-idempotent POST & re-dial!
        //   (3) Clean idle keep-alive -> reuse pooled TLS connection!
        // =====================================================================
        let direct_listener = TcpListener::bind("127.0.0.1:0").await?;
        let direct_addr = direct_listener.local_addr()?;
        let direct_accepts = Arc::new(AtomicU64::new(0));
        let direct_accepts_srv = Arc::clone(&direct_accepts);
        let direct_acceptor_m5 = mock_direct_acceptor.clone();

        // Scenario mode:
        //   0 = send resp1 then unsolicited POISON bytes (expect conn #2 for req2 -> resp2)
        //   1 = send resp1 then close_notify EOF (expect conn #2 for POST req2 -> resp2)
        //   2 = clean keep-alive (expect reuse on conn #1 for both req1 & req2)
        let scenario_mode = Arc::new(AtomicU64::new(0));
        let scenario_mode_srv = Arc::clone(&scenario_mode);
        let poison_sent_tx = Arc::new(Mutex::new(None::<tokio::sync::oneshot::Sender<()>>));
        let poison_sent_srv = Arc::clone(&poison_sent_tx);
        let first_response_read = Arc::new(tokio::sync::Notify::new());
        let response_read_srv = Arc::clone(&first_response_read);

        let direct_m5_task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = direct_listener.accept().await else {
                    break;
                };
                let conn_num = direct_accepts_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let acceptor = direct_acceptor_m5.clone();
                let mode = scenario_mode_srv.load(Ordering::SeqCst);
                let notify_slot = Arc::clone(&poison_sent_srv);
                let response_read = Arc::clone(&response_read_srv);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    let mut req_idx = 0u64;
                    while let Ok(Some((_head, _body))) = read_http_request(&mut tls).await {
                        req_idx += 1;
                        let body = format!("conn{conn_num}-req{req_idx}");
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                            body.len()
                        );
                        if tls.write_all(resp.as_bytes()).await.is_err() || tls.flush().await.is_err()
                        {
                            return;
                        }
                        if mode < 2 && conn_num == 1 && req_idx == 1 {
                            // Start the idle phase only after the client has consumed response one.
                            // Scheduling and TCP buffering can otherwise combine both writes.
                            response_read.notified().await;
                        }
                        if mode == 0 && conn_num == 1 && req_idx == 1 {
                            let poison = b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: keep-alive\r\n\r\nPOISON";
                            let _ = tls.write_all(poison).await;
                            let _ = tls.flush().await;
                            if let Some(tx) = notify_slot.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            // Hold socket open so EOF is NOT what triggers discard!
                            tokio::time::sleep(Duration::from_secs(2)).await;
                            return;
                        }
                        if mode == 1 && conn_num == 1 && req_idx == 1 {
                            // Cleanly send TLS close_notify while idle!
                            let _ = tls.shutdown().await;
                            if let Some(tx) = notify_slot.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            return;
                        }
                    }
                });
            }
        });

        let dummy_relay: SocketAddr = "127.0.0.1:1".parse()?;
        let proxy_m5 = AgyLoopbackProxy::start_with_test_config(
            DEFAULT_AGY_UPSTREAM_HOST,
            dummy_relay,
            temp_dir.path(),
            Some(mock_client_connector.clone()),
            Some(direct_addr),
            None,
            Arc::new(PiiGuard::new(PiiMode::Off)),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let client_tls_m5 = build_test_tls_connector(&fs::read_to_string(
            proxy_m5.ca_bundle_path(),
        )?)?;

        // A1. Unsolicited bytes on idle pooled TLS stream -> discarded, fresh conn #2 dialed!
        {
            let (tx, rx) = tokio::sync::oneshot::channel();
            *poison_sent_tx.lock().unwrap() = Some(tx);
            let mut client =
                open_tunnel(proxy_m5.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls_m5)
                    .await?;
            let req = format!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let (_, body1) = read_one_cl_response(&mut client).await?;
            assert_eq!(body1, b"conn1-req1");
            first_response_read.notify_one();
            // Wait until server writes unsolicited POISON onto idle pooled TLS stream.
            timeout(Duration::from_secs(2), rx).await??;
            tokio::time::sleep(Duration::from_millis(25)).await;

            // Send POST request #2 on the SAME downstream keep-alive connection.
            client.write_all(req.as_bytes()).await?;
            let (_, body2) = read_one_cl_response(&mut client).await?;
            assert_eq!(
                body2, b"conn2-req1",
                "R12-Proxy-M5: dirty pooled TLS stream with unsolicited bytes must be discarded and redialed (never returning POISON)"
            );
            assert_eq!(direct_accepts.load(Ordering::SeqCst), 2);
            let _ = client.shutdown().await;
        }

        // A2. Idle EOF (`close_notify`) on pooled TLS stream -> discarded BEFORE non-idempotent POST!
        {
            scenario_mode.store(1, Ordering::SeqCst);
            direct_accepts.store(0, Ordering::SeqCst);
            let (tx, rx) = tokio::sync::oneshot::channel();
            *poison_sent_tx.lock().unwrap() = Some(tx);
            let mut client =
                open_tunnel(proxy_m5.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls_m5)
                    .await?;
            let req = format!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let (_, body1) = read_one_cl_response(&mut client).await?;
            assert_eq!(body1, b"conn1-req1");
            first_response_read.notify_one();
            timeout(Duration::from_secs(2), rx).await??;
            tokio::time::sleep(Duration::from_millis(25)).await;

            // POST is non-idempotent (no retry allowed), so succeeding proves EOF was detected BEFORE writing!
            client.write_all(req.as_bytes()).await?;
            let (_, body2) = read_one_cl_response(&mut client).await?;
            assert_eq!(
                body2, b"conn2-req1",
                "R12-Proxy-M5: pooled TLS stream with idle close_notify/EOF must be discarded before writing non-idempotent POST"
            );
            assert_eq!(direct_accepts.load(Ordering::SeqCst), 2);
            let _ = client.shutdown().await;
        }

        // A3. [R13-Proxy-M1] Even for clean sequential requests on the SAME downstream keep-alive
        //     loopback TLS tunnel, direct upstream MUST NOT reuse a TLS stream (2 fresh accepts!).
        {
            scenario_mode.store(2, Ordering::SeqCst);
            direct_accepts.store(0, Ordering::SeqCst);
            let mut client =
                open_tunnel(proxy_m5.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls_m5)
                    .await?;
            let req = format!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let (_, body1) = read_one_cl_response(&mut client).await?;
            assert_eq!(body1, b"conn1-req1");

            client.write_all(req.as_bytes()).await?;
            let (_, body2) = read_one_cl_response(&mut client).await?;
            assert_eq!(
                body2, b"conn2-req1",
                "R13-Proxy-M1: sequential direct upstream requests must always dial a fresh TLS stream"
            );
            assert_eq!(direct_accepts.load(Ordering::SeqCst), 2);
            let _ = client.shutdown().await;
        }

        assert!(proxy_m5.shutdown_and_drain(Duration::from_secs(3)).await);
        direct_m5_task.abort();

        // =====================================================================
        // Part B: [R12-Proxy-M4] End-to-end 400 rejection for Connection nominating
        //         present Content-Encoding + [R12-SC-H4] CredentialHeadRecorder across
        //         direct control-plane, inspected OAuth, and relayed requests/responses,
        //         including fail-closed rejection on request & response recorder errors!
        // =====================================================================
        let cp_listener = TcpListener::bind("127.0.0.1:0").await?;
        let cp_addr = cp_listener.local_addr()?;
        let cp_hits = Arc::new(AtomicU64::new(0));
        let cp_hits_srv = Arc::clone(&cp_hits);
        let cp_acceptor = mock_direct_acceptor.clone();
        let cp_task = tokio::spawn(async move {
            while let Ok((tcp, _)) = cp_listener.accept().await {
                let hits = Arc::clone(&cp_hits_srv);
                let acc = cp_acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(tcp).await else {
                        return;
                    };
                    if let Ok(Some(_)) = read_http_request(&mut tls).await {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let resp = b"HTTP/1.1 200 OK\r\nSet-Cookie: cp_sess=opaque-cp-cookie-111; HttpOnly\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                        let _ = tls.write_all(resp).await;
                        let _ = tls.shutdown().await;
                    }
                });
            }
        });

        let oauth_listener = TcpListener::bind("127.0.0.1:0").await?;
        let oauth_addr = oauth_listener.local_addr()?;
        let oauth_hits = Arc::new(AtomicU64::new(0));
        let oauth_hits_srv = Arc::clone(&oauth_hits);
        let oauth_task = tokio::spawn(async move {
            while let Ok((tcp, _)) = oauth_listener.accept().await {
                let hits = Arc::clone(&oauth_hits_srv);
                let acc = mock_oauth_acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(tcp).await else {
                        return;
                    };
                    if let Ok(Some(_)) = read_http_request(&mut tls).await {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let resp = b"HTTP/1.1 200 OK\r\nSet-Cookie: oauth_sess=opaque-oauth-cookie-222; Secure\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                        let _ = tls.write_all(resp).await;
                        let _ = tls.shutdown().await;
                    }
                });
            }
        });

        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let relay_hits = Arc::new(AtomicU64::new(0));
        let relay_hits_srv = Arc::clone(&relay_hits);
        let relay_task = tokio::spawn(async move {
            while let Ok((mut tcp, _)) = relay_listener.accept().await {
                let hits = Arc::clone(&relay_hits_srv);
                tokio::spawn(async move {
                    if let Ok(Some(_)) = read_http_request(&mut tcp).await {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let resp = b"HTTP/1.1 200 OK\r\nSet-Cookie: relay_sess=opaque-relay-cookie-333\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                        let _ = tcp.write_all(resp).await;
                        let _ = tcp.shutdown().await;
                    }
                });
            }
        });

        let recorded_heads: Arc<Mutex<Vec<(bool, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let fail_req = Arc::new(AtomicBool::new(false));
        let fail_resp = Arc::new(AtomicBool::new(false));
        let pii_errors = Arc::new(Mutex::new(Vec::<String>::new()));

        let rec_clone = Arc::clone(&recorded_heads);
        let fail_req_clone = Arc::clone(&fail_req);
        let fail_resp_clone = Arc::clone(&fail_resp);
        let recorder: CredentialHeadRecorder = Arc::new(move |raw_head: &[u8], is_response: bool| {
            if !is_response && fail_req_clone.load(Ordering::SeqCst) {
                anyhow::bail!("simulated credential tracker overflow on request");
            }
            if is_response && fail_resp_clone.load(Ordering::SeqCst) {
                anyhow::bail!("simulated credential tracker overflow on response");
            }
            rec_clone
                .lock()
                .unwrap()
                .push((is_response, String::from_utf8_lossy(raw_head).into_owned()));
            Ok(())
        });

        let proxy_h4 = AgyLoopbackProxy::start_with_test_config_errors_and_credentials(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            Some(mock_client_connector.clone()),
            Some(cp_addr),
            Some(oauth_addr),
            None,
            Arc::new(PiiGuard::new(PiiMode::Scrub)),
            Some(Arc::clone(&pii_errors)),
            Some(recorder),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let client_tls_h4 = build_test_tls_connector(&fs::read_to_string(
            proxy_h4.ca_bundle_path(),
        )?)?;

        // B1. [R12-Proxy-M4] Requests whose Connection header nominates a present Content-Encoding
        //     are rejected with 400 Bad Request across DirectControlPlane, AttestedRelay, and OAuth!
        for (host, req_line) in [
            (
                DEFAULT_AGY_UPSTREAM_HOST,
                "POST /v1internal:countTokens HTTP/1.1",
            ),
            (
                DEFAULT_AGY_UPSTREAM_HOST,
                "POST /v1internal:streamGenerateContent HTTP/1.1",
            ),
            (INSPECTED_OAUTH_HOST, "GET /oauth2/v2/userinfo HTTP/1.1"),
        ] {
            let mut client = open_tunnel(proxy_h4.proxy_addr(), host, &client_tls_h4).await?;
            let req = format!(
                "{req_line}\r\nHost: {host}\r\nConnection: keep-alive, Content-Encoding\r\nContent-Encoding: gzip\r\nContent-Length: 0\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(
                resp_str.starts_with("HTTP/1.1 400 Bad Request"),
                "R12-Proxy-M4: Connection nominating present Content-Encoding on {host} {req_line} must return 400, got: {resp_str}"
            );
        }
        assert_eq!(cp_hits.load(Ordering::SeqCst), 0);
        assert_eq!(oauth_hits.load(Ordering::SeqCst), 0);
        assert_eq!(relay_hits.load(Ordering::SeqCst), 0);
        recorded_heads.lock().unwrap().clear();

        // B2. [R12-SC-H4] Direct control-plane, inspected OAuth, and relayed requests ALL invoke
        //     `credential_recorder` for BOTH request (`is_response=false`) and response (`is_response=true`)!
        // Direct control-plane:
        {
            let mut client =
                open_tunnel(proxy_h4.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls_h4)
                    .await?;
            let req = format!(
                "POST /v1internal:fetchUserInfo HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Authorization: Bearer opaque-cp-token-alpha\r\n\
                 Content-Length: 2\r\n\
                 Connection: close\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
        }
        // Inspected OAuth (`www.googleapis.com`):
        {
            let mut client =
                open_tunnel(proxy_h4.proxy_addr(), INSPECTED_OAUTH_HOST, &client_tls_h4).await?;
            let req = format!(
                "GET /oauth2/v2/userinfo HTTP/1.1\r\n\
                 Host: {INSPECTED_OAUTH_HOST}\r\n\
                 Authorization: Bearer opaque-oauth-token-beta\r\n\
                 Connection: close\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
        }
        // Relayed inference:
        {
            let mut client =
                open_tunnel(proxy_h4.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls_h4)
                    .await?;
            let req = format!(
                "POST /v1internal:streamGenerateContent HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Authorization: Bearer opaque-relay-token-gamma\r\n\
                 Content-Length: 2\r\n\
                 Connection: close\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
        }

        {
            let recs = recorded_heads.lock().unwrap();
            assert!(
                recs.iter()
                    .any(|(is_resp, h)| !is_resp && h.contains("opaque-cp-token-alpha")),
                "R12-SC-H4: direct control-plane request head must be recorded"
            );
            assert!(
                recs.iter()
                    .any(|(is_resp, h)| *is_resp && h.contains("opaque-cp-cookie-111")),
                "R12-SC-H4: direct control-plane response head must be recorded"
            );
            assert!(
                recs.iter()
                    .any(|(is_resp, h)| !is_resp && h.contains("opaque-oauth-token-beta")),
                "R12-SC-H4: inspected OAuth request head must be recorded"
            );
            assert!(
                recs.iter()
                    .any(|(is_resp, h)| *is_resp && h.contains("opaque-oauth-cookie-222")),
                "R12-SC-H4: inspected OAuth response head must be recorded"
            );
            assert!(
                recs.iter()
                    .any(|(is_resp, h)| !is_resp && h.contains("opaque-relay-token-gamma")),
                "R12-SC-H4: relayed request head must be recorded"
            );
            assert!(
                recs.iter()
                    .any(|(is_resp, h)| *is_resp && h.contains("opaque-relay-cookie-333")),
                "R12-SC-H4: relayed response head must be recorded"
            );
        }

        // B3. Fail-closed on request recorder error: 403 Forbidden, pii_errors recorded, ZERO
        //     additional upstream hits on direct control-plane or inspected OAuth!
        //     (Open tunnels before failing inner request capture so we test inner HTTPS capture;
        //     outer CONNECT capture failure is verified separately in R14-Proxy-M2.)
        let cp_before = cp_hits.load(Ordering::SeqCst);
        let oauth_before = oauth_hits.load(Ordering::SeqCst);
        for (host, req_line) in [
            (
                DEFAULT_AGY_UPSTREAM_HOST,
                "POST /v1internal:fetchUserInfo HTTP/1.1",
            ),
            (INSPECTED_OAUTH_HOST, "GET /oauth2/v2/userinfo HTTP/1.1"),
        ] {
            fail_req.store(false, Ordering::SeqCst);
            let mut client = open_tunnel(proxy_h4.proxy_addr(), host, &client_tls_h4).await?;
            fail_req.store(true, Ordering::SeqCst);
            let req = format!(
                "{req_line}\r\nHost: {host}\r\nAuthorization: Bearer opaque-overflow-tok\r\nContent-Length: 0\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(
                resp_str.starts_with("HTTP/1.1 403 Forbidden"),
                "R12-SC-H4: request credential recorder error must fail closed with 403, got: {resp_str}"
            );
        }
        assert_eq!(
            cp_hits.load(Ordering::SeqCst),
            cp_before,
            "R12-SC-H4: failed request credential capture must NOT forward to direct upstream"
        );
        assert_eq!(
            oauth_hits.load(Ordering::SeqCst),
            oauth_before,
            "R12-SC-H4: failed request credential capture must NOT forward to OAuth upstream"
        );
        assert!(
            pii_errors
                .lock()
                .unwrap()
                .iter()
                .any(|e| e == "agy_proxy_credential_request_record_failed"),
            "R12-SC-H4: failed request credential capture must record into pii_errors"
        );

        // B4. Fail-closed on response recorder error: 403 Forbidden, pii_errors recorded,
        //     unrecorded response Set-Cookie never forwarded downstream!
        fail_req.store(false, Ordering::SeqCst);
        fail_resp.store(true, Ordering::SeqCst);
        {
            let mut client =
                open_tunnel(proxy_h4.proxy_addr(), INSPECTED_OAUTH_HOST, &client_tls_h4).await?;
            let req = format!(
                "GET /oauth2/v2/userinfo HTTP/1.1\r\nHost: {INSPECTED_OAUTH_HOST}\r\nAuthorization: Bearer opaque-ok-req\r\nConnection: close\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(
                resp_str.starts_with("HTTP/1.1 403 Forbidden"),
                "R12-SC-H4: response credential recorder error must fail closed with 403, got: {resp_str}"
            );
            assert!(
                !resp_str.contains("opaque-oauth-cookie-222"),
                "R12-SC-H4: unrecorded response Set-Cookie must never be leaked downstream"
            );
        }
        assert!(
            pii_errors
                .lock()
                .unwrap()
                .iter()
                .any(|e| e == "agy_proxy_credential_response_record_failed"),
            "R12-SC-H4: failed response credential capture must record into pii_errors"
        );

        assert!(proxy_h4.shutdown_and_drain(Duration::from_secs(3)).await);
        cp_task.abort();
        oauth_task.abort();
        relay_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn test_r13_proxy_h1_h2_m2_m3_h3_and_l2() -> Result<()> {
        let temp_dir = TestTempDir::new("agy-proxy-r13")?;
        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let mock_direct_acceptor = build_tls_acceptor(
            upstream_pki.leaf_cert_der.clone(),
            upstream_pki.leaf_key_der.clone_key(),
        )?;
        let mock_oauth_acceptor = build_tls_acceptor(
            upstream_pki.oauth_leaf_cert_der.clone(),
            upstream_pki.oauth_leaf_key_der.clone_key(),
        )?;
        let mock_client_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        async fn open_tunnel(
            proxy_addr: SocketAddr,
            host: &str,
            connector: &TlsConnector,
        ) -> Result<tokio_rustls::client::TlsStream<TcpStream>> {
            let mut tcp = TcpStream::connect(proxy_addr).await?;
            let connect = format!("CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n");
            tcp.write_all(connect.as_bytes()).await?;
            tcp.flush().await?;
            let hdrs = read_http_headers(&mut tcp).await?;
            assert!(
                hdrs.starts_with("HTTP/1.1 200 Connection Established"),
                "CONNECT failed: {hdrs}"
            );
            let sni = ServerName::try_from(host.to_string()).unwrap();
            Ok(connector.connect(sni, tcp).await?)
        }

        // 1. [R13-Proxy-M2] Unit test for `filter_http_response_head`: reject Connection
        //    nominating a present Content-Encoding; allow when Content-Encoding is absent.
        {
            let bad_resp = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Connection: keep-alive, Content-Encoding\r\n",
                "Content-Encoding: gzip\r\n",
                "Content-Length: 4\r\n\r\n"
            );
            assert!(
                filter_http_response_head(bad_resp.as_bytes(), true, true, false).is_err(),
                "R13-Proxy-M2: response nominating present Content-Encoding must be rejected"
            );
            let ok_resp = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Connection: Content-Encoding\r\n",
                "Content-Length: 2\r\n\r\n"
            );
            assert!(filter_http_response_head(ok_resp.as_bytes(), true, true, false).is_ok());
        }

        // 2. [R13-Proxy-H2] Chunked response trailers MUST be withheld until completion and
        //    recorded via `credential_recorder` BEFORE forwarding downstream; abort without
        //    flushing trailers on recording error!
        {
            let recorded: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let rec_clone = Arc::clone(&recorded);
            let recorder: CredentialHeadRecorder =
                Arc::new(move |raw: &[u8], is_response: bool| {
                    assert!(is_response);
                    rec_clone
                        .lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(raw).into_owned());
                    Ok(())
                });

            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            let producer = tokio::spawn(async move {
                up_w.write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\nSet-Cookie: tr_sess=opaque-trailer-ok-1; HttpOnly\r\n",
                )
                .await
                .unwrap();
                tokio::time::sleep(Duration::from_millis(15)).await;
                up_w.write_all(b"X-Trace: ok\r\n\r\n").await.unwrap();
            });
            let consumer = tokio::spawn(async move {
                let mut out = Vec::new();
                cli_r.read_to_end(&mut out).await.unwrap();
                out
            });

            let outcome = forward_http_response_streaming_with_keep_alive_and_credentials(
                &mut up_r,
                &mut cli_w,
                "POST",
                true,
                ResponseReadTimeouts::uniform(Duration::from_secs(2)),
                Duration::from_secs(2),
                &mut shutdown_rx,
                Some(&recorder),
                None,
            )
            .await
            .expect("chunked trailer streaming should succeed")
            .expect("not shut down");
            assert!(outcome.keep_alive);
            drop(cli_w);
            producer.await?;
            let forwarded = String::from_utf8(consumer.await?)?;
            assert!(forwarded.contains("opaque-trailer-ok-1"));
            let recs = recorded.lock().unwrap();
            assert_eq!(recs.len(), 2, "must record BOTH response head AND chunked trailer block");
            assert!(
                recs[1].contains("Set-Cookie: tr_sess=opaque-trailer-ok-1; HttpOnly"),
                "R13-H2: trailer Set-Cookie must be passed to credential_recorder, got: {:?}",
                recs[1]
            );
        }
        {
            // When `credential_recorder` rejects the chunked trailer block, ZERO trailer bytes may
            // be flushed downstream!
            let call_num = Arc::new(AtomicU64::new(0));
            let call_num_clone = Arc::clone(&call_num);
            let pii_errors = Arc::new(Mutex::new(Vec::<String>::new()));
            let recorder: CredentialHeadRecorder =
                Arc::new(move |_raw: &[u8], _is_response: bool| {
                    if call_num_clone.fetch_add(1, Ordering::SeqCst) == 1 {
                        anyhow::bail!("simulated tracker overflow on chunked trailer");
                    }
                    Ok(())
                });

            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\nSet-Cookie: tr_secret=MUST_NOT_LEAK_TRAILER\r\n\r\n",
            )
            .await?;
            drop(up_w);

            let err = forward_http_response_streaming_with_keep_alive_and_credentials(
                &mut up_r,
                &mut cli_w,
                "POST",
                true,
                ResponseReadTimeouts::uniform(Duration::from_secs(2)),
                Duration::from_secs(2),
                &mut shutdown_rx,
                Some(&recorder),
                Some(&pii_errors),
            )
            .await
            .expect_err("failed chunked trailer recording must abort streaming");
            assert!(err.credential_record_failed);
            drop(cli_w);

            let mut client_bytes = Vec::new();
            cli_r.read_to_end(&mut client_bytes).await?;
            let client_str = String::from_utf8_lossy(&client_bytes);
            assert!(
                !client_str.contains("MUST_NOT_LEAK_TRAILER"),
                "R13-H2: unrecorded chunked trailer MUST NEVER be forwarded downstream: {client_str:?}"
            );
            assert!(
                pii_errors
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|e| e == "agy_proxy_credential_response_record_failed")
            );
        }

        // 3. [R13-Proxy-L2] `forward_ws_upgrade_via_relay` rejects an unterminated
        //    `MAX_WS_101_HEADER_BYTES` response head immediately without waiting for another read.
        {
            let relay_l2 = TcpListener::bind("127.0.0.1:0").await?;
            let relay_l2_addr = relay_l2.local_addr()?;
            let l2_srv = tokio::spawn(async move {
                let (mut sock, _) = relay_l2.accept().await.unwrap();
                let mut req_buf = [0u8; 512];
                let _ = sock.read(&mut req_buf).await;
                let mut exact_unterm = Vec::with_capacity(MAX_WS_101_HEADER_BYTES);
                exact_unterm.extend_from_slice(b"HTTP/1.1 101 Switching Protocols\r\nX-Pad: ");
                exact_unterm.resize(MAX_WS_101_HEADER_BYTES, b'Z');
                let _ = sock.write_all(&exact_unterm).await;
                let _ = sock.flush().await;
                // Hold connection open so waiting for another read would time out!
                tokio::time::sleep(Duration::from_secs(10)).await;
            });

            let pki_l2 = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
            let state_l2 = ProxyState {
                target_host: DEFAULT_AGY_UPSTREAM_HOST.to_string(),
                relay_addr: relay_l2_addr,
                tls_acceptor: build_tls_acceptor(pki_l2.leaf_cert_der, pki_l2.leaf_key_der)?,
                oauth_tls_acceptor: build_tls_acceptor(
                    pki_l2.oauth_leaf_cert_der,
                    pki_l2.oauth_leaf_key_der,
                )?,
                oauth2_token_tls_acceptor: build_tls_acceptor(
                    pki_l2.oauth2_token_leaf_cert_der,
                    pki_l2.oauth2_token_leaf_key_der,
                )?,
                upstream_tls_connector: build_test_tls_connector(&pki_l2.ca_pem)?,
                pii_guard: Arc::new(PiiGuard::new(PiiMode::Off)),
                pii_errors: None,
                credential_recorder: None,
                direct_request_validator: None,
                route1_idle_read_timeout: Duration::from_secs(10),
                relay_response_timeout: Duration::from_secs(10),
                route1_client_write_timeout: Duration::from_secs(2),
                conn_limit: Arc::new(Semaphore::new(4)),
                reject_limit: Arc::new(Semaphore::new(4)),
                active_tasks: Arc::new(Mutex::new(Vec::new())),
                any_handler_failed: Arc::new(AtomicBool::new(false)),
                delivery_failed: CancellationToken::new(),
                test_direct_upstream_addr: None,
                test_oauth_upstream_addr: None,
                test_passthrough_addr: None,
            };
            let mut relay_conn = None;
            let (mut cli_w, _cli_r) = tokio::io::duplex(4096);
            let (_tx, mut shutdown_rx) = watch::channel(false);
            let ws_req = b"GET /ws HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n";
            let res = timeout(
                Duration::from_secs(2),
                forward_ws_upgrade_via_relay(
                    &state_l2,
                    &mut relay_conn,
                    ws_req,
                    "dGhlIHNhbXBsZSBub25jZQ==",
                    &[],
                    false,
                    &mut cli_w,
                    &mut shutdown_rx,
                ),
            )
            .await
            .expect("R13-Proxy-L2: must reject exact-cap unterminated 101 head immediately without hanging");
            let err = res.expect_err("expected cap error");
            assert!(
                format!("{:#}", err.err).contains("exceed"),
                "unexpected error: {:#}",
                err.err
            );
            l2_srv.abort();
        }

        // 4. End-to-end tests for [R13-H1], [R13-M2], [R13-M3], and [R13-SC-H3]
        //    (`DirectRequestValidator` on direct control-plane & inspected OAuth).
        let cp_listener = TcpListener::bind("127.0.0.1:0").await?;
        let cp_addr = cp_listener.local_addr()?;
        let cp_hits = Arc::new(AtomicU64::new(0));
        let cp_bad_ce_resp = Arc::new(AtomicBool::new(false));
        let cp_hits_srv = Arc::clone(&cp_hits);
        let cp_bad_ce_srv = Arc::clone(&cp_bad_ce_resp);
        let cp_acceptor = mock_direct_acceptor.clone();
        let cp_task = tokio::spawn(async move {
            while let Ok((tcp, _)) = cp_listener.accept().await {
                let hits = Arc::clone(&cp_hits_srv);
                let bad_ce = Arc::clone(&cp_bad_ce_srv);
                let acc = cp_acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(tcp).await else {
                        return;
                    };
                    if let Ok(Some((_h, _b))) = read_http_request(&mut tls).await {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let resp: &[u8] = if bad_ce.load(Ordering::SeqCst) {
                            b"HTTP/1.1 200 OK\r\nConnection: keep-alive, Content-Encoding\r\nContent-Encoding: gzip\r\nContent-Length: 9\r\n\r\nGZIPBYTES"
                        } else {
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                        };
                        let _ = tls.write_all(resp).await;
                        let _ = tls.shutdown().await;
                    }
                });
            }
        });

        let oauth_listener = TcpListener::bind("127.0.0.1:0").await?;
        let oauth_addr = oauth_listener.local_addr()?;
        let oauth_hits = Arc::new(AtomicU64::new(0));
        let oauth_hits_srv = Arc::clone(&oauth_hits);
        let oauth_task = tokio::spawn(async move {
            while let Ok((tcp, _)) = oauth_listener.accept().await {
                let hits = Arc::clone(&oauth_hits_srv);
                let acc = mock_oauth_acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(tcp).await else {
                        return;
                    };
                    if let Ok(Some((_h, _b))) = read_http_request(&mut tls).await {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let _ = tls
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                            )
                            .await;
                        let _ = tls.shutdown().await;
                    }
                });
            }
        });

        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;
        let relay_hits = Arc::new(AtomicU64::new(0));
        let relay_hits_srv = Arc::clone(&relay_hits);
        let relay_task = tokio::spawn(async move {
            while let Ok((mut tcp, _)) = relay_listener.accept().await {
                let hits = Arc::clone(&relay_hits_srv);
                tokio::spawn(async move {
                    if let Ok(Some((_h, _b))) = read_http_request(&mut tcp).await {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let _ = tcp
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                            )
                            .await;
                        let _ = tcp.shutdown().await;
                    }
                });
            }
        });

        let recorded_reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let fail_req_record = Arc::new(AtomicBool::new(false));
        let validator_seen: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let fail_validator = Arc::new(AtomicBool::new(false));
        let pii_errors = Arc::new(Mutex::new(Vec::<String>::new()));

        let rec_reqs_cl = Arc::clone(&recorded_reqs);
        let fail_rec_cl = Arc::clone(&fail_req_record);
        let recorder: CredentialHeadRecorder = Arc::new(move |raw: &[u8], is_response: bool| {
            if !is_response {
                rec_reqs_cl
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(raw).into_owned());
                if fail_rec_cl.load(Ordering::SeqCst) {
                    anyhow::bail!("simulated credential recorder rejection");
                }
            }
            Ok(())
        });

        let val_seen_cl = Arc::clone(&validator_seen);
        let fail_val_cl = Arc::clone(&fail_validator);
        let validator: DirectRequestValidator =
            Arc::new(move |head: &[u8], body: &[u8]| -> Result<()> {
                val_seen_cl.lock().unwrap().push((
                    String::from_utf8_lossy(head).into_owned(),
                    String::from_utf8_lossy(body).into_owned(),
                ));
                if fail_val_cl.load(Ordering::SeqCst) {
                    anyhow::bail!("simulated historical credential leak or incomplete audit latch");
                }
                Ok(())
            });

        let proxy = AgyLoopbackProxy::start_with_test_full_guards(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            Some(mock_client_connector.clone()),
            Some(cp_addr),
            Some(oauth_addr),
            None,
            Arc::new(
                PiiGuard::new(PiiMode::Scrub)
                    .with_home_dir_prefix(Some("/Users/alice".to_string())),
            ),
            Some(Arc::clone(&pii_errors)),
            Some(recorder),
            Some(validator),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let client_tls = build_test_tls_connector(&fs::read_to_string(proxy.ca_bundle_path())?)?;

        // 4a. [R13-H1] Target TLS: unsupported Expect -> 417, yet head ALREADY recorded!
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            let req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Authorization: Bearer h1-target-expect-tok\r\n\
                 Expect: unsupported-feature\r\n\
                 Content-Length: 2\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(
                String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 417 Expectation Failed"),
                "expected 417, got: {}",
                String::from_utf8_lossy(&resp)
            );
            assert!(
                recorded_reqs
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|h| h.contains("h1-target-expect-tok")),
                "R13-H1: target request head must be recorded BEFORE Expect validation"
            );
        }

        // 4b. [R13-H1] Target TLS: client disconnects mid-body -> head ALREADY recorded!
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            let req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Authorization: Bearer h1-target-body-eof-tok\r\n\
                 Content-Length: 500\r\n\r\npart"
            );
            client.write_all(req.as_bytes()).await?;
            client.flush().await?;
            let _ = client.shutdown().await;
            drop(client);
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(
                recorded_reqs
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|h| h.contains("h1-target-body-eof-tok")),
                "R13-H1: target request head must be recorded BEFORE body EOF"
            );
        }

        // 4c. [R13-H1] Target TLS: Expect: 100-continue when recorder fails -> 403 WITHOUT 100 Continue!
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            fail_req_record.store(true, Ordering::SeqCst);
            let req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Authorization: Bearer h1-no-100-tok\r\n\
                 Expect: 100-continue\r\n\
                 Content-Length: 2\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(
                resp_str.starts_with("HTTP/1.1 403 Forbidden")
                    && !resp_str.contains("100 Continue"),
                "R13-H1: failed head recording must return 403 BEFORE 100 Continue, got: {resp_str}"
            );
        }
        fail_req_record.store(false, Ordering::SeqCst);

        // 4d. [R13-H1] Target TLS: partial unterminated head + EOF signals credential_recorder!
        {
            let before_len = recorded_reqs.lock().unwrap().len();
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            client
                .write_all(b"POST /v1internal:countTokens HTTP/1.1\r\nAuthorization: Bearer partial-unterm")
                .await?;
            client.flush().await?;
            let _ = client.shutdown().await;
            drop(client);
            tokio::time::sleep(Duration::from_millis(50)).await;
            let recs = recorded_reqs.lock().unwrap();
            assert!(
                recs.len() > before_len && recs[before_len..].iter().any(|h| h.contains("partial-unterm")),
                "R13-H1: partial unterminated head must notify credential_recorder to fail closed"
            );
        }

        // 4e. [R13-H1] OAuth TLS: unsupported Expect -> 417, yet head ALREADY recorded!
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), INSPECTED_OAUTH_HOST, &client_tls).await?;
            let req = format!(
                "GET /oauth2/v2/userinfo HTTP/1.1\r\n\
                 Host: {INSPECTED_OAUTH_HOST}\r\n\
                 Authorization: Bearer h1-oauth-expect-tok\r\n\
                 Expect: unsupported-oauth\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(
                String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 417 Expectation Failed")
            );
            assert!(
                recorded_reqs
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|h| h.contains("h1-oauth-expect-tok")),
                "R13-H1: OAuth request head must be recorded BEFORE Expect validation"
            );
        }

        // 4f. [R13-M3] OAuth TLS: full unredacted query string (`?access_token=...`) passed to
        //     `credential_recorder` BEFORE routing/forwarding!
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), INSPECTED_OAUTH_HOST, &client_tls).await?;
            let req = format!(
                "GET /oauth2/v1/tokeninfo?access_token=ya29%2Em3_query_tok&access_token=tok_m3_two HTTP/1.1\r\n\
                 Host: {INSPECTED_OAUTH_HOST}\r\n\
                 Connection: close\r\n\r\n"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
            assert!(
                recorded_reqs
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|h| h.contains("access_token=ya29%2Em3_query_tok&access_token=tok_m3_two")),
                "R13-M3: OAuth raw head with full query string must reach credential_recorder"
            );
        }

        // 4g. [R13-Proxy-M2] Direct upstream returning Connection nominating present
        //     Content-Encoding MUST be rejected with 502 before forwarding encoded body bytes!
        cp_bad_ce_resp.store(true, Ordering::SeqCst);
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            let req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Content-Length: 2\r\n\
                 Connection: close\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(
                resp_str.starts_with("HTTP/1.1 502 Bad Gateway"),
                "R13-Proxy-M2: upstream response nominating present Content-Encoding must yield 502, got: {resp_str}"
            );
            assert!(!resp_str.contains("GZIPBYTES"));
        }
        cp_bad_ce_resp.store(false, Ordering::SeqCst);

        // 4h. [R13-SC-H3] `DirectRequestValidator` runs on post-scrubbed direct control-plane AND
        //     inspected OAuth requests IMMEDIATELY BEFORE upstream dial; on Err -> 403 Forbidden,
        //     pii_errors recorded, ZERO upstream hits; relayed inference remains unaffected!
        validator_seen.lock().unwrap().clear();
        {
            // Allowed direct control-plane request: validator sees scrubbed body (not raw email).
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            let body = r#"{"text":"open /Users/alice/private-notes.txt"}"#;
            let req = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
            let seen = validator_seen.lock().unwrap();
            assert_eq!(
                seen.len(),
                2,
                "R13-SC-H3 / R14-Proxy-M1: direct_request_validator must run BOTH pre-dial AND post-handshake"
            );
            for (_, body_seen) in seen.iter() {
                assert!(
                    !body_seen.contains("/Users/alice"),
                    "R13-SC-H3: direct_request_validator must receive POST-PII-scrubbed body, got: {:?}",
                    body_seen
                );
            }
        }

        let cp_before_block = cp_hits.load(Ordering::SeqCst);
        let oauth_before_block = oauth_hits.load(Ordering::SeqCst);
        fail_validator.store(true, Ordering::SeqCst);
        for (host, req_line, body) in [
            (
                DEFAULT_AGY_UPSTREAM_HOST,
                "POST /v1internal:countTokens HTTP/1.1",
                "{}",
            ),
            (
                INSPECTED_OAUTH_HOST,
                "GET /oauth2/v2/userinfo HTTP/1.1",
                "",
            ),
        ] {
            let mut client = open_tunnel(proxy.proxy_addr(), host, &client_tls).await?;
            let cl_hdr = if body.is_empty() {
                String::new()
            } else {
                format!("Content-Length: {}\r\n", body.len())
            };
            let req = format!("{req_line}\r\nHost: {host}\r\n{cl_hdr}Connection: close\r\n\r\n{body}");
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(
                String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 403 Forbidden"),
                "R13-SC-H3: direct_request_validator Err on {host} {req_line} must return 403, got: {}",
                String::from_utf8_lossy(&resp)
            );
        }
        assert_eq!(
            cp_hits.load(Ordering::SeqCst),
            cp_before_block,
            "R13-SC-H3: blocked direct control-plane request must NEVER dial upstream"
        );
        assert_eq!(
            oauth_hits.load(Ordering::SeqCst),
            oauth_before_block,
            "R13-SC-H3: blocked inspected OAuth request must NEVER dial upstream"
        );
        assert!(
            pii_errors
                .lock()
                .unwrap()
                .iter()
                .any(|e| e.contains("direct_request_validator_blocked")),
            "R13-SC-H3: direct_request_validator rejection must record into pii_errors"
        );

        // Relayed inference still reaches relay cleanly (not gated by direct-only validator).
        {
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, &client_tls).await?;
            let req = format!(
                "POST /v1internal:streamGenerateContent HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Content-Length: 2\r\n\
                 Connection: close\r\n\r\n{{}}"
            );
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
            assert_eq!(relay_hits.load(Ordering::SeqCst), 1);
        }

        assert!(proxy.shutdown_and_drain(Duration::from_secs(3)).await);
        cp_task.abort();
        oauth_task.abort();
        relay_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn test_r14_proxy_h1_m1_m2_l3_trailers_revalidation_connect_creds_and_host() -> Result<()>
    {
        // 1. [R14-Proxy-L3] `parse_connect_request` requires strictly ONE valid `Host` header for
        //    HTTP/1.1 CONNECT requests and rejects duplicate or invalid `Host` on HTTP/1.0 too.
        assert!(
            parse_connect_request(
                b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\n\r\n"
            )
            .is_ok()
        );
        assert!(
            parse_connect_request(
                b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com\r\n\r\n"
            )
            .is_ok()
        );
        assert!(
            parse_connect_request(
                b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.0\r\n\r\n"
            )
            .is_ok(),
            "HTTP/1.0 CONNECT without Host remains valid per RFC 9112"
        );
        for bad_connect in [
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\n\r\n".as_slice(),
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: a.example:443\r\nHost: b.example:443\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: \r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: bad host\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: example.com:99999\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.0\r\nHost: a.example\r\nHost: b.example\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.0\r\nHost: bad host\r\n\r\n",
        ] {
            assert_eq!(
                parse_connect_request(bad_connect),
                Err(HttpError::BadRequest),
                "R14-Proxy-L3: invalid CONNECT Host must yield 400: {bad_connect:?}"
            );
        }

        // 2. Live proxy harness verifying H1 (request chunked trailers), M1 (post-handshake direct
        //    revalidation), and M2 (outer CONNECT head credential recording).
        let temp_dir = TestTempDir::new("agy-proxy-r14")?;
        let upstream_pki = generate_ephemeral_pki(DEFAULT_AGY_UPSTREAM_HOST)?;
        let mock_direct_acceptor = build_tls_acceptor(
            upstream_pki.leaf_cert_der.clone(),
            upstream_pki.leaf_key_der.clone_key(),
        )?;
        let mock_oauth_acceptor = build_tls_acceptor(
            upstream_pki.oauth_leaf_cert_der.clone(),
            upstream_pki.oauth_leaf_key_der.clone_key(),
        )?;
        let mock_client_connector = build_test_tls_connector(&upstream_pki.ca_pem)?;

        let cp_listener = TcpListener::bind("127.0.0.1:0").await?;
        let cp_addr = cp_listener.local_addr()?;
        let cp_http_bytes_seen = Arc::new(AtomicU64::new(0));
        let cp_bytes_cl = Arc::clone(&cp_http_bytes_seen);
        let cp_acc = mock_direct_acceptor.clone();
        let cp_task = tokio::spawn(async move {
            while let Ok((sock, _)) = cp_listener.accept().await {
                let acc = cp_acc.clone();
                let seen = Arc::clone(&cp_bytes_cl);
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(sock).await else {
                        return;
                    };
                    let mut buf = [0u8; 4096];
                    if let Ok(n) = tls.read(&mut buf).await
                        && n > 0
                    {
                        seen.fetch_add(n as u64, Ordering::SeqCst);
                        let _ = tls
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                            )
                            .await;
                        let _ = tls.shutdown().await;
                    }
                });
            }
        });

        let oauth_listener = TcpListener::bind("127.0.0.1:0").await?;
        let oauth_addr = oauth_listener.local_addr()?;
        let oauth_http_bytes_seen = Arc::new(AtomicU64::new(0));
        let oauth_bytes_cl = Arc::clone(&oauth_http_bytes_seen);
        let oauth_acc = mock_oauth_acceptor.clone();
        let oauth_task = tokio::spawn(async move {
            while let Ok((sock, _)) = oauth_listener.accept().await {
                let acc = oauth_acc.clone();
                let seen = Arc::clone(&oauth_bytes_cl);
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(sock).await else {
                        return;
                    };
                    let mut buf = [0u8; 4096];
                    if let Ok(n) = tls.read(&mut buf).await
                        && n > 0
                    {
                        seen.fetch_add(n as u64, Ordering::SeqCst);
                        let _ = tls
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                            )
                            .await;
                        let _ = tls.shutdown().await;
                    }
                });
            }
        });

        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let relay_addr = relay_listener.local_addr()?;

        let pii_errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded_reqs = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let fail_on_substring = Arc::new(Mutex::new(Option::<String>::None));
        let fail_second_validator_call = Arc::new(AtomicBool::new(false));
        let validator_calls = Arc::new(AtomicU64::new(0));

        let rec_cl = Arc::clone(&recorded_reqs);
        let fail_sub_cl = Arc::clone(&fail_on_substring);
        let recorder: CredentialHeadRecorder = Arc::new(move |raw: &[u8], is_response: bool| {
            if !is_response {
                rec_cl.lock().unwrap().push(raw.to_vec());
                if raw.is_empty() {
                    anyhow::bail!("incomplete capture notified");
                }
                if let Some(ref needle) = *fail_sub_cl.lock().unwrap()
                    && String::from_utf8_lossy(raw).contains(needle.as_str())
                {
                    anyhow::bail!("simulated credential recording failure on {needle}");
                }
            }
            Ok(())
        });

        let val_calls_cl = Arc::clone(&validator_calls);
        let fail_2nd_cl = Arc::clone(&fail_second_validator_call);
        let validator: DirectRequestValidator =
            Arc::new(move |_head: &[u8], _body: &[u8]| -> Result<()> {
                let n = val_calls_cl.fetch_add(1, Ordering::SeqCst) + 1;
                if fail_2nd_cl.load(Ordering::SeqCst) && n.is_multiple_of(2) {
                    anyhow::bail!(
                        "simulated concurrent credential/audit latch during TLS handshake"
                    );
                }
                Ok(())
            });

        let proxy = AgyLoopbackProxy::start_with_test_full_guards(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_addr,
            temp_dir.path(),
            Some(mock_client_connector),
            Some(cp_addr),
            Some(oauth_addr),
            None,
            Arc::new(PiiGuard::new(PiiMode::Off)),
            Some(Arc::clone(&pii_errors)),
            Some(recorder),
            Some(validator),
            ROUTE1_IDLE_READ_TIMEOUT,
            ROUTE1_CLIENT_WRITE_TIMEOUT,
        )
        .await?;
        let client_tls = build_test_tls_connector(&fs::read_to_string(proxy.ca_bundle_path())?)?;

        let open_tunnel = |addr: SocketAddr,
                           host: &str,
                           extra_hdr: &str,
                           connector: &TlsConnector| {
            let connect = format!("CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n{extra_hdr}\r\n");
            let server_name = ServerName::try_from(host.to_string()).unwrap();
            let connector = connector.clone();
            async move {
                let mut tcp = TcpStream::connect(addr).await?;
                tcp.write_all(connect.as_bytes()).await?;
                let mut resp = Vec::new();
                let mut b = [0u8; 1];
                while !resp.ends_with(b"\r\n\r\n") {
                    if tcp.read(&mut b).await? == 0 {
                        break;
                    }
                    resp.push(b[0]);
                }
                let hdrs = String::from_utf8_lossy(&resp).into_owned();
                anyhow::ensure!(
                    hdrs.starts_with("HTTP/1.1 200 "),
                    "CONNECT failed: {hdrs}"
                );
                Ok::<_, anyhow::Error>(connector.connect(server_name, tcp).await?)
            }
        };

        // 2a. [R14-Proxy-M2] Outer CONNECT head carrying `Proxy-Authorization` MUST be recorded
        //     BEFORE acknowledging the tunnel; if recorder fails on CONNECT -> 403 without 200!
        {
            recorded_reqs.lock().unwrap().clear();
            let mut client = open_tunnel(
                proxy.proxy_addr(),
                DEFAULT_AGY_UPSTREAM_HOST,
                "Proxy-Authorization: Basic dXNlcjpwcm94eV9zZWNyZXQ=\r\n",
                &client_tls,
            )
            .await?;
            let _ = client.shutdown().await;
            let recs = recorded_reqs.lock().unwrap();
            assert!(
                recs.iter().any(|r| {
                    String::from_utf8_lossy(r).contains("dXNlcjpwcm94eV9zZWNyZXQ=")
                }),
                "R14-Proxy-M2: outer CONNECT Proxy-Authorization must be passed to credential_recorder"
            );
        }
        {
            *fail_on_substring.lock().unwrap() = Some("connect-fail-tok".to_string());
            let status = send_raw_and_read_status_line(
                proxy.proxy_addr(),
                format!(
                    "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\nProxy-Authorization: Bearer connect-fail-tok\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
            assert!(
                status.starts_with("HTTP/1.1 403 Forbidden"),
                "R14-Proxy-M2: failed credential recording on CONNECT must return 403, got: {status:?}"
            );
            *fail_on_substring.lock().unwrap() = None;
        }
        {
            // Truncated CONNECT notifies incomplete capture.
            recorded_reqs.lock().unwrap().clear();
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nProxy-Authorization: Bearer trunc-conn")
                .await?;
            tcp.shutdown().await?;
            let mut resp = Vec::new();
            let _ = tcp.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 400 Bad Request"));
            assert!(
                recorded_reqs
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|r| String::from_utf8_lossy(r).contains("trunc-conn")),
                "R14-Proxy-M2: truncated CONNECT head must notify credential_recorder"
            );
        }

        // 2b. [R14-HTTP-H1] Chunked request trailer credentials recorded BEFORE forwarding;
        //     recording failure on a trailer aborts fail-closed with 403 and ZERO upstream bytes;
        //     truncated chunked trailer notifies incomplete capture (`&[]`).
        {
            recorded_reqs.lock().unwrap().clear();
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, "", &client_tls)
                    .await?;
            let chunked_with_trailer = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: close\r\n\r\n\
                 2\r\n{{}}\r\n\
                 0\r\n\
                 Authorization: Bearer chunked-req-trailer-tok\r\n\r\n"
            );
            client.write_all(chunked_with_trailer.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
            assert!(
                recorded_reqs
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|r| String::from_utf8_lossy(r).contains("chunked-req-trailer-tok")),
                "R14-HTTP-H1: chunked request trailer must be passed to credential_recorder"
            );
        }
        {
            let bytes_before = cp_http_bytes_seen.load(Ordering::SeqCst);
            *fail_on_substring.lock().unwrap() = Some("trailer-abort-secret".to_string());
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, "", &client_tls)
                    .await?;
            let chunked_abort = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: close\r\n\r\n\
                 2\r\n{{}}\r\n\
                 0\r\n\
                 Authorization: Bearer trailer-abort-secret\r\n\r\n"
            );
            client.write_all(chunked_abort.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(
                String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 403 Forbidden"),
                "R14-HTTP-H1: trailer recording failure must return 403, got: {}",
                String::from_utf8_lossy(&resp)
            );
            assert_eq!(
                cp_http_bytes_seen.load(Ordering::SeqCst),
                bytes_before,
                "R14-HTTP-H1: failed trailer recording must NEVER forward to upstream"
            );
            *fail_on_substring.lock().unwrap() = None;
        }
        {
            recorded_reqs.lock().unwrap().clear();
            let mut client =
                open_tunnel(proxy.proxy_addr(), DEFAULT_AGY_UPSTREAM_HOST, "", &client_tls)
                    .await?;
            let truncated_trailer = format!(
                "POST /v1internal:countTokens HTTP/1.1\r\n\
                 Host: {DEFAULT_AGY_UPSTREAM_HOST}\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: close\r\n\r\n\
                 0\r\n\
                 Authorization: Bearer partial-trailer-eof"
            );
            client.write_all(truncated_trailer.as_bytes()).await?;
            client.flush().await?;
            let _ = client.shutdown().await;
            drop(client);
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(
                recorded_reqs.lock().unwrap().iter().any(|r| r.is_empty()),
                "R14-HTTP-H1: truncated chunked request trailer must notify incomplete capture via empty slice"
            );
        }

        // 2c. [R14-Proxy-M1] Post-handshake revalidation: pre-dial check passes (call #1),
        //     post-handshake check fails (call #2) -> proxy closes direct upstream TLS WITHOUT
        //     writing any HTTP bytes and returns 403 Forbidden on BOTH direct routes!
        validator_calls.store(0, Ordering::SeqCst);
        fail_second_validator_call.store(true, Ordering::SeqCst);
        let cp_bytes_before_m1 = cp_http_bytes_seen.load(Ordering::SeqCst);
        let oauth_bytes_before_m1 = oauth_http_bytes_seen.load(Ordering::SeqCst);
        for (host, req_line, body) in [
            (
                DEFAULT_AGY_UPSTREAM_HOST,
                "POST /v1internal:countTokens HTTP/1.1",
                "{}",
            ),
            (
                INSPECTED_OAUTH_HOST,
                "GET /oauth2/v2/userinfo HTTP/1.1",
                "",
            ),
        ] {
            let mut client = open_tunnel(proxy.proxy_addr(), host, "", &client_tls).await?;
            let cl_hdr = if body.is_empty() {
                String::new()
            } else {
                format!("Content-Length: {}\r\n", body.len())
            };
            let req = format!("{req_line}\r\nHost: {host}\r\n{cl_hdr}Connection: close\r\n\r\n{body}");
            client.write_all(req.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = client.read_to_end(&mut resp).await;
            assert!(
                String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 403 Forbidden"),
                "R14-Proxy-M1: post-handshake revalidation failure on {host} must yield 403, got: {}",
                String::from_utf8_lossy(&resp)
            );
        }
        assert_eq!(
            validator_calls.load(Ordering::SeqCst),
            4,
            "R14-Proxy-M1: each direct route must invoke validator twice (pre-dial + post-handshake)"
        );
        assert_eq!(
            cp_http_bytes_seen.load(Ordering::SeqCst),
            cp_bytes_before_m1,
            "R14-Proxy-M1: post-handshake failure must write ZERO HTTP bytes to direct control-plane upstream"
        );
        assert_eq!(
            oauth_http_bytes_seen.load(Ordering::SeqCst),
            oauth_bytes_before_m1,
            "R14-Proxy-M1: post-handshake failure must write ZERO HTTP bytes to inspected OAuth upstream"
        );

        assert!(proxy.shutdown_and_drain(Duration::from_secs(3)).await);
        cp_task.abort();
        oauth_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn test_r15_proxy_m2_boundary_independent_response_capture_and_m5_connect_framing()
    -> Result<()> {
        // 1. [R15-Proxy-M2] Complete credential-bearing head followed by malformed body framing
        //    in the SAME transport read MUST still record the head AND signal incomplete capture.
        {
            let recorded: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
            let pii_errors = Arc::new(Mutex::new(Vec::<String>::new()));
            let rec_cl = Arc::clone(&recorded);
            let recorder: CredentialHeadRecorder =
                Arc::new(move |raw: &[u8], is_response: bool| {
                    assert!(is_response);
                    rec_cl.lock().unwrap().push(raw.to_vec());
                    if raw.is_empty() {
                        anyhow::bail!("incomplete response capture latched");
                    }
                    Ok(())
                });

            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(
                b"HTTP/1.1 200 OK\r\nSet-Cookie: sid=r15_same_read_secret\r\nTransfer-Encoding: chunked\r\n\r\nNOTHEX\r\n",
            )
            .await?;
            drop(up_w);

            let err = forward_http_response_streaming_with_keep_alive_and_credentials(
                &mut up_r,
                &mut cli_w,
                "POST",
                true,
                ResponseReadTimeouts::uniform(Duration::from_secs(2)),
                Duration::from_secs(2),
                &mut shutdown_rx,
                Some(&recorder),
                Some(&pii_errors),
            )
            .await
            .expect_err("malformed chunked body must fail");
            assert!(!err.credential_record_failed);
            drop(cli_w);

            let mut client_bytes = Vec::new();
            cli_r.read_to_end(&mut client_bytes).await?;
            assert!(
                client_bytes.is_empty(),
                "malformed same-read response must not forward bytes downstream"
            );
            let recs = recorded.lock().unwrap();
            assert!(
                recs.iter()
                    .any(|b| String::from_utf8_lossy(b).contains("r15_same_read_secret")),
                "R15-Proxy-M2: completed head before malformed body in same read MUST be recorded: {recs:?}"
            );
            assert!(
                recs.iter().any(|b| b.is_empty()),
                "R15-Proxy-M2: malformed body framing MUST signal incomplete capture via empty slice: {recs:?}"
            );
            assert!(
                pii_errors
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|e| e == "agy_proxy_credential_response_record_failed")
            );
        }

        // 1b. [R15-Proxy-M2] Completed interim 1xx head followed by malformed final head in the
        //     SAME read records the 1xx head AND signals incomplete capture.
        {
            let recorded: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
            let rec_cl = Arc::clone(&recorded);
            let recorder: CredentialHeadRecorder =
                Arc::new(move |raw: &[u8], is_response: bool| {
                    assert!(is_response);
                    rec_cl.lock().unwrap().push(raw.to_vec());
                    if raw.is_empty() {
                        anyhow::bail!("incomplete response capture latched");
                    }
                    Ok(())
                });

            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, _cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(
                b"HTTP/1.1 103 Early Hints\r\nSet-Cookie: c103=r15_interim_secret\r\n\r\nHTTP/1.1 200 OK\r\nBad Header\r\n\r\n",
            )
            .await?;
            drop(up_w);

            assert!(
                forward_http_response_streaming_with_keep_alive_and_credentials(
                    &mut up_r,
                    &mut cli_w,
                    "POST",
                    true,
                    ResponseReadTimeouts::uniform(Duration::from_secs(2)),
                    Duration::from_secs(2),
                    &mut shutdown_rx,
                    Some(&recorder),
                    None,
                )
                .await
                .is_err()
            );
            let recs = recorded.lock().unwrap();
            assert!(
                recs.iter()
                    .any(|b| String::from_utf8_lossy(b).contains("r15_interim_secret")),
                "R15-Proxy-M2: completed 1xx head before malformed final head MUST be recorded: {recs:?}"
            );
            assert!(recs.iter().any(|b| b.is_empty()));
        }

        // 1c. [R15-Proxy-M2] Validated credential trailer followed by transport EOF MUST record
        //     the validated trailer AND signal incomplete capture.
        {
            let recorded: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
            let rec_cl = Arc::clone(&recorded);
            let recorder: CredentialHeadRecorder =
                Arc::new(move |raw: &[u8], is_response: bool| {
                    assert!(is_response);
                    rec_cl.lock().unwrap().push(raw.to_vec());
                    if raw.is_empty() {
                        anyhow::bail!("incomplete response capture latched");
                    }
                    Ok(())
                });

            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, mut cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            let producer = tokio::spawn(async move {
                up_w.write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\nSet-Cookie: tr_eof=r15_trailer_before_eof\r\n",
                )
                .await
                .unwrap();
                // Close without final empty CRLF!
                drop(up_w);
            });
            let consumer = tokio::spawn(async move {
                let mut out = Vec::new();
                cli_r.read_to_end(&mut out).await.unwrap();
                out
            });

            assert!(
                forward_http_response_streaming_with_keep_alive_and_credentials(
                    &mut up_r,
                    &mut cli_w,
                    "POST",
                    true,
                    ResponseReadTimeouts::uniform(Duration::from_secs(2)),
                    Duration::from_secs(2),
                    &mut shutdown_rx,
                    Some(&recorder),
                    None,
                )
                .await
                .is_err()
            );
            drop(cli_w);
            producer.await?;
            let forwarded = String::from_utf8_lossy(&consumer.await?).into_owned();
            assert!(
                !forwarded.contains("r15_trailer_before_eof"),
                "truncated trailer must never be forwarded downstream"
            );
            let recs = recorded.lock().unwrap();
            assert!(
                recs.iter()
                    .any(|b| String::from_utf8_lossy(b).contains("r15_trailer_before_eof")),
                "R15-Proxy-M2: validated trailer before EOF MUST be recorded: {recs:?}"
            );
            assert!(
                recs.iter().any(|b| b.is_empty()),
                "R15-Proxy-M2: EOF interrupting pending trailer section MUST signal incomplete capture: {recs:?}"
            );
        }

        // 1d. [R15-Proxy-M2] Incomplete/truncated response head followed by EOF signals incomplete
        //     capture.
        {
            let recorded: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
            let rec_cl = Arc::clone(&recorded);
            let recorder: CredentialHeadRecorder =
                Arc::new(move |raw: &[u8], is_response: bool| {
                    assert!(is_response);
                    rec_cl.lock().unwrap().push(raw.to_vec());
                    if raw.is_empty() {
                        anyhow::bail!("incomplete response capture latched");
                    }
                    Ok(())
                });

            let (mut up_w, mut up_r) = tokio::io::duplex(8192);
            let (mut cli_w, _cli_r) = tokio::io::duplex(8192);
            let (_tx, mut shutdown_rx) = watch::channel(false);

            up_w.write_all(b"HTTP/1.1 200 OK\r\nSet-Cookie: partial=trunc")
                .await?;
            drop(up_w);

            assert!(
                forward_http_response_streaming_with_keep_alive_and_credentials(
                    &mut up_r,
                    &mut cli_w,
                    "GET",
                    true,
                    ResponseReadTimeouts::uniform(Duration::from_secs(2)),
                    Duration::from_secs(2),
                    &mut shutdown_rx,
                    Some(&recorder),
                    None,
                )
                .await
                .is_err()
            );
            let recs = recorded.lock().unwrap();
            assert!(
                recs.iter().any(|b| b.is_empty()),
                "R15-Proxy-M2: truncated head before EOF MUST signal incomplete capture: {recs:?}"
            );
        }

        // 2. [R15-Proxy-M5] `parse_connect_request` rejects `Transfer-Encoding` and malformed,
        //    conflicting, or nonzero `Content-Length` BEFORE acknowledging a tunnel with `200`,
        //    while accepting absent or valid zero `Content-Length: 0`.
        for ok_connect in [
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\n\r\n".as_slice(),
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: 0\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: 0, 0\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.0\r\nContent-Length: 0\r\n\r\n",
        ] {
            assert!(
                parse_connect_request(ok_connect).is_ok(),
                "R15-Proxy-M5: valid CONNECT {ok_connect:?} must succeed"
            );
        }
        for bad_connect in [
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nTransfer-Encoding: \r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: 5\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: 0\r\nContent-Length: 5\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: 0, 5\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: abc\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: \r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: +0\r\n\r\n",
            b"CONNECT daily-cloudcode-pa.googleapis.com:443 HTTP/1.1\r\nHost: daily-cloudcode-pa.googleapis.com:443\r\nContent-Length: 999999999999999999999999999\r\n\r\n",
        ] {
            assert_eq!(
                parse_connect_request(bad_connect),
                Err(HttpError::BadRequest),
                "R15-Proxy-M5: invalid CONNECT framing must yield 400: {bad_connect:?}"
            );
        }

        // End-to-end live proxy check: CONNECT with nonzero Content-Length + trailing body bytes
        // returns `400 Bad Request` directly without ever emitting `200 Connection Established`.
        let temp_dir = TestTempDir::new("agy-proxy-r15-m5")?;
        let relay_listener = TcpListener::bind("127.0.0.1:0").await?;
        let proxy = AgyLoopbackProxy::start(
            DEFAULT_AGY_UPSTREAM_HOST,
            relay_listener.local_addr()?,
            temp_dir.path(),
        )
        .await?;
        for wire in [
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\nContent-Length: 5\r\n\r\nSMUGG"
            ),
            format!(
                "CONNECT {DEFAULT_AGY_UPSTREAM_HOST}:443 HTTP/1.1\r\nHost: {DEFAULT_AGY_UPSTREAM_HOST}:443\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            ),
        ] {
            let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
            tcp.write_all(wire.as_bytes()).await?;
            let mut resp = Vec::new();
            let _ = tcp.read_to_end(&mut resp).await;
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(
                resp_str.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                "R15-Proxy-M5: live proxy MUST reject invalid CONNECT framing with 400 before 200, got: {resp_str:?}"
            );
        }
        assert!(proxy.shutdown_and_drain(Duration::from_secs(3)).await);

        Ok(())
    }

    #[test]
    fn test_oauth2_token_host_policy_allows_only_oauth2_endpoints() {
        for (method, path) in [
            ("POST", "/token"),
            ("POST", "/o/oauth2/token"),
            ("POST", "/revoke"),
            ("GET", "/tokeninfo?access_token=abc"),
            ("GET", "/v1/certs"),
            ("GET", "/v3/certs"),
        ] {
            let raw = format!(
                "{method} {path} HTTP/1.1\r\nHost: oauth2.googleapis.com\r\nContent-Length: 0\r\n\r\n"
            );
            let parsed = parse_request_head_for_read(raw.as_bytes()).unwrap();
            let head = ProxyRequestHead::new(parsed);
            assert!(
                inspect_oauth2_token_request_head_policy(&head).is_ok(),
                "expected {method} {path} on oauth2.googleapis.com to be allowed"
            );
        }

        // Disallowed path, spoofed Host, oversized body, chunked body, and GET with body MUST fail closed.
        for bad_raw in [
            "POST /v1beta/models/gemini:generateContent HTTP/1.1\r\nHost: oauth2.googleapis.com\r\nContent-Length: 2\r\n\r\n",
            "POST /token HTTP/1.1\r\nHost: generativelanguage.googleapis.com\r\nContent-Length: 2\r\n\r\n",
            "POST /token HTTP/1.1\r\nHost: oauth2.googleapis.com\r\nTransfer-Encoding: chunked\r\n\r\n",
            "POST /token HTTP/1.1\r\nHost: oauth2.googleapis.com\r\nContent-Length: 65536\r\n\r\n",
            "GET /tokeninfo HTTP/1.1\r\nHost: oauth2.googleapis.com\r\nContent-Length: 10\r\n\r\n",
            "GET /token HTTP/1.1\r\nHost: oauth2.googleapis.com\r\n\r\n",
            "POST /token/../v1internal:streamGenerateContent HTTP/1.1\r\nHost: oauth2.googleapis.com\r\nContent-Length: 2\r\n\r\n",
        ] {
            let rejected = match parse_request_head_for_read(bad_raw.as_bytes()) {
                Err(_) => true,
                Ok(parsed) => {
                    let head = ProxyRequestHead::new(parsed);
                    inspect_oauth2_token_request_head_policy(&head).is_err()
                }
            };
            assert!(
                rejected,
                "expected {bad_raw:?} to be rejected by oauth2.googleapis.com policy"
            );
        }
    }
}
