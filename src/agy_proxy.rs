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
    fs::{self, OpenOptions},
    io::{self, Write as _},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context as TaskContext, Poll},
    time::Duration,
};

#[cfg(unix)]
use std::os::unix::fs::{
    DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _,
};

use anyhow::{Context as _, Result, bail};
use chrono::{Datelike as _, Duration as ChronoDuration, Utc};
use rcgen::{
    BasicConstraints, CertificateParams, CertifiedIssuer, DistinguishedName, DnType,
    ExtendedKeyUsagePurpose, IsCa, KeyPair, KeyUsagePurpose, PKCS_ECDSA_P256_SHA256, SanType,
    date_time_ymd, string::Ia5String,
};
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
use tracing::{debug, warn};
use zeroize::{Zeroize as _, Zeroizing};

use crate::http::{HttpResponseStreamTracker, read_http_request};
use crate::sandbox::{PiiGuard, PiiMode};

/// Default Antigravity (`agy`) Cloud Code API upstream hostname intercepted on loopback.
pub const DEFAULT_AGY_UPSTREAM_HOST: &str = "daily-cloudcode-pa.googleapis.com";

/// Common Name (`CN`) embedded in the ephemeral loopback Root CA certificate.
const LOOPBACK_CA_COMMON_NAME: &str = "noldor-local-loopback-ca";

/// Filename written inside `cert_dir` containing system root CAs + the ephemeral loopback CA.
const CA_BUNDLE_FILENAME: &str = "ca-bundle.pem";

/// Maximum permitted HTTP `CONNECT` request header size (16 KiB).
const MAX_CONNECT_HEADER_BYTES: usize = 16 * 1024;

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

/// Maximum idle lifetime for a per-connection pooled direct upstream TLS connection (Case B).
const DIRECT_UPSTREAM_POOL_MAX_IDLE: Duration = Duration::from_secs(30);

/// Per-read timeout for direct upstream non-inference control-plane RPC responses (Case B).
const DIRECT_UPSTREAM_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// Idle timeout waiting for the next HTTP/1.1 request on a Route 1 keep-alive TLS connection.
const ROUTE1_IDLE_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// Per-chunk write timeout when streaming HTTP/1.1 responses back to a Route 1 local client.
const ROUTE1_CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Strict allowlist of Google OAuth/Account auth endpoints permitted for direct port-443 TLS
/// passthrough (subject to TLS `ClientHello` SNI == `CONNECT` host verification).
/// `www.googleapis.com` is required for `agy`'s OAuth eligibility check (`/oauth2/v2/userinfo`).
const ALLOWED_PASSTHROUGH_HOSTS: &[&str] = &[
    "oauth2.googleapis.com",
    "accounts.google.com",
    "www.googleapis.com",
];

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
    target_host: String,
    shutdown_tx: watch::Sender<bool>,
    accept_task: Option<JoinHandle<()>>,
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
        let normalized_target = validate_target_host(target_host)?;
        let _ = ServerName::try_from(normalized_target.clone()).map_err(|_| {
            anyhow::anyhow!("invalid TLS ServerName for target_host '{normalized_target}'")
        })?;
        let pki = generate_ephemeral_pki(&normalized_target)?;
        let (ca_bundle_path, system_ca_pem) = write_ca_bundle(cert_dir, &pki.ca_pem)?;
        let tls_acceptor = build_tls_acceptor(pki.leaf_cert_der, pki.leaf_key_der)?;
        let upstream_tls_connector = build_upstream_tls_connector(&system_ca_pem)?;

        Self::start_with_state(
            normalized_target.clone(),
            ca_bundle_path,
            ProxyState {
                target_host: normalized_target,
                relay_addr,
                tls_acceptor,
                upstream_tls_connector,
                pii_guard,
                pii_errors,
                route1_idle_read_timeout: ROUTE1_IDLE_READ_TIMEOUT,
                route1_client_write_timeout: ROUTE1_CLIENT_WRITE_TIMEOUT,
                conn_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS)),
                reject_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_REJECTS)),
                #[cfg(test)]
                test_direct_upstream_addr: None,
                #[cfg(test)]
                test_passthrough_addr: None,
            },
        )
        .await
    }

    async fn start_with_state(
        normalized_target: String,
        ca_bundle_path: PathBuf,
        state: ProxyState,
    ) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind AGY loopback proxy listener on 127.0.0.1:0")?;
        let proxy_addr = listener
            .local_addr()
            .context("read local address of AGY loopback proxy listener")?;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let state = Arc::new(state);
        let accept_task = tokio::spawn(run_accept_loop(listener, state, shutdown_rx));

        Ok(Self {
            proxy_addr,
            ca_bundle_path,
            target_host: normalized_target,
            shutdown_tx,
            accept_task: Some(accept_task),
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
        let normalized_target = validate_target_host(target_host)?;
        let _ = ServerName::try_from(normalized_target.clone()).map_err(|_| {
            anyhow::anyhow!("invalid TLS ServerName for target_host '{normalized_target}'")
        })?;
        let pki = generate_ephemeral_pki(&normalized_target)?;
        let (ca_bundle_path, system_ca_pem) = write_ca_bundle(cert_dir, &pki.ca_pem)?;
        let tls_acceptor = build_tls_acceptor(pki.leaf_cert_der, pki.leaf_key_der)?;
        let upstream_tls_connector = match upstream_tls_connector {
            Some(c) => c,
            None => build_upstream_tls_connector(&system_ca_pem)?,
        };

        Self::start_with_state(
            normalized_target.clone(),
            ca_bundle_path,
            ProxyState {
                target_host: normalized_target,
                relay_addr,
                tls_acceptor,
                upstream_tls_connector,
                pii_guard,
                pii_errors,
                route1_idle_read_timeout,
                route1_client_write_timeout,
                conn_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS)),
                reject_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_REJECTS)),
                test_direct_upstream_addr,
                test_passthrough_addr,
            },
        )
        .await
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

    fn signal_shutdown(&mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.accept_task.take() {
            handle.abort();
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

    // 2. Ephemeral ECDSA P-256 leaf cert scoped strictly to `DNS:<target_host>` + ServerAuth.
    let leaf_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256)
        .context("generate ephemeral ECDSA P-256 leaf keypair")?;
    let dns_san = Ia5String::try_from(target_host.to_string())
        .with_context(|| format!("encode DNS SAN for target host '{target_host}'"))?;

    let mut leaf_params = CertificateParams::default();
    leaf_params.distinguished_name = DistinguishedName::new();
    leaf_params
        .distinguished_name
        .push(DnType::CommonName, target_host);
    leaf_params.subject_alt_names = vec![SanType::DnsName(dns_san)];
    leaf_params.is_ca = IsCa::ExplicitNoCa;
    leaf_params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    leaf_params.use_authority_key_identifier_extension = true;
    leaf_params.not_before = not_before;
    leaf_params.not_after = leaf_not_after;

    let leaf_cert = leaf_params
        .signed_by(&leaf_key, &ca_issuer)
        .with_context(|| format!("sign ephemeral leaf cert for '{target_host}'"))?;

    // Drop the CA issuer (and its private key) immediately after signing the single leaf cert.
    drop(ca_issuer);

    let leaf_cert_der = CertificateDer::from(leaf_cert.der().as_ref().to_vec());
    let leaf_key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key.serialize_der()));

    Ok(EphemeralCertMaterial {
        ca_pem,
        leaf_cert_der,
        leaf_key_der,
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

fn write_ca_bundle(cert_dir: &Path, ephemeral_ca_pem: &str) -> Result<(PathBuf, String)> {
    ensure_cert_dir(cert_dir)?;
    let ca_bundle_path = cert_dir.join(CA_BUNDLE_FILENAME);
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

    write_private_file(&ca_bundle_path, combined.as_bytes()).with_context(|| {
        format!(
            "write combined CA bundle to {}",
            ca_bundle_path.display()
        )
    })?;

    Ok((ca_bundle_path, system_ca_pem))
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

fn ensure_cert_dir(cert_dir: &Path) -> Result<()> {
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
            return Ok(());
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err)
                .with_context(|| format!("inspect cert_dir {}", cert_dir.display()));
        }
    }

    #[cfg(unix)]
    {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(target)
            .with_context(|| format!("create cert_dir {}", cert_dir.display()))?;
        fs::set_permissions(target, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("chmod 0700 cert_dir {}", cert_dir.display()))?;
    }

    #[cfg(not(unix))]
    {
        fs::create_dir_all(target)
            .with_context(|| format!("create cert_dir {}", cert_dir.display()))?;
    }

    let meta = fs::symlink_metadata(target)
        .with_context(|| format!("re-inspect created cert_dir {}", cert_dir.display()))?;
    verify_cert_dir_metadata(cert_dir, &meta)?;

    Ok(())
}

fn write_private_file(path: &Path, data: &[u8]) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to write private file through symlink {}", path.display()),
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
    #[cfg(unix)]
    {
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }

    let mut file = opts.open(path)?;
    #[cfg(unix)]
    file.set_permissions(fs::Permissions::from_mode(0o600))?;

    file.write_all(data)?;
    file.flush()?;
    Ok(())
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
    upstream_tls_connector: TlsConnector,
    pii_guard: Arc<PiiGuard>,
    pii_errors: Option<Arc<Mutex<Vec<String>>>>,
    route1_idle_read_timeout: Duration,
    route1_client_write_timeout: Duration,
    conn_limit: Arc<Semaphore>,
    reject_limit: Arc<Semaphore>,
    #[cfg(test)]
    test_direct_upstream_addr: Option<SocketAddr>,
    #[cfg(test)]
    test_passthrough_addr: Option<SocketAddr>,
}

fn record_pii_error(state: &ProxyState, message: &str) {
    if let Some(pii_list) = &state.pii_errors
        && let Ok(mut g) = pii_list.lock()
    {
        g.push(message.to_string());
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
                                    tokio::spawn(async move {
                                        let _reject_permit = reject_permit;
                                        let _ = timeout(
                                            ERROR_WRITE_TIMEOUT,
                                            write_error_and_close(
                                                &mut stream,
                                                HttpError::ServiceUnavailable,
                                            ),
                                        )
                                        .await;
                                    });
                                }
                                continue;
                            }
                        };

                        let conn_state = Arc::clone(&state);
                        let conn_shutdown = shutdown_rx.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            if let Err(err) = handle_client(stream, peer_addr, conn_state, conn_shutdown).await {
                                debug!(%peer_addr, error = %err, "AGY loopback proxy connection closed with error");
                            }
                        });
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

    let (header_bytes, leftover) =
        match read_connect_header(&mut client_tcp, &mut shutdown_rx).await {
            Ok(pair) => pair,
            Err(ConnectHeaderReadError::EmptyEof | ConnectHeaderReadError::Shutdown) => {
                return Ok(());
            }
            Err(ConnectHeaderReadError::TooLarge) => {
                write_error_and_close(&mut client_tcp, HttpError::HeaderFieldsTooLarge).await;
                return Ok(());
            }
            Err(ConnectHeaderReadError::Truncated) => {
                write_error_and_close(&mut client_tcp, HttpError::BadRequest).await;
                return Ok(());
            }
            Err(ConnectHeaderReadError::Timeout) => {
                write_error_and_close(&mut client_tcp, HttpError::RequestTimeout).await;
                return Ok(());
            }
            Err(ConnectHeaderReadError::Io(err)) => return Err(err.into()),
        };

    let req = match parse_connect_request(&header_bytes) {
        Ok(req) => req,
        Err(http_err) => {
            write_error_and_close(&mut client_tcp, http_err).await;
            return Ok(());
        }
    };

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
    debug!(%peer_addr, host = %req.host, port = req.port, "rejected disallowed CONNECT target");
    write_error_and_close(&mut client_tcp, HttpError::Forbidden).await;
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
    let _ = timeout(
        ERROR_WRITE_TIMEOUT,
        write_http_response(stream, err.response_bytes()),
    )
    .await;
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

fn classify_target_request_path(target: &str) -> TargetRoute {
    // Strip optional `#fragment` and `?query` components before canonicality checks.
    let without_frag = target.split_once('#').map_or(target, |(p, _)| p);
    let path = without_frag
        .split_once('?')
        .map_or(without_frag, |(p, _)| p);

    // Fail closed to `AttestedRelay` on any non-canonical, traversal, or encoded path.
    if !path.starts_with('/')
        || !path.bytes().all(|b| (0x21..=0x7e).contains(&b))
        || path.contains("//")
        || path.contains('\\')
        || path.contains(';')
        || path.contains('%')
        || path.split('/').any(|seg| seg == "." || seg == "..")
    {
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

fn trim_http_ows(s: &str) -> &str {
    s.trim_matches(|c| c == ' ' || c == '\t')
}

fn extract_request_method_and_target(raw_head: &[u8]) -> Option<(&str, &str)> {
    let head = std::str::from_utf8(raw_head).ok()?;
    let first_line = head.split("\r\n").next()?;
    let mut parts = first_line.split(' ');
    let method = parts.next()?;
    let target = parts.next()?;
    let version = parts.next()?;
    if parts.next().is_some() || method.is_empty() || target.is_empty() || version != "HTTP/1.1" {
        return None;
    }
    Some((method, target))
}

fn request_wants_close(raw_head: &[u8]) -> bool {
    let Ok(head) = std::str::from_utf8(raw_head) else {
        return true;
    };
    for line in head.split("\r\n").skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((name, val)) = line.split_once(':')
            && name.eq_ignore_ascii_case("connection")
            && val
                .split(',')
                .any(|tok| trim_http_ows(tok).eq_ignore_ascii_case("close"))
        {
            return true;
        }
    }
    false
}

fn request_has_upgrade(raw_head: &[u8]) -> bool {
    let Ok(head) = std::str::from_utf8(raw_head) else {
        return false;
    };
    for line in head.split("\r\n").skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((name, _)) = line.split_once(':')
            && name.eq_ignore_ascii_case("upgrade")
        {
            return true;
        }
    }
    false
}

fn request_host_matches_target(raw_head: &[u8], target_host: &str) -> bool {
    let Ok(head) = std::str::from_utf8(raw_head) else {
        return false;
    };
    let mut matched = false;
    let mut host_count = 0usize;
    for line in head.split("\r\n").skip(1) {
        if line.is_empty() {
            break;
        }
        if let Some((name, val)) = line.split_once(':')
            && name.eq_ignore_ascii_case("host")
        {
            host_count += 1;
            let trimmed = trim_http_ows(val);
            let host_only = match trimmed.rsplit_once(':') {
                Some((h, "443")) => h,
                _ => trimmed,
            };
            if host_only.eq_ignore_ascii_case(target_host) {
                matched = true;
            }
        }
    }
    host_count == 1 && matched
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

fn parse_control_plane_request_head(
    raw_head: &[u8],
) -> Result<(Zeroizing<String>, ZeroizingHeaders)> {
    let head_slice = match raw_head.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(pos) => &raw_head[..pos],
        None => raw_head.strip_suffix(b"\r\n").unwrap_or(raw_head),
    };
    let head_str = std::str::from_utf8(head_slice)
        .context("direct control-plane HTTP request head is not valid UTF-8")?;
    let mut lines = head_str.split("\r\n");
    let first_line = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("empty HTTP request header block"))?;
    if first_line.is_empty() || first_line.contains('\r') || first_line.contains('\n') {
        bail!("malformed HTTP request line in direct control-plane request");
    }
    let request_line = Zeroizing::new(first_line.to_string());

    let mut headers = ZeroizingHeaders(Vec::new());
    for line in lines {
        if line.is_empty() {
            break;
        }
        if line.contains('\r') || line.contains('\n') {
            bail!("malformed HTTP header line containing bare CR/LF");
        }
        let Some((name, val)) = line.split_once(':') else {
            bail!("malformed HTTP header line (missing ':')");
        };
        headers
            .push((trim_http_ows(name).to_string(), trim_http_ows(val).to_string()));
    }
    Ok((request_line, headers))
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

/// Rebuilds the HTTP/1.1 request header block for `DirectControlPlane` forwarding from the
/// sanitized `(request_line, headers)` whenever headers, body, `Content-Encoding`, or
/// `Transfer-Encoding` changed.
///
/// - When nothing changed and no `Transfer-Encoding` header was present, preserves `raw_head`.
/// - When `body_or_encoding_changed` or `Transfer-Encoding` was present, strips stale
///   `Transfer-Encoding`, `Content-Length`, and `Content-Encoding` headers, emits exact
///   `Content-Length: <body_len>`, and emits `Content-Encoding` only if `new_encoding` is `Some`.
/// - When only headers changed (tracking headers stripped/anonymized), preserves exact original
///   `Content-Length` / `Content-Encoding` while emitting the sanitized header list.
fn prepare_forwarded_control_plane_head(
    raw_head: &[u8],
    request_line: &str,
    headers: &[(String, String)],
    body_len: usize,
    new_encoding: Option<&str>,
    headers_changed: bool,
    body_or_encoding_changed: bool,
) -> Zeroizing<Vec<u8>> {
    let has_te = headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"));
    if !headers_changed && !body_or_encoding_changed && !has_te {
        return Zeroizing::new(raw_head.to_vec());
    }

    let rewrite_framing = body_or_encoding_changed || has_te;
    let mut rebuilt = Vec::with_capacity(raw_head.len().saturating_add(64));
    rebuilt.extend_from_slice(request_line.as_bytes());
    rebuilt.extend_from_slice(b"\r\n");

    for (name, val) in headers {
        if rewrite_framing
            && (name.eq_ignore_ascii_case("transfer-encoding")
                || name.eq_ignore_ascii_case("content-length")
                || name.eq_ignore_ascii_case("content-encoding"))
        {
            continue;
        }
        rebuilt.extend_from_slice(name.as_bytes());
        rebuilt.extend_from_slice(b": ");
        rebuilt.extend_from_slice(val.as_bytes());
        rebuilt.extend_from_slice(b"\r\n");
    }

    if rewrite_framing {
        rebuilt.extend_from_slice(format!("Content-Length: {body_len}\r\n").as_bytes());
        if let Some(enc) = new_encoding {
            rebuilt.extend_from_slice(format!("Content-Encoding: {enc}\r\n").as_bytes());
        }
    }
    rebuilt.extend_from_slice(b"\r\n");
    Zeroizing::new(rebuilt)
}

/// Prepares the HTTP/1.1 request header block for forwarding alongside the dechunked `body`
/// returned by [`crate::http::read_http_request`].
///
/// - When no `Transfer-Encoding` header is present, returns `raw_head` byte-for-byte unchanged.
/// - When `Transfer-Encoding: chunked` is present, replaces it in place with
///   `Content-Length: <body_len>` so downstream HTTP/1.1 servers (`noldor relay` or direct
///   upstream) receive framing consistent with the dechunked `body` bytes.
fn prepare_forwarded_request_head(raw_head: &[u8], body_len: usize) -> Zeroizing<Vec<u8>> {
    let Some(head_body) = raw_head.strip_suffix(b"\r\n\r\n") else {
        return Zeroizing::new(raw_head.to_vec());
    };
    let Ok(head_str) = std::str::from_utf8(head_body) else {
        return Zeroizing::new(raw_head.to_vec());
    };

    let has_te = head_str.split("\r\n").skip(1).any(|line| {
        line.split_once(':')
            .is_some_and(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"))
    });
    if !has_te {
        return Zeroizing::new(raw_head.to_vec());
    }

    let mut rebuilt = Vec::with_capacity(raw_head.len().saturating_add(32));
    let mut lines = head_str.split("\r\n");
    if let Some(request_line) = lines.next() {
        rebuilt.extend_from_slice(request_line.as_bytes());
        rebuilt.extend_from_slice(b"\r\n");
    }

    let mut emitted_cl = false;
    for line in lines {
        if let Some((name, _)) = line.split_once(':')
            && name.eq_ignore_ascii_case("transfer-encoding")
        {
            if !emitted_cl {
                rebuilt.extend_from_slice(format!("Content-Length: {body_len}\r\n").as_bytes());
                emitted_cl = true;
            }
            continue;
        }
        rebuilt.extend_from_slice(line.as_bytes());
        rebuilt.extend_from_slice(b"\r\n");
    }
    rebuilt.extend_from_slice(b"\r\n");
    Zeroizing::new(rebuilt)
}

struct PooledDirectUpstream {
    stream: tokio_rustls::client::TlsStream<TcpStream>,
    last_used: Instant,
}

#[derive(Debug)]
struct StreamResponseOutcome {
    keep_alive: bool,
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
    let mut direct_conn: Option<PooledDirectUpstream> = None;

    loop {
        let read_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => {
                let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                break;
            }
            res = timeout(state.route1_idle_read_timeout, read_http_request(&mut tls_client)) => {
                match res {
                    Ok(r) => r,
                    Err(_) => {
                        debug!(
                            %peer_addr,
                            limit = ?state.route1_idle_read_timeout,
                            "AGY loopback proxy Route 1 connection closed after idle timeout"
                        );
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        break;
                    }
                }
            }
        };

        let (raw_head, body) = match read_res {
            Ok(Some((raw_head, body))) => (Zeroizing::new(raw_head), Zeroizing::new(body)),
            Ok(None) => break,
            Err(err) => {
                if err
                    .downcast_ref::<io::Error>()
                    .is_some_and(is_benign_disconnect)
                {
                    break;
                }
                warn!(
                    %peer_addr,
                    error = %err,
                    "AGY loopback proxy rejected malformed HTTP/1.1 request on target TLS stream"
                );
                write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
                break;
            }
        };

        let Some((method, target)) = extract_request_method_and_target(&raw_head) else {
            write_tls_error_and_close(&mut tls_client, HttpError::BadRequest).await;
            break;
        };
        let method = method.to_string();
        let client_wants_close = request_wants_close(&raw_head);

        let mut route = classify_target_request_path(target);
        // Fail closed to `AttestedRelay` if the request attempts an HTTP Upgrade or carries a
        // Host header that does not match `state.target_host` (blocks Host-header domain fronting
        // on direct control-plane upstream connections).
        if route == TargetRoute::DirectControlPlane
            && (request_has_upgrade(&raw_head)
                || !request_host_matches_target(&raw_head, &state.target_host))
        {
            route = TargetRoute::AttestedRelay;
        }

        match route {
            TargetRoute::RefuseTelemetry => {
                debug!(%peer_addr, target, "refused AGY telemetry RPC locally with 404");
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
                debug!(
                    %peer_addr,
                    target,
                    "forwarding non-inference AGY control-plane RPC directly to upstream TLS"
                );
                let (forwarded_head, sanitized_body) = if state.pii_guard.mode() == PiiMode::Off {
                    let forwarded_head = prepare_forwarded_request_head(&raw_head, body.len());
                    drop(raw_head);
                    (forwarded_head, body)
                } else {
                    let (request_line, mut headers) = match parse_control_plane_request_head(
                        &raw_head,
                    ) {
                        Ok(parsed) => parsed,
                        Err(err) => {
                            let err_msg = format!(
                                "PII guard refused unparseable direct control-plane request head {target}: {err}"
                            );
                            record_pii_error(&state, &err_msg);
                            warn!(
                                %peer_addr,
                                target,
                                error = %err,
                                "PII guard blocked unparseable direct control-plane request head (fail-closed 403)"
                            );
                            drop(raw_head);
                            drop(body);
                            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                            break;
                        }
                    };

                    let orig_encoding = extract_content_encoding_from_headers(&headers);
                    let sanitized_headers = state.pii_guard.sanitize_request_headers(&mut headers);
                    if state.pii_guard.mode() == PiiMode::Block && !sanitized_headers.is_empty() {
                        let err_msg = format!(
                            "PII guard (Block mode) refused direct control-plane request {target}: identifying tracking headers detected: {sanitized_headers:?}"
                        );
                        record_pii_error(&state, &err_msg);
                        warn!(
                            %peer_addr,
                            target,
                            headers = ?sanitized_headers,
                            "PII guard (Block mode) blocked direct control-plane request headers (fail-closed 403)"
                        );
                        drop(headers);
                        drop(request_line);
                        drop(raw_head);
                        drop(body);
                        write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                        break;
                    }
                    if !sanitized_headers.is_empty() {
                        debug!(
                            %peer_addr,
                            target,
                            headers = ?sanitized_headers,
                            "sanitized tracking headers on direct control-plane request"
                        );
                    }

                    if let Err(err) = state
                        .pii_guard
                        .audit_request_head(&request_line, &headers)
                    {
                        let err_msg = format!(
                            "PII guard refused direct control-plane request head {target}: {err}"
                        );
                        record_pii_error(&state, &err_msg);
                        warn!(
                            %peer_addr,
                            target,
                            error = %err,
                            "PII guard blocked direct control-plane request head (fail-closed 403)"
                        );
                        drop(headers);
                        drop(request_line);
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
                                    target,
                                    scrubbed = ?report.scrubbed_fields,
                                    "scrubbed PII from direct control-plane request body"
                                );
                            }
                            (Zeroizing::new(new_body), new_enc)
                        }
                        Err(err) => {
                            let err_msg = format!(
                                "PII guard refused direct control-plane request body {target}: {err}"
                            );
                            record_pii_error(&state, &err_msg);
                            warn!(
                                %peer_addr,
                                target,
                                error = %err,
                                "PII guard blocked direct control-plane request body (fail-closed 403)"
                            );
                            drop(headers);
                            drop(request_line);
                            drop(raw_head);
                            drop(body);
                            write_tls_error_and_close(&mut tls_client, HttpError::Forbidden).await;
                            break;
                        }
                    };
                    let headers_changed = !sanitized_headers.is_empty();
                    let body_or_encoding_changed = sanitized_body.as_slice() != body.as_slice()
                        || orig_encoding != sanitized_encoding;
                    let forwarded_head = prepare_forwarded_control_plane_head(
                        &raw_head,
                        &request_line,
                        &headers,
                        sanitized_body.len(),
                        sanitized_encoding.as_deref(),
                        headers_changed,
                        body_or_encoding_changed,
                    );
                    drop(headers);
                    drop(request_line);
                    drop(raw_head);
                    drop(body);
                    (forwarded_head, sanitized_body)
                };

                let outcome = forward_via_direct_upstream(
                    &state,
                    &mut direct_conn,
                    &forwarded_head,
                    &sanitized_body,
                    &method,
                    &mut tls_client,
                    shutdown_rx,
                )
                .await;
                drop(forwarded_head);
                drop(sanitized_body);

                match outcome {
                    Ok(Some(res)) => {
                        if client_wants_close || !res.keep_alive {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        break;
                    }
                    Err((err, wrote_any)) => {
                        warn!(
                            %peer_addr,
                            host = %state.target_host,
                            error = %err,
                            "direct control-plane upstream request failed"
                        );
                        if !wrote_any {
                            write_tls_error_and_close(&mut tls_client, HttpError::BadGateway).await;
                        } else {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        }
                        break;
                    }
                }
            }

            TargetRoute::AttestedRelay => {
                let forwarded_head = prepare_forwarded_request_head(&raw_head, body.len());
                drop(raw_head);

                let outcome = forward_via_relay(
                    &state,
                    &mut relay_conn,
                    &forwarded_head,
                    &body,
                    &method,
                    &mut tls_client,
                    shutdown_rx,
                )
                .await;
                drop(forwarded_head);
                drop(body);

                match outcome {
                    Ok(Some(res)) => {
                        if client_wants_close || !res.keep_alive {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                            break;
                        }
                    }
                    Ok(None) => {
                        let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        break;
                    }
                    Err((err, wrote_any)) => {
                        debug!(%peer_addr, error = %err, "attested relay forwarding failed");
                        if !wrote_any {
                            write_tls_error_and_close(&mut tls_client, HttpError::BadGateway).await;
                        } else {
                            let _ = timeout(ERROR_WRITE_TIMEOUT, tls_client.shutdown()).await;
                        }
                        break;
                    }
                }
            }
        }
    }

    if let Some(mut relay) = relay_conn {
        let _ = timeout(ERROR_WRITE_TIMEOUT, relay.shutdown()).await;
    }
    if let Some(mut direct) = direct_conn {
        let _ = timeout(ERROR_WRITE_TIMEOUT, direct.stream.shutdown()).await;
    }
    Ok(())
}

async fn connect_direct_upstream_tls(
    state: &ProxyState,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<Option<tokio_rustls::client::TlsStream<TcpStream>>> {
    let tcp_stream = {
        #[cfg(test)]
        let test_override = state.test_direct_upstream_addr;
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
            match connect_validated_passthrough(&state.target_host, 443, shutdown_rx).await {
                Ok(Some(stream)) => stream,
                Ok(None) => return Ok(None),
                Err(PassthroughError::Forbidden(reason)) => {
                    bail!(
                        "blocked direct upstream connection to '{}': {reason}",
                        state.target_host
                    );
                }
                Err(PassthroughError::BadGateway(err)) => return Err(err),
            }
        }
    };
    let _ = tcp_stream.set_nodelay(true);

    let server_name = ServerName::try_from(state.target_host.clone()).map_err(|_| {
        anyhow::anyhow!(
            "invalid TLS ServerName for direct upstream host '{}'",
            state.target_host
        )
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
                    format!("direct upstream TLS handshake failed for '{}'", state.target_host)
                }),
                Err(_) => bail!(
                    "direct upstream TLS handshake timed out for '{}'",
                    state.target_host
                ),
            }
        }
    }
}

async fn forward_via_direct_upstream<C>(
    state: &ProxyState,
    direct_conn: &mut Option<PooledDirectUpstream>,
    forwarded_head: &[u8],
    body: &[u8],
    method: &str,
    tls_client: &mut C,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, (anyhow::Error, bool)>
where
    C: AsyncWrite + Unpin,
{
    if let Some(pooled) = direct_conn.as_ref()
        && pooled.last_used.elapsed() > DIRECT_UPSTREAM_POOL_MAX_IDLE
    {
        *direct_conn = None;
    }

    for attempt in 0..2 {
        let used_pooled = direct_conn.is_some();
        if direct_conn.is_none() {
            let Some(stream) = connect_direct_upstream_tls(state, shutdown_rx)
                .await
                .map_err(|err| (err, false))?
            else {
                return Ok(None);
            };
            *direct_conn = Some(PooledDirectUpstream {
                stream,
                last_used: Instant::now(),
            });
        }

        let pooled = direct_conn.as_mut().expect("direct_conn initialized");
        match write_request_with_shutdown(
            &mut pooled.stream,
            forwarded_head,
            body,
            DIRECT_UPSTREAM_READ_TIMEOUT,
            shutdown_rx,
        )
        .await
        {
            Ok(false) => {
                *direct_conn = None;
                return Ok(None);
            }
            Err(err) => {
                *direct_conn = None;
                if used_pooled && attempt == 0 {
                    continue;
                }
                return Err((err, false));
            }
            Ok(true) => {}
        }

        match forward_http_response_streaming(
            &mut pooled.stream,
            tls_client,
            method,
            Some(DIRECT_UPSTREAM_READ_TIMEOUT),
            state.route1_client_write_timeout,
            shutdown_rx,
        )
        .await
        {
            Ok(Some(res)) => {
                if res.keep_alive {
                    pooled.last_used = Instant::now();
                } else {
                    *direct_conn = None;
                }
                return Ok(Some(res));
            }
            Ok(None) => {
                *direct_conn = None;
                return Ok(None);
            }
            Err((err, wrote_any)) => {
                *direct_conn = None;
                if used_pooled && !wrote_any && attempt == 0 {
                    continue;
                }
                return Err((err, wrote_any));
            }
        }
    }

    unreachable!("direct upstream retry loop always returns on attempt 0 or 1")
}

async fn forward_via_relay<C>(
    state: &ProxyState,
    relay_conn: &mut Option<TcpStream>,
    forwarded_head: &[u8],
    body: &[u8],
    method: &str,
    tls_client: &mut C,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, (anyhow::Error, bool)>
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
                .map_err(|err| (err, false))?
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
            return Err((err, false));
        }
        Ok(true) => {}
    }

    match forward_http_response_streaming(
        conn,
        tls_client,
        method,
        None,
        state.route1_client_write_timeout,
        shutdown_rx,
    )
    .await {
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
        Err((err, wrote_any)) => {
            *relay_conn = None;
            Err((err, wrote_any))
        }
    }
}

async fn forward_http_response_streaming<U, C>(
    upstream: &mut U,
    client: &mut C,
    request_method: &str,
    read_timeout: Option<Duration>,
    client_write_timeout: Duration,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<Option<StreamResponseOutcome>, (anyhow::Error, bool)>
where
    U: AsyncRead + Unpin,
    C: AsyncWrite + Unpin,
{
    let mut tracker = HttpResponseStreamTracker::for_method(request_method);
    let mut buf = [0u8; 16 * 1024];
    let mut wrote_any = false;

    loop {
        let read_res = match read_timeout {
            Some(limit) => {
                tokio::select! {
                    biased;
                    () = wait_for_shutdown(shutdown_rx) => return Ok(None),
                    res = timeout(limit, upstream.read(&mut buf)) => {
                        match res {
                            Ok(r) => r,
                            Err(_) => {
                                return Err((
                                    anyhow::anyhow!("timed out reading HTTP response from upstream"),
                                    wrote_any,
                                ));
                            }
                        }
                    }
                }
            }
            None => {
                tokio::select! {
                    biased;
                    () = wait_for_shutdown(shutdown_rx) => return Ok(None),
                    res = upstream.read(&mut buf) => res,
                }
            }
        };

        let n = match read_res {
            Ok(n) => n,
            Err(err) => {
                return Err((
                    anyhow::Error::new(err).context("read HTTP response from upstream"),
                    wrote_any,
                ));
            }
        };

        if n == 0 {
            tracker.mark_eof();
            if tracker.is_complete() {
                return Ok(Some(StreamResponseOutcome { keep_alive: false }));
            }
            return Err((
                anyhow::anyhow!("unexpected EOF from upstream before HTTP response completed"),
                wrote_any,
            ));
        }

        if let Err(err) = tracker.feed(&buf[..n]) {
            return Err((
                err.context("invalid HTTP/1.1 response framing from upstream"),
                wrote_any,
            ));
        }

        let write_res = tokio::select! {
            biased;
            () = wait_for_shutdown(shutdown_rx) => return Ok(None),
            res = timeout(client_write_timeout, async {
                client.write_all(&buf[..n]).await?;
                client.flush().await
            }) => {
                match res {
                    Ok(r) => r,
                    Err(_) => {
                        return Err((
                            anyhow::anyhow!("timed out writing HTTP response chunk to local client"),
                            wrote_any,
                        ));
                    }
                }
            }
        };
        if let Err(err) = write_res {
            return Err((
                anyhow::Error::new(err).context("write HTTP response chunk to local client"),
                wrote_any,
            ));
        }
        wrote_any = true;

        if tracker.is_complete() {
            return Ok(Some(StreamResponseOutcome {
                keep_alive: tracker.is_keep_alive(),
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

async fn read_connect_header(
    stream: &mut TcpStream,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::result::Result<(Vec<u8>, Vec<u8>), ConnectHeaderReadError> {
    let deadline = Instant::now() + CONNECT_HEADER_TIMEOUT;
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 1024];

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
            res = timeout(remaining, stream.read(&mut chunk)) => res,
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
            return Ok((buf, leftover));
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

    // Validate optional header lines strictly (no bare CR/LF/NUL, valid token header names).
    for line in lines {
        if line.is_empty()
            || line
                .bytes()
                .any(|b| b == b'\r' || b == b'\n' || b == 0)
        {
            return Err(HttpError::BadRequest);
        }
        let (name, value) = line.split_once(':').ok_or(HttpError::BadRequest)?;
        if name.is_empty() || !name.bytes().all(is_http_token_byte) {
            return Err(HttpError::BadRequest);
        }
        if value
            .bytes()
            .any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return Err(HttpError::BadRequest);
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

fn is_http_token_byte(b: u8) -> bool {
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

fn is_globally_routable_ip(ip: IpAddr) -> bool {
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

    use super::*;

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

        let expected_request = concat!(
            "POST /v1internal:streamGenerateContent HTTP/1.1\r\n",
            "Host: daily-cloudcode-pa.googleapis.com\r\n",
            "Content-Type: application/json\r\n",
            "Content-Length: 17\r\n",
            "Connection: close\r\n",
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
        tls_stream.write_all(expected_request.as_bytes()).await?;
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
            &[
                "oauth2.googleapis.com",
                "accounts.google.com",
                "www.googleapis.com",
            ],
            "passthrough allowlist must stay minimized strictly to Google OAuth/Account hosts"
        );

        for allowed in [
            "oauth2.googleapis.com",
            "OAUTH2.GOOGLEAPIS.COM",
            "accounts.google.com",
            "ACCOUNTS.GOOGLE.COM",
            "www.googleapis.com",
            "WWW.GOOGLEAPIS.COM",
        ] {
            assert!(
                is_allowed_passthrough_host(allowed),
                "expected allowlisted host {allowed} to be allowed"
            );
        }

        for blocked_host in [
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
        // Strictly minimized Google OAuth/Account auth hosts remain allowed.
        for allowed in ["oauth2.googleapis.com", "accounts.google.com"] {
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
            write_ca_bundle(
                &bundle_dir,
                "-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----\n"
            )
            .is_err(),
            "write_ca_bundle must reject symlinked ca-bundle.pem"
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
            let err = ensure_cert_dir(&dir).expect_err("insecure cert_dir mode must be rejected");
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

        // 1. GFE IP-coalescing attack: CONNECT oauth2.googleapis.com:443 with TLS SNI set to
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
                b"CONNECT oauth2.googleapis.com:443 HTTP/1.1\r\nHost: oauth2.googleapis.com:443\r\n\r\n",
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
                "CONNECT oauth2.googleapis.com with spoofed SNI {spoofed_sni} MUST be rejected"
            );
        }

        // Give the accept loop a moment to ensure zero upstream dials happened.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            accepted_conns.load(Ordering::SeqCst),
            0,
            "proxy MUST NOT dial upstream when TLS ClientHello SNI mismatches CONNECT host"
        );

        // 2. Legitimate passthrough: CONNECT oauth2.googleapis.com:443 with matching SNI
        //    (case-insensitive, fragmented across 2 TLS records) MUST dial upstream, forward the
        //    exact buffered ClientHello bytes first, and tunnel bidirectionally.
        let ch_body = build_synthetic_client_hello_body(
            &[(0x0000, build_synthetic_sni_ext(&["OAUTH2.GOOGLEAPIS.COM"]))],
            true,
        );
        let raw_client_hello = wrap_client_hello_in_tls_records(&ch_body, Some(23));

        let mut tcp = TcpStream::connect(proxy.proxy_addr()).await?;
        tcp.write_all(
            b"CONNECT oauth2.googleapis.com:443 HTTP/1.1\r\nHost: oauth2.googleapis.com:443\r\n\r\n",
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
            Some(Duration::from_secs(2)),
            Duration::from_millis(60),
            &mut shutdown_rx,
        )
        .await;
        match res {
            Err((err, _)) => {
                assert!(
                    format!("{err:#}").contains("timed out writing HTTP response chunk"),
                    "unexpected write timeout error: {err:#}"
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
            assert!(errs[0].contains("identifying tracking headers"));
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
}
