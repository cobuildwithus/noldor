//! Pure-Rust ephemeral local loopback HTTPS `CONNECT` shim for `noldor run --provider agy`.
//!
//! Antigravity (`agy` / Go `net/http`) routes HTTPS traffic via `HTTPS_PROXY` + `SSL_CERT_FILE`:
//! - For the configured model-inference `target_host:443` (default:
//!   `daily-cloudcode-pa.googleapis.com:443`), this shim terminates **only** the local `127.0.0.1`
//!   TLS hop using an ephemeral in-memory ECDSA P-256 CA + leaf certificate (pinning ALPN to
//!   `http/1.1`) and forwards the plaintext HTTP/1.1 byte stream to `noldor relay`.
//! - For explicitly allowlisted non-model Google auth/OAuth/account endpoints (port 443 only,
//!   such as `oauth2.googleapis.com`, `accounts.google.com`, `www.googleapis.com`,
//!   `openidconnect.googleapis.com`, `play.googleapis.com`, `sts.googleapis.com`,
//!   `iamcredentials.googleapis.com`, `clientservices.googleapis.com`,
//!   `firebaseinstallations.googleapis.com`), this shim resolves DNS, rejects any
//!   non-globally-routable IP (SSRF / DNS-rebinding defense), and transparently tunnels the
//!   untouched raw TLS stream directly upstream.
//! - All non-`CONNECT` methods, oversized headers (> 16 KiB), non-443 ports, IP literals, and
//!   non-allowlisted hosts are strictly rejected.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write as _},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc,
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
    TlsAcceptor,
    rustls::{
        ServerConfig,
        pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer},
    },
};
use tracing::{debug, warn};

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

/// Explicit allowlist of non-inference Google auth/OAuth/account endpoints permitted for
/// direct port-443 TLS passthrough.
const ALLOWED_PASSTHROUGH_HOSTS: &[&str] = &[
    "oauth2.googleapis.com",
    "accounts.google.com",
    "www.googleapis.com",
    "openidconnect.googleapis.com",
    "play.googleapis.com",
    "sts.googleapis.com",
    "iamcredentials.googleapis.com",
    "clientservices.googleapis.com",
    "firebaseinstallations.googleapis.com",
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
/// Terminates only the local `127.0.0.1` TLS hop for `target_host:443` and forwards decrypted
/// HTTP/1.1 traffic to `noldor relay`, while transparently tunneling explicitly allowlisted
/// Google auth/OAuth/account endpoints on port 443 untouched.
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
    /// - Configures `tokio_rustls::TlsAcceptor` with ALPN pinned to `["http/1.1"]`.
    /// - Binds `127.0.0.1:0` and spawns the connection accept loop.
    pub async fn start(
        target_host: &str,
        relay_addr: SocketAddr,
        cert_dir: &Path,
    ) -> Result<Self> {
        let normalized_target = validate_target_host(target_host)?;
        let pki = generate_ephemeral_pki(&normalized_target)?;
        let ca_bundle_path = write_ca_bundle(cert_dir, &pki.ca_pem)?;
        let tls_acceptor = build_tls_acceptor(pki.leaf_cert_der, pki.leaf_key_der)?;

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind AGY loopback proxy listener on 127.0.0.1:0")?;
        let proxy_addr = listener
            .local_addr()
            .context("read local address of AGY loopback proxy listener")?;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let state = Arc::new(ProxyState {
            target_host: normalized_target.clone(),
            relay_addr,
            tls_acceptor,
            conn_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_CONNS)),
            reject_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_REJECTS)),
        });

        let accept_task = tokio::spawn(run_accept_loop(listener, state, shutdown_rx));

        Ok(Self {
            proxy_addr,
            ca_bundle_path,
            target_host: normalized_target,
            shutdown_tx,
            accept_task: Some(accept_task),
        })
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

fn write_ca_bundle(cert_dir: &Path, ephemeral_ca_pem: &str) -> Result<PathBuf> {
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

    Ok(ca_bundle_path)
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

// ============================================================================
// Accept Loop & Per-Connection CONNECT State Machine
// ============================================================================

struct ProxyState {
    target_host: String,
    relay_addr: SocketAddr,
    tls_acceptor: TlsAcceptor,
    conn_limit: Arc<Semaphore>,
    reject_limit: Arc<Semaphore>,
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
    // forward plaintext HTTP/1.1 to `noldor relay`.
    if !req.is_ip_literal && req.port == 443 && req.host.eq_ignore_ascii_case(&state.target_host) {
        write_http_response(&mut client_tcp, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .context("write 200 Connection Established for intercepted target")?;

        let client_stream = PrefixedStream::new(leftover, client_tcp);
        let Some(mut tls_client) =
            accept_tls_with_shutdown(&state.tls_acceptor, client_stream, &mut shutdown_rx).await?
        else {
            return Ok(());
        };

        let Some(mut relay_tcp) =
            connect_addr_with_shutdown(state.relay_addr, UPSTREAM_CONNECT_TIMEOUT, &mut shutdown_rx)
                .await?
        else {
            return Ok(());
        };
        let _ = relay_tcp.set_nodelay(true);

        copy_bidirectional_until_shutdown(
            &mut tls_client,
            &mut relay_tcp,
            &mut shutdown_rx,
            None,
        )
        .await?;
        return Ok(());
    }

    // Route 2: Passthrough ONLY for port 443 + explicitly allowlisted non-inference Google
    // auth/OAuth/account hosts resolving exclusively to globally routable public IP addresses.
    if !req.is_ip_literal && req.port == 443 && is_allowed_passthrough_host(&req.host) {
        let mut upstream_tcp =
            match connect_validated_passthrough(&req.host, req.port, &mut shutdown_rx).await {
                Ok(Some(stream)) => stream,
                Ok(None) => return Ok(()),
                Err(PassthroughError::Forbidden(reason)) => {
                    warn!(%peer_addr, host = %req.host, port = req.port, reason, "blocked passthrough CONNECT");
                    write_error_and_close(&mut client_tcp, HttpError::Forbidden).await;
                    return Ok(());
                }
                Err(PassthroughError::BadGateway(err)) => {
                    debug!(%peer_addr, host = %req.host, port = req.port, error = %err, "passthrough CONNECT upstream failed");
                    write_error_and_close(&mut client_tcp, HttpError::BadGateway).await;
                    return Ok(());
                }
            };
        let _ = upstream_tcp.set_nodelay(true);

        write_http_response(&mut client_tcp, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .context("write 200 Connection Established for passthrough upstream")?;

        let mut client_stream = PrefixedStream::new(leftover, client_tcp);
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

    use tokio_rustls::{
        TlsConnector,
        rustls::{
            ClientConfig, RootCertStore,
            pki_types::{ServerName, pem::PemObject as _},
        },
    };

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

        // Loopback IPv4 & IPv6 literals on port 443, plus non-allowlisted / sibling Google
        // inference endpoints -> 403 Forbidden.
        for bad_target in [
            "127.0.0.1:443",
            "[::1]:443",
            "evil.example.com:443",
            "evilgoogle.com:443",
            "daily-cloudcode-pa.googleapis.com:80",
            "www.googleapis.com:8443",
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
        for allowed in [
            "oauth2.googleapis.com",
            "OAUTH2.GOOGLEAPIS.COM",
            "accounts.google.com",
            "www.googleapis.com",
            "openidconnect.googleapis.com",
            "play.googleapis.com",
            "sts.googleapis.com",
            "iamcredentials.googleapis.com",
            "clientservices.googleapis.com",
            "firebaseinstallations.googleapis.com",
        ] {
            assert!(
                is_allowed_passthrough_host(allowed),
                "expected allowlisted host {allowed} to be allowed"
            );
        }

        for blocked_host in [
            "api.googleapis.com",
            "drive.googleapis.com",
            "storage.googleapis.com",
            "mail.google.com",
            "evilgoogle.com",
            "evil-googleapis.com",
            ".googleapis.com",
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
        // Non-inference Google auth/account hosts remain allowed.
        for allowed in [
            "oauth2.googleapis.com",
            "play.googleapis.com",
            "www.googleapis.com",
            "accounts.google.com",
            "openidconnect.googleapis.com",
            "sts.googleapis.com",
            "iamcredentials.googleapis.com",
            "clientservices.googleapis.com",
            "firebaseinstallations.googleapis.com",
        ] {
            assert!(
                is_allowed_passthrough_host(allowed),
                "expected {allowed} to remain allowed for passthrough"
            );
        }

        // Sibling Google model-inference, regional/rep/mtls/sandbox, and unrelated Google APIs
        // MUST be denied in passthrough so `agy` cannot silently bypass attestation.
        for denied in [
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
}
