//! Bounded, read-only verifier discovery and health endpoints.

use crate::jwt_nullifier::AsyncNullifierStore;
use anyhow::Result;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpListener,
    sync::{Mutex, watch},
    task::JoinSet,
    time::{Instant, timeout, timeout_at},
};

pub struct SidecarState {
    pub pubkey_json: Arc<[u8]>,
    pub info_json: Arc<[u8]>,
    pub shutting_down: Arc<AtomicBool>,
    pub nullifier_store: Arc<dyn AsyncNullifierStore>,
}

const IO_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_TTL: Duration = Duration::from_secs(2);
const OK: &[u8] = br#"{"ok":true}"#;

#[derive(Default)]
struct Readiness(Mutex<Option<(Instant, bool)>>);

impl Readiness {
    async fn healthy(&self, state: &SidecarState) -> bool {
        // Serialize refreshes as well as reads so simultaneous misses issue one probe.
        if state.shutting_down.load(Ordering::SeqCst) {
            return false;
        }
        let mut cached = self.0.lock().await;
        if state.shutting_down.load(Ordering::SeqCst) {
            return false;
        }
        if let Some((at, ok)) = *cached
            && at.elapsed() < PROBE_TTL
        {
            return ok;
        }
        let ok = matches!(
            timeout(PROBE_TTL, state.nullifier_store.health_check()).await,
            Ok(Ok(()))
        );
        *cached = Some((Instant::now(), ok));
        ok && !state.shutting_down.load(Ordering::SeqCst)
    }
}

pub async fn serve_http_sidecar(
    listener: TcpListener,
    state: SidecarState,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let state = Arc::new(state);
    let readiness = Arc::new(Readiness::default());
    let mut connections = JoinSet::new();
    while !*shutdown.borrow() {
        tokio::select! {
            biased;
            changed = shutdown.changed() => if changed.is_err() { break; },
            Some(_) = connections.join_next(), if !connections.is_empty() => {},
            accepted = listener.accept() => {
                let (socket, _) = match accepted {
                    Ok(peer) => peer,
                    Err(error) => {
                        tracing::warn!("HTTP sidecar accept failed: {error}");
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        continue;
                    }
                };
                if connections.len() < 32 {
                    let state = Arc::clone(&state);
                    let readiness = Arc::clone(&readiness);
                    connections.spawn(async move {
                        let _ = serve_request(socket, &state, &readiness).await;
                    });
                }
            }
        }
    }
    Ok(())
}

async fn serve_request(
    mut socket: impl AsyncRead + AsyncWrite + Unpin,
    state: &SidecarState,
    readiness: &Readiness,
) -> Result<()> {
    let mut buf = [0; 4096];
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut used = 0;
    let (method, path) = loop {
        let n = timeout_at(deadline, socket.read(&mut buf[used..])).await??;
        if n == 0 {
            return Ok(());
        }
        let start = used.saturating_sub(3);
        used += n;
        if let Some(end) = buf[start..used].windows(4).position(|b| b == b"\r\n\r\n") {
            let header = &buf[..start + end];
            let line = header.split(|&b| b == b'\r').next().unwrap_or_default();
            let mut words = line.split(|&b| b == b' ');
            match (words.next(), words.next(), words.next(), words.next()) {
                (Some(method), Some(path), Some(b"HTTP/1.1" | b"HTTP/1.0"), None) => {
                    break (method, path);
                }
                _ => break (&b""[..], &b""[..]),
            }
        }
        if used == buf.len() {
            return respond(
                &mut socket,
                "431 Request Header Fields Too Large",
                b"{}",
                false,
                false,
            )
            .await;
        }
    };
    let (status, body): (&str, &[u8]) = match (method, path) {
        (b"", _) => ("400 Bad Request", b"{}"),
        (b"GET" | b"HEAD", b"/pubkey") => ("200 OK", &state.pubkey_json),
        (b"GET" | b"HEAD", b"/info" | b"/.well-known/westmarch-verifier.json") => {
            ("200 OK", &state.info_json)
        }
        (b"GET" | b"HEAD", b"/healthz") => ("200 OK", OK),
        (b"GET" | b"HEAD", b"/readyz") => {
            if readiness.healthy(state).await {
                ("200 OK", OK)
            } else {
                (
                    "503 Service Unavailable",
                    br#"{"ok":false,"error":"verifier unavailable"}"#,
                )
            }
        }
        (b"GET" | b"HEAD", _) => ("404 Not Found", b"{}"),
        _ => ("405 Method Not Allowed", b"{}"),
    };
    respond(
        &mut socket,
        status,
        body,
        method == b"HEAD",
        status == "200 OK" && path == b"/pubkey",
    )
    .await
}

async fn respond(
    socket: &mut (impl AsyncWrite + Unpin),
    status: &str,
    body: &[u8],
    head: bool,
    cacheable: bool,
) -> Result<()> {
    let cache = if cacheable {
        "public, max-age=300"
    } else {
        "no-store"
    };
    let headers = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: {cache}\r\nAccess-Control-Allow-Origin: *\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    timeout(IO_TIMEOUT, async {
        socket.write_all(headers.as_bytes()).await?;
        if !head {
            socket.write_all(body).await?;
        }
        socket.shutdown().await
    })
    .await??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct Probe {
        calls: AtomicUsize,
        fail: AtomicBool,
    }

    #[async_trait::async_trait]
    impl AsyncNullifierStore for Probe {
        async fn contains(&self, _: &str, _: &str) -> Result<bool> {
            unreachable!()
        }
        async fn check_and_record(&self, _: &str, _: &str, _: Option<&str>) -> Result<bool> {
            unreachable!()
        }
        async fn health_check(&self) -> Result<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            anyhow::ensure!(
                !self.fail.load(Ordering::SeqCst),
                "private backend diagnostic"
            );
            Ok(())
        }
    }

    fn state() -> (SidecarState, Arc<Probe>) {
        let store = Arc::new(Probe {
            calls: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
        });
        (
            SidecarState {
                pubkey_json: Arc::from(
                    br#"{"mldsa87_pk_hex":"00","slhdsa_sha2_256f_pk_hex":"01"}"#.as_slice(),
                ),
                info_json: Arc::from(br#"{"protocol_version":5}"#.as_slice()),
                shutting_down: Arc::new(AtomicBool::new(false)),
                nullifier_store: store.clone(),
            },
            store,
        )
    }

    async fn request(state: &SidecarState, cache: &Readiness, bytes: &[u8]) -> Result<String> {
        let (mut client, server) = tokio::io::duplex(8192);
        client.write_all(bytes).await?;
        client.shutdown().await?;
        serve_request(server, state, cache).await?;
        let mut reply = String::new();
        client.read_to_string(&mut reply).await?;
        Ok(reply)
    }

    #[tokio::test]
    async fn fleet_sidecar_routes_headers_body_and_request_cap() -> Result<()> {
        let (state, store) = state();
        let cache = Readiness::default();
        for (path, payload) in [
            ("/pubkey", &*state.pubkey_json),
            ("/info", &*state.info_json),
            ("/.well-known/westmarch-verifier.json", &*state.info_json),
            ("/healthz", OK),
        ] {
            for method in ["GET", "HEAD"] {
                let req = format!("{method} {path} HTTP/1.1\r\nHost: fixture\r\n\r\n");
                let response = request(&state, &cache, req.as_bytes()).await?;
                let (headers, body) = response.split_once("\r\n\r\n").unwrap();
                assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"));
                assert!(headers.contains("X-Content-Type-Options: nosniff"));
                assert!(headers.contains("Access-Control-Allow-Origin: *"));
                assert_eq!(headers.contains("public, max-age=300"), path == "/pubkey");
                assert!(headers.contains(&format!("Content-Length: {}", payload.len())));
                assert_eq!(
                    body.as_bytes(),
                    if method == "HEAD" { &[] } else { payload }
                );
            }
        }
        for (wire, status) in [
            (b"POST /pubkey HTTP/1.1\r\n\r\n".as_slice(), "405"),
            (b"GET /absent HTTP/1.1\r\n\r\n", "404"),
            (b"malformed\r\n\r\n", "400"),
            (&[b'a'; 4096], "431"),
        ] {
            assert!(
                request(&state, &cache, wire)
                    .await?
                    .starts_with(&format!("HTTP/1.1 {status}"))
            );
        }
        assert_eq!(store.calls.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn fleet_readiness_coalesces_storms_caches_failures_and_drains() -> Result<()> {
        let (state, probe) = state();
        let cache = Readiness::default();
        let req = b"GET /readyz HTTP/1.1\r\n\r\n";
        for (fail, expected, calls) in [(false, "200 OK", 1), (true, "503 Service Unavailable", 2)]
        {
            probe.fail.store(fail, Ordering::SeqCst);
            if let Some((at, _)) = cache.0.lock().await.as_mut() {
                *at -= PROBE_TTL;
            }
            let responses =
                futures::future::try_join_all((0..64).map(|_| request(&state, &cache, req)))
                    .await?;
            for response in responses {
                assert!(response.starts_with(&format!("HTTP/1.1 {expected}")));
                assert!(!response.contains("private backend diagnostic"));
            }
            assert_eq!(probe.calls.load(Ordering::SeqCst), calls);
        }
        *cache.0.lock().await = Some((Instant::now(), true));
        state.shutting_down.store(true, Ordering::SeqCst);
        assert!(
            request(&state, &cache, req)
                .await?
                .starts_with("HTTP/1.1 503")
        );
        assert_eq!(probe.calls.load(Ordering::SeqCst), 2);
        Ok(())
    }
}
