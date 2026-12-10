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

fn trim_ascii_ows(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b == b' ' || b == b'\t' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b == b' ' || b == b'\t' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// Returns `true` iff `buf` begins with a complete CRLF-terminated `HEAD <target> HTTP/1.{0,1}`
/// request line so error responses (`431`, `400`) suppress the message body per RFC 9110 §9.3.2
/// (`[R13-Sidecar-L5]`).
fn request_line_is_head(buf: &[u8]) -> bool {
    let Some(crlf) = buf.windows(2).position(|w| w == b"\r\n") else {
        return false;
    };
    let line = &buf[..crlf];
    if line.contains(&b'\r') || line.contains(&b'\n') {
        return false;
    }
    let mut words = line.split(|&b| b == b' ');
    matches!(
        (words.next(), words.next(), words.next(), words.next()),
        (Some(b"HEAD"), Some(path), Some(b"HTTP/1.1" | b"HTTP/1.0"), None)
            if !path.is_empty() && path.iter().all(|&b| (0x21..=0x7e).contains(&b))
    )
}

/// Strictly parses a CRLF-delimited HTTP/1.x request head before routing (`[R13-Sidecar-L3]`):
/// - Rejects bare CR/LF, obs-fold continuations, malformed header lines, invalid header names,
///   and C0/DEL control bytes in field values.
/// - Requires exactly ONE valid `Host` header for `HTTP/1.1` requests (RFC 9112 §3.2), and
///   rejects duplicate or syntactically invalid `Host` headers for `HTTP/1.0` as well.
fn parse_sidecar_request_head(header: &[u8]) -> Option<(&[u8], &[u8])> {
    let mut lines: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    while start <= header.len() {
        let line = if let Some(rel) = header[start..].windows(2).position(|w| w == b"\r\n") {
            let l = &header[start..start + rel];
            start += rel + 2;
            l
        } else {
            let l = &header[start..];
            start = header.len() + 1;
            l
        };
        if line.contains(&b'\r') || line.contains(&b'\n') {
            return None;
        }
        lines.push(line);
    }

    let (&req_line, header_lines) = lines.split_first()?;
    if req_line.is_empty() || !req_line.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        return None;
    }
    let mut words = req_line.split(|&b| b == b' ');
    let (Some(method), Some(path), Some(version), None) = (
        words.next(),
        words.next(),
        words.next(),
        words.next(),
    ) else {
        return None;
    };
    if method.is_empty()
        || !method.iter().all(|&b| crate::http::is_http_tchar(b))
        || path.is_empty()
        || !path.iter().all(|&b| (0x21..=0x7e).contains(&b))
    {
        return None;
    }
    let is_http_1_1 = match version {
        b"HTTP/1.1" => true,
        b"HTTP/1.0" => false,
        _ => return None,
    };

    let mut host_count = 0usize;
    for &line in header_lines {
        if line.is_empty() || matches!(line[0], b' ' | b'\t') {
            return None;
        }
        let colon = line.iter().position(|&b| b == b':')?;
        let name = &line[..colon];
        if name.is_empty() || !name.iter().all(|&b| crate::http::is_http_tchar(b)) {
            return None;
        }
        let val = &line[colon + 1..];
        if val
            .iter()
            .any(|&b| b == 0 || (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return None;
        }
        if name.eq_ignore_ascii_case(b"host") {
            host_count += 1;
            if host_count > 1 {
                return None;
            }
            let host_str = std::str::from_utf8(trim_ascii_ows(val)).ok()?;
            crate::http::parse_host_port(host_str).ok()?;
        }
    }

    if is_http_1_1 && host_count != 1 {
        return None;
    }

    Some((method, path))
}

async fn serve_request(
    mut socket: impl AsyncRead + AsyncWrite + Unpin,
    state: &SidecarState,
    readiness: &Readiness,
) -> Result<()> {
    let mut buf = [0; 4096];
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut used = 0;
    let (parsed, is_head) = loop {
        let n = timeout_at(deadline, socket.read(&mut buf[used..])).await??;
        if n == 0 {
            return Ok(());
        }
        let start = used.saturating_sub(3);
        used += n;
        if let Some(end) = buf[start..used].windows(4).position(|b| b == b"\r\n\r\n") {
            let head_end = start + end;
            let header = &buf[..head_end];
            let parsed = parse_sidecar_request_head(header);
            let is_head = parsed.map_or_else(
                || request_line_is_head(&buf[..head_end + 4]),
                |(method, _)| method == b"HEAD",
            );
            break (parsed, is_head);
        }
        if used == buf.len() {
            let is_head = request_line_is_head(&buf[..used]);
            return respond(
                &mut socket,
                "431 Request Header Fields Too Large",
                b"{}",
                is_head,
                false,
            )
            .await;
        }
    };
    let (status, body): (&str, &[u8]) = match parsed {
        None => ("400 Bad Request", b"{}"),
        Some((b"GET" | b"HEAD", b"/pubkey")) => ("200 OK", &state.pubkey_json),
        Some((b"GET" | b"HEAD", b"/info" | b"/.well-known/westmarch-verifier.json")) => {
            ("200 OK", &state.info_json)
        }
        Some((b"GET" | b"HEAD", b"/healthz")) => ("200 OK", OK),
        Some((b"GET" | b"HEAD", b"/readyz")) => {
            if readiness.healthy(state).await {
                ("200 OK", OK)
            } else {
                (
                    "503 Service Unavailable",
                    br#"{"ok":false,"error":"verifier unavailable"}"#,
                )
            }
        }
        Some((b"GET" | b"HEAD", _)) => ("404 Not Found", b"{}"),
        Some(_) => ("405 Method Not Allowed", b"{}"),
    };
    respond(
        &mut socket,
        status,
        body,
        is_head,
        status == "200 OK" && parsed.is_some_and(|(_, path)| path == b"/pubkey"),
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
    // [R13-Sidecar-L4] Emit `Allow: GET, HEAD` on 405 Method Not Allowed (RFC 9110 §15.5.6).
    let allow = if status.starts_with("405 ") {
        "Allow: GET, HEAD\r\n"
    } else {
        ""
    };
    let headers = format!(
        "HTTP/1.1 {status}\r\n{allow}Content-Type: application/json\r\nContent-Length: {}\r\nCache-Control: {cache}\r\nAccess-Control-Allow-Origin: *\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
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
            (
                b"POST /pubkey HTTP/1.1\r\nHost: fixture\r\n\r\n".as_slice(),
                "405",
            ),
            (b"GET /absent HTTP/1.1\r\nHost: fixture\r\n\r\n", "404"),
            (b"malformed\r\n\r\n", "400"),
            (&[b'a'; 4096], "431"),
        ] {
            let reply = request(&state, &cache, wire).await?;
            assert!(
                reply.starts_with(&format!("HTTP/1.1 {status}")),
                "expected {status}, got: {reply:?}"
            );
            if status == "405" {
                assert!(
                    reply.contains("\r\nAllow: GET, HEAD\r\n"),
                    "405 response must include Allow header: {reply:?}"
                );
            }
        }
        assert_eq!(store.calls.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn fleet_readiness_coalesces_storms_caches_failures_and_drains() -> Result<()> {
        let (state, probe) = state();
        let cache = Readiness::default();
        let req = b"GET /readyz HTTP/1.1\r\nHost: fixture\r\n\r\n";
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

    #[tokio::test]
    async fn fleet_sidecar_strict_http11_host_allow_and_head_431() -> Result<()> {
        let (state, _probe) = state();
        let cache = Readiness::default();

        // [R13-Sidecar-L3] Malformed HTTP/1.1 heads (missing Host, duplicate Host, invalid Host,
        // bare CR/LF, obs-fold, invalid header syntax) MUST return 400 Bad Request.
        for bad in [
            b"GET /pubkey HTTP/1.1\r\n\r\n".as_slice(),
            b"GET /pubkey HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost: \r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost: bad host\r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost: bad:99999\r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost: fixture\nX-Bare: 1\r\n\r\n",
            b"GET /pubkey HTTP/1.1\rHost: fixture\r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost: fixture\r\n folded: value\r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost : fixture\r\n\r\n",
            b"GET /pubkey HTTP/1.1\r\nHost: fixture\r\nMissingColon\r\n\r\n",
            b"GET /pubkey HTTP/1.0\r\nHost: a\r\nHost: b\r\n\r\n",
        ] {
            let reply = request(&state, &cache, bad).await?;
            assert!(
                reply.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                "R13-Sidecar-L3: expected 400 for {bad:?}, got {reply:?}"
            );
        }

        // HTTP/1.0 without Host remains accepted; HTTP/1.1 with IPv6/port Host accepted.
        for ok in [
            b"GET /healthz HTTP/1.0\r\n\r\n".as_slice(),
            b"GET /healthz HTTP/1.1\r\nHost: [::1]:8080\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
        ] {
            let reply = request(&state, &cache, ok).await?;
            assert!(
                reply.starts_with("HTTP/1.1 200 OK\r\n"),
                "expected 200 for {ok:?}, got {reply:?}"
            );
        }

        // [R13-Sidecar-L4] 405 Method Not Allowed emits `Allow: GET, HEAD`.
        for method in ["POST", "PUT", "DELETE"] {
            let req = format!("{method} /pubkey HTTP/1.1\r\nHost: fixture\r\n\r\n");
            let reply = request(&state, &cache, req.as_bytes()).await?;
            assert!(reply.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));
            assert!(
                reply.contains("\r\nAllow: GET, HEAD\r\n"),
                "R13-Sidecar-L4: 405 must include Allow: GET, HEAD: {reply:?}"
            );
        }

        // [R13-Sidecar-L5] Oversized HEAD request returns 431 with empty body, while oversized GET
        // returns 431 with JSON body; malformed HEAD (missing Host) also suppresses body.
        let mut oversized_head = b"HEAD /pubkey HTTP/1.1\r\nHost: fixture\r\nX-Pad: ".to_vec();
        oversized_head.resize(4096, b'x');
        let head_431 = request(&state, &cache, &oversized_head).await?;
        let (h_hdrs, h_body) = head_431.split_once("\r\n\r\n").unwrap();
        assert!(h_hdrs.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"));
        assert!(
            h_body.is_empty(),
            "R13-Sidecar-L5: oversized HEAD 431 must suppress response body, got {h_body:?}"
        );

        let mut oversized_get = b"GET /pubkey HTTP/1.1\r\nHost: fixture\r\nX-Pad: ".to_vec();
        oversized_get.resize(4096, b'x');
        let get_431 = request(&state, &cache, &oversized_get).await?;
        let (g_hdrs, g_body) = get_431.split_once("\r\n\r\n").unwrap();
        assert!(g_hdrs.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"));
        assert_eq!(g_body, "{}");

        let head_400 = request(&state, &cache, b"HEAD /pubkey HTTP/1.1\r\n\r\n").await?;
        let (h400_hdrs, h400_body) = head_400.split_once("\r\n\r\n").unwrap();
        assert!(h400_hdrs.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(
            h400_body.is_empty(),
            "HEAD 400 must suppress response body, got {h400_body:?}"
        );

        Ok(())
    }
}
