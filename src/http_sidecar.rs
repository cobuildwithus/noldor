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

/// Returns `true` iff `buf` begins with the exact `HEAD ` method prefix so early error responses
/// (`431`, `400`) suppress the message body per RFC 9110 §9.3.2 even when the request line fills
/// the 4096-byte buffer before its first `\r\n` (`[R13-Sidecar-L5 / R14-Sidecar-L2]`).
fn request_line_is_head(buf: &[u8]) -> bool {
    buf.starts_with(b"HEAD ")
}

fn authorities_match(
    (host_a, port_a): (&str, Option<&str>),
    (host_b, port_b): (&str, Option<&str>),
) -> bool {
    let eff_port_a = port_a.unwrap_or("80");
    let eff_port_b = port_b.unwrap_or("80");
    if eff_port_a != eff_port_b {
        return false;
    }
    if let (Some(inner_a), Some(inner_b)) = (
        host_a.strip_prefix('[').and_then(|s| s.strip_suffix(']')),
        host_b.strip_prefix('[').and_then(|s| s.strip_suffix(']')),
    ) && let (Ok(ip_a), Ok(ip_b)) = (
        inner_a.parse::<std::net::Ipv6Addr>(),
        inner_b.parse::<std::net::Ipv6Addr>(),
    ) {
        return ip_a == ip_b;
    }
    host_a.eq_ignore_ascii_case(host_b)
}

/// Parses an HTTP/1.x request-target in either origin-form (`/path[?query]`) or absolute-form
/// (`http://host[:port][/path][?query]`) per RFC 9112 §§3.2.1–3.2.2 (`[R15-Sidecar-L6]`).
///
/// Rejects fragments (`#`), non-`http` schemes, empty/invalid authorities, userinfo (`@`),
/// backslashes, and malformed ports; returns `(route_path, optional_uri_authority)`.
fn parse_sidecar_request_target<'a>(
    target: &'a [u8],
) -> Option<(&'a [u8], Option<(&'a str, Option<&'a str>)>)> {
    if target.is_empty()
        || !target.iter().all(|&b| (0x21..=0x7e).contains(&b))
        || target.contains(&b'#')
    {
        return None;
    }
    if target.starts_with(b"/") {
        let route_path = target.split(|&b| b == b'?').next().unwrap_or(target);
        return Some((route_path, None));
    }
    let target_str = std::str::from_utf8(target).ok()?;
    let (scheme, rest) = target_str.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") {
        return None;
    }
    let (authority, route_path): (&str, &'a [u8]) = match rest.find(['/', '?']) {
        Some(pos) if rest.as_bytes()[pos] == b'/' => {
            let path_and_query = &rest[pos..];
            let path = path_and_query
                .split_once('?')
                .map_or(path_and_query, |(p, _)| p);
            (&rest[..pos], path.as_bytes())
        }
        Some(pos) => (&rest[..pos], b"/"),
        None => (rest, b"/"),
    };
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return None;
    }
    let parsed_authority = crate::http::parse_host_port(authority).ok()?;
    Some((route_path, Some(parsed_authority)))
}

/// Strictly parses a CRLF-delimited HTTP/1.x request head before routing (`[R13-Sidecar-L3 / R14-Sidecar-L1 / R15-Sidecar-L6]`):
/// - Rejects bare CR/LF, obs-fold continuations, malformed header lines, invalid header names,
///   and C0/DEL control bytes in field values.
/// - Accepts both origin-form (`/path[?query]`) and HTTP/1.1 absolute-form
///   (`http://host[:port][/path][?query]`) request-targets per RFC 9112 §3.2.2, validating the
///   `http` scheme, authority syntax (rejecting userinfo/fragments/control chars), and authority
///   consistency with any present `Host` header before routing the extracted path.
/// - Requires exactly ONE valid `Host` header for `HTTP/1.1` requests (RFC 9112 §3.2), and
///   rejects duplicate or syntactically invalid `Host` headers for `HTTP/1.0` as well.
/// - Validates `Content-Length` and `Transfer-Encoding` framing per RFC 9112 §§6.1, 6.3 before
///   routing (rejecting non-numeric or conflicting `Content-Length`, `Transfer-Encoding` on
///   HTTP/1.0, simultaneous `Transfer-Encoding` + `Content-Length`, and empty/malformed/unsupported
///   `Transfer-Encoding`).
fn parse_sidecar_request_head<'a>(header: &'a [u8]) -> Option<(&'a [u8], &'a [u8])> {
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
    let (Some(method), Some(raw_target), Some(version), None) = (
        words.next(),
        words.next(),
        words.next(),
        words.next(),
    ) else {
        return None;
    };
    if method.is_empty() || !method.iter().all(|&b| crate::http::is_http_tchar(b)) {
        return None;
    }
    let (route_path, uri_authority) = parse_sidecar_request_target(raw_target)?;
    let is_http_1_1 = match version {
        b"HTTP/1.1" => true,
        b"HTTP/1.0" => false,
        _ => return None,
    };

    let mut host_count = 0usize;
    let mut host_authority: Option<(&str, Option<&str>)> = None;
    let mut content_length: Option<usize> = None;
    let mut te_values: Vec<&str> = Vec::new();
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
            host_authority = Some(crate::http::parse_host_port(host_str).ok()?);
        } else if name.eq_ignore_ascii_case(b"content-length") {
            let cl_str = std::str::from_utf8(trim_ascii_ows(val)).ok()?;
            if cl_str.is_empty() {
                return None;
            }
            for part in cl_str.split(',') {
                let item = std::str::from_utf8(trim_ascii_ows(part.as_bytes())).ok()?;
                if item.is_empty() || !item.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let parsed_cl = item.parse::<usize>().ok()?;
                match content_length {
                    None => content_length = Some(parsed_cl),
                    Some(prev) if prev == parsed_cl => {}
                    Some(_) => return None,
                }
            }
        } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
            let te_str = std::str::from_utf8(trim_ascii_ows(val)).ok()?;
            te_values.push(te_str);
        }
    }

    if is_http_1_1 && host_count != 1 {
        return None;
    }

    if let (Some(uri_auth), Some(hdr_auth)) = (uri_authority, host_authority)
        && !authorities_match(uri_auth, hdr_auth)
    {
        return None;
    }

    if !te_values.is_empty() {
        if !is_http_1_1 || content_length.is_some() {
            return None;
        }
        let mut tokens: Vec<String> = Vec::new();
        for te_val in te_values {
            let mut saw_any = false;
            for part in te_val.split(',') {
                let tok = std::str::from_utf8(trim_ascii_ows(part.as_bytes())).ok()?;
                if tok.is_empty() {
                    continue;
                }
                if !tok.bytes().all(crate::http::is_http_tchar) {
                    return None;
                }
                tokens.push(tok.to_ascii_lowercase());
                saw_any = true;
            }
            if !saw_any {
                return None;
            }
        }
        if tokens.len() != 1 || tokens[0] != "chunked" {
            return None;
        }
    }

    Some((method, route_path))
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

    #[tokio::test]
    async fn test_r14_sidecar_l1_framing_validation_and_l2_oversized_head_line() -> Result<()> {
        let (state, _probe) = state();
        let cache = Readiness::default();

        // [R14-Sidecar-L1] Non-numeric Content-Length, conflicting duplicate Content-Length,
        // Transfer-Encoding + Content-Length, HTTP/1.0 Transfer-Encoding, and unsupported/malformed
        // Transfer-Encoding MUST return 400 Bad Request before routing.
        for bad in [
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: abc\r\n\r\n".as_slice(),
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: \r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: +0\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: -1\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 999999999999999999999999999\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 0\r\nContent-Length: 5\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 0, 5\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 0, \r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n",
            b"GET /healthz HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: gzip\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: chunked, chunked\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: \r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: ,\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: bad token\r\n\r\n",
        ] {
            let reply = request(&state, &cache, bad).await?;
            assert!(
                reply.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                "R14-Sidecar-L1: invalid framing {bad:?} must yield 400, got {reply:?}"
            );
        }

        // Valid framing (single/identical numeric Content-Length, or HTTP/1.1 Transfer-Encoding: chunked)
        // still routes normally.
        for ok in [
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 0\r\n\r\n".as_slice(),
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nContent-Length: 0, 0\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: fixture\r\nTransfer-Encoding: chunked\r\n\r\n",
        ] {
            let reply = request(&state, &cache, ok).await?;
            assert!(
                reply.starts_with("HTTP/1.1 200 OK\r\n"),
                "R14-Sidecar-L1: valid framing {ok:?} must yield 200, got {reply:?}"
            );
        }

        // [R14-Sidecar-L2] An oversized `HEAD /...` request line that fills the entire 4096-byte
        // buffer BEFORE its first `\r\n` MUST still be recognized as HEAD and suppress its 431 body.
        let mut oversized_head_line = b"HEAD /".to_vec();
        oversized_head_line.resize(4096, b'a');
        let head_line_431 = request(&state, &cache, &oversized_head_line).await?;
        let (hl_hdrs, hl_body) = head_line_431.split_once("\r\n\r\n").unwrap();
        assert!(hl_hdrs.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"));
        assert!(
            hl_body.is_empty(),
            "R14-Sidecar-L2: oversized HEAD request line without CRLF must suppress 431 body, got {hl_body:?}"
        );

        // Non-HEAD prefix (e.g., `HEADX /...`) MUST NOT suppress its 431 body.
        let mut oversized_headx_line = b"HEADX /".to_vec();
        oversized_headx_line.resize(4096, b'a');
        let headx_431 = request(&state, &cache, &oversized_headx_line).await?;
        let (hx_hdrs, hx_body) = headx_431.split_once("\r\n\r\n").unwrap();
        assert!(hx_hdrs.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"));
        assert_eq!(hx_body, "{}");

        Ok(())
    }

    #[tokio::test]
    async fn test_r15_sidecar_l6_absolute_form_request_targets() -> Result<()> {
        let (state, _probe) = state();
        let cache = Readiness::default();

        // 1. Valid HTTP/1.1 and HTTP/1.0 absolute-form targets route to their extracted path
        //    (including case-insensitive `HTTP://`, default port `:80` normalization, IPv6
        //    authority normalization, query strings, `HEAD`, and `/pubkey` caching).
        for (req, expected_body, expect_cacheable, expect_head) in [
            (
                b"GET http://127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n"
                    .as_slice(),
                OK,
                false,
                false,
            ),
            (
                b"GET HTTP://LOCALHOST:80/healthz?probe=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
                OK,
                false,
                false,
            ),
            (
                b"GET http://localhost/info HTTP/1.1\r\nHost: localhost:80\r\n\r\n",
                &*state.info_json,
                false,
                false,
            ),
            (
                b"GET http://[::1]:8080/.well-known/westmarch-verifier.json HTTP/1.1\r\nHost: [0:0:0:0:0:0:0:1]:8080\r\n\r\n",
                &*state.info_json,
                false,
                false,
            ),
            (
                b"GET http://127.0.0.1:8080/pubkey HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
                &*state.pubkey_json,
                true,
                false,
            ),
            (
                b"HEAD http://127.0.0.1:8080/pubkey HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
                &*state.pubkey_json,
                true,
                true,
            ),
            (
                b"GET http://127.0.0.1:8080/readyz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
                OK,
                false,
                false,
            ),
            (
                b"GET http://127.0.0.1:8080/healthz HTTP/1.0\r\n\r\n",
                OK,
                false,
                false,
            ),
        ] {
            let reply = request(&state, &cache, req).await?;
            let (hdrs, body) = reply.split_once("\r\n\r\n").unwrap();
            assert!(
                hdrs.starts_with("HTTP/1.1 200 OK\r\n"),
                "R15-Sidecar-L6: valid absolute-form {req:?} must return 200, got: {reply:?}"
            );
            assert_eq!(hdrs.contains("public, max-age=300"), expect_cacheable);
            assert!(hdrs.contains(&format!("Content-Length: {}", expected_body.len())));
            assert_eq!(
                body.as_bytes(),
                if expect_head { &[] } else { expected_body }
            );
        }

        // Valid absolute-form with unknown or empty path returns 404; POST returns 405 + Allow.
        for req in [
            b"GET http://127.0.0.1:8080/absent HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n"
                .as_slice(),
            b"GET http://127.0.0.1:8080 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
            b"GET http://127.0.0.1:8080?x=1 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
        ] {
            let reply = request(&state, &cache, req).await?;
            assert!(
                reply.starts_with("HTTP/1.1 404 Not Found\r\n"),
                "R15-Sidecar-L6: unknown/root absolute-form {req:?} must return 404, got: {reply:?}"
            );
        }
        let post_reply = request(
            &state,
            &cache,
            b"POST http://127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
        )
        .await?;
        assert!(post_reply.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));
        assert!(post_reply.contains("\r\nAllow: GET, HEAD\r\n"));

        // 2. Invalid absolute-form targets (non-http scheme, mismatched Host/port, userinfo,
        //    fragments, missing authority, missing Host on HTTP/1.1, invalid port) MUST return 400.
        for bad in [
            b"GET https://127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n"
                .as_slice(),
            b"GET ftp://127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
            b"GET http://127.0.0.1:8080/healthz HTTP/1.1\r\nHost: evil.example:8080\r\n\r\n",
            b"GET http://127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n",
            b"GET http://user:pass@127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
            b"GET http://127.0.0.1:8080/healthz#frag HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
            b"GET /healthz#frag HTTP/1.1\r\nHost: fixture\r\n\r\n",
            b"GET http:///healthz HTTP/1.1\r\nHost: fixture\r\n\r\n",
            b"GET http://127.0.0.1:8080/healthz HTTP/1.1\r\n\r\n",
            b"GET http://127.0.0.1:99999/healthz HTTP/1.1\r\nHost: 127.0.0.1:99999\r\n\r\n",
            b"GET 127.0.0.1:8080/healthz HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
        ] {
            let reply = request(&state, &cache, bad).await?;
            assert!(
                reply.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                "R15-Sidecar-L6: invalid absolute-form {bad:?} must return 400, got: {reply:?}"
            );
        }

        Ok(())
    }
}
