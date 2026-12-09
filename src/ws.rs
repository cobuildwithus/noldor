//! RFC 6455 WebSocket upgrade validation/splitting, wire frame codec, and Codex Responses
//! WebSocket turn tracker for `noldor`.
//!
//! Zero extra crate dependencies: includes a pure-Rust RFC 3174 SHA-1 + standard Base64
//! implementation for `Sec-WebSocket-Key` validation and `Sec-WebSocket-Accept` verification.

use std::collections::VecDeque;

use anyhow::{Context, Result, anyhow, bail};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt};
use zeroize::{Zeroize, Zeroizing};

use crate::{
    http::{SplitRequest, check_no_sensitive_query_params, is_secret_request_header},
    types::{Record0Layout, SecretSpan},
};

/// Maximum single WebSocket frame payload length (`32 MiB`).
pub const MAX_WS_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// Maximum reassembled WebSocket message payload length (`32 MiB`).
pub const MAX_WS_MESSAGE_BYTES: usize = 32 * 1024 * 1024;

/// TLS 1.3 inner content type byte for ApplicationData (`0x17`).
const CONTENT_APPLICATION_DATA: u8 = 0x17;

/// Upper bound on HTTP WebSocket upgrade request header block size (`16 KiB`, matching TLS 1.3 `MAX_TLS_PLAINTEXT`).
const MAX_WS_UPGRADE_HEADER_BYTES: usize = 16384;

/// Upper bound on HTTP 101 Switching Protocols response header block size (`64 KiB`).
const MAX_WS_101_HEADER_BYTES: usize = 64 * 1024;

/// Maximum total canonical NDJSON bytes accumulated for one Codex WebSocket turn (`64 MiB`).
const MAX_CODEX_TURN_NDJSON_BYTES: usize = 64 * 1024 * 1024;

/// Maximum preview length (in Unicode scalar values) for Codex WebSocket turn response summaries.
const PREVIEW_MAX_CHARS: usize = 240;

/// RFC 6455 §1.3 globally unique identifier appended to `Sec-WebSocket-Key`.
const WS_ACCEPT_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

// ============================================================================
// 1. RFC 3174 SHA-1, RFC 4648 Standard Base64, and RFC 6455 Sec-WebSocket-Accept
// ============================================================================

/// Pure-Rust RFC 3174 / FIPS 180-4 SHA-1 hash function (used solely for RFC 6455
/// `Sec-WebSocket-Accept` handshake key derivation).
fn sha1_digest(input: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len: u64 = (input.len() as u64).wrapping_mul(8);

    // Build padded message: input || 0x80 || 0x00* || bit_len(u64 BE)
    let rem = (input.len() + 1) % 64;
    let zero_pad = if rem <= 56 { 56 - rem } else { 120 - rem };
    let mut msg = Vec::with_capacity(input.len() + 1 + zero_pad + 8);
    msg.extend_from_slice(input);
    msg.push(0x80);
    msg.resize(msg.len() + zero_pad, 0u8);
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;

        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Encodes `input` using RFC 4648 standard Base64 with `=` padding.
fn base64_encode_standard(input: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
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
    String::from_utf8(out).expect("ASCII Base64 output")
}

fn base64_decode_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Strictly validates an RFC 6455 §4.1 `Sec-WebSocket-Key`:
/// must be an exact 24-character canonical RFC 4648 standard Base64 encoding of 16 bytes.
fn validate_sec_websocket_key(key: &str) -> Result<[u8; 16]> {
    let bytes = key.as_bytes();
    if bytes.len() != 24 {
        bail!(
            "invalid Sec-WebSocket-Key length ({}, expected 24 Base64 chars)",
            bytes.len()
        );
    }
    if bytes[22] != b'=' || bytes[23] != b'=' {
        bail!("invalid Sec-WebSocket-Key padding (expected trailing '==')");
    }
    let mut vals = [0u8; 22];
    for (i, &b) in bytes[..22].iter().enumerate() {
        vals[i] = base64_decode_char(b)
            .ok_or_else(|| anyhow!("invalid Base64 character in Sec-WebSocket-Key at index {i}"))?;
    }
    // Canonical Base64 check: for 16 bytes (128 bits = 21*6 + 2), the low 4 bits of vals[21] must be 0.
    if (vals[21] & 0x0f) != 0 {
        bail!("non-canonical trailing Base64 bits in Sec-WebSocket-Key");
    }

    let mut out = [0u8; 16];
    for block in 0..5 {
        let base_in = block * 4;
        let base_out = block * 3;
        let n = ((vals[base_in] as u32) << 18)
            | ((vals[base_in + 1] as u32) << 12)
            | ((vals[base_in + 2] as u32) << 6)
            | (vals[base_in + 3] as u32);
        out[base_out] = (n >> 16) as u8;
        out[base_out + 1] = (n >> 8) as u8;
        out[base_out + 2] = n as u8;
    }
    out[15] = (vals[20] << 2) | (vals[21] >> 4);
    Ok(out)
}

/// Computes RFC 6455 §1.3 `Sec-WebSocket-Accept` from `sec_websocket_key`:
/// `Base64(SHA-1(key.trim() || "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))`.
pub fn compute_ws_accept_key(sec_websocket_key: &str) -> String {
    let trimmed = sec_websocket_key.trim();
    let mut material = Vec::with_capacity(trimmed.len() + WS_ACCEPT_GUID.len());
    material.extend_from_slice(trimmed.as_bytes());
    material.extend_from_slice(WS_ACCEPT_GUID.as_bytes());
    let digest = sha1_digest(&material);
    base64_encode_standard(&digest)
}

// ============================================================================
// 2. Shared Strict HTTP Header Helpers (matching `src/http.rs` semantics 100%)
// ============================================================================

fn find_sub(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > hay.len() || needle.is_empty() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

/// RFC 9110 §5.6.2 `tchar` token byte predicate for HTTP header field names and tokens.
fn is_http_tchar(b: u8) -> bool {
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

/// Trims ONLY HTTP OWS (SP `0x20` and HTAB `0x09`) from start and end.
fn trim_http_ows(s: &str) -> &str {
    s.trim_matches(|c| c == ' ' || c == '\t')
}

/// Splits `bytes` strictly on `\r\n`, rejecting any bare `\r` or bare `\n`.
fn split_strict_crlf_lines(bytes: &[u8]) -> Result<Vec<(usize, usize)>> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                lines.push((start, i));
                i += 2;
                start = i;
            } else {
                bail!("HTTP header block contains bare CR at offset {i}");
            }
        } else if bytes[i] == b'\n' {
            bail!("HTTP header block contains bare LF at offset {i}");
        } else {
            i += 1;
        }
    }
    lines.push((start, bytes.len()));
    Ok(lines)
}

/// Parses a strict RFC 9110 `Content-Length` value: non-empty ASCII digits ONLY.
fn parse_strict_content_length(val: &str) -> Result<usize> {
    if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid Content-Length (must be strict ASCII digits): {val:?}");
    }
    val.parse::<usize>()
        .with_context(|| format!("Content-Length overflow: {val:?}"))
}

fn validate_request_target(target: &str) -> Result<()> {
    if !target.starts_with('/') || !target.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        bail!("invalid HTTP origin-form request target: {target:?}");
    }
    if target.contains('#') {
        bail!("HTTP origin-form request target must not contain '#': {target:?}");
    }
    let path = target.split_once('?').map_or(target, |(p, _)| p);
    if path.contains("//") {
        bail!("non-canonical HTTP request target path (duplicate '//'): {target:?}");
    }
    if path.contains('\\') {
        bail!("non-canonical HTTP request target path (backslash): {target:?}");
    }
    if path.contains(';') {
        bail!("non-canonical HTTP request target path (path parameter ';'): {target:?}");
    }
    if path.split('/').any(|seg| seg == "." || seg == "..") {
        bail!("non-canonical HTTP request target path (dot segment): {target:?}");
    }
    if path.contains('%') {
        bail!(
            "non-canonical HTTP request target path (percent-encoding in path is forbidden): {target:?}"
        );
    }
    Ok(())
}

fn validate_port_str(p: &str) -> Result<u16> {
    if p.is_empty() || p.len() > 5 || !p.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid port in host: {p:?}");
    }
    if p.len() > 1 && p.starts_with('0') {
        bail!("leading zero in host port: {p:?}");
    }
    let port: u16 = p
        .parse()
        .with_context(|| format!("port out of u16 range: {p:?}"))?;
    if port == 0 {
        bail!("port 0 is not allowed in host");
    }
    Ok(port)
}

/// Strictly validates a `host[:port]` authority (DNS name, IPv4, or bracketed IPv6 literal)
/// and returns `(host_part, optional_port_str)`.
fn parse_host_port(s: &str) -> Result<(&str, Option<&str>)> {
    if s.is_empty() || s.len() > 255 {
        bail!("invalid host length: {s:?}");
    }
    if let Some(rest) = s.strip_prefix('[') {
        let Some(close) = rest.find(']') else {
            bail!("unclosed IPv6 bracket in host: {s:?}");
        };
        let ipv6 = &rest[..close];
        if ipv6.is_empty()
            || !ipv6
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            bail!("invalid IPv6 literal in host: {s:?}");
        }
        let after = &rest[close + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            validate_port_str(p)?;
            Some(p)
        } else {
            bail!("invalid trailing characters after IPv6 host: {s:?}");
        };
        Ok((&s[..=close + 1], port))
    } else {
        let (host, port) = match s.rsplit_once(':') {
            Some((h, p)) => {
                validate_port_str(p)?;
                (h, Some(p))
            }
            None => (s, None),
        };
        if host.is_empty()
            || host.starts_with('.')
            || host.ends_with('.')
            || host.contains("..")
            || !host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
        {
            bail!("invalid host name: {s:?}");
        }
        Ok((host, port))
    }
}

/// Validates a WebSocket `Connection` header value, permitting ONLY `upgrade`, `keep-alive`,
/// and `close` tokens (preventing hop-by-hop smuggling such as `Connection: Upgrade, Host`).
/// Returns `Ok(true)` if the `upgrade` token is present.
fn validate_ws_connection_header(val: &str) -> Result<bool> {
    let mut saw_any = false;
    let mut saw_upgrade = false;
    for tok in val.split(',') {
        let t = trim_http_ows(tok);
        if t.is_empty() {
            continue;
        }
        if t.eq_ignore_ascii_case("upgrade") {
            saw_upgrade = true;
        } else if !t.eq_ignore_ascii_case("keep-alive") && !t.eq_ignore_ascii_case("close") {
            bail!("disallowed Connection header token in WebSocket upgrade: {t:?}");
        }
        saw_any = true;
    }
    if !saw_any {
        bail!("empty Connection header value in WebSocket upgrade");
    }
    Ok(saw_upgrade)
}

/// Validates an RFC 6455 `Upgrade` header value (must contain exclusively `"websocket"` tokens).
fn validate_ws_upgrade_header(val: &str) -> Result<()> {
    let mut saw_ws = false;
    for tok in val.split(',') {
        let t = trim_http_ows(tok);
        if t.is_empty() {
            continue;
        }
        if !t.eq_ignore_ascii_case("websocket") {
            bail!("unsupported Upgrade protocol token (expected 'websocket'): {t:?}");
        }
        saw_ws = true;
    }
    if !saw_ws {
        bail!("empty Upgrade header value (expected 'websocket')");
    }
    Ok(())
}

// ============================================================================
// 3. WebSocket Upgrade Detection, Splitting, Verifier Validation & 101 Verification
// ============================================================================

/// Returns `true` if `raw_head` is an HTTP request header block containing both an `Upgrade`
/// header with token `websocket` and a `Connection` header with token `upgrade` (case-insensitive).
pub fn is_websocket_upgrade_request(raw_head: &[u8]) -> bool {
    let head_body = match find_sub(raw_head, b"\r\n\r\n", 0) {
        Some(pos) => &raw_head[..pos],
        None => raw_head,
    };
    let Ok(lines) = split_strict_crlf_lines(head_body) else {
        return false;
    };
    if lines.len() < 2 {
        return false;
    }

    let mut has_upgrade_ws = false;
    let mut has_conn_upgrade = false;

    for &(line_start, line_end) in &lines[1..] {
        if line_start == line_end {
            return false;
        }
        let line = &head_body[line_start..line_end];
        if line[0] == b' ' || line[0] == b'\t' {
            return false;
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return false;
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
            return false;
        }
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return false;
        };
        let Ok(val) = std::str::from_utf8(&line[colon + 1..]) else {
            return false;
        };

        if name.eq_ignore_ascii_case("upgrade") {
            if val
                .split(',')
                .any(|tok| trim_http_ows(tok).eq_ignore_ascii_case("websocket"))
            {
                has_upgrade_ws = true;
            }
        } else if name.eq_ignore_ascii_case("connection")
            && val
                .split(',')
                .any(|tok| trim_http_ows(tok).eq_ignore_ascii_case("upgrade"))
        {
            has_conn_upgrade = true;
        }
    }

    has_upgrade_ws && has_conn_upgrade
}

/// Strictly validated WebSocket HTTP/1.1 upgrade request head extracted by the Verifier
/// from Record 0's `Record0Layout`.
#[derive(Debug, Clone)]
pub struct ValidatedWsUpgrade {
    pub request_line: String,
    pub target: String,
    pub host: String,
    pub sec_websocket_key: String,
    pub secret_header_names: Vec<String>,
}

struct ParsedWsUpgradeHead {
    request_line: String,
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    host_count: usize,
}

fn parse_strict_ws_upgrade_head(raw_head: &[u8]) -> Result<ParsedWsUpgradeHead> {
    if raw_head.len() > MAX_WS_UPGRADE_HEADER_BYTES {
        bail!("WebSocket upgrade headers exceed {MAX_WS_UPGRADE_HEADER_BYTES} bytes");
    }
    if raw_head.len() < 4 || &raw_head[raw_head.len() - 4..] != b"\r\n\r\n" {
        bail!(
            "WebSocket upgrade headers must terminate with \\r\\n\\r\\n without trailing body bytes"
        );
    }

    let head_body = &raw_head[..raw_head.len() - 4];
    if find_sub(head_body, b"\r\n\r\n", 0).is_some() {
        bail!("WebSocket upgrade headers contain embedded \\r\\n\\r\\n or non-empty body");
    }

    let lines = split_strict_crlf_lines(head_body)?;
    if lines.is_empty() {
        bail!("empty WebSocket upgrade request header block");
    }

    let (rl_start, rl_end) = lines[0];
    if rl_start == rl_end {
        bail!("empty WebSocket upgrade request line");
    }
    let rl_bytes = &head_body[rl_start..rl_end];
    if !rl_bytes.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        bail!("WebSocket upgrade request line contains invalid byte outside 0x20..=0x7E");
    }
    let rl_str = std::str::from_utf8(rl_bytes).expect("ASCII request line");
    let mut rl_parts = rl_str.split(' ');
    let method = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing HTTP method in WebSocket upgrade request line"))?;
    let target = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing HTTP target in WebSocket upgrade request line"))?;
    let version = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing HTTP version in WebSocket upgrade request line"))?;
    if rl_parts.next().is_some() {
        bail!("invalid WebSocket upgrade request line (extra spaces): {rl_str:?}");
    }
    if method != "GET" {
        bail!("WebSocket upgrade request must use GET method (got {method:?})");
    }
    validate_request_target(target)?;
    check_no_sensitive_query_params(target)?;
    if version != "HTTP/1.1" {
        bail!("WebSocket upgrade request must use HTTP/1.1 (got {version:?})");
    }

    let mut headers: Vec<(String, String)> = Vec::with_capacity(lines.len().saturating_sub(1));
    let mut host_count = 0usize;
    let mut auth_count = 0usize;
    let mut saw_content_length = false;

    for &(line_start, line_end) in &lines[1..] {
        if line_start == line_end {
            bail!("empty line inside WebSocket upgrade header block");
        }
        let line = &head_body[line_start..line_end];
        if line[0] == b' ' || line[0] == b'\t' {
            bail!("obs-fold continuation header is forbidden in WebSocket upgrade request");
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("malformed WebSocket upgrade header line (missing ':')");
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
            bail!(
                "invalid WebSocket upgrade header name (must be RFC 9110 tchar, no whitespace): {:?}",
                String::from_utf8_lossy(name_bytes)
            );
        }
        let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");
        let lower = name.to_ascii_lowercase();

        let val_bytes = &line[colon + 1..];
        if !val_bytes
            .iter()
            .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
        {
            bail!(
                "WebSocket upgrade header {name:?} contains invalid byte outside HTAB / 0x20..=0x7E"
            );
        }
        let raw_val = std::str::from_utf8(val_bytes).expect("ASCII header value");
        let val = trim_http_ows(raw_val);

        if matches!(
            lower.as_str(),
            "transfer-encoding" | "expect" | "proxy-connection" | "proxy-authorization" | "te"
        ) {
            bail!("forbidden HTTP header in WebSocket upgrade request: {name:?}");
        }

        if lower == "host" {
            host_count += 1;
            if host_count > 1 {
                bail!("duplicate Host header in WebSocket upgrade request ({host_count})");
            }
        } else if lower == "authorization" {
            auth_count += 1;
            if auth_count > 1 {
                bail!("duplicate Authorization header in WebSocket upgrade request ({auth_count})");
            }
        } else if lower == "content-length" {
            if saw_content_length {
                bail!("duplicate Content-Length header in WebSocket upgrade request");
            }
            let cl = parse_strict_content_length(val)?;
            if cl != 0 {
                bail!(
                    "WebSocket upgrade request must not have a non-empty body (Content-Length: {cl})"
                );
            }
            saw_content_length = true;
        }

        headers.push((name.to_string(), val.to_string()));
    }

    Ok(ParsedWsUpgradeHead {
        request_line: rl_str.to_string(),
        method: method.to_string(),
        target: target.to_string(),
        headers,
        host_count,
    })
}

/// Parses a local WebSocket `GET ... HTTP/1.1` upgrade request and splits all secret header
/// values into a `Record0Layout` while preserving **exact unmodified header order**.
///
/// - Rewrites `Host` in-place to `upstream_host` (or inserts `Host: {upstream_host}\r\n`
///   immediately after the request line if absent).
/// - Preserves `Upgrade: websocket`, `Connection: Upgrade`, `Sec-WebSocket-Key`, and
///   `Sec-WebSocket-Version: 13` verbatim in-place.
/// - Strips `Sec-WebSocket-Extensions` so upstream never negotiates unsupported compression
///   extensions (e.g. `permessage-deflate`, which would set `RSV1`).
/// - Masks ALL `is_secret_request_header` values into `Record0Layout.secret_spans` (keeping
///   `"Bearer "` or `"Basic "` public on `authorization`).
/// - Rejects non-empty bodies, non-zero `Content-Length`, `Transfer-Encoding`, `Expect`,
///   `Proxy-Connection`, `Proxy-Authorization`, and `TE`.
/// - Self-validates the resulting `Record0Layout` via [`validate_ws_upgrade_layout`].
pub fn parse_and_split_ws_upgrade(raw_head: &[u8], upstream_host: &str) -> Result<SplitRequest> {
    parse_host_port(upstream_host)
        .with_context(|| format!("invalid upstream_host: {upstream_host:?}"))?;

    let parsed = parse_strict_ws_upgrade_head(raw_head)?;

    let mut masked = Vec::with_capacity(raw_head.len().saturating_add(64));
    let mut secret_spans: Vec<SecretSpan> = Vec::new();
    let mut secret_bytes = Zeroizing::new(Vec::<u8>::new());
    let mut secret_header_names: Vec<String> = Vec::new();

    masked.extend_from_slice(parsed.request_line.as_bytes());
    masked.extend_from_slice(b"\r\n");

    if parsed.host_count == 0 {
        masked.extend_from_slice(b"Host: ");
        masked.extend_from_slice(upstream_host.as_bytes());
        masked.extend_from_slice(b"\r\n");
    }

    for (name, val) in &parsed.headers {
        let lower = name.to_ascii_lowercase();

        // Strip WebSocket extension offers so upstream sends uncompressed frames (RSV1/2/3 == 0).
        if lower == "sec-websocket-extensions" {
            continue;
        }

        if lower == "host" {
            masked.extend_from_slice(name.as_bytes());
            masked.extend_from_slice(b": ");
            masked.extend_from_slice(upstream_host.as_bytes());
            masked.extend_from_slice(b"\r\n");
            continue;
        }

        if is_secret_request_header(&lower) {
            let vb = val.as_bytes();
            let public_prefix_len = if lower == "authorization" {
                if vb.len() > 7 && vb[..7].eq_ignore_ascii_case(b"Bearer ") {
                    7
                } else if vb.len() > 6 && vb[..6].eq_ignore_ascii_case(b"Basic ") {
                    6
                } else {
                    0
                }
            } else {
                0
            };

            let secret_slice = &vb[public_prefix_len..];
            if secret_slice.iter().any(|&b| !(0x20..=0x7e).contains(&b)) {
                bail!("secret header {name} contains invalid byte outside 0x20..=0x7E");
            }

            masked.extend_from_slice(name.as_bytes());
            masked.extend_from_slice(b": ");
            masked.extend_from_slice(&vb[..public_prefix_len]);

            if !secret_slice.is_empty() {
                let start = masked.len();
                masked.resize(start + secret_slice.len(), 0u8);
                let end = masked.len();
                secret_spans.push(SecretSpan {
                    header_name: lower.clone(),
                    start,
                    end,
                });
                secret_bytes.extend_from_slice(secret_slice);
                secret_header_names.push(lower);
            }

            masked.extend_from_slice(b"\r\n");
            continue;
        }

        masked.extend_from_slice(name.as_bytes());
        masked.extend_from_slice(b": ");
        masked.extend_from_slice(val.as_bytes());
        masked.extend_from_slice(b"\r\n");
    }

    // End of HTTP upgrade header block.
    masked.extend_from_slice(b"\r\n");
    let header_len = masked.len();

    // TLS 1.3 inner content type byte (`0x17` = ApplicationData).
    masked.push(CONTENT_APPLICATION_DATA);

    let record0_layout = Record0Layout {
        header_len,
        secret_spans,
        masked_inner_plaintext: masked,
    };

    validate_ws_upgrade_layout(&record0_layout, upstream_host)?;

    Ok(SplitRequest {
        request_line: parsed.request_line,
        method: parsed.method,
        target: parsed.target,
        host: upstream_host.to_string(),
        record0_layout,
        secret_bytes: std::mem::take(&mut *secret_bytes),
        secret_header_names,
        body: Vec::new(),
        content_encoding: None,
        wire_header_bytes_count: header_len,
    })
}

/// Strictly validates Record 0's public WebSocket upgrade HTTP/1.1 header template on the Verifier side.
///
/// Mirrors `http::verifier_validate_record0_layout` while enforcing RFC 6455 upgrade invariants:
/// - `layout.validate()?`, trailing `\r\n\r\n` + `0x17`, no earlier `\r\n\r\n`, no bare CR/LF/NUL/obs-fold/space-before-colon.
/// - Strictly `GET` + origin-form `/...` (`0x21..=0x7E`, no sensitive query params) + `HTTP/1.1`.
/// - Exact single `Host` matching `expected_host` (case-insensitive hostname, exact port).
/// - Required `Upgrade: websocket` (case-insensitive), `Connection` containing `upgrade`
///   (and only `upgrade`/`keep-alive`/`close` tokens), `Sec-WebSocket-Version: 13`, and single
///   valid `Sec-WebSocket-Key` (exact 24-char canonical Base64 decoding to 16 bytes).
/// - Rejects `Transfer-Encoding`, `Expect`, `Proxy-Connection`, `Proxy-Authorization`, `TE`,
///   and any non-zero `Content-Length`.
/// - Strict secret-span validation: exact match against `is_secret_request_header`, no unmasked
///   non-empty secret headers, no `SecretSpan` overlapping the request line, header names,
///   delimiters, `Upgrade`, `Connection`, `Host`, `Content-Length`, or RFC 6455 framing headers
///   (`Sec-WebSocket-Key`, `Sec-WebSocket-Version`, `Sec-WebSocket-Extensions`, `Sec-WebSocket-Accept`).
///   `Sec-WebSocket-Protocol` IS masked as a `SecretSpan` because it can carry bearer tokens/API keys.
pub fn validate_ws_upgrade_layout(
    layout: &Record0Layout,
    expected_host: &str,
) -> Result<ValidatedWsUpgrade> {
    layout.validate()?;
    let (exp_host, exp_port) = parse_host_port(expected_host)
        .with_context(|| format!("invalid expected_host: {expected_host:?}"))?;

    let head = &layout.masked_inner_plaintext[..layout.header_len];
    if head.len() < 4 || &head[head.len() - 4..] != b"\r\n\r\n" {
        bail!("Record 0 WebSocket upgrade headers must terminate with \\r\\n\\r\\n");
    }
    let head_end_excl = layout.header_len - 4;
    for span in &layout.secret_spans {
        if span.end > head_end_excl {
            bail!(
                "SecretSpan {:?} overlaps terminating \\r\\n\\r\\n (header_len={})",
                span,
                layout.header_len
            );
        }
    }
    for (pos, &b) in head.iter().enumerate() {
        if b == 0 && !layout.is_secret_byte(pos) {
            bail!("Record 0 contains NUL byte outside secret_spans at offset {pos}");
        }
    }

    let head_body = &head[..head_end_excl];
    if find_sub(head_body, b"\r\n\r\n", 0).is_some() {
        bail!("Record 0 WebSocket upgrade headers contain embedded \\r\\n\\r\\n");
    }

    let lines = split_strict_crlf_lines(head_body)?;
    if lines.is_empty() {
        bail!("Record 0 contains no HTTP request line");
    }

    let (rl_start, rl_end) = lines[0];
    if rl_start == rl_end {
        bail!("Record 0 contains empty HTTP request line");
    }
    if layout
        .secret_spans
        .iter()
        .any(|s| s.start < rl_end && s.end > rl_start)
    {
        bail!("SecretSpan may not overlap HTTP request line");
    }
    let rl_bytes = &head[rl_start..rl_end];
    if !rl_bytes.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        bail!("Record 0 HTTP request line contains invalid byte outside 0x20..=0x7E");
    }
    let rl_str = std::str::from_utf8(rl_bytes).expect("ASCII request line");
    let mut rl_parts = rl_str.split(' ');
    let method = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing HTTP method in Record 0 request line"))?;
    let target = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing HTTP target in Record 0 request line"))?;
    let version = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing HTTP version in Record 0 request line"))?;
    if rl_parts.next().is_some() {
        bail!("invalid Record 0 HTTP request line (extra spaces): {rl_str:?}");
    }
    if method != "GET" {
        bail!("Record 0 WebSocket upgrade method must be GET (got {method:?})");
    }
    validate_request_target(target)?;
    check_no_sensitive_query_params(target)?;
    if version != "HTTP/1.1" {
        bail!("invalid Record 0 HTTP version (only HTTP/1.1 is allowed): {version:?}");
    }
    let request_line = rl_str.to_string();
    let target = target.to_string();

    let mut host_count = 0usize;
    let mut validated_host: Option<String> = None;
    let mut auth_count = 0usize;
    let mut upgrade_count = 0usize;
    let mut has_conn_upgrade = false;
    let mut ws_version_count = 0usize;
    let mut ws_key_count = 0usize;
    let mut validated_ws_key: Option<String> = None;
    let mut saw_content_length = false;
    let mut matched_spans = 0usize;
    let mut secret_header_names = Vec::new();

    for &(line_start, line_end) in &lines[1..] {
        if line_start == line_end {
            bail!("unexpected empty line inside Record 0 header block");
        }
        let line = &head[line_start..line_end];
        if line[0] == b' ' || line[0] == b'\t' {
            bail!("obs-fold continuation header is forbidden in Record 0");
        }
        let Some(colon_rel) = line.iter().position(|&b| b == b':') else {
            bail!("malformed header line in Record 0 (missing ':')");
        };
        let colon_abs = line_start + colon_rel;
        if layout
            .secret_spans
            .iter()
            .any(|s| s.start <= colon_abs && s.end > line_start)
        {
            bail!("SecretSpan may not overlap header name or ':'");
        }

        let name_bytes = &head[line_start..colon_abs];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
            bail!(
                "invalid Record 0 header name (must be RFC 9110 tchar, no whitespace): {:?}",
                String::from_utf8_lossy(name_bytes)
            );
        }
        let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");
        let lower = name.to_ascii_lowercase();

        // Validate EVERY non-secret byte across the entire header value region.
        for pos in (colon_abs + 1)..line_end {
            if !layout.is_secret_byte(pos) {
                let b = head[pos];
                if !(b == 0x09 || (0x20..=0x7e).contains(&b)) {
                    bail!(
                        "Record 0 header {name:?} contains invalid non-secret byte {b:#04x} at offset {pos}"
                    );
                }
            }
        }

        let mut val_start = colon_abs + 1;
        while val_start < line_end && (head[val_start] == b' ' || head[val_start] == b'\t') {
            val_start += 1;
        }
        let mut val_end = line_end;
        while val_end > val_start && (head[val_end - 1] == b' ' || head[val_end - 1] == b'\t') {
            val_end -= 1;
        }

        if matches!(
            lower.as_str(),
            "transfer-encoding"
                | "expect"
                | "proxy-connection"
                | "proxy-authorization"
                | "te"
                | "sec-websocket-extensions"
                | "sec-websocket-accept"
        ) {
            bail!("forbidden HTTP header in Record 0 WebSocket upgrade: {name:?}");
        }

        if lower == "authorization" {
            auth_count += 1;
            if auth_count > 1 {
                bail!("duplicate Authorization header in Record 0 WebSocket upgrade");
            }
        }

        let line_spans: Vec<&SecretSpan> = layout
            .secret_spans
            .iter()
            .filter(|s| s.start < line_end && s.end > line_start)
            .collect();

        let is_protected_ws_public_header = matches!(
            lower.as_str(),
            "host"
                | "upgrade"
                | "connection"
                | "content-length"
                | "sec-websocket-key"
                | "sec-websocket-version"
                | "sec-websocket-extensions"
                | "sec-websocket-accept"
        );

        let is_secret = is_secret_request_header(&lower);

        if !line_spans.is_empty() {
            if is_protected_ws_public_header || !is_secret {
                bail!("SecretSpan placed inside non-secret or WebSocket framing header {name:?}");
            }
            for span in &line_spans {
                if span.header_name != lower {
                    bail!(
                        "SecretSpan header_name {:?} does not match header {:?}",
                        span.header_name,
                        lower
                    );
                }
                if span.start < val_start || span.end > val_end {
                    bail!(
                        "SecretSpan {:?} extends outside header value bounds [{val_start}, {val_end})",
                        span
                    );
                }
                matched_spans += 1;
                secret_header_names.push(lower.clone());
            }
            if lower == "authorization" {
                let prefix = &head[val_start..line_spans[0].start];
                let valid_prefix = prefix.is_empty()
                    || prefix.eq_ignore_ascii_case(b"Bearer ")
                    || prefix.eq_ignore_ascii_case(b"Basic ");
                if !valid_prefix {
                    bail!(
                        "Record 0 Authorization SecretSpan has disallowed public prefix: {:?}",
                        String::from_utf8_lossy(prefix)
                    );
                }
                if line_spans.len() != 1 || line_spans[0].end != val_end {
                    bail!(
                        "Record 0 Authorization SecretSpan must cover the full credential after optional Bearer/Basic prefix"
                    );
                }
            } else if line_spans.len() != 1
                || line_spans[0].start != val_start
                || line_spans[0].end != val_end
            {
                bail!("Record 0 secret header {name:?} must be masked by a single full-value SecretSpan");
            }
            continue;
        }

        if is_secret && val_start < val_end {
            bail!("Record 0 contains unmasked non-empty secret header {name:?}");
        }

        let val = std::str::from_utf8(&head[val_start..val_end]).expect("ASCII header value");

        match lower.as_str() {
            "host" => {
                host_count += 1;
                let (vh, vp) = parse_host_port(val)
                    .with_context(|| format!("invalid Record 0 Host header: {val:?}"))?;
                if !vh.eq_ignore_ascii_case(exp_host) || vp != exp_port {
                    bail!(
                        "Record 0 Host header ({val:?}) does not match expected host ({expected_host:?})"
                    );
                }
                validated_host = Some(val.to_string());
            }
            "upgrade" => {
                upgrade_count += 1;
                if upgrade_count > 1 {
                    bail!("duplicate Upgrade header in Record 0 WebSocket upgrade");
                }
                validate_ws_upgrade_header(val)?;
            }
            "connection" => {
                if validate_ws_connection_header(val)? {
                    has_conn_upgrade = true;
                }
            }
            "sec-websocket-version" => {
                ws_version_count += 1;
                if ws_version_count > 1 {
                    bail!("duplicate Sec-WebSocket-Version header in Record 0");
                }
                if val != "13" {
                    bail!("unsupported Sec-WebSocket-Version (expected '13', got {val:?})");
                }
            }
            "sec-websocket-key" => {
                ws_key_count += 1;
                if ws_key_count > 1 {
                    bail!("duplicate Sec-WebSocket-Key header in Record 0");
                }
                validate_sec_websocket_key(val)?;
                validated_ws_key = Some(val.to_string());
            }
            "content-length" => {
                if saw_content_length {
                    bail!("duplicate Content-Length header in Record 0 WebSocket upgrade");
                }
                let cl = parse_strict_content_length(val)?;
                if cl != 0 {
                    bail!("Record 0 WebSocket upgrade forbids non-zero Content-Length ({cl})");
                }
                saw_content_length = true;
            }
            _ => {}
        }
    }

    if matched_spans != layout.secret_spans.len() {
        bail!(
            "Record 0 contains {} unmatched SecretSpan(s) outside validated secret headers",
            layout.secret_spans.len().saturating_sub(matched_spans)
        );
    }
    if host_count != 1 {
        bail!("Record 0 WebSocket upgrade must contain exactly one Host header (found {host_count})");
    }
    if upgrade_count != 1 {
        bail!("Record 0 WebSocket upgrade missing required Upgrade: websocket header");
    }
    if !has_conn_upgrade {
        bail!("Record 0 WebSocket upgrade missing required Connection: Upgrade token");
    }
    if ws_version_count != 1 {
        bail!("Record 0 WebSocket upgrade missing required Sec-WebSocket-Version: 13 header");
    }
    if ws_key_count != 1 {
        bail!("Record 0 WebSocket upgrade missing required Sec-WebSocket-Key header");
    }

    Ok(ValidatedWsUpgrade {
        request_line,
        target,
        host: validated_host.expect("host_count == 1"),
        sec_websocket_key: validated_ws_key.expect("ws_key_count == 1"),
        secret_header_names,
    })
}

/// Verified HTTP/1.1 `101 Switching Protocols` WebSocket handshake response plus any trailing
/// WebSocket frame bytes that arrived in the same TLS record.
#[derive(Debug, Clone)]
pub struct Ws101Response {
    pub status_line: String,
    pub headers: Vec<(String, String)>,
    pub raw_head: Vec<u8>,
    pub leftover: Vec<u8>,
}

/// Parses and cryptographically verifies an upstream HTTP/1.1 `101 Switching Protocols` response
/// against `expected_ws_key`.
///
/// - Returns `Ok(None)` if the `\r\n\r\n` header terminator has not yet been received (enforcing
///   a strict 64 KiB header cap).
/// - Verifies `HTTP/1.1 101 ...`, `Upgrade: websocket`, `Connection` containing `upgrade`,
///   and exact case-sensitive `Sec-WebSocket-Accept == compute_ws_accept_key(expected_ws_key)`.
/// - Returns any bytes following `\r\n\r\n` in `leftover` (e.g. an initial server WS frame).
pub fn parse_and_verify_ws_101(
    raw_bytes: &[u8],
    expected_ws_key: &str,
) -> Result<Option<Ws101Response>> {
    if expected_ws_key.trim().is_empty() {
        bail!("expected_ws_key must not be empty");
    }

    let Some(head_end) = find_sub(raw_bytes, b"\r\n\r\n", 0) else {
        if raw_bytes.len() > MAX_WS_101_HEADER_BYTES {
            bail!(
                "WebSocket 101 response headers exceed {MAX_WS_101_HEADER_BYTES} bytes without terminator"
            );
        }
        return Ok(None);
    };

    let raw_head_len = head_end + 4;
    if raw_head_len > MAX_WS_101_HEADER_BYTES {
        bail!(
            "WebSocket 101 response headers ({raw_head_len} B) exceed limit ({MAX_WS_101_HEADER_BYTES} B)"
        );
    }

    let head = &raw_bytes[..head_end];
    let lines = split_strict_crlf_lines(head)?;
    if lines.is_empty() {
        bail!("empty WebSocket 101 response");
    }

    let (sl_start, sl_end) = lines[0];
    if sl_start == sl_end {
        bail!("empty WebSocket 101 status line");
    }
    let sl_bytes = &head[sl_start..sl_end];
    if !sl_bytes
        .iter()
        .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
    {
        bail!("WebSocket 101 status line contains invalid non-ASCII or control byte");
    }
    let status_line = std::str::from_utf8(sl_bytes)
        .expect("ASCII status line")
        .to_string();

    if !status_line.starts_with("HTTP/1.1 ") {
        bail!("WebSocket 101 response must use HTTP/1.1 (got {status_line:?})");
    }
    if status_line.len() < 12 {
        bail!("truncated WebSocket 101 status line: {status_line:?}");
    }
    let code_str = &status_line[9..12];
    if code_str != "101" {
        bail!("expected HTTP 101 Switching Protocols for WebSocket upgrade (got {status_line:?})");
    }
    let reason_rest = &status_line[12..];
    if !reason_rest.is_empty() && !reason_rest.starts_with(' ') {
        bail!("invalid WebSocket 101 status line after status code: {status_line:?}");
    }

    let mut headers = Vec::with_capacity(lines.len().saturating_sub(1));
    let mut has_upgrade_ws = false;
    let mut has_conn_upgrade = false;
    let mut accept_value: Option<String> = None;

    for &(line_start, line_end) in &lines[1..] {
        if line_start == line_end {
            bail!("empty line inside WebSocket 101 response headers");
        }
        let line = &head[line_start..line_end];
        if line[0] == b' ' || line[0] == b'\t' {
            bail!("obs-fold continuation header is forbidden in WebSocket 101 response");
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("malformed WebSocket 101 header line (missing ':')");
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
            bail!(
                "invalid WebSocket 101 response header name: {:?}",
                String::from_utf8_lossy(name_bytes)
            );
        }
        let name = std::str::from_utf8(name_bytes)
            .expect("ASCII tchar")
            .to_string();
        let lower = name.to_ascii_lowercase();

        let val_bytes = &line[colon + 1..];
        if val_bytes
            .iter()
            .any(|&b| b == 0 || (b < 0x20 && b != 0x09) || b == 0x7f)
        {
            bail!("WebSocket 101 response header {name:?} contains control/NUL byte");
        }
        let val = trim_http_ows(&String::from_utf8_lossy(val_bytes)).to_string();

        match lower.as_str() {
            "upgrade" => {
                validate_ws_upgrade_header(&val)?;
                has_upgrade_ws = true;
            }
            "connection" => {
                if val
                    .split(',')
                    .any(|tok| trim_http_ows(tok).eq_ignore_ascii_case("upgrade"))
                {
                    has_conn_upgrade = true;
                }
            }
            "sec-websocket-accept" => {
                if accept_value.is_some() {
                    bail!("duplicate Sec-WebSocket-Accept header in 101 response");
                }
                accept_value = Some(val.clone());
            }
            "sec-websocket-extensions" => {
                if !val.is_empty() {
                    bail!("unexpected unnegotiated Sec-WebSocket-Extensions in 101 response: {val:?}");
                }
            }
            "transfer-encoding" => {
                bail!("forbidden Transfer-Encoding header in WebSocket 101 response");
            }
            "content-length" => {
                let cl = parse_strict_content_length(&val)?;
                if cl != 0 {
                    bail!("forbidden non-zero Content-Length ({cl}) in WebSocket 101 response");
                }
            }
            _ => {}
        }

        headers.push((name, val));
    }

    if !has_upgrade_ws {
        bail!("WebSocket 101 response missing Upgrade: websocket header");
    }
    if !has_conn_upgrade {
        bail!("WebSocket 101 response missing Connection: upgrade token");
    }

    let expected_accept = compute_ws_accept_key(expected_ws_key);
    let actual_accept = accept_value
        .ok_or_else(|| anyhow!("WebSocket 101 response missing Sec-WebSocket-Accept header"))?;
    if actual_accept != expected_accept {
        bail!(
            "Sec-WebSocket-Accept mismatch: expected {expected_accept:?}, got {actual_accept:?}"
        );
    }

    Ok(Some(Ws101Response {
        status_line,
        headers,
        raw_head: raw_bytes[..raw_head_len].to_vec(),
        leftover: raw_bytes[raw_head_len..].to_vec(),
    }))
}

// ============================================================================
// 4. RFC 6455 Wire Frame Codec (`WsOpcode`, `WsMessage`, Encoder & Stream Decoder)
// ============================================================================

/// RFC 6455 §5.2 WebSocket frame opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsOpcode {
    Continuation = 0,
    Text = 1,
    Binary = 2,
    Close = 8,
    Ping = 9,
    Pong = 10,
}

impl WsOpcode {
    fn from_u8(val: u8) -> Result<Self> {
        match val {
            0 => Ok(Self::Continuation),
            1 => Ok(Self::Text),
            2 => Ok(Self::Binary),
            8 => Ok(Self::Close),
            9 => Ok(Self::Ping),
            10 => Ok(Self::Pong),
            other => bail!("unsupported or reserved WebSocket opcode: {other:#04x}"),
        }
    }

    fn is_control(self) -> bool {
        matches!(self, Self::Close | Self::Ping | Self::Pong)
    }
}

/// Decoded high-level RFC 6455 WebSocket message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close(Option<u16>, String),
}

fn validate_wire_close_code(code: u16) -> Result<()> {
    // RFC 6455 §7.4: codes < 1000, >= 5000, or reserved non-wire codes (1004, 1005, 1006, 1015) are invalid.
    if !(1000..=4999).contains(&code) || matches!(code, 1004 | 1005 | 1006 | 1015) {
        bail!("invalid WebSocket Close status code on wire: {code}");
    }
    Ok(())
}

/// Encodes a single `FIN=1`, `RSV=0` RFC 6455 WebSocket frame.
///
/// - Set `mask_key = Some(rand4)` for Client -> Server frames (RFC 6455 §5.1).
/// - Set `mask_key = None` for Server -> Client frames.
/// - Enforces `payload.len() <= MAX_WS_FRAME_BYTES` and control-frame payload `<= 125` bytes.
pub fn encode_ws_frame(
    opcode: WsOpcode,
    payload: &[u8],
    mask_key: Option<[u8; 4]>,
) -> Result<Vec<u8>> {
    if payload.len() > MAX_WS_FRAME_BYTES {
        bail!(
            "WebSocket frame payload ({} B) exceeds MAX_WS_FRAME_BYTES ({MAX_WS_FRAME_BYTES} B)",
            payload.len()
        );
    }
    if opcode.is_control() && payload.len() > 125 {
        bail!(
            "WebSocket control frame ({opcode:?}) payload ({} B) exceeds 125-byte RFC 6455 limit",
            payload.len()
        );
    }
    if opcode == WsOpcode::Close && payload.len() == 1 {
        bail!("WebSocket Close frame payload cannot be 1 byte (must be 0 or >= 2 bytes)");
    }

    let len = payload.len();
    let extra_len_bytes = if len <= 125 {
        0
    } else if len <= 65535 {
        2
    } else {
        8
    };
    let mask_bytes = if mask_key.is_some() { 4 } else { 0 };

    let mut out = Vec::with_capacity(2 + extra_len_bytes + mask_bytes + len);
    // FIN = 1, RSV1/2/3 = 0, opcode = lower 4 bits.
    out.push(0x80 | (opcode as u8));

    let mask_bit = if mask_key.is_some() { 0x80 } else { 0x00 };
    if len <= 125 {
        out.push(mask_bit | (len as u8));
    } else if len <= 65535 {
        out.push(mask_bit | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(mask_bit | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }

    if let Some(key) = mask_key {
        out.extend_from_slice(&key);
        let start = out.len();
        out.extend_from_slice(payload);
        apply_ws_mask(&mut out[start..], key);
    } else {
        out.extend_from_slice(payload);
    }

    Ok(out)
}

/// Encodes a [`WsMessage`] into a single `FIN=1` RFC 6455 wire frame.
///
/// Samples a fresh 4-byte CSPRNG masking key when `client_to_server == true`.
pub fn encode_ws_message(msg: &WsMessage, client_to_server: bool) -> Result<Vec<u8>> {
    let mask_key = if client_to_server {
        let mut key = [0u8; 4];
        SystemRandom::new()
            .fill(&mut key)
            .map_err(|_| anyhow!("CSPRNG failed generating WebSocket masking key"))?;
        Some(key)
    } else {
        None
    };

    match msg {
        WsMessage::Text(s) => encode_ws_frame(WsOpcode::Text, s.as_bytes(), mask_key),
        WsMessage::Binary(b) => encode_ws_frame(WsOpcode::Binary, b, mask_key),
        WsMessage::Ping(b) => encode_ws_frame(WsOpcode::Ping, b, mask_key),
        WsMessage::Pong(b) => encode_ws_frame(WsOpcode::Pong, b, mask_key),
        WsMessage::Close(code_opt, reason) => match code_opt {
            Some(code) => {
                validate_wire_close_code(*code)?;
                let mut payload = Vec::with_capacity(2 + reason.len());
                payload.extend_from_slice(&code.to_be_bytes());
                payload.extend_from_slice(reason.as_bytes());
                encode_ws_frame(WsOpcode::Close, &payload, mask_key)
            }
            None => {
                if !reason.is_empty() {
                    bail!("WebSocket Close frame cannot include a reason without a status code");
                }
                encode_ws_frame(WsOpcode::Close, &[], mask_key)
            }
        },
    }
}

#[inline]
fn apply_ws_mask(buf: &mut [u8], key: [u8; 4]) {
    let mut chunks = buf.chunks_exact_mut(4);
    for chunk in &mut chunks {
        chunk[0] ^= key[0];
        chunk[1] ^= key[1];
        chunk[2] ^= key[2];
        chunk[3] ^= key[3];
    }
    for (i, b) in chunks.into_remainder().iter_mut().enumerate() {
        *b ^= key[i];
    }
}

/// Incremental RFC 6455 WebSocket byte-stream decoder supporting arbitrary TCP/TLS splits,
/// multi-frame fragmentation reassembly, and control-frame interleaving.
#[derive(Debug, Clone)]
pub struct WsStreamDecoder {
    expect_masked: bool,
    buf: Vec<u8>,
    cursor: usize,
    frag_opcode: Option<WsOpcode>,
    frag_buf: Vec<u8>,
    pending: VecDeque<WsMessage>,
    poisoned: bool,
}

impl Drop for WsStreamDecoder {
    fn drop(&mut self) {
        self.buf.zeroize();
        self.frag_buf.zeroize();
        for msg in &mut self.pending {
            match msg {
                WsMessage::Text(s) => s.zeroize(),
                WsMessage::Binary(b) | WsMessage::Ping(b) | WsMessage::Pong(b) => b.zeroize(),
                WsMessage::Close(_, reason) => reason.zeroize(),
            }
        }
        self.pending.clear();
    }
}

impl WsStreamDecoder {
    /// Creates a new incremental decoder.
    ///
    /// - `expect_masked = true` when reading Client -> Server frames (e.g. from local Codex CLI).
    /// - `expect_masked = false` when reading Server -> Client frames (e.g. from `chatgpt.com`).
    pub fn new(expect_masked: bool) -> Self {
        Self {
            expect_masked,
            buf: Vec::new(),
            cursor: 0,
            frag_opcode: None,
            frag_buf: Vec::new(),
            pending: VecDeque::new(),
            poisoned: false,
        }
    }

    /// Feeds raw wire bytes and returns all complete WebSocket messages decoded so far.
    ///
    /// Enforces RFC 6455 invariants strictly:
    /// - `RSV1 == RSV2 == RSV3 == 0`
    /// - `MASK == self.expect_masked`
    /// - Control frames must have `FIN == 1` and payload `<= 125` bytes
    /// - Minimal payload length encoding & `payload_len <= MAX_WS_FRAME_BYTES`
    /// - Reassembled fragmented message length `<= MAX_WS_MESSAGE_BYTES`
    /// - Valid UTF-8 on `Text` messages and `Close` reason strings
    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<WsMessage>> {
        if self.poisoned {
            bail!("WsStreamDecoder is poisoned after a prior protocol error");
        }
        if !bytes.is_empty() {
            self.compact_if_needed();
            self.buf.extend_from_slice(bytes);
        }

        let mut out = Vec::new();
        while let Some(msg) = self.pending.pop_front() {
            out.push(msg);
        }

        match self.decode_available(&mut out) {
            Ok(()) => {
                if self.cursor == self.buf.len() {
                    self.buf.zeroize();
                    self.cursor = 0;
                }
                Ok(out)
            }
            Err(err) => {
                self.poisoned = true;
                Err(err)
            }
        }
    }

    /// Returns `true` if unconsumed partial frame bytes or an in-progress fragmented message
    /// remain buffered in the decoder.
    pub fn has_buffered_incomplete(&self) -> bool {
        self.cursor < self.buf.len() || self.frag_opcode.is_some() || !self.pending.is_empty()
    }

    /// Reads from an async byte stream until one complete [`WsMessage`] is decoded,
    /// returning `Ok(None)` on clean EOF at a message boundary.
    pub async fn read_next_message<R: AsyncRead + Unpin>(
        &mut self,
        r: &mut R,
    ) -> Result<Option<WsMessage>> {
        if self.poisoned {
            bail!("WsStreamDecoder is poisoned after a prior protocol error");
        }
        if let Some(msg) = self.pending.pop_front() {
            return Ok(Some(msg));
        }

        // First drain any complete message already present in `self.buf`.
        let already = self.feed(&[])?;
        if !already.is_empty() {
            let mut iter = already.into_iter();
            let first = iter.next().expect("non-empty vec");
            self.pending.extend(iter);
            return Ok(Some(first));
        }

        let mut chunk = [0u8; 16 * 1024];
        loop {
            let n = r.read(&mut chunk).await?;
            if n == 0 {
                if self.cursor < self.buf.len() || self.frag_opcode.is_some() {
                    self.poisoned = true;
                    bail!("unexpected EOF inside incomplete WebSocket frame or fragmented message");
                }
                return Ok(None);
            }
            let msgs = self.feed(&chunk[..n])?;
            if !msgs.is_empty() {
                let mut iter = msgs.into_iter();
                let first = iter.next().expect("non-empty vec");
                self.pending.extend(iter);
                return Ok(Some(first));
            }
        }
    }

    fn compact_if_needed(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if self.cursor >= self.buf.len() {
            self.buf.zeroize();
            self.cursor = 0;
        } else if self.cursor >= 64 * 1024 && self.cursor.saturating_mul(2) >= self.buf.len() {
            let remaining = self.buf.len() - self.cursor;
            self.buf[..self.cursor].zeroize();
            self.buf.copy_within(self.cursor.., 0);
            self.buf[remaining..].zeroize();
            self.buf.truncate(remaining);
            self.cursor = 0;
        }
    }

    fn decode_available(&mut self, out: &mut Vec<WsMessage>) -> Result<()> {
        loop {
            let avail = &self.buf[self.cursor..];
            if avail.len() < 2 {
                return Ok(());
            }

            let b0 = avail[0];
            let b1 = avail[1];

            let fin = (b0 & 0x80) != 0;
            let rsv = b0 & 0x70;
            if rsv != 0 {
                bail!("non-zero WebSocket RSV bits ({rsv:#04x}): extensions are not negotiated");
            }

            let opcode = WsOpcode::from_u8(b0 & 0x0f)?;
            let masked = (b1 & 0x80) != 0;
            if masked != self.expect_masked {
                bail!(
                    "WebSocket frame MASK bit violation: expected masked={}, got masked={}",
                    self.expect_masked,
                    masked
                );
            }

            let len7 = b1 & 0x7f;
            if opcode.is_control() {
                if !fin {
                    bail!("WebSocket control frame ({opcode:?}) MUST NOT be fragmented (FIN=0)");
                }
                if len7 > 125 {
                    bail!(
                        "WebSocket control frame ({opcode:?}) payload length indicator {len7} exceeds 125-byte limit"
                    );
                }
            }

            let (payload_len, mut header_len) = match len7 {
                0..=125 => (len7 as usize, 2usize),
                126 => {
                    if avail.len() < 4 {
                        return Ok(());
                    }
                    let ext = u16::from_be_bytes([avail[2], avail[3]]) as usize;
                    if ext < 126 {
                        bail!("non-minimal 16-bit WebSocket payload length ({ext})");
                    }
                    (ext, 4usize)
                }
                127 => {
                    if avail.len() < 10 {
                        return Ok(());
                    }
                    let ext_u64 = u64::from_be_bytes([
                        avail[2], avail[3], avail[4], avail[5], avail[6], avail[7], avail[8],
                        avail[9],
                    ]);
                    if (ext_u64 >> 63) != 0 {
                        bail!("invalid 64-bit WebSocket payload length with MSB set");
                    }
                    if ext_u64 < 65536 {
                        bail!("non-minimal 64-bit WebSocket payload length ({ext_u64})");
                    }
                    if ext_u64 > MAX_WS_FRAME_BYTES as u64 {
                        bail!(
                            "WebSocket frame payload ({ext_u64} B) exceeds MAX_WS_FRAME_BYTES ({MAX_WS_FRAME_BYTES} B)"
                        );
                    }
                    (ext_u64 as usize, 10usize)
                }
                _ => unreachable!("7-bit masked length"),
            };

            if payload_len > MAX_WS_FRAME_BYTES {
                bail!(
                    "WebSocket frame payload ({payload_len} B) exceeds MAX_WS_FRAME_BYTES ({MAX_WS_FRAME_BYTES} B)"
                );
            }

            // Validate fragmentation transitions and total message size cap BEFORE waiting for full payload.
            match opcode {
                WsOpcode::Continuation => {
                    if self.frag_opcode.is_none() {
                        bail!("unexpected WebSocket Continuation frame without an active fragmented message");
                    }
                    let next_total = self
                        .frag_buf
                        .len()
                        .checked_add(payload_len)
                        .ok_or_else(|| anyhow!("fragmented WebSocket message length overflow"))?;
                    if next_total > MAX_WS_MESSAGE_BYTES {
                        bail!(
                            "fragmented WebSocket message ({next_total} B) exceeds MAX_WS_MESSAGE_BYTES ({MAX_WS_MESSAGE_BYTES} B)"
                        );
                    }
                }
                WsOpcode::Text | WsOpcode::Binary => {
                    if self.frag_opcode.is_some() {
                        bail!(
                            "unexpected new WebSocket data frame ({opcode:?}) while fragmented message is in progress"
                        );
                    }
                    if payload_len > MAX_WS_MESSAGE_BYTES {
                        bail!(
                            "WebSocket message ({payload_len} B) exceeds MAX_WS_MESSAGE_BYTES ({MAX_WS_MESSAGE_BYTES} B)"
                        );
                    }
                }
                WsOpcode::Close | WsOpcode::Ping | WsOpcode::Pong => {}
            }

            let mask_key = if masked {
                if avail.len() < header_len + 4 {
                    return Ok(());
                }
                let key = [
                    avail[header_len],
                    avail[header_len + 1],
                    avail[header_len + 2],
                    avail[header_len + 3],
                ];
                header_len += 4;
                Some(key)
            } else {
                None
            };

            let total_frame_len = header_len
                .checked_add(payload_len)
                .ok_or_else(|| anyhow!("WebSocket frame total length overflow"))?;
            if avail.len() < total_frame_len {
                return Ok(());
            }

            let mut payload = avail[header_len..total_frame_len].to_vec();
            if let Some(key) = mask_key {
                apply_ws_mask(&mut payload, key);
            }
            self.cursor += total_frame_len;

            match opcode {
                WsOpcode::Ping => out.push(WsMessage::Ping(payload)),
                WsOpcode::Pong => out.push(WsMessage::Pong(payload)),
                WsOpcode::Close => {
                    if payload.is_empty() {
                        out.push(WsMessage::Close(None, String::new()));
                    } else if payload.len() == 1 {
                        bail!("invalid 1-byte WebSocket Close frame payload");
                    } else {
                        let code = u16::from_be_bytes([payload[0], payload[1]]);
                        validate_wire_close_code(code)?;
                        let reason = String::from_utf8(payload[2..].to_vec())
                            .context("invalid UTF-8 in WebSocket Close frame reason")?;
                        out.push(WsMessage::Close(Some(code), reason));
                    }
                }
                WsOpcode::Text => {
                    if fin {
                        let text = String::from_utf8(payload)
                            .context("invalid UTF-8 in WebSocket Text frame")?;
                        out.push(WsMessage::Text(text));
                    } else {
                        self.frag_opcode = Some(WsOpcode::Text);
                        self.frag_buf = payload;
                    }
                }
                WsOpcode::Binary => {
                    if fin {
                        out.push(WsMessage::Binary(payload));
                    } else {
                        self.frag_opcode = Some(WsOpcode::Binary);
                        self.frag_buf = payload;
                    }
                }
                WsOpcode::Continuation => {
                    self.frag_buf.extend_from_slice(&payload);
                    if fin {
                        let frag_op = self.frag_opcode.take().expect("checked frag_opcode");
                        let full = std::mem::take(&mut self.frag_buf);
                        match frag_op {
                            WsOpcode::Text => {
                                let text = String::from_utf8(full)
                                    .context("invalid UTF-8 in fragmented WebSocket Text message")?;
                                out.push(WsMessage::Text(text));
                            }
                            WsOpcode::Binary => out.push(WsMessage::Binary(full)),
                            _ => unreachable!("frag_opcode is only Text or Binary"),
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. Codex Responses WebSocket Turn Tracker
// ============================================================================

/// Returns `true` if `json_text` is a client Codex WebSocket turn-initiating JSON event
/// (`"type"` is `"response.create"` or `"response.append"`).
pub fn is_codex_ws_turn_request(json_text: &str) -> bool {
    let Ok(val) = crate::policy::parse_json_str_no_duplicate_keys(json_text) else {
        return false;
    };
    matches!(
        val.get("type").and_then(Value::as_str),
        Some("response.create" | "response.append")
    )
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn extract_response_output_text(ev: &Value) -> Option<String> {
    let resp = ev.get("response").unwrap_or(ev);
    if let Some(s) = resp.get("output_text").and_then(Value::as_str)
        && !s.is_empty()
    {
        return Some(s.to_string());
    }
    let output = resp.get("output").and_then(Value::as_array)?;
    let mut text = String::new();
    for item in output {
        if let Some(parts) = item.get("content").and_then(Value::as_array) {
            for part in parts {
                if let Some(s) = part.get("text").and_then(Value::as_str) {
                    text.push_str(s);
                }
            }
        } else if let Some(s) = item.get("text").and_then(Value::as_str) {
            text.push_str(s);
        }
    }
    if text.is_empty() { None } else { Some(text) }
}

/// Tracks ONE client `response.create` / `response.append` turn on a Codex Responses WebSocket
/// connection, accumulating server JSON events into canonical NDJSON for attestation receipts.
#[derive(Debug, Clone, Default)]
pub struct CodexWsTurnTracker {
    ndjson: Vec<u8>,
    model: Option<String>,
    response_id: Option<String>,
    delta_text: String,
    done_text: String,
    final_output_text: Option<String>,
    error_message: Option<String>,
    terminal_event: Option<String>,
}

impl Drop for CodexWsTurnTracker {
    fn drop(&mut self) {
        self.ndjson.zeroize();
        self.delta_text.zeroize();
        self.done_text.zeroize();
        if let Some(ref mut s) = self.final_output_text {
            s.zeroize();
        }
        if let Some(ref mut s) = self.error_message {
            s.zeroize();
        }
        if let Some(ref mut s) = self.response_id {
            s.zeroize();
        }
        if let Some(ref mut s) = self.model {
            s.zeroize();
        }
        if let Some(ref mut s) = self.terminal_event {
            s.zeroize();
        }
    }
}

impl CodexWsTurnTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds one server WebSocket `Text` frame (JSON event) for the current turn.
    ///
    /// Returns `Ok(true)` once the turn reaches a terminal event (`"response.completed"`,
    /// `"response.failed"`, `"response.incomplete"`, or `"error"`).
    pub fn feed_server_text(&mut self, json_text: &str) -> Result<bool> {
        if self.terminal_event.is_some() {
            bail!("CodexWsTurnTracker already reached terminal event");
        }

        let val: Value = crate::policy::parse_json_str_no_duplicate_keys(json_text)
            .context("invalid JSON in Codex WebSocket server text frame")?;

        let trimmed = json_text.trim();
        let line_owned: String;
        let line_bytes: &[u8] = if trimmed.contains('\n') || trimmed.contains('\r') {
            line_owned =
                serde_json::to_string(&val).context("serialize compact NDJSON event")?;
            line_owned.as_bytes()
        } else {
            trimmed.as_bytes()
        };

        let next_len = self
            .ndjson
            .len()
            .checked_add(line_bytes.len())
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| anyhow!("Codex WebSocket turn NDJSON length overflow"))?;
        if next_len > MAX_CODEX_TURN_NDJSON_BYTES {
            bail!(
                "Codex WebSocket turn NDJSON ({next_len} B) exceeds limit ({MAX_CODEX_TURN_NDJSON_BYTES} B)"
            );
        }
        self.ndjson.extend_from_slice(line_bytes);
        self.ndjson.push(b'\n');

        let ev_type = val.get("type").and_then(Value::as_str).unwrap_or("");

        // Extract `response.model` (or top-level `model`) from `response.created` / `response.completed` / etc.
        if let Some(m) = val
            .pointer("/response/model")
            .or_else(|| val.get("model"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.model = Some(m.to_string());
        }

        // Extract `response.id` from `response.created` / `response.completed` / `response.incomplete` / `response.failed`.
        if let Some(rid) = val
            .pointer("/response/id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.response_id = Some(rid.to_string());
        }

        match ev_type {
            "response.output_text.delta" => {
                if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                    self.delta_text.push_str(delta);
                }
            }
            "response.output_text.done" => {
                if let Some(text) = val.get("text").and_then(Value::as_str) {
                    self.done_text.push_str(text);
                }
            }
            "response.completed" => {
                if let Some(out) = extract_response_output_text(&val) {
                    self.final_output_text = Some(out);
                }
                self.terminal_event = Some("response.completed".to_string());
            }
            "response.incomplete" => {
                if let Some(out) = extract_response_output_text(&val) {
                    self.final_output_text = Some(out);
                }
                self.terminal_event = Some("response.incomplete".to_string());
            }
            "response.failed" => {
                if let Some(msg) = val
                    .pointer("/response/error/message")
                    .or_else(|| val.pointer("/error/message"))
                    .or_else(|| val.get("message"))
                    .and_then(Value::as_str)
                {
                    self.error_message = Some(msg.to_string());
                }
                self.terminal_event = Some("response.failed".to_string());
            }
            "error" => {
                if let Some(msg) = val
                    .pointer("/error/message")
                    .or_else(|| val.get("message"))
                    .and_then(Value::as_str)
                {
                    self.error_message = Some(msg.to_string());
                }
                self.terminal_event = Some("error".to_string());
            }
            _ => {}
        }

        Ok(self.terminal_event.is_some())
    }

    pub fn is_complete(&self) -> bool {
        self.terminal_event.is_some()
    }

    pub fn response_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub fn response_id(&self) -> Option<&str> {
        self.response_id.as_deref()
    }

    pub fn response_text_preview(&self) -> String {
        if !self.delta_text.is_empty() {
            return truncate_chars(&self.delta_text, PREVIEW_MAX_CHARS);
        }
        if let Some(ref out) = self.final_output_text
            && !out.is_empty()
        {
            return truncate_chars(out, PREVIEW_MAX_CHARS);
        }
        if !self.done_text.is_empty() {
            return truncate_chars(&self.done_text, PREVIEW_MAX_CHARS);
        }
        if let Some(ref err) = self.error_message {
            return truncate_chars(&format!("[error] {err}"), PREVIEW_MAX_CHARS);
        }
        String::new()
    }

    pub fn canonical_response_bytes(&self) -> Vec<u8> {
        self.ndjson.clone()
    }

    pub fn terminal_event_type(&self) -> Option<&str> {
        self.terminal_event.as_deref()
    }

    pub fn status_code_equivalent(&self) -> u16 {
        match self.terminal_event.as_deref() {
            Some("response.completed") => 200,
            Some("response.incomplete") => 206,
            Some("response.failed") | Some("error") => 500,
            _ => 0,
        }
    }
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_codex_ws_upgrade_request() -> Vec<u8> {
        concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: 127.0.0.1:41234\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "OpenAI-Beta: responses_websockets=2026-02-06\r\n",
            "Authorization: Bearer eyJhbGciOiJSUzI1NiJ9.secretpayload.sig12345\r\n",
            "chatgpt-account-id: acct_01JCODEXSECRET999\r\n",
            "User-Agent: codex-cli/0.105.0\r\n",
            "\r\n",
        )
        .as_bytes()
        .to_vec()
    }

    #[test]
    fn test_sha1_and_rfc6455_accept_key() {
        // FIPS 180-4 SHA-1 known-answer tests (including 56-byte two-block boundary).
        assert_eq!(
            hex::encode(sha1_digest(b"")),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        assert_eq!(
            hex::encode(sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            hex::encode(sha1_digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );

        // RFC 6455 §1.3 official test vector.
        assert_eq!(
            compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
        // Trims surrounding whitespace cleanly.
        assert_eq!(
            compute_ws_accept_key("  dGhlIHNhbXBsZSBub25jZQ==  "),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn test_is_websocket_upgrade_request() {
        let req = sample_codex_ws_upgrade_request();
        assert!(is_websocket_upgrade_request(&req));

        // Case-insensitive + multi-token Connection header.
        let mixed = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "host: chatgpt.com\r\n",
            "connection: keep-alive, UPGRADE\r\n",
            "upgrade: WebSocket\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(is_websocket_upgrade_request(mixed));

        // Regular HTTP POST is not a WebSocket upgrade.
        let normal_post = concat!(
            "POST /v1/responses HTTP/1.1\r\n",
            "Host: api.openai.com\r\n",
            "Connection: keep-alive\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(!is_websocket_upgrade_request(normal_post));

        // Missing Connection: upgrade -> false.
        let missing_conn = concat!(
            "GET /ws HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Upgrade: websocket\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(!is_websocket_upgrade_request(missing_conn));
    }

    #[test]
    fn test_parse_split_and_validate_codex_ws_upgrade() {
        let raw = sample_codex_ws_upgrade_request();
        let split = parse_and_split_ws_upgrade(&raw, "chatgpt.com").expect("valid WS upgrade");

        assert_eq!(split.method, "GET");
        assert_eq!(split.target, "/backend-api/codex/responses");
        assert_eq!(split.host, "chatgpt.com");
        assert!(split.body.is_empty());
        assert_eq!(
            split.secret_header_names,
            vec!["authorization".to_string(), "chatgpt-account-id".to_string()]
        );

        // Verify Authorization keeps "Bearer " public and masks only the JWT; account id fully masked.
        let template_str =
            String::from_utf8_lossy(&split.record0_layout.masked_inner_plaintext[..split.record0_layout.header_len]);
        assert!(template_str.contains("Host: chatgpt.com\r\n"));
        assert!(template_str.contains("Authorization: Bearer "));
        assert!(!template_str.contains("eyJhbGciOiJSUzI1NiJ9"));
        assert!(!template_str.contains("acct_01JCODEXSECRET999"));

        // Verify exact header order preserved.
        let idx_host = template_str.find("Host: chatgpt.com").unwrap();
        let idx_conn = template_str.find("Connection: Upgrade").unwrap();
        let idx_upg = template_str.find("Upgrade: websocket").unwrap();
        let idx_ver = template_str.find("Sec-WebSocket-Version: 13").unwrap();
        let idx_key = template_str.find("Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==").unwrap();
        let idx_beta = template_str.find("OpenAI-Beta: responses_websockets=2026-02-06").unwrap();
        let idx_auth = template_str.find("Authorization: Bearer ").unwrap();
        let idx_acct = template_str.find("chatgpt-account-id: ").unwrap();
        let idx_ua = template_str.find("User-Agent: codex-cli/0.105.0").unwrap();
        assert!(
            idx_host < idx_conn
                && idx_conn < idx_upg
                && idx_upg < idx_ver
                && idx_ver < idx_key
                && idx_key < idx_beta
                && idx_beta < idx_auth
                && idx_auth < idx_acct
                && idx_acct < idx_ua
        );

        // Secret slices reconstruct exact secret values.
        let slices = split.secret_slices();
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0], b"eyJhbGciOiJSUzI1NiJ9.secretpayload.sig12345");
        assert_eq!(slices[1], b"acct_01JCODEXSECRET999");

        // Verifier-side layout validation succeeds and extracts metadata.
        let validated =
            validate_ws_upgrade_layout(&split.record0_layout, "chatgpt.com").expect("verifier ok");
        assert_eq!(validated.request_line, "GET /backend-api/codex/responses HTTP/1.1");
        assert_eq!(validated.target, "/backend-api/codex/responses");
        assert_eq!(validated.host, "chatgpt.com");
        assert_eq!(validated.sec_websocket_key, "dGhlIHNhbXBsZSBub25jZQ==");
        assert_eq!(
            validated.secret_header_names,
            vec!["authorization".to_string(), "chatgpt-account-id".to_string()]
        );

        // Wrong expected_host must be rejected.
        assert!(validate_ws_upgrade_layout(&split.record0_layout, "evil.example.com").is_err());
    }

    #[test]
    fn test_ws_upgrade_rejections() {
        // Missing Sec-WebSocket-Key.
        let missing_key = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(missing_key, "chatgpt.com").is_err());

        // Invalid Sec-WebSocket-Key (wrong length / non-canonical trailing bits).
        let bad_key = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAB==\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(bad_key, "chatgpt.com").is_err());

        // Non-GET method (POST).
        let post_req = concat!(
            "POST /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(post_req, "chatgpt.com").is_err());

        // Transfer-Encoding rejected.
        let with_te = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(with_te, "chatgpt.com").is_err());

        // obs-fold continuation rejected.
        let with_obs_fold = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "User-Agent: codex\r\n",
            " continued\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(with_obs_fold, "chatgpt.com").is_err());

        // Non-zero Content-Length rejected.
        let with_cl10 = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Content-Length: 10\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(with_cl10, "chatgpt.com").is_err());

        // Trailing non-empty body bytes rejected.
        let mut with_body = sample_codex_ws_upgrade_request();
        with_body.extend_from_slice(b"{\"sneaky\":1}");
        assert!(parse_and_split_ws_upgrade(&with_body, "chatgpt.com").is_err());

        // Expect header rejected.
        let with_expect = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Expect: 100-continue\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_split_ws_upgrade(with_expect, "chatgpt.com").is_err());

        // SecretSpan placed over Sec-WebSocket-Key must be rejected by Verifier.
        let raw_no_secrets = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "\r\n",
        )
        .as_bytes();
        let mut forged = parse_and_split_ws_upgrade(raw_no_secrets, "chatgpt.com")
            .unwrap()
            .record0_layout
            .clone();
        let key_pos = find_sub(&forged.masked_inner_plaintext, b"dGhlIHNhbXBsZSBub25jZQ==", 0)
            .expect("key present");
        for b in &mut forged.masked_inner_plaintext[key_pos..key_pos + 24] {
            *b = 0;
        }
        forged.secret_spans.push(SecretSpan {
            header_name: "sec-websocket-key".into(),
            start: key_pos,
            end: key_pos + 24,
        });
        assert!(validate_ws_upgrade_layout(&forged, "chatgpt.com").is_err());
    }

    #[test]
    fn test_parse_and_verify_ws_101() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let head = concat!(
            "HTTP/1.1 101 Switching Protocols\r\n",
            "Upgrade: websocket\r\n",
            "Connection: Upgrade\r\n",
            "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n",
            "Server: cloudflare\r\n",
            "\r\n",
        )
        .as_bytes();

        // Incomplete response returns Ok(None).
        assert!(parse_and_verify_ws_101(&head[..head.len() - 2], key).unwrap().is_none());

        // Complete 101 + leftover WS server frame.
        let initial_frame =
            encode_ws_frame(WsOpcode::Text, br#"{"type":"codex.rate_limits"}"#, None).unwrap();
        let mut combined = head.to_vec();
        combined.extend_from_slice(&initial_frame);

        let parsed = parse_and_verify_ws_101(&combined, key)
            .expect("valid 101")
            .expect("complete 101");
        assert_eq!(parsed.status_line, "HTTP/1.1 101 Switching Protocols");
        assert_eq!(parsed.raw_head, head);
        assert_eq!(parsed.leftover, initial_frame);

        // Wrong Sec-WebSocket-Accept rejected.
        let wrong_accept = concat!(
            "HTTP/1.1 101 Switching Protocols\r\n",
            "Upgrade: websocket\r\n",
            "Connection: Upgrade\r\n",
            "Sec-WebSocket-Accept: AAAAAAAAAAAAAAAAAAAAAAAAAAA=\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_verify_ws_101(wrong_accept, key).is_err());

        // HTTP 200 rejected.
        let status_200 = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Upgrade: websocket\r\n",
            "Connection: Upgrade\r\n",
            "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(parse_and_verify_ws_101(status_200, key).is_err());
    }

    #[test]
    fn test_ws_stream_decoder_roundtrip_and_edge_cases() {
        // 1. Masked client -> server + 1-byte-at-a-time split.
        let client_msgs = vec![
            WsMessage::Text("{\"type\":\"response.create\",\"model\":\"gpt-5.3-codex\"}".into()),
            WsMessage::Binary(vec![0, 1, 2, 255, 128]),
            WsMessage::Ping(b"heartbeat".to_vec()),
            WsMessage::Pong(Vec::new()),
            WsMessage::Close(Some(1000), "normal closure".into()),
        ];
        let mut wire = Vec::new();
        for m in &client_msgs {
            wire.extend_from_slice(&encode_ws_message(m, true).unwrap());
        }
        let mut dec = WsStreamDecoder::new(true);
        let mut got = Vec::new();
        for b in &wire {
            got.extend(dec.feed(&[*b]).unwrap());
        }
        assert_eq!(got, client_msgs);

        // 2. Unmasked server -> client including medium 100 KB frame (64-bit extended length).
        let big_text = "x".repeat(100 * 1024);
        let big_frame = encode_ws_message(&WsMessage::Text(big_text.clone()), false).unwrap();
        let mut srv_dec = WsStreamDecoder::new(false);
        let srv_msgs = srv_dec.feed(&big_frame).unwrap();
        assert_eq!(srv_msgs, vec![WsMessage::Text(big_text)]);

        // 3. Fragmented Text message with multi-byte UTF-8 split across frames + interleaved Ping.
        // "Hello 🦀!" where 🦀 is [0xF0, 0x9F, 0xA6, 0x80].
        let mut frag_stream = Vec::new();
        // Frame 1: FIN=0, opcode=Text, payload = b"Hello " + [0xF0, 0x9F]
        frag_stream.extend_from_slice(&[0x01, 8]);
        frag_stream.extend_from_slice(b"Hello ");
        frag_stream.extend_from_slice(&[0xF0, 0x9F]);
        // Interleaved Ping: FIN=1, opcode=Ping, payload = b"ping"
        frag_stream.extend_from_slice(&encode_ws_frame(WsOpcode::Ping, b"ping", None).unwrap());
        // Frame 2: FIN=1, opcode=Continuation, payload = [0xA6, 0x80] + b"!"
        frag_stream.extend_from_slice(&[0x80, 3, 0xA6, 0x80, b'!']);

        let mut frag_dec = WsStreamDecoder::new(false);
        let mut frag_out = Vec::new();
        for b in &frag_stream {
            frag_out.extend(frag_dec.feed(&[*b]).unwrap());
        }
        assert_eq!(
            frag_out,
            vec![
                WsMessage::Ping(b"ping".to_vec()),
                WsMessage::Text("Hello 🦀!".to_string()),
            ]
        );

        // 4. Rejects wrong MASK bit.
        let unmasked = encode_ws_frame(WsOpcode::Text, b"hi", None).unwrap();
        assert!(WsStreamDecoder::new(true).feed(&unmasked).is_err());
        let masked = encode_ws_frame(WsOpcode::Text, b"hi", Some([1, 2, 3, 4])).unwrap();
        assert!(WsStreamDecoder::new(false).feed(&masked).is_err());

        // 5. Rejects non-zero RSV bits.
        let rsv_frame = [0xC1u8, 0x02, b'o', b'k']; // FIN=1, RSV1=1, Text
        assert!(WsStreamDecoder::new(false).feed(&rsv_frame).is_err());

        // 6. Rejects control frame > 125 bytes (both encoder and decoder).
        assert!(encode_ws_frame(WsOpcode::Ping, &[0u8; 126], None).is_err());
        let mut bad_ctrl = vec![0x89u8, 126, 0, 126];
        bad_ctrl.extend_from_slice(&[0u8; 126]);
        assert!(WsStreamDecoder::new(false).feed(&bad_ctrl).is_err());

        // 7. Rejects fragmented control frame (FIN=0, Ping).
        assert!(WsStreamDecoder::new(false).feed(&[0x09, 0x00]).is_err());
    }

    #[tokio::test]
    async fn test_ws_stream_decoder_read_next_message_batched() {
        let m1 = WsMessage::Text("{\"type\":\"response.create\"}".into());
        let m2 = WsMessage::Ping(b"p".to_vec());
        let m3 = WsMessage::Close(Some(1000), String::new());

        let mut wire = Vec::new();
        wire.extend_from_slice(&encode_ws_message(&m1, true).unwrap());
        wire.extend_from_slice(&encode_ws_message(&m2, true).unwrap());
        wire.extend_from_slice(&encode_ws_message(&m3, true).unwrap());

        let mut reader: &[u8] = &wire;
        let mut dec = WsStreamDecoder::new(true);
        assert_eq!(dec.read_next_message(&mut reader).await.unwrap(), Some(m1));
        assert_eq!(dec.read_next_message(&mut reader).await.unwrap(), Some(m2));
        assert_eq!(dec.read_next_message(&mut reader).await.unwrap(), Some(m3));
        assert_eq!(dec.read_next_message(&mut reader).await.unwrap(), None);
    }

    #[test]
    fn test_codex_ws_turn_tracker() {
        assert!(is_codex_ws_turn_request(
            r#"{"type":"response.create","model":"gpt-5.3-codex","input":[]}"#
        ));
        assert!(is_codex_ws_turn_request(
            r#"{"type":"response.append","input":[]}"#
        ));
        assert!(!is_codex_ws_turn_request(r#"{"type":"session.update"}"#));
        assert!(!is_codex_ws_turn_request("not json"));

        let mut tracker = CodexWsTurnTracker::new();
        assert!(!tracker.is_complete());
        assert_eq!(tracker.status_code_equivalent(), 0);

        assert!(!tracker
            .feed_server_text(r#"{"type":"codex.rate_limits","remaining":42}"#)
            .unwrap());
        assert!(!tracker
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.3-codex","status":"in_progress"}}"#
            )
            .unwrap());
        assert_eq!(tracker.response_model(), Some("gpt-5.3-codex"));

        assert!(!tracker
            .feed_server_text(r#"{"type":"response.output_text.delta","delta":"Hello, "}"#)
            .unwrap());
        assert!(!tracker
            .feed_server_text(r#"{"type":"response.output_text.delta","delta":"world!"}"#)
            .unwrap());

        let done = tracker
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.3-codex","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Hello, world!"}]}]}}"#,
            )
            .unwrap();
        assert!(done);
        assert!(tracker.is_complete());
        assert_eq!(tracker.terminal_event_type(), Some("response.completed"));
        assert_eq!(tracker.status_code_equivalent(), 200);
        assert_eq!(tracker.response_model(), Some("gpt-5.3-codex"));
        assert_eq!(tracker.response_text_preview(), "Hello, world!");

        let ndjson = String::from_utf8(tracker.canonical_response_bytes()).unwrap();
        let lines: Vec<&str> = ndjson.lines().collect();
        assert_eq!(lines.len(), 5);
        for line in lines {
            serde_json::from_str::<Value>(line).expect("valid NDJSON line");
        }

        // Terminal error / incomplete status equivalents + fallback output extraction.
        let mut failed = CodexWsTurnTracker::new();
        assert!(failed
            .feed_server_text(r#"{"type":"error","error":{"message":"rate limit exceeded"}}"#)
            .unwrap());
        assert_eq!(failed.terminal_event_type(), Some("error"));
        assert_eq!(failed.status_code_equivalent(), 500);
        assert_eq!(failed.response_text_preview(), "[error] rate limit exceeded");

        let mut incomplete = CodexWsTurnTracker::new();
        assert!(incomplete
            .feed_server_text(
                r#"{"type":"response.incomplete","response":{"model":"gpt-5.3-codex","output":[{"type":"message","content":[{"type":"output_text","text":"partial answer"}]}]}}"#
            )
            .unwrap());
        assert_eq!(incomplete.terminal_event_type(), Some("response.incomplete"));
        assert_eq!(incomplete.status_code_equivalent(), 206);
        assert_eq!(incomplete.response_text_preview(), "partial answer");
    }

    #[test]
    fn test_ws_upgrade_duplicate_authorization_rejected() {
        let make_layout = |raw: &[u8], spans: Vec<SecretSpan>| -> Record0Layout {
            let mut masked = raw.to_vec();
            for s in &spans {
                for b in &mut masked[s.start..s.end] {
                    *b = 0;
                }
            }
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            Record0Layout {
                header_len,
                secret_spans: spans,
                masked_inner_plaintext: masked,
            }
        };

        // 1. Two Bearer Authorization headers rejected by both parse_and_split_ws_upgrade and validate_ws_upgrade_layout.
        let dup_bearer = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Authorization: Bearer jwt_one_secret\r\n",
            "authorization: Bearer jwt_two_secret\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(
            parse_and_split_ws_upgrade(dup_bearer, "chatgpt.com").is_err(),
            "Relay WS upgrade parser must reject duplicate Bearer Authorization headers"
        );

        let s1 = find_sub(dup_bearer, b"jwt_one_secret", 0).unwrap();
        let s2 = find_sub(dup_bearer, b"jwt_two_secret", 0).unwrap();
        let dup_bearer_layout = make_layout(
            dup_bearer,
            vec![
                SecretSpan {
                    header_name: "authorization".into(),
                    start: s1,
                    end: s1 + b"jwt_one_secret".len(),
                },
                SecretSpan {
                    header_name: "authorization".into(),
                    start: s2,
                    end: s2 + b"jwt_two_secret".len(),
                },
            ],
        );
        assert!(
            validate_ws_upgrade_layout(&dup_bearer_layout, "chatgpt.com").is_err(),
            "Verifier WS layout validator must reject duplicate Bearer Authorization headers"
        );

        // 2. One Bearer + one empty Authorization header rejected by both Relay and Verifier.
        let bearer_plus_empty = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Authorization: Bearer jwt_one_secret\r\n",
            "Authorization:\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(
            parse_and_split_ws_upgrade(bearer_plus_empty, "chatgpt.com").is_err(),
            "Relay WS upgrade parser must reject Bearer + empty Authorization headers"
        );
        let s1 = find_sub(bearer_plus_empty, b"jwt_one_secret", 0).unwrap();
        let bearer_plus_empty_layout = make_layout(
            bearer_plus_empty,
            vec![SecretSpan {
                header_name: "authorization".into(),
                start: s1,
                end: s1 + b"jwt_one_secret".len(),
            }],
        );
        assert!(
            validate_ws_upgrade_layout(&bearer_plus_empty_layout, "chatgpt.com").is_err(),
            "Verifier WS layout validator must reject Bearer + empty Authorization headers"
        );
    }

    #[test]
    fn test_ws_upgrade_path_traversal_targets_rejected() {
        let bad_targets = [
            "/api/event_logging/../../backend-api/codex/responses",
            "/backend-api/%2e%2e/codex/responses",
            "/backend-api/%2E%2E/codex/responses",
            "/backend-api%2fcodex/responses",
            "/backend-api%2Fcodex/responses",
            "/backend-api%5ccodex/responses",
            "/backend-api%5Ccodex/responses",
            "/backend-api\\codex/responses",
            "/backend-api//codex/responses",
            "/backend-api/codex/responses;foo=1",
            "/backend-api/./codex/responses",
        ];

        for bad in bad_targets {
            assert!(
                validate_request_target(bad).is_err(),
                "ws::validate_request_target must reject {bad:?}"
            );

            let raw = format!(
                "GET {bad} HTTP/1.1\r\n\
                 Host: chatgpt.com\r\n\
                 Connection: Upgrade\r\n\
                 Upgrade: websocket\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 \r\n"
            );
            assert!(
                parse_and_split_ws_upgrade(raw.as_bytes(), "chatgpt.com").is_err(),
                "parse_and_split_ws_upgrade must reject {bad:?}"
            );

            let mut masked = raw.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            assert!(
                validate_ws_upgrade_layout(&layout, "chatgpt.com").is_err(),
                "validate_ws_upgrade_layout must reject {bad:?}"
            );
        }
    }

    #[test]
    fn test_codex_ws_turn_tracker_extracts_response_id() {
        let mut tracker = CodexWsTurnTracker::new();
        assert_eq!(tracker.response_id(), None);

        // Non-response event leaves response_id unset.
        assert!(!tracker
            .feed_server_text(r#"{"type":"codex.rate_limits","remaining":10}"#)
            .unwrap());
        assert_eq!(tracker.response_id(), None);

        // Empty response.id is ignored.
        assert!(!tracker
            .feed_server_text(r#"{"type":"response.created","response":{"id":"","model":"gpt-5.3-codex"}}"#)
            .unwrap());
        assert_eq!(tracker.response_id(), None);

        // response.created populates response_id immediately.
        assert!(!tracker
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_01JCREATED","model":"gpt-5.3-codex","status":"in_progress"}}"#
            )
            .unwrap());
        assert_eq!(tracker.response_id(), Some("resp_01JCREATED"));

        // Delta frame without response.id preserves captured response_id.
        assert!(!tracker
            .feed_server_text(r#"{"type":"response.output_text.delta","delta":"hi"}"#)
            .unwrap());
        assert_eq!(tracker.response_id(), Some("resp_01JCREATED"));

        // response.completed also captures/confirms response_id.
        assert!(tracker
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_01JCREATED","model":"gpt-5.3-codex","status":"completed"}}"#
            )
            .unwrap());
        assert_eq!(tracker.response_id(), Some("resp_01JCREATED"));

        // Direct response.completed without prior response.created still extracts response_id.
        let mut completed_only = CodexWsTurnTracker::new();
        assert!(completed_only
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_01JCOMPLETED","model":"gpt-5.3-codex"}}"#
            )
            .unwrap());
        assert_eq!(completed_only.response_id(), Some("resp_01JCOMPLETED"));

        // response.failed and response.incomplete also extract response_id.
        let mut failed = CodexWsTurnTracker::new();
        assert!(failed
            .feed_server_text(
                r#"{"type":"response.failed","response":{"id":"resp_01JFAILED","error":{"message":"boom"}}}"#
            )
            .unwrap());
        assert_eq!(failed.response_id(), Some("resp_01JFAILED"));

        let mut incomplete = CodexWsTurnTracker::new();
        assert!(incomplete
            .feed_server_text(
                r#"{"type":"response.incomplete","response":{"id":"resp_01JINCOMPLETE","model":"gpt-5.3-codex"}}"#
            )
            .unwrap());
        assert_eq!(incomplete.response_id(), Some("resp_01JINCOMPLETE"));
    }

    #[test]
    fn test_ws_upgrade_sec_websocket_protocol_masked_and_query_hardening() {
        // 1. Sec-WebSocket-Protocol (carrying bearer/API key) and privacy telemetry headers
        //    MUST be ZK-masked into SecretSpans and accepted by validate_ws_upgrade_layout.
        let proto_val = "realtime, openai-insecure-api-key.sk-proj-secretWsKey123456";
        let raw = format!(
            "GET /backend-api/codex/responses?beta=true&api-version=2025-01-01 HTTP/1.1\r\n\
             Host: 127.0.0.1:41234\r\n\
             Connection: Upgrade\r\n\
             Upgrade: websocket\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Protocol: {proto_val}\r\n\
             oai-device-id: dev_ws_999\r\n\
             x-codex-window-id: win_ws_888\r\n\
             x-codex-turn-state: state_ws_777\r\n\
             Origin: https://private.corp.example\r\n\
             x-stainless-os: MacOS\r\n\
             User-Agent: codex-cli/0.105.0\r\n\
             \r\n"
        );
        let split = parse_and_split_ws_upgrade(raw.as_bytes(), "chatgpt.com")
            .expect("WS upgrade with Sec-WebSocket-Protocol and telemetry headers should succeed");
        let validated = validate_ws_upgrade_layout(&split.record0_layout, "chatgpt.com")
            .expect("Verifier must accept ZK-masked Sec-WebSocket-Protocol");

        assert_eq!(
            validated.secret_header_names,
            vec![
                "sec-websocket-protocol",
                "oai-device-id",
                "x-codex-window-id",
                "x-codex-turn-state",
                "origin",
                "x-stainless-os",
            ]
        );
        let slices = split.secret_slices();
        assert_eq!(slices[0], proto_val.as_bytes());
        assert_eq!(slices[1], b"dev_ws_999");

        let template_str = String::from_utf8_lossy(
            &split.record0_layout.masked_inner_plaintext[..split.record0_layout.header_len],
        );
        for leaked in [
            "sk-proj-secretWsKey123456",
            "dev_ws_999",
            "win_ws_888",
            "state_ws_777",
            "private.corp.example",
            "MacOS",
        ] {
            assert!(
                !template_str.contains(leaked),
                "sensitive header value {leaked:?} leaked into WS Record 0 masked template"
            );
        }
        assert!(template_str.contains("Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ=="));
        assert!(template_str.contains("Sec-WebSocket-Version: 13"));

        // 2. Unmasked non-empty Sec-WebSocket-Protocol MUST be rejected by Verifier.
        let unmasked_proto = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Sec-WebSocket-Protocol: openai-insecure-api-key.sk-proj-exposed\r\n",
            "\r\n",
        );
        let mut unmasked_bytes = unmasked_proto.as_bytes().to_vec();
        let unmasked_len = unmasked_bytes.len();
        unmasked_bytes.push(CONTENT_APPLICATION_DATA);
        let unmasked_layout = Record0Layout {
            header_len: unmasked_len,
            secret_spans: vec![],
            masked_inner_plaintext: unmasked_bytes,
        };
        assert!(
            validate_ws_upgrade_layout(&unmasked_layout, "chatgpt.com").is_err(),
            "Verifier must reject unmasked Sec-WebSocket-Protocol"
        );

        // 3. Hardened query parameter rejection applies identically in WS upgrade (shared helper).
        let bad_ws_targets = [
            "/backend-api/codex/responses?beta=true;api_key=abc",
            "/backend-api/codex/responses?%61%70%69%5f%6b%65%79=abc",
            "/backend-api/codex/responses?beta%2=true",
            "/backend-api/codex/responses?x_device_id=abc",
            "/backend-api/codex/responses?beta=sk-proj-secret123456",
            "/backend-api/codex/responses?beta=eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig123",
        ];
        for bad in bad_ws_targets {
            let req = format!(
                "GET {bad} HTTP/1.1\r\n\
                 Host: chatgpt.com\r\n\
                 Connection: Upgrade\r\n\
                 Upgrade: websocket\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 \r\n"
            );
            assert!(
                parse_and_split_ws_upgrade(req.as_bytes(), "chatgpt.com").is_err(),
                "parse_and_split_ws_upgrade must reject {bad:?}"
            );
            let mut masked = req.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            assert!(
                validate_ws_upgrade_layout(&layout, "chatgpt.com").is_err(),
                "validate_ws_upgrade_layout must reject {bad:?}"
            );
        }
    }

    #[test]
    fn test_pass1_audit_ws_fixes_l1_l2_l3_l13() {
        // [L-1] Reject `#` fragments in `ws::validate_request_target`, parser, and Verifier layout.
        for frag_target in [
            "/backend-api/codex/responses#frag",
            "/backend-api/codex/responses?beta=true#frag",
            "/#anything",
        ] {
            assert!(
                validate_request_target(frag_target).is_err(),
                "L-1: ws::validate_request_target must reject {frag_target:?}"
            );
            let raw = format!(
                "GET {frag_target} HTTP/1.1\r\n\
                 Host: chatgpt.com\r\n\
                 Connection: Upgrade\r\n\
                 Upgrade: websocket\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 \r\n"
            );
            assert!(parse_and_split_ws_upgrade(raw.as_bytes(), "chatgpt.com").is_err());
            let mut masked = raw.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            assert!(validate_ws_upgrade_layout(&layout, "chatgpt.com").is_err());
        }

        // [L-2] Forbid `Sec-WebSocket-Extensions` and `Sec-WebSocket-Accept` in `validate_ws_upgrade_layout`.
        for forbidden_hdr in [
            "Sec-WebSocket-Extensions: permessage-deflate",
            "sec-websocket-extensions: ",
            "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        ] {
            let raw = format!(
                "GET /backend-api/codex/responses HTTP/1.1\r\n\
                 Host: chatgpt.com\r\n\
                 Connection: Upgrade\r\n\
                 Upgrade: websocket\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 {forbidden_hdr}\r\n\
                 \r\n"
            );
            let mut masked = raw.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            let err = validate_ws_upgrade_layout(&layout, "chatgpt.com").expect_err(&format!(
                "L-2: validate_ws_upgrade_layout must reject {forbidden_hdr:?}"
            ));
            assert!(
                format!("{err:#}").contains("forbidden HTTP header"),
                "unexpected L-2 error: {err:#}"
            );
        }

        // Relay `parse_and_split_ws_upgrade` still strips client `Sec-WebSocket-Extensions` so local clients work.
        let with_ext_req = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Sec-WebSocket-Extensions: permessage-deflate; client_max_window_bits\r\n",
            "\r\n",
        );
        assert!(parse_and_split_ws_upgrade(with_ext_req.as_bytes(), "chatgpt.com").is_ok());

        // [L-3] `CodexWsTurnTracker::feed_server_text` rejects duplicate JSON keys.
        for dup_json in [
            r#"{"type":"response.completed","response":{"model":"gpt-5-mini","model":"gpt-6.2-astra"}}"#,
            r#"{"type":"response.completed","response":{"model":"gpt-5-mini","\u006dodel":"gpt-6.2-astra"}}"#,
            r#"{"type":"response.created","type":"response.completed","response":{"model":"gpt-6.2-astra"}}"#,
        ] {
            let mut tracker = CodexWsTurnTracker::new();
            let err = tracker
                .feed_server_text(dup_json)
                .expect_err(&format!("L-3: duplicate JSON key must be rejected: {dup_json}"));
            assert!(
                format!("{err:#}").contains("duplicate JSON key"),
                "unexpected L-3 error: {err:#}"
            );
        }

        // [L-13] `WsStreamDecoder` and `CodexWsTurnTracker` implement `Drop` zeroization.
        assert!(std::mem::needs_drop::<WsStreamDecoder>());
        assert!(std::mem::needs_drop::<CodexWsTurnTracker>());
        {
            let mut dec = WsStreamDecoder::new(false);
            // Feed an incomplete fragmented text frame so `frag_buf` and `buf` hold plaintext on drop.
            let _ = dec.feed(&[0x01, 5, b'h', b'e', b'l', b'l', b'o']).unwrap();
            let _ = dec.feed(&[0x80, 10, b'p', b'a', b'r']).unwrap();
            drop(dec);
        }
        {
            let mut tracker = CodexWsTurnTracker::new();
            let _ = tracker
                .feed_server_text(r#"{"type":"response.output_text.delta","delta":"secret text"}"#)
                .unwrap();
            let _ = tracker
                .feed_server_text(r#"{"type":"response.output_text.done","text":"secret text"}"#)
                .unwrap();
            let _ = tracker
                .feed_server_text(
                    r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-6.2-astra","output_text":"secret text"}}"#,
                )
                .unwrap();
            drop(tracker);
        }
    }

    #[test]
    fn test_round2_pass2_ws_percent_path_rejection_and_decoder_compaction_zeroize() {
        // [R2-H3] Reject ANY `%` in the path component (before `?`), while allowing query strings.
        let bad_percent_paths = [
            "/v1/%72esponses",
            "/backend-api/codex/%72esponses",
            "/v1beta/%6dodels/gemini-4-neon:generateContent",
            "/v1beta/models/foo%3AgenerateContent",
            "/backend-api/codex/responses%20",
            "/backend-api/codex/responses%2",
            "/%",
        ];
        for bad in bad_percent_paths {
            assert!(
                validate_request_target(bad).is_err(),
                "R2-H3: ws::validate_request_target must reject {bad:?}"
            );
            let raw = format!(
                "GET {bad} HTTP/1.1\r\n\
                 Host: chatgpt.com\r\n\
                 Connection: Upgrade\r\n\
                 Upgrade: websocket\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 \r\n"
            );
            assert!(
                parse_and_split_ws_upgrade(raw.as_bytes(), "chatgpt.com").is_err(),
                "R2-H3: parse_and_split_ws_upgrade must reject {bad:?}"
            );
            let mut masked = raw.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            assert!(
                validate_ws_upgrade_layout(&layout, "chatgpt.com").is_err(),
                "R2-H3: validate_ws_upgrade_layout must reject {bad:?}"
            );
        }

        // Safe percent-encoding in query string after `?` remains permitted by validate_request_target.
        assert!(validate_request_target("/backend-api/codex/responses?beta=true&v=%31").is_ok());

        // [L-2] Exercise `WsStreamDecoder` full drain (`self.buf.zeroize()`) AND `compact_if_needed`
        // (> 64 KiB consumed prefix + trailing partial frame, verifying zeroization + exact decode).
        let big_payload = "A".repeat(70 * 1024);
        let second_payload = "second-message-after-compaction-payload";
        let frame1 = encode_ws_message(&WsMessage::Text(big_payload.clone()), false).unwrap();
        let frame2 = encode_ws_message(&WsMessage::Text(second_payload.to_string()), false).unwrap();

        let mut combined = frame1.clone();
        // Append only the first 10 bytes of frame2 so cursor >= 64 KiB with unread tail remaining.
        combined.extend_from_slice(&frame2[..10]);

        let mut dec = WsStreamDecoder::new(false);
        let msgs1 = dec.feed(&combined).unwrap();
        assert_eq!(msgs1, vec![WsMessage::Text(big_payload)]);
        assert!(dec.cursor >= 64 * 1024);
        assert!(dec.cursor < dec.buf.len());

        // Feeding the rest of frame2 triggers `compact_if_needed` (which zeroizes drained prefix +
        // leftover tail) and then full drain (which calls `self.buf.zeroize()`).
        let msgs2 = dec.feed(&frame2[10..]).unwrap();
        assert_eq!(msgs2, vec![WsMessage::Text(second_payload.to_string())]);
        assert_eq!(dec.cursor, 0);
        assert!(dec.buf.is_empty());
    }
}
