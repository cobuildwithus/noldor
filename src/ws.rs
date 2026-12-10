//! RFC 6455 WebSocket upgrade validation/splitting, wire frame codec, and Codex Responses
//! WebSocket turn tracker for `noldor`.
//!
//! Zero extra crate dependencies: includes a pure-Rust RFC 3174 SHA-1 + standard Base64
//! implementation for `Sec-WebSocket-Key` validation and `Sec-WebSocket-Accept` verification.

use std::{
    collections::{HashSet, VecDeque},
    fmt,
};

use anyhow::{Context, Result, anyhow, bail};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde_json::Value;
use sha2::{Digest as _, Sha384};
use subtle::ConstantTimeEq as _;
use tokio::io::{AsyncRead, AsyncReadExt};
use zeroize::{Zeroize, Zeroizing};

use crate::{
    http::{
        SplitRequest, check_no_sensitive_query_params, is_secret_request_header, parse_host_port,
        validate_request_target,
    },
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

/// Maximum bounded number of interim `1xx` informational responses (`100`, `102`, `103`, etc.)
/// accepted before the final `101 Switching Protocols` head (`[R9-HTTP-M3]`).
const MAX_WS_INTERIM_RESPONSES: usize = 16;

/// Maximum total canonical NDJSON bytes accumulated for one Codex WebSocket turn (`64 MiB`).
const MAX_CODEX_TURN_NDJSON_BYTES: usize = 64 * 1024 * 1024;

/// Maximum preview length (in Unicode scalar values) for Codex WebSocket turn response summaries.
const PREVIEW_MAX_CHARS: usize = 240;

/// Maximum byte length of a server-attested `response.id` retained for `previous_response_id`
/// continuity anchoring (bounds Verifier RAM in `TurnContinuityAnchor` and `CodexWsTurnTracker`).
pub const MAX_ANCHOR_RESPONSE_ID_BYTES: usize = 512;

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
        bail!("invalid Content-Length (must be strict ASCII digits)");
    }
    val.parse::<usize>()
        .map_err(|_| anyhow!("Content-Length overflow"))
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

struct ParsedWsUpgradeHead<'a> {
    request_line: &'a str,
    method: &'a str,
    target: &'a str,
    headers: Vec<(&'a str, &'a str)>,
    host_count: usize,
    offered_protocol_sha384s: Vec<[u8; 48]>,
}

fn parse_strict_ws_upgrade_head(raw_head: &[u8]) -> Result<ParsedWsUpgradeHead<'_>> {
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
        bail!("invalid WebSocket upgrade request line (extra spaces)");
    }
    if method != "GET" {
        bail!("WebSocket upgrade request must use GET method");
    }
    validate_request_target(target)?;
    check_no_sensitive_query_params(target)?;
    if version != "HTTP/1.1" {
        bail!("WebSocket upgrade request must use HTTP/1.1");
    }

    let mut headers: Vec<(&str, &str)> = Vec::with_capacity(lines.len().saturating_sub(1));
    let mut host_count = 0usize;
    let mut auth_count = 0usize;
    let mut saw_content_length = false;
    let mut offered_protocol_sha384s: Vec<[u8; 48]> = Vec::new();
    let mut offered_protocol_seen: HashSet<[u8; 48]> = HashSet::new();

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
            bail!("invalid WebSocket upgrade header name (must be RFC 9110 tchar, no whitespace)");
        }
        let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");

        let val_bytes = &line[colon + 1..];
        if !val_bytes
            .iter()
            .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
        {
            bail!("WebSocket upgrade header value contains invalid byte outside HTAB / 0x20..=0x7E");
        }
        let raw_val = std::str::from_utf8(val_bytes).expect("ASCII header value");
        let val = trim_http_ows(raw_val);

        if name.eq_ignore_ascii_case("transfer-encoding")
            || name.eq_ignore_ascii_case("expect")
            || name.eq_ignore_ascii_case("proxy-connection")
            || name.eq_ignore_ascii_case("proxy-authorization")
            || name.eq_ignore_ascii_case("te")
        {
            bail!("forbidden HTTP header in WebSocket upgrade request");
        }

        if name.eq_ignore_ascii_case("host") {
            host_count += 1;
            if host_count > 1 {
                bail!("duplicate Host header in WebSocket upgrade request ({host_count})");
            }
        } else if name.eq_ignore_ascii_case("authorization") {
            auth_count += 1;
            if auth_count > 1 {
                bail!("duplicate Authorization header in WebSocket upgrade request ({auth_count})");
            }
        } else if name.eq_ignore_ascii_case("content-length") {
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
        } else if name.eq_ignore_ascii_case("sec-websocket-protocol") {
            // [R13-WS-L1] Validate the complete RFC 6455 §4.1 `Sec-WebSocket-Protocol` offer
            // strictly BEFORE masking (requiring >= 1 valid RFC 9110 `tchar` token per header
            // field and rejecting duplicate subprotocol tokens across single or repeated headers).
            collect_ws_protocol_token_sha384s_strict(
                val,
                &mut offered_protocol_sha384s,
                &mut offered_protocol_seen,
            )?;
        }

        headers.push((name, val));
    }

    Ok(ParsedWsUpgradeHead {
        request_line: rl_str,
        method,
        target,
        headers,
        host_count,
        offered_protocol_sha384s,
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
    // [R10-HTTP-L3 / R14-WS-L4] Pre-reserve enough capacity for the already-bounded raw head
    // (accounting for canonical `", "` expansion of compact `a,b` `Sec-WebSocket-Protocol` lists)
    // so `secret_bytes` never reallocates and drops an unwiped backing buffer during growth.
    let mut secret_bytes = Zeroizing::new(Vec::<u8>::with_capacity(raw_head.len().saturating_mul(2)));
    let mut secret_span_full_values: Vec<Option<Zeroizing<Vec<u8>>>> = Vec::new();
    let mut secret_header_names: Vec<String> = Vec::new();

    masked.extend_from_slice(parsed.request_line.as_bytes());
    masked.extend_from_slice(b"\r\n");

    if parsed.host_count == 0 {
        masked.extend_from_slice(b"Host: ");
        masked.extend_from_slice(upstream_host.as_bytes());
        masked.extend_from_slice(b"\r\n");
    }

    for &(name, val) in &parsed.headers {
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
            // [R14-WS-L4] Serialize validated `Sec-WebSocket-Protocol` tokens with canonical `", "`
            // separators before masking so valid RFC 9110 OWS tab separators between tokens never
            // trip the `0x20..=0x7E` masked-span check.
            let canonical_ws_proto = (lower == "sec-websocket-protocol")
                .then(|| canonicalize_ws_protocol_tokens(val));
            let vb = canonical_ws_proto
                .as_deref()
                .map_or_else(|| val.as_bytes(), |s| s.as_bytes());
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
                secret_span_full_values.push(if public_prefix_len > 0 {
                    Some(Zeroizing::new(vb.to_vec()))
                } else {
                    None
                });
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
        request_line: parsed.request_line.to_string(),
        method: parsed.method.to_string(),
        target: parsed.target.to_string(),
        host: upstream_host.to_string(),
        record0_layout,
        secret_bytes: std::mem::take(&mut *secret_bytes),
        secret_span_full_values,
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
    let is_secret_byte = layout.secret_byte_bitmap();
    for (pos, &b) in head.iter().enumerate() {
        if b == 0 && !is_secret_byte[pos] {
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
    if is_secret_byte[rl_start..rl_end].iter().any(|&s| s) {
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
        bail!("invalid Record 0 HTTP request line (extra spaces)");
    }
    if method != "GET" {
        bail!("Record 0 WebSocket upgrade method must be GET");
    }
    validate_request_target(target)?;
    check_no_sensitive_query_params(target)?;
    if version != "HTTP/1.1" {
        bail!("invalid Record 0 HTTP version (only HTTP/1.1 is allowed)");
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
    let mut span_cursor = 0usize;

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
        if is_secret_byte[line_start..=colon_abs].iter().any(|&s| s) {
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
            if !is_secret_byte[pos] {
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

        while span_cursor < layout.secret_spans.len()
            && layout.secret_spans[span_cursor].end <= line_start
        {
            span_cursor += 1;
        }
        let line_span_start = span_cursor;
        while span_cursor < layout.secret_spans.len()
            && layout.secret_spans[span_cursor].start < line_end
        {
            span_cursor += 1;
        }
        let line_spans = &layout.secret_spans[line_span_start..span_cursor];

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
            for span in line_spans {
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
                        "Record 0 Authorization SecretSpan #{line_span_start} has disallowed public prefix ({} B at offset {val_start})",
                        prefix.len()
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
#[derive(Clone)]
pub struct Ws101Response {
    pub status_line: String,
    pub headers: Vec<(String, String)>,
    /// Complete consumed upgrade response header bytes from offset `0` through the terminating
    /// `\r\n\r\n` of the `101 Switching Protocols` head (including any validated preceding `1xx`
    /// interim heads so transcript hashes cover every consumed wire byte).
    pub raw_head: Vec<u8>,
    /// Byte offset within `raw_head` where the final `101 Switching Protocols` header block
    /// begins (`0` when no preceding `1xx` interim responses were sent).
    pub raw_101_offset: usize,
    /// Deduplicated raw `(normalized_header_name, raw_value_bytes)` credential entries captured
    /// verbatim from any validated interim `1xx` response heads preceding `101` (never exposed
    /// in `Debug`).
    pub interim_secret_headers: Vec<(String, Vec<u8>)>,
    pub leftover: Vec<u8>,
}

impl fmt::Debug for Ws101Response {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ws101Response")
            .field("status_line", &self.status_line)
            .field("header_count", &self.headers.len())
            .field("raw_head_len", &self.raw_head.len())
            .field("raw_101_offset", &self.raw_101_offset)
            .field(
                "interim_secret_header_count",
                &self.interim_secret_headers.len(),
            )
            .field("leftover_len", &self.leftover.len())
            .finish()
    }
}

impl Ws101Response {
    /// Returns total consumed upgrade response bytes (all preceding `1xx` interim heads plus the
    /// final `101 Switching Protocols` head).
    pub fn consumed_len(&self) -> usize {
        self.raw_head.len()
    }

    /// Returns the single negotiated `Sec-WebSocket-Protocol` subprotocol token if present.
    pub fn negotiated_protocol(&self) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("sec-websocket-protocol"))
            .map(|(_, v)| v.as_str())
    }

    /// Returns deduplicated typed `(normalized_header_name, raw_value_bytes)` credential entries
    /// captured directly from BOTH any validated interim `1xx` heads AND the final `101` head in
    /// `self.raw_head` BEFORE any lossy UTF-8 string conversion (falling back to `self.headers` if
    /// the final `101` slice of `self.raw_head` is absent).
    pub fn all_secret_response_headers(&self) -> Vec<(String, Vec<u8>)> {
        let final_raw = self
            .raw_head
            .get(self.raw_101_offset..)
            .unwrap_or(&self.raw_head);
        let mut out = if let Some(head) = final_raw.strip_suffix(b"\r\n\r\n")
            && let Ok(lines) = split_strict_crlf_lines(head)
            && lines.len() > 1
        {
            let mut raw_pairs: Vec<(&str, &[u8])> = Vec::with_capacity(lines.len() - 1);
            for &(line_start, line_end) in &lines[1..] {
                let line = &head[line_start..line_end];
                if let Some(colon) = line.iter().position(|&b| b == b':')
                    && let Ok(name) = std::str::from_utf8(&line[..colon])
                {
                    raw_pairs.push((name, &line[colon + 1..]));
                }
            }
            crate::http::extract_secret_response_headers_raw(raw_pairs)
        } else {
            crate::http::extract_secret_response_headers(&self.headers)
        };

        if !self.interim_secret_headers.is_empty() {
            let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(out.len());
            for (name, val) in &out {
                seen.insert(crate::http::secret_header_dedup_digest(name, val));
            }
            for (name, val) in &self.interim_secret_headers {
                if !val.is_empty()
                    && seen.insert(crate::http::secret_header_dedup_digest(name, val))
                {
                    out.push((name.clone(), val.clone()));
                }
            }
        }
        out
    }
}

/// Computes the canonical SHA-384 digest of a single RFC 6455 `Sec-WebSocket-Protocol` token
/// so the Verifier can validate the server's selected subprotocol without seeing plaintext
/// credential-bearing subprotocol offers from masked Record 0.
pub fn hash_ws_protocol_token_sha384(token: &str) -> [u8; 48] {
    Sha384::digest(token.as_bytes()).into()
}

fn collect_ws_protocol_token_sha384s(
    header_val: &str,
    out: &mut Vec<[u8; 48]>,
    seen: &mut HashSet<[u8; 48]>,
) {
    for part in header_val.split(',') {
        let tok = trim_http_ows(part);
        if !tok.is_empty() && tok.bytes().all(is_http_tchar) {
            let digest = hash_ws_protocol_token_sha384(tok);
            if seen.insert(digest) {
                out.push(digest);
            }
        }
    }
}

/// Strictly parses comma-separated RFC 6455 §4.1 `Sec-WebSocket-Protocol` subprotocol tokens:
/// - Rejects any nonempty malformed token (bytes outside RFC 9110 `tchar`) (`[R12-WS-L2]`).
/// - Rejects duplicate subprotocol tokens within a header or across repeated headers
///   (RFC 6455 §4.1 requires all offered subprotocol values to be unique) (`[R13-WS-L1]`).
/// - Requires at least one valid subprotocol token when the header field is present, rejecting
///   empty or comma-only offers (`[R13-WS-L1]`).
fn collect_ws_protocol_token_sha384s_strict(
    header_val: &str,
    out: &mut Vec<[u8; 48]>,
    seen: &mut HashSet<[u8; 48]>,
) -> Result<()> {
    let mut found_in_header = 0usize;
    for part in header_val.split(',') {
        let tok = trim_http_ows(part);
        if tok.is_empty() {
            continue;
        }
        if !tok.bytes().all(is_http_tchar) {
            bail!("Sec-WebSocket-Protocol header contains malformed subprotocol token");
        }
        let digest = hash_ws_protocol_token_sha384(tok);
        if !seen.insert(digest) {
            bail!("Sec-WebSocket-Protocol header contains duplicate subprotocol token");
        }
        out.push(digest);
        found_in_header += 1;
    }
    if found_in_header == 0 {
        bail!("Sec-WebSocket-Protocol header must offer at least one valid subprotocol token");
    }
    Ok(())
}

/// Serializes an already-validated RFC 6455 §4.1 `Sec-WebSocket-Protocol` offer with canonical
/// `", "` separators inside a zeroizing buffer, normalizing RFC 9110 OWS tabs/spaces and empty
/// comma elements before masking (`[R14-WS-L4]`).
fn canonicalize_ws_protocol_tokens(header_val: &str) -> Zeroizing<String> {
    let mut out = Zeroizing::new(String::with_capacity(header_val.len().saturating_mul(2)));
    for part in header_val.split(',') {
        let tok = trim_http_ows(part);
        if tok.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(tok);
    }
    out
}

/// Extracts SHA-384 digests of all valid RFC 6455 `Sec-WebSocket-Protocol` subprotocol tokens
/// offered in a parsed header list (preserving privacy for credential-bearing tokens).
pub fn extract_offered_ws_protocol_sha384s(headers: &[(String, String)]) -> Vec<[u8; 48]> {
    let mut out = Vec::new();
    let mut seen: HashSet<[u8; 48]> = HashSet::new();
    for (name, val) in headers {
        if name.eq_ignore_ascii_case("sec-websocket-protocol") {
            collect_ws_protocol_token_sha384s(val, &mut out, &mut seen);
        }
    }
    out
}

/// Extracts SHA-384 digests of all valid RFC 6455 `Sec-WebSocket-Protocol` subprotocol tokens
/// directly from a raw (or `Record0Layout`-masked) WebSocket HTTP/1.1 upgrade request head,
/// borrowing without copying secret header values into temporary `String`s.
///
/// Tolerates `0x00`-masked bytes inside *other* headers (such as masked `Authorization` / `Cookie`
/// spans in `Record0Layout::masked_inner_plaintext`) while strictly validating every
/// `Sec-WebSocket-Protocol` header line (rejecting NUL/control bytes or invalid tokens).
pub fn extract_offered_ws_protocol_sha384s_from_raw_head(
    raw_head: &[u8],
) -> Result<Vec<[u8; 48]>> {
    if raw_head.len() > MAX_WS_UPGRADE_HEADER_BYTES {
        bail!("WebSocket upgrade headers exceed {MAX_WS_UPGRADE_HEADER_BYTES} bytes");
    }
    let Some(head_body) = raw_head.strip_suffix(b"\r\n\r\n") else {
        bail!("WebSocket upgrade headers must terminate with \\r\\n\\r\\n");
    };
    if find_sub(head_body, b"\r\n\r\n", 0).is_some() {
        bail!("WebSocket upgrade headers contain embedded \\r\\n\\r\\n");
    }
    let lines = split_strict_crlf_lines(head_body)?;
    if lines.is_empty() {
        bail!("empty WebSocket upgrade request header block");
    }

    let mut out = Vec::new();
    let mut seen: HashSet<[u8; 48]> = HashSet::new();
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
            bail!("invalid WebSocket upgrade header name");
        }
        if name_bytes.eq_ignore_ascii_case(b"sec-websocket-protocol") {
            let val_bytes = &line[colon + 1..];
            if !val_bytes
                .iter()
                .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
            {
                bail!(
                    "Sec-WebSocket-Protocol header value contains invalid or masked byte outside HTAB / 0x20..=0x7E"
                );
            }
            let val = std::str::from_utf8(val_bytes).expect("ASCII header value");
            collect_ws_protocol_token_sha384s_strict(val, &mut out, &mut seen)?;
        }
    }
    Ok(out)
}

/// Extracts SHA-384 digests of all valid RFC 6455 `Sec-WebSocket-Protocol` subprotocol tokens
/// from a [`SplitRequest`] produced by [`parse_and_split_ws_upgrade`], allowing callers that only
/// hold `SplitRequest` to forward privacy-preserving subprotocol offer digests to the Verifier.
pub fn extract_offered_ws_protocol_sha384s_from_split(split: &SplitRequest) -> Vec<[u8; 48]> {
    let mut out = Vec::new();
    let mut seen: HashSet<[u8; 48]> = HashSet::new();
    for (span, slice) in split
        .record0_layout
        .secret_spans
        .iter()
        .zip(split.secret_slices())
    {
        if span.header_name.eq_ignore_ascii_case("sec-websocket-protocol")
            && let Ok(val) = std::str::from_utf8(slice)
        {
            collect_ws_protocol_token_sha384s(val, &mut out, &mut seen);
        }
    }
    out
}

/// Parses and cryptographically verifies an upstream HTTP/1.1 `101 Switching Protocols` response
/// against `expected_ws_key`, rejecting any unsolicited `Sec-WebSocket-Protocol` header.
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
    parse_and_verify_ws_101_with_protocol_digests(raw_bytes, expected_ws_key, &[])
}

/// Incremental variant of [`parse_and_verify_ws_101`] that retains `scan_offset` across reads
/// (with a 3-byte overlap) so small reads cannot trigger quadratic `\r\n\r\n` prefix rescans.
pub fn parse_and_verify_ws_101_incremental(
    raw_bytes: &[u8],
    expected_ws_key: &str,
    scan_offset: &mut usize,
) -> Result<Option<Ws101Response>> {
    parse_and_verify_ws_101_with_protocol_digests_incremental(
        raw_bytes,
        expected_ws_key,
        &[],
        scan_offset,
    )
}

/// Parses and cryptographically verifies an upstream HTTP/1.1 `101 Switching Protocols` response
/// against `expected_ws_key` and an explicit list of client-`offered` `Sec-WebSocket-Protocol`
/// subprotocol tokens (RFC 6455 §4.1 / §4.2.2).
///
/// - Rejects duplicate `Sec-WebSocket-Protocol` headers.
/// - Rejects any `Sec-WebSocket-Protocol` header when `offered` is empty.
/// - When `Sec-WebSocket-Protocol` is present and `offered` is non-empty, requires the value to
///   be a single valid RFC 9110 `tchar` token matching an exact entry in `offered`.
pub fn parse_and_verify_ws_101_with_protocols(
    raw_bytes: &[u8],
    expected_ws_key: &str,
    offered: &[String],
) -> Result<Option<Ws101Response>> {
    let digests: Vec<[u8; 48]> = offered
        .iter()
        .filter(|p| !p.is_empty() && p.bytes().all(is_http_tchar))
        .map(|p| hash_ws_protocol_token_sha384(p))
        .collect();
    parse_and_verify_ws_101_with_protocol_digests(raw_bytes, expected_ws_key, &digests)
}

/// Returns `true` if `layout` contains any `SecretSpan` masking a `Sec-WebSocket-Protocol`
/// header.
///
/// When `Sec-WebSocket-Protocol` is ZK-masked inside Record 0, the Verifier cannot
/// cryptographically bind an unauthenticated Relay-supplied digest list to the authenticated
/// request bytes, so the Verifier MUST pass `&[]` as `offered_protocol_sha384s` (rejecting any
/// server-negotiated `Sec-WebSocket-Protocol` in `101` while still accepting `101` responses that
/// do not echo a subprotocol, such as Codex WebSocket turns).
pub fn record0_has_masked_ws_protocol(layout: &Record0Layout) -> bool {
    layout
        .secret_spans
        .iter()
        .any(|s| s.header_name.eq_ignore_ascii_case("sec-websocket-protocol"))
}

/// Derives the cryptographically bound `offered_protocol_sha384s` list for Verifier-side `101`
/// verification directly from an authenticated `Record0Layout`:
/// - If `Sec-WebSocket-Protocol` is masked in `layout.secret_spans`, returns `Ok(Vec::new())`
///   so any server-echoed `Sec-WebSocket-Protocol` is rejected fail-closed.
/// - Otherwise extracts SHA-384 digests strictly from the public unmasked `Record0Layout` bytes.
pub fn verified_offered_ws_protocol_sha384s_for_record0(
    layout: &Record0Layout,
) -> Result<Vec<[u8; 48]>> {
    if record0_has_masked_ws_protocol(layout) {
        return Ok(Vec::new());
    }
    if layout.header_len > layout.masked_inner_plaintext.len() {
        bail!("Record0Layout header_len exceeds masked_inner_plaintext length");
    }
    extract_offered_ws_protocol_sha384s_from_raw_head(
        &layout.masked_inner_plaintext[..layout.header_len],
    )
}

/// Strictly validates a raw unmasked HTTP/1.1 WebSocket upgrade request head and returns
/// `(sec_websocket_key, offered_protocol_sha384s)` for local proxy `101` handshake verification.
pub fn extract_ws_key_and_protocol_digests_from_raw_head(
    raw_head: &[u8],
) -> Result<(String, Vec<[u8; 48]>)> {
    let parsed = parse_strict_ws_upgrade_head(raw_head)?;
    let mut upgrade_count = 0usize;
    let mut has_conn_upgrade = false;
    let mut ws_version_count = 0usize;
    let mut ws_key_count = 0usize;
    let mut ws_key: Option<String> = None;

    for &(name, val) in &parsed.headers {
        let lower = name.to_ascii_lowercase();
        match lower.as_str() {
            "upgrade" => {
                upgrade_count += 1;
                if upgrade_count > 1 {
                    bail!("duplicate Upgrade header in WebSocket upgrade request");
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
                    bail!("duplicate Sec-WebSocket-Version header in WebSocket upgrade request");
                }
                if val != "13" {
                    bail!("unsupported Sec-WebSocket-Version (expected '13', got {val:?})");
                }
            }
            "sec-websocket-key" => {
                ws_key_count += 1;
                if ws_key_count > 1 {
                    bail!("duplicate Sec-WebSocket-Key header in WebSocket upgrade request");
                }
                validate_sec_websocket_key(val)?;
                ws_key = Some(val.to_string());
            }
            _ => {}
        }
    }

    if upgrade_count != 1 {
        bail!("WebSocket upgrade request missing required Upgrade: websocket header");
    }
    if !has_conn_upgrade {
        bail!("WebSocket upgrade request missing required Connection: Upgrade token");
    }
    if ws_version_count != 1 {
        bail!("WebSocket upgrade request missing required Sec-WebSocket-Version: 13 header");
    }
    let key = ws_key
        .ok_or_else(|| anyhow!("WebSocket upgrade request missing required Sec-WebSocket-Key"))?;
    Ok((key, parsed.offered_protocol_sha384s))
}

/// Parses and cryptographically verifies an upstream HTTP/1.1 `101 Switching Protocols` response
/// against `expected_ws_key` and SHA-384 digests of the client's offered `Sec-WebSocket-Protocol`
/// subprotocol tokens.
///
/// Verifier callers MUST cryptographically bind `offered_protocol_sha384s` to Record 0 and pass
/// `&[]` whenever [`record0_has_masked_ws_protocol`] returns `true` (or use
/// [`parse_and_verify_ws_101_for_record0_incremental`]).
pub fn parse_and_verify_ws_101_with_protocol_digests(
    buf: &[u8],
    expected_ws_key: &str,
    offered_protocol_sha384s: &[[u8; 48]],
) -> Result<Option<Ws101Response>> {
    let mut scan_offset = 0usize;
    parse_and_verify_ws_101_with_protocol_digests_incremental(
        buf,
        expected_ws_key,
        offered_protocol_sha384s,
        &mut scan_offset,
    )
}

/// Incremental Verifier-side `101 Switching Protocols` verifier that binds allowed negotiated
/// `Sec-WebSocket-Protocol` tokens directly to `layout` via
/// [`verified_offered_ws_protocol_sha384s_for_record0`] (rejecting any echoed subprotocol when
/// `Sec-WebSocket-Protocol` was masked in Record 0).
pub fn parse_and_verify_ws_101_for_record0_incremental(
    raw_bytes: &[u8],
    layout: &Record0Layout,
    expected_ws_key: &str,
    scan_offset: &mut usize,
) -> Result<Option<Ws101Response>> {
    let bound_digests = verified_offered_ws_protocol_sha384s_for_record0(layout)?;
    parse_and_verify_ws_101_with_protocol_digests_incremental(
        raw_bytes,
        expected_ws_key,
        &bound_digests,
        scan_offset,
    )
}

struct ZeroizingWsSecretHeaders(Vec<(String, Vec<u8>)>);

impl Drop for ZeroizingWsSecretHeaders {
    fn drop(&mut self) {
        for (k, v) in &mut self.0 {
            k.zeroize();
            v.zeroize();
        }
    }
}

/// Incremental variant of [`parse_and_verify_ws_101_with_protocol_digests`] retaining `scan_offset`
/// across chunked appends with a 3-byte overlap to avoid quadratic `\r\n\r\n` prefix scans, while
/// strictly validating and skipping bounded `1xx` informational responses (`100`, `102`, `103`,
/// etc., up to [`MAX_WS_INTERIM_RESPONSES`]) and capturing their raw credential header bytes
/// before verifying the final `101 Switching Protocols` head (`[R9-HTTP-M3]`).
pub fn parse_and_verify_ws_101_with_protocol_digests_incremental(
    raw_bytes: &[u8],
    expected_ws_key: &str,
    offered_protocol_sha384s: &[[u8; 48]],
    scan_offset: &mut usize,
) -> Result<Option<Ws101Response>> {
    if expected_ws_key.trim().is_empty() {
        bail!("expected_ws_key must not be empty");
    }

    let search_from = (*scan_offset).min(raw_bytes.len());
    if find_sub(raw_bytes, b"\r\n\r\n", search_from).is_none() {
        *scan_offset = raw_bytes.len().saturating_sub(3).max(search_from);
        // [R13-WS-L2] Reject immediately once an unterminated 101 response head reaches the cap
        // (`>=`), since a complete `\r\n\r\n`-terminated head can no longer fit.
        if raw_bytes.len() >= MAX_WS_101_HEADER_BYTES {
            bail!(
                "WebSocket 101 response headers exceed {MAX_WS_101_HEADER_BYTES} bytes without terminator"
            );
        }
        return Ok(None);
    }

    let mut block_start = 0usize;
    let mut interim_count = 0usize;
    let mut interim_secret_headers = ZeroizingWsSecretHeaders(Vec::new());
    let mut interim_secret_seen: HashSet<[u8; 32]> = HashSet::new();
    let mut interim_secret_bytes = 0usize;

    loop {
        let Some(head_end) = find_sub(raw_bytes, b"\r\n\r\n", block_start) else {
            *scan_offset = raw_bytes.len().saturating_sub(3).max(block_start);
            if raw_bytes.len() >= MAX_WS_101_HEADER_BYTES {
                bail!(
                    "WebSocket 101 response headers exceed {MAX_WS_101_HEADER_BYTES} bytes without terminator"
                );
            }
            return Ok(None);
        };

        let consumed_len = head_end + 4;
        if consumed_len > MAX_WS_101_HEADER_BYTES {
            bail!(
                "WebSocket 101 response headers ({consumed_len} B) exceed limit ({MAX_WS_101_HEADER_BYTES} B)"
            );
        }

        let head = &raw_bytes[block_start..head_end];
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
        if !code_str.bytes().all(|b| b.is_ascii_digit()) {
            bail!(
                "expected HTTP 101 Switching Protocols for WebSocket upgrade (got {status_line:?})"
            );
        }
        let status_code: u16 = code_str.parse()?;
        let reason_rest = &status_line[12..];
        if !reason_rest.is_empty() && !reason_rest.starts_with(' ') {
            bail!("invalid WebSocket 101 status line after status code: {status_line:?}");
        }

        // [R9-HTTP-M3] Validate and skip bounded interim 1xx informational heads (e.g. 100/102/103)
        // before verifying the final 101 Switching Protocols head, retaining raw credential bytes.
        if (100..200).contains(&status_code) && status_code != 101 {
            interim_count += 1;
            if interim_count > MAX_WS_INTERIM_RESPONSES {
                bail!(
                    "too many interim 1xx HTTP responses before WebSocket 101 (exceeded {MAX_WS_INTERIM_RESPONSES})"
                );
            }
            for &(line_start, line_end) in &lines[1..] {
                if line_start == line_end {
                    bail!("empty line inside interim {status_code} response headers");
                }
                let line = &head[line_start..line_end];
                if line[0] == b' ' || line[0] == b'\t' {
                    bail!(
                        "obs-fold continuation header is forbidden in interim {status_code} response"
                    );
                }
                let Some(colon) = line.iter().position(|&b| b == b':') else {
                    bail!("malformed interim {status_code} header line (missing ':')");
                };
                let name_bytes = &line[..colon];
                if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
                    bail!(
                        "invalid interim {status_code} response header name: {:?}",
                        String::from_utf8_lossy(name_bytes)
                    );
                }
                let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");
                let val_bytes = &line[colon + 1..];
                if val_bytes
                    .iter()
                    .any(|&b| b == 0 || (b < 0x20 && b != 0x09) || b == 0x7f)
                {
                    bail!(
                        "interim {status_code} response header {name:?} contains control/NUL byte"
                    );
                }
                if name.eq_ignore_ascii_case("transfer-encoding")
                    || name.eq_ignore_ascii_case("content-length")
                {
                    bail!(
                        "interim {status_code} HTTP response must not carry Transfer-Encoding or Content-Length"
                    );
                }
                crate::http::record_accumulated_response_secret(
                    &mut interim_secret_headers.0,
                    &mut interim_secret_seen,
                    &mut interim_secret_bytes,
                    name,
                    val_bytes,
                )?;
            }
            block_start = consumed_len;
            continue;
        }

        if status_code != 101 {
            bail!(
                "expected HTTP 101 Switching Protocols for WebSocket upgrade (got {status_line:?})"
            );
        }

        *scan_offset = consumed_len;

        let mut headers = Vec::with_capacity(lines.len().saturating_sub(1));
        let mut has_upgrade_ws = false;
        let mut has_conn_upgrade = false;
        let mut accept_value: Option<String> = None;
        let mut protocol_value: Option<String> = None;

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
                "sec-websocket-protocol" => {
                    if protocol_value.is_some() {
                        bail!("duplicate Sec-WebSocket-Protocol header in 101 response");
                    }
                    protocol_value = Some(val.clone());
                }
                "sec-websocket-extensions" => {
                    if !val.is_empty() {
                        bail!(
                            "unexpected unnegotiated Sec-WebSocket-Extensions in 101 response: {val:?}"
                        );
                    }
                }
                "transfer-encoding" => {
                    bail!("forbidden Transfer-Encoding header in WebSocket 101 response");
                }
                "content-length" => {
                    // RFC 9110 §8.6: 1xx responses MUST NOT carry any Content-Length header (even 0).
                    bail!("forbidden Content-Length header in WebSocket 101 response");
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

        if let Some(ref proto) = protocol_value {
            if offered_protocol_sha384s.is_empty() {
                bail!("unexpected unnegotiated Sec-WebSocket-Protocol header in 101 response");
            }
            if proto.is_empty() || !proto.bytes().all(is_http_tchar) {
                bail!("invalid Sec-WebSocket-Protocol token in 101 response");
            }
            let proto_digest = hash_ws_protocol_token_sha384(proto);
            if !offered_protocol_sha384s
                .iter()
                .any(|d| bool::from(d.ct_eq(&proto_digest)))
            {
                bail!(
                    "Sec-WebSocket-Protocol in 101 response does not match any offered subprotocol"
                );
            }
        }

        let expected_accept = compute_ws_accept_key(expected_ws_key);
        let actual_accept = accept_value
            .ok_or_else(|| anyhow!("WebSocket 101 response missing Sec-WebSocket-Accept header"))?;
        if actual_accept != expected_accept {
            bail!(
                "Sec-WebSocket-Accept mismatch: expected {expected_accept:?}, got {actual_accept:?}"
            );
        }

        return Ok(Some(Ws101Response {
            status_line,
            headers,
            raw_head: raw_bytes[..consumed_len].to_vec(),
            raw_101_offset: block_start,
            interim_secret_headers: std::mem::take(&mut interim_secret_headers.0),
            leftover: raw_bytes[consumed_len..].to_vec(),
        }));
    }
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
    let mask = client_to_server.then(sample_ws_mask_key).transpose()?;
    encode_message(msg, mask)
}

pub fn sample_ws_mask_key() -> Result<[u8; 4]> {
    let mut key = [0; 4];
    SystemRandom::new()
        .fill(&mut key)
        .map_err(|_| anyhow!("CSPRNG failed generating WebSocket masking key"))?;
    Ok(key)
}

pub fn encode_ws_message_with_mask(msg: &WsMessage, mask_key: [u8; 4]) -> Result<Vec<u8>> {
    encode_message(msg, Some(mask_key))
}

fn encode_message(msg: &WsMessage, mask_key: Option<[u8; 4]>) -> Result<Vec<u8>> {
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
/// multi-frame fragmentation reassembly, control-frame interleaving, and post-`Close` latching.
#[derive(Clone)]
pub struct WsStreamDecoder {
    expect_masked: bool,
    buf: Vec<u8>,
    cursor: usize,
    frag_opcode: Option<WsOpcode>,
    frag_buf: Vec<u8>,
    pending: VecDeque<WsMessage>,
    peer_closed: bool,
    poisoned: bool,
}

impl fmt::Debug for WsStreamDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WsStreamDecoder")
            .field("expect_masked", &self.expect_masked)
            .field("buf_len", &self.buf.len())
            .field("cursor", &self.cursor)
            .field("frag_opcode", &self.frag_opcode)
            .field("frag_buf_len", &self.frag_buf.len())
            .field("pending_len", &self.pending.len())
            .field("peer_closed", &self.peer_closed)
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

fn zeroize_ws_message(msg: &mut WsMessage) {
    match msg {
        WsMessage::Text(s) => s.zeroize(),
        WsMessage::Binary(b) | WsMessage::Ping(b) | WsMessage::Pong(b) => b.zeroize(),
        WsMessage::Close(_, reason) => reason.zeroize(),
    }
}

impl Drop for WsStreamDecoder {
    fn drop(&mut self) {
        self.buf.zeroize();
        self.frag_buf.zeroize();
        for msg in &mut self.pending {
            zeroize_ws_message(msg);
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
            peer_closed: false,
            poisoned: false,
        }
    }

    /// Returns `true` once a `Close` frame has been decoded from this peer direction.
    pub fn is_peer_closed(&self) -> bool {
        self.peer_closed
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
    /// - No data frames (`Text`/`Binary`/`Continuation`) permitted after a `Close` frame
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
                    if !self.buf.is_empty() {
                        self.buf.as_mut_slice().zeroize();
                        self.buf.clear();
                    }
                    self.cursor = 0;
                }
                Ok(out)
            }
            Err(err) => {
                for msg in &mut out {
                    zeroize_ws_message(msg);
                }
                self.buf.zeroize();
                self.frag_buf.zeroize();
                self.cursor = 0;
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
        if self.cursor < self.buf.len() {
            let already = self.feed(&[])?;
            if !already.is_empty() {
                let mut iter = already.into_iter();
                let first = iter.next().expect("non-empty vec");
                self.pending.extend(iter);
                return Ok(Some(first));
            }
        }

        let mut chunk = Zeroizing::new([0u8; 16 * 1024]);
        loop {
            let n = r.read(&mut chunk[..]).await?;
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
            if !self.buf.is_empty() {
                self.buf.as_mut_slice().zeroize();
                self.buf.clear();
            }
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
            if self.peer_closed
                && matches!(
                    opcode,
                    WsOpcode::Text | WsOpcode::Binary | WsOpcode::Continuation
                )
            {
                bail!("unexpected WebSocket data frame ({opcode:?}) received after Close frame");
            }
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

            let mut payload = Zeroizing::new(avail[header_len..total_frame_len].to_vec());
            if let Some(key) = mask_key {
                apply_ws_mask(&mut payload, key);
            }
            self.cursor += total_frame_len;

            match opcode {
                WsOpcode::Ping => out.push(WsMessage::Ping(std::mem::take(&mut *payload))),
                WsOpcode::Pong => out.push(WsMessage::Pong(std::mem::take(&mut *payload))),
                WsOpcode::Close => {
                    if payload.is_empty() {
                        self.peer_closed = true;
                        // [R7-H-L1] RFC 6455 §5.4: clear and zeroize any abandoned in-progress
                        // fragmented message on valid Close so clean EOF is not misreported as
                        // truncation and partial payload bytes do not linger in RAM.
                        self.frag_opcode = None;
                        self.frag_buf.zeroize();
                        self.frag_buf.clear();
                        out.push(WsMessage::Close(None, String::new()));
                    } else if payload.len() == 1 {
                        bail!("invalid 1-byte WebSocket Close frame payload");
                    } else {
                        let code = u16::from_be_bytes([payload[0], payload[1]]);
                        validate_wire_close_code(code)?;
                        let reason = std::str::from_utf8(&payload[2..])
                            .context("invalid UTF-8 in WebSocket Close frame reason")?
                            .to_string();
                        self.peer_closed = true;
                        self.frag_opcode = None;
                        self.frag_buf.zeroize();
                        self.frag_buf.clear();
                        out.push(WsMessage::Close(Some(code), reason));
                    }
                }
                WsOpcode::Text => {
                    if fin {
                        let text = String::from_utf8(std::mem::take(&mut *payload)).map_err(|e| {
                            let mut bytes = e.into_bytes();
                            bytes.zeroize();
                            anyhow!("invalid UTF-8 in WebSocket Text frame")
                        })?;
                        out.push(WsMessage::Text(text));
                    } else {
                        self.frag_opcode = Some(WsOpcode::Text);
                        self.frag_buf = std::mem::take(&mut *payload);
                    }
                }
                WsOpcode::Binary => {
                    if fin {
                        out.push(WsMessage::Binary(std::mem::take(&mut *payload)));
                    } else {
                        self.frag_opcode = Some(WsOpcode::Binary);
                        self.frag_buf = std::mem::take(&mut *payload);
                    }
                }
                WsOpcode::Continuation => {
                    self.frag_buf.extend_from_slice(&payload);
                    // `payload` is a `Zeroizing<Vec<u8>>` and is zeroized on every exit path.
                    if fin {
                        let frag_op = self.frag_opcode.take().expect("checked frag_opcode");
                        let mut full = Zeroizing::new(std::mem::take(&mut self.frag_buf));
                        match frag_op {
                            WsOpcode::Text => {
                                let text =
                                    String::from_utf8(std::mem::take(&mut *full)).map_err(|e| {
                                        let mut bytes = e.into_bytes();
                                        bytes.zeroize();
                                        anyhow!("invalid UTF-8 in fragmented WebSocket Text message")
                                    })?;
                                out.push(WsMessage::Text(text));
                            }
                            WsOpcode::Binary => {
                                out.push(WsMessage::Binary(std::mem::take(&mut *full)));
                            }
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

fn append_preview_bounded(preview: &mut String, preview_chars: &mut usize, s: &str) {
    if *preview_chars >= PREVIEW_MAX_CHARS {
        return;
    }
    let remaining = PREVIEW_MAX_CHARS - *preview_chars;
    for ch in s.chars().take(remaining) {
        preview.push(ch);
        *preview_chars += 1;
    }
}

fn extract_response_output_text(ev: &Value) -> Option<String> {
    let resp = ev.get("response").unwrap_or(ev);
    if let Some(s) = resp.get("output_text").and_then(Value::as_str)
        && !s.is_empty()
    {
        return Some(truncate_chars(s, PREVIEW_MAX_CHARS));
    }
    let output = resp.get("output").and_then(Value::as_array)?;
    let mut text = String::new();
    let mut text_chars = 0usize;
    for item in output {
        if text_chars >= PREVIEW_MAX_CHARS {
            break;
        }
        if let Some(parts) = item.get("content").and_then(Value::as_array) {
            for part in parts {
                if text_chars >= PREVIEW_MAX_CHARS {
                    break;
                }
                if let Some(s) = part.get("text").and_then(Value::as_str) {
                    append_preview_bounded(&mut text, &mut text_chars, s);
                }
            }
        } else if let Some(s) = item.get("text").and_then(Value::as_str) {
            append_preview_bounded(&mut text, &mut text_chars, s);
        }
    }
    if text.is_empty() { None } else { Some(text) }
}

/// Returns `true` iff `ev_type` is an authoritative OpenAI Responses lifecycle event whose
/// `response.model` and `response.id` metadata are trusted for turn attribution and continuity.
///
/// Shared between live WebSocket turn tracking ([`CodexWsTurnTracker`]) and offline receipt
/// continuity replay (`protocol.rs`) so both paths agree 100% on lifecycle membership including
/// `"response.queued"` (`[R13-WS-M6]`).
pub fn is_authoritative_response_lifecycle_event(ev_type: &str) -> bool {
    matches!(
        ev_type,
        "response.created"
            | "response.in_progress"
            | "response.queued"
            | "response.completed"
            | "response.done"
            | "response.failed"
            | "response.incomplete"
    )
}

/// Result of observing authoritative response ID fields (`/response/id` and top-level
/// `/response_id`) on an OpenAI Responses lifecycle event (`[R14-WS-M3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LifecycleResponseId {
    /// Neither `/response/id` nor top-level `/response_id` supplied a valid non-blank string ID
    /// (absent, `null`, non-string, empty, or whitespace-only), or the event carries an explicit
    /// non-lifecycle `"type"`.
    Absent,
    /// A single consistent, verbatim (non-blank, `<= MAX_ANCHOR_RESPONSE_ID_BYTES`) response ID
    /// was observed across `/response/id` and top-level `/response_id`.
    Valid(String),
    /// A present non-blank ID exceeded `MAX_ANCHOR_RESPONSE_ID_BYTES`, OR both `/response/id` and
    /// `/response_id` were present with differing verbatim values; callers MUST clear any retained
    /// anchor and latch invalidation fail-closed.
    Conflict,
}

fn observe_lifecycle_response_id_borrowed<'a>(
    val: &'a Value,
) -> std::result::Result<Option<&'a str>, ()> {
    let mut valid: Option<&'a str> = None;
    for field in [val.pointer("/response/id"), val.get("response_id")] {
        let Some(s) = field.and_then(Value::as_str) else {
            continue;
        };
        if s.is_empty() || s.trim().is_empty() {
            continue;
        }
        if s.len() > MAX_ANCHOR_RESPONSE_ID_BYTES {
            return Err(());
        }
        match valid {
            None => valid = Some(s),
            Some(prev) if prev == s => {}
            Some(_) => return Err(()),
        }
    }
    Ok(valid)
}

/// Shared lifecycle response-ID observation and conflict-detection rule for BOTH live WebSocket
/// turn tracking ([`CodexWsTurnTracker`]) and offline receipt replay (`protocol.rs`) (`[R14-WS-M3 / R15-WS-H1]`):
/// - Ignores events carrying an explicit non-lifecycle (or non-string/non-null) `"type"`.
/// - Inspects BOTH `/response/id` and top-level `/response_id`.
/// - Rejects non-string, empty, or whitespace-only IDs (treating them as [`LifecycleResponseId::Absent`]).
/// - Latches [`LifecycleResponseId::Conflict`] whenever an ID exceeds
///   `MAX_ANCHOR_RESPONSE_ID_BYTES` or `/response/id` and `/response_id` are both present and
///   differ verbatim.
pub fn observe_authoritative_lifecycle_response_id(val: &Value) -> LifecycleResponseId {
    if let Some(raw_type) = val.get("type")
        && !raw_type.is_null()
    {
        match raw_type.as_str() {
            Some(ev_type) if is_authoritative_response_lifecycle_event(ev_type) => {}
            _ => return LifecycleResponseId::Absent,
        }
    }
    match observe_lifecycle_response_id_borrowed(val) {
        Ok(None) => LifecycleResponseId::Absent,
        Ok(Some(id)) => LifecycleResponseId::Valid(id.to_string()),
        Err(()) => LifecycleResponseId::Conflict,
    }
}

/// Shared three-state lifecycle response-ID observation given an explicitly resolved event type
/// `ev_type` (e.g. from an SSE `event:` header or JSON `"type"` field) and event JSON `val`
/// (`[R15-WS-H1]`):
/// - Returns [`LifecycleResponseId::Absent`] if `ev_type` is not an authoritative OpenAI Responses
///   lifecycle event or if `val` carries an explicit non-lifecycle (or non-string/non-null) `"type"`.
/// - Otherwise delegates to [`observe_authoritative_lifecycle_response_id`], preserving
///   [`LifecycleResponseId::Conflict`] distinctly from [`LifecycleResponseId::Absent`] so offline
///   receipt replay latches conflicts identically to live WebSocket tracking.
pub fn observe_authoritative_lifecycle_response_id_for_type(
    ev_type: &str,
    val: &Value,
) -> LifecycleResponseId {
    if !is_authoritative_response_lifecycle_event(ev_type) {
        return LifecycleResponseId::Absent;
    }
    observe_authoritative_lifecycle_response_id(val)
}

/// Legacy two-state wrapper that extracts the exact verbatim (untrimmed, non-blank,
/// `<= MAX_ANCHOR_RESPONSE_ID_BYTES`) response ID across `/response/id` and top-level
/// `/response_id` from an authoritative OpenAI Responses lifecycle event, or `None` if `ev_type`
/// is not a lifecycle event, both fields are absent/`null`, either field is malformed, or the two
/// fields conflict (`[R13-WS-M6 / R14-WS-M3]`).
///
/// NOTE (`[R15-WS-H1]`): Because this helper collapses [`LifecycleResponseId::Conflict`] and
/// [`LifecycleResponseId::Absent`] into `None`, continuity-anchor and receipt-replay callers MUST
/// use [`observe_authoritative_lifecycle_response_id`] or
/// [`observe_authoritative_lifecycle_response_id_for_type`] directly and latch `Conflict` fail-closed.
pub fn extract_authoritative_lifecycle_response_id<'a>(
    ev_type: &str,
    val: &'a Value,
) -> Option<&'a str> {
    if !is_authoritative_response_lifecycle_event(ev_type) {
        return None;
    }
    if let Some(raw_type) = val.get("type")
        && !raw_type.is_null()
    {
        match raw_type.as_str() {
            Some(inner_type) if is_authoritative_response_lifecycle_event(inner_type) => {}
            _ => return None,
        }
    }
    observe_lifecycle_response_id_borrowed(val).ok().flatten()
}

/// Maps an OpenAI Responses / Codex WebSocket server event `(ev_type, val)` to its canonical
/// terminal event label and HTTP-equivalent status code (`200`, `206`, or `500`), or `None` if
/// the event is non-terminal.
///
/// Handles `"response.done"` identically to `"response.completed"`, inspecting embedded
/// `/response/status`, `/status`, `/response/error`, and `/error` so live WebSocket tracking and
/// offline receipt verification agree 100%. Distinguishes absent/`null` optional `status` from
/// present non-string, blank, or unrecognized `status` values (mapping any malformed/unrecognized
/// present `status` to `("malformed_status", 500)` instead of `200`).
pub fn map_codex_ws_terminal_event(ev_type: &str, val: &Value) -> Option<(&'static str, u16)> {
    match ev_type {
        "response.completed" | "response.done" => {
            let has_non_null_error = val.pointer("/response/error").is_some_and(|v| !v.is_null())
                || val.pointer("/error").is_some_and(|v| !v.is_null());
            let mut saw_failed = has_non_null_error;
            let mut saw_malformed = false;
            let mut saw_incomplete = false;
            for ptr in ["/response/status", "/status"] {
                let Some(raw_status) = val.pointer(ptr) else {
                    continue;
                };
                if raw_status.is_null() {
                    continue;
                }
                let Some(st_raw) = raw_status.as_str() else {
                    // Present non-string status (number, bool, array, object) is malformed!
                    saw_malformed = true;
                    continue;
                };
                let st = st_raw.trim();
                if st.is_empty() {
                    // Present blank/whitespace-only status is malformed!
                    saw_malformed = true;
                } else if st.eq_ignore_ascii_case("completed") {
                    // Valid completed status.
                } else if st.eq_ignore_ascii_case("failed")
                    || st.eq_ignore_ascii_case("cancelled")
                    || st.eq_ignore_ascii_case("canceled")
                {
                    saw_failed = true;
                } else if st.eq_ignore_ascii_case("incomplete")
                    || st.eq_ignore_ascii_case("in_progress")
                    || st.eq_ignore_ascii_case("queued")
                {
                    saw_incomplete = true;
                } else {
                    // Any unrecognized present status value fails closed as malformed.
                    saw_malformed = true;
                }
            }
            if saw_failed {
                Some(("response.failed", 500))
            } else if saw_malformed {
                Some(("malformed_status", 500))
            } else if saw_incomplete {
                Some(("response.incomplete", 206))
            } else if ev_type == "response.done" {
                Some(("response.done", 200))
            } else {
                Some(("response.completed", 200))
            }
        }
        "response.incomplete" => Some(("response.incomplete", 206)),
        "response.failed" => Some(("response.failed", 500)),
        "error" => Some(("error", 500)),
        _ => None,
    }
}

/// Tracks ONE client `response.create` / `response.append` turn on a Codex Responses WebSocket
/// connection, accumulating server JSON events into canonical NDJSON for attestation receipts.
#[derive(Clone, Default)]
pub struct CodexWsTurnTracker {
    ndjson: Vec<u8>,
    allow_empty_warmup: bool,
    model: Option<String>,
    observed_model_raw: Option<String>,
    observed_model_canonical: Option<String>,
    model_conflict: Option<String>,
    response_id: Option<String>,
    invalidated_response_id: bool,
    delta_text: String,
    delta_text_chars: usize,
    done_text: String,
    done_text_chars: usize,
    final_output_text: Option<String>,
    error_message: Option<String>,
    terminal_event: Option<String>,
}

impl fmt::Debug for CodexWsTurnTracker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodexWsTurnTracker")
            .field("ndjson_len", &self.ndjson.len())
            .field("allow_empty_warmup", &self.allow_empty_warmup)
            .field("model", &self.model)
            .field("has_model_conflict", &self.model_conflict.is_some())
            .field("has_response_id", &self.response_id.is_some())
            .field("invalidated_response_id", &self.invalidated_response_id)
            .field("delta_text_len", &self.delta_text.len())
            .field("done_text_len", &self.done_text.len())
            .field("has_final_output_text", &self.final_output_text.is_some())
            .field("has_error_message", &self.error_message.is_some())
            .field("terminal_event", &self.terminal_event)
            .finish()
    }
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
        if let Some(ref mut s) = self.observed_model_raw {
            s.zeroize();
        }
        if let Some(ref mut s) = self.observed_model_canonical {
            s.zeroize();
        }
        if let Some(ref mut s) = self.model_conflict {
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

    /// Creates a tracker configured with the turn's exact warmup permission (`allow_empty_warmup`,
    /// `false` on ordinary turns and `true` ONLY on attested Codex `generate: false` warmup turns)
    /// (`[R13-Pol-M4]`).
    pub fn new_with_warmup(allow_empty_warmup: bool) -> Self {
        let mut tracker = Self::default();
        tracker.allow_empty_warmup = allow_empty_warmup;
        tracker
    }

    /// Updates whether empty `response.completed`/`response.done` outputs may establish positive
    /// model attribution for an attested warmup turn (`[R13-Pol-M4]`).
    pub fn set_allow_empty_warmup(&mut self, allow_empty_warmup: bool) {
        self.allow_empty_warmup = allow_empty_warmup;
    }

    /// Returns whether empty warmup completions are permitted on this turn.
    pub fn allow_empty_warmup(&self) -> bool {
        self.allow_empty_warmup
    }

    fn observe_lifecycle_model(&mut self, raw: &str, credit_primary: bool) {
        if self.model_conflict.is_some() {
            return;
        }
        let m = raw.trim();
        if m.is_empty() {
            return;
        }
        let (canon, _) = crate::policy::canonicalize_model_id(m);
        if canon.is_empty() {
            return;
        }
        match self.observed_model_canonical.as_deref() {
            None => {
                self.observed_model_raw = Some(m.to_string());
                self.observed_model_canonical = Some(canon);
                if credit_primary {
                    self.model = Some(m.to_string());
                }
            }
            Some(existing_canon) if existing_canon == canon => {
                if credit_primary && self.model.is_none() {
                    self.model = Some(m.to_string());
                }
            }
            Some(_) => {
                let existing_raw = self.observed_model_raw.as_deref().unwrap_or("");
                let conflict = format!(
                    "conflicting WebSocket lifecycle response models: {existing_raw:?} vs {m:?}"
                );
                if let Some(ref mut prev) = self.model {
                    prev.zeroize();
                }
                self.model = None;
                self.model_conflict = Some(conflict);
            }
        }
    }

    /// Feeds one server WebSocket `Text` frame (JSON event) for the current turn.
    ///
    /// Returns `Ok(true)` once the turn reaches a terminal event (`"response.completed"`,
    /// `"response.done"`, `"response.failed"`, `"response.incomplete"`, or `"error"`).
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
        let is_lifecycle = is_authoritative_response_lifecycle_event(ev_type);

        // [R6-H-M10 / R11-WS-H1 / R11-WS-M6 / R12-WS-L1 / R13-Pol-M4] Accept authoritative
        // positive serving model ONLY from `/response/model` on OpenAI Responses lifecycle events
        // that pass `policy::is_valid_openai_responses_lifecycle_envelope_with_warmup` using this
        // turn's exact warmup permission (default `false`; `true` ONLY on attested warmup turns),
        // while still observing `/response/model` and top-level `/model` on any lifecycle event
        // for conflict detection.
        if is_lifecycle {
            let allow_positive_credit =
                crate::policy::is_valid_openai_responses_lifecycle_envelope_with_warmup(
                    &val,
                    self.allow_empty_warmup,
                );
            if let Some(m) = val.pointer("/response/model").and_then(Value::as_str) {
                self.observe_lifecycle_model(m, allow_positive_credit);
            }
            if let Some(m) = val.get("model").and_then(Value::as_str) {
                self.observe_lifecycle_model(m, false);
            }
        }

        // [A5-M9 / R13-WS-M6 / R14-WS-M3] Observe BOTH `/response/id` and top-level
        // `/response_id` ONLY on authoritative lifecycle events using the shared observation rule;
        // require verbatim byte-for-byte consistency across both fields and across the turn, and
        // latch `invalidated_response_id = true` + clear `response_id = None` on any conflicting,
        // malformed (non-string / blank / whitespace-only), or oversized lifecycle response ID.
        if is_lifecycle {
            match observe_authoritative_lifecycle_response_id_for_type(ev_type, &val) {
                LifecycleResponseId::Absent => {}
                LifecycleResponseId::Conflict => {
                    if let Some(ref mut prev) = self.response_id {
                        prev.zeroize();
                    }
                    self.response_id = None;
                    self.invalidated_response_id = true;
                }
                LifecycleResponseId::Valid(rid) => {
                    if !self.invalidated_response_id {
                        match self.response_id.as_deref() {
                            None => {
                                self.response_id = Some(rid);
                            }
                            Some(existing) if existing == rid => {}
                            Some(_) => {
                                if let Some(ref mut prev) = self.response_id {
                                    prev.zeroize();
                                }
                                self.response_id = None;
                                self.invalidated_response_id = true;
                            }
                        }
                    }
                }
            }
        }

        // [R11-WS-L10] Cap each preview buffer incrementally to `PREVIEW_MAX_CHARS` as text
        // arrives so large multi-megabyte turns never retain redundant plaintext copies alongside
        // canonical NDJSON.
        match ev_type {
            "response.output_text.delta" => {
                if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                    append_preview_bounded(&mut self.delta_text, &mut self.delta_text_chars, delta);
                }
            }
            "response.output_text.done" => {
                if let Some(text) = val.get("text").and_then(Value::as_str) {
                    append_preview_bounded(&mut self.done_text, &mut self.done_text_chars, text);
                }
            }
            _ => {
                if let Some((terminal, _code)) = map_codex_ws_terminal_event(ev_type, &val) {
                    match terminal {
                        "response.completed" | "response.done" | "response.incomplete" => {
                            if let Some(out) = extract_response_output_text(&val) {
                                self.final_output_text = Some(out);
                            }
                        }
                        "response.failed" | "error" => {
                            if let Some(msg) = val
                                .pointer("/response/error/message")
                                .or_else(|| val.pointer("/error/message"))
                                .or_else(|| val.get("message"))
                                .and_then(Value::as_str)
                            {
                                let max_err_chars =
                                    PREVIEW_MAX_CHARS.saturating_sub("[error] ".len());
                                self.error_message = Some(truncate_chars(msg, max_err_chars));
                            }
                        }
                        _ => {}
                    }
                    self.terminal_event = Some(terminal.to_string());
                }
            }
        }

        Ok(self.terminal_event.is_some())
    }

    pub fn is_complete(&self) -> bool {
        self.terminal_event.is_some()
    }

    pub fn response_model(&self) -> Option<&str> {
        if self.model_conflict.is_some() {
            None
        } else {
            self.model.as_deref()
        }
    }

    /// Returns a diagnostic description if two authoritative lifecycle events reported conflicting
    /// response models during this turn.
    pub fn model_conflict(&self) -> Option<&str> {
        self.model_conflict.as_deref()
    }

    pub fn response_id(&self) -> Option<&str> {
        if self.invalidated_response_id {
            None
        } else {
            self.response_id.as_deref()
        }
    }

    /// Returns `true` if a conflicting or oversized lifecycle `response.id` invalidated continuity
    /// anchoring for this turn; callers MUST treat `response_id() == None` as authoritative absence
    /// rather than re-scraping the receipt body.
    pub fn response_id_invalidated(&self) -> bool {
        self.invalidated_response_id
    }

    pub fn is_response_id_invalidated(&self) -> bool {
        self.invalidated_response_id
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
            Some("response.completed" | "response.done") => 200,
            Some("response.incomplete") => 206,
            Some("response.failed" | "error" | "malformed_status") => 500,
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

    #[test]
    fn v6_mask_reconstructs_exact_client_text_frame() -> Result<()> {
        let key = sample_ws_mask_key()?;
        let mut changed = key;
        changed[0] ^= 1;
        for len in [0, 1, 125, 126, 65535, 65536] {
            let text = "a".repeat(len);
            let msg = WsMessage::Text(text.clone());
            let wire = encode_ws_message_with_mask(&msg, key)?;
            assert_eq!(wire[0], 0x81);
            let prefix = match len {
                0..=125 => 2,
                126..=65535 => 4,
                _ => 10,
            };
            assert_eq!(&wire[prefix..prefix + 4], &key);
            let decoded: Vec<_> = wire[prefix + 4..]
                .iter()
                .enumerate()
                .map(|(i, b)| b ^ key[i % 4])
                .collect();
            assert_eq!(decoded, text.as_bytes());
            assert_eq!(encode_ws_message_with_mask(&msg, key)?, wire);
            assert_ne!(encode_ws_message_with_mask(&msg, changed)?, wire);
        }
        Ok(())
    }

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

    #[test]
    fn codex_ws_turn_tracker_bounds_response_id_length() {
        // [R4-M1] Exact 512-byte response.id is accepted; 513-byte response.id is ignored.
        let ok_id = "r".repeat(MAX_ANCHOR_RESPONSE_ID_BYTES);
        let ok_ev = serde_json::json!({
            "type": "response.completed",
            "response": { "id": ok_id, "model": "gpt-6.2-astra", "output": [] }
        })
        .to_string();
        let mut tracker_ok = CodexWsTurnTracker::new();
        tracker_ok.feed_server_text(&ok_ev).unwrap();
        assert_eq!(tracker_ok.response_id(), Some(ok_id.as_str()));

        let too_long_id = "r".repeat(MAX_ANCHOR_RESPONSE_ID_BYTES + 1);
        let long_ev = serde_json::json!({
            "type": "response.completed",
            "response": { "id": too_long_id, "model": "gpt-6.2-astra", "output": [] }
        })
        .to_string();
        let mut tracker_long = CodexWsTurnTracker::new();
        tracker_long.feed_server_text(&long_ev).unwrap();
        assert_eq!(
            tracker_long.response_id(),
            None,
            "CodexWsTurnTracker MUST ignore response.id > MAX_ANCHOR_RESPONSE_ID_BYTES"
        );
    }

    #[test]
    fn test_a5_m3_ws_oauth_code_and_code_verifier_rejection() {
        let ok_req = concat!(
            "GET /backend-api/codex/responses?encode=true&codec=json HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "\r\n",
        );
        assert!(parse_and_split_ws_upgrade(ok_req.as_bytes(), "chatgpt.com").is_ok());

        for (target, secret_val) in [
            ("/backend-api/codex/responses?code=OAUTH_WS_SECRET_CODE_777", "OAUTH_WS_SECRET_CODE_777"),
            ("/backend-api/codex/responses?CODE=OAUTH_WS_SECRET_CODE_777", "OAUTH_WS_SECRET_CODE_777"),
            ("/backend-api/codex/responses?%63%6f%64%65=OAUTH_WS_SECRET_CODE_777", "OAUTH_WS_SECRET_CODE_777"),
            ("/backend-api/codex/responses?code_verifier=PKCE_WS_SECRET_888", "PKCE_WS_SECRET_888"),
            ("/backend-api/codex/responses?Code_Verifier=PKCE_WS_SECRET_888", "PKCE_WS_SECRET_888"),
            ("/backend-api/codex/responses?%63ode_%76erifier=PKCE_WS_SECRET_888", "PKCE_WS_SECRET_888"),
        ] {
            let raw = format!(
                "GET {target} HTTP/1.1\r\n\
                 Host: chatgpt.com\r\n\
                 Connection: Upgrade\r\n\
                 Upgrade: websocket\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 \r\n"
            );
            let err = parse_and_split_ws_upgrade(raw.as_bytes(), "chatgpt.com")
                .expect_err(&format!("WS upgrade must reject {target:?}"));
            assert!(
                !format!("{err:#}").contains(secret_val),
                "WS upgrade error MUST NOT echo secret parameter value: {err:#}"
            );

            let mut masked = raw.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            let v_err = validate_ws_upgrade_layout(&layout, "chatgpt.com")
                .expect_err(&format!("Verifier WS layout must reject {target:?}"));
            assert!(
                !format!("{v_err:#}").contains(secret_val),
                "Verifier WS layout error MUST NOT echo secret parameter value: {v_err:#}"
            );
        }
    }

    #[test]
    fn test_a5_m8_ws_101_sec_websocket_protocol_validation() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";

        let make_101 = |extra_headers: &str| -> Vec<u8> {
            format!(
                "HTTP/1.1 101 Switching Protocols\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Accept: {accept}\r\n\
                 {extra_headers}\
                 \r\n"
            )
            .into_bytes()
        };

        // 1. Default parse_and_verify_ws_101 (no offered protocols) rejects ANY Sec-WebSocket-Protocol.
        assert!(parse_and_verify_ws_101(&make_101("Sec-WebSocket-Protocol: realtime\r\n"), key).is_err());
        assert!(parse_and_verify_ws_101(&make_101("Sec-WebSocket-Protocol: \r\n"), key).is_err());

        // 2. Duplicate Sec-WebSocket-Protocol headers are always rejected.
        let offered = vec!["realtime".to_string(), "chat.v1".to_string()];
        let dup_101 = make_101("Sec-WebSocket-Protocol: realtime\r\nSec-WebSocket-Protocol: realtime\r\n");
        assert!(parse_and_verify_ws_101_with_protocols(&dup_101, key, &offered).is_err());

        // 3. Exact single matching offered protocol succeeds.
        let ok_101 = make_101("Sec-WebSocket-Protocol: realtime\r\n");
        let parsed = parse_and_verify_ws_101_with_protocols(&ok_101, key, &offered)
            .expect("exact offered protocol must succeed")
            .expect("complete 101");
        assert_eq!(parsed.negotiated_protocol(), Some("realtime"));

        // 4. Omitted Sec-WebSocket-Protocol is permitted even when protocols were offered.
        let no_proto = make_101("");
        let parsed_none = parse_and_verify_ws_101_with_protocols(&no_proto, key, &offered)
            .expect("omitted protocol must succeed")
            .expect("complete 101");
        assert_eq!(parsed_none.negotiated_protocol(), None);

        // 5. Unoffered, case-mismatched, comma-list, empty, or non-tchar values are rejected.
        for bad_hdr in [
            "Sec-WebSocket-Protocol: other\r\n",
            "Sec-WebSocket-Protocol: REALTIME\r\n",
            "Sec-WebSocket-Protocol: realtime, chat.v1\r\n",
            "Sec-WebSocket-Protocol: \r\n",
            "Sec-WebSocket-Protocol: real time\r\n",
        ] {
            assert!(
                parse_and_verify_ws_101_with_protocols(&make_101(bad_hdr), key, &offered).is_err(),
                "must reject invalid/unmatched Sec-WebSocket-Protocol header: {bad_hdr:?}"
            );
        }
    }

    #[test]
    fn test_a5_m9_codex_ws_turn_tracker_response_id_lifecycle_and_invalidation() {
        // 1. Non-lifecycle events carrying /response/id MUST NOT set or overwrite response_id.
        let mut t_non_lifecycle = CodexWsTurnTracker::new();
        t_non_lifecycle
            .feed_server_text(r#"{"type":"codex.rate_limits","response":{"id":"spoof_1"}}"#)
            .unwrap();
        assert_eq!(t_non_lifecycle.response_id(), None);
        t_non_lifecycle
            .feed_server_text(r#"{"type":"response.output_text.delta","delta":"hi","response":{"id":"spoof_2"}}"#)
            .unwrap();
        assert_eq!(t_non_lifecycle.response_id(), None);
        t_non_lifecycle
            .feed_server_text(r#"{"type":"response.created","response":{"id":"resp_real","model":"gpt-6.2-astra"}}"#)
            .unwrap();
        assert_eq!(t_non_lifecycle.response_id(), Some("resp_real"));
        // Subsequent non-lifecycle event with different /response/id must NOT overwrite or poison.
        t_non_lifecycle
            .feed_server_text(r#"{"type":"response.output_item.added","response":{"id":"spoof_3"}}"#)
            .unwrap();
        assert_eq!(t_non_lifecycle.response_id(), Some("resp_real"));
        assert!(!t_non_lifecycle.is_response_id_invalidated());
        t_non_lifecycle
            .feed_server_text(r#"{"type":"response.in_progress","response":{"id":"resp_real"}}"#)
            .unwrap();
        let done_completed = t_non_lifecycle
            .feed_server_text(r#"{"type":"response.completed","response":{"id":"resp_real"}}"#)
            .unwrap();
        assert!(done_completed);
        assert_eq!(t_non_lifecycle.response_id(), Some("resp_real"));
        assert!(!t_non_lifecycle.is_response_id_invalidated());
        assert!(!t_non_lifecycle.response_id_invalidated());

        // `response.done` is also a terminal lifecycle event preserving consistent response_id.
        let mut t_done = CodexWsTurnTracker::new();
        assert!(!t_done
            .feed_server_text(r#"{"type":"response.created","response":{"id":"resp_real"}}"#)
            .unwrap());
        assert!(t_done
            .feed_server_text(r#"{"type":"response.done","response":{"id":"resp_real","status":"completed"}}"#)
            .unwrap());
        assert_eq!(t_done.response_id(), Some("resp_real"));
        assert!(!t_done.response_id_invalidated());

        // 2. Conflicting lifecycle response_ids latch invalidated_response_id = true and clear ID.
        let mut t_conflict = CodexWsTurnTracker::new();
        t_conflict
            .feed_server_text(r#"{"type":"response.created","response":{"id":"resp_first"}}"#)
            .unwrap();
        assert_eq!(t_conflict.response_id(), Some("resp_first"));
        t_conflict
            .feed_server_text(r#"{"type":"response.in_progress","response":{"id":"resp_second"}}"#)
            .unwrap();
        assert_eq!(t_conflict.response_id(), None);
        assert!(t_conflict.is_response_id_invalidated());
        // Later lifecycle event cannot un-invalidate it.
        t_conflict
            .feed_server_text(r#"{"type":"response.completed","response":{"id":"resp_first"}}"#)
            .unwrap();
        assert_eq!(t_conflict.response_id(), None);
        assert!(t_conflict.is_response_id_invalidated());

        // 3. Oversized lifecycle response_id (> 512 B) after a valid one clears and latches invalidation.
        let mut t_oversized = CodexWsTurnTracker::new();
        t_oversized
            .feed_server_text(r#"{"type":"response.created","response":{"id":"resp_ok"}}"#)
            .unwrap();
        assert_eq!(t_oversized.response_id(), Some("resp_ok"));
        let too_long = "z".repeat(MAX_ANCHOR_RESPONSE_ID_BYTES + 1);
        t_oversized
            .feed_server_text(
                &serde_json::json!({
                    "type": "response.in_progress",
                    "response": { "id": too_long }
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(t_oversized.response_id(), None);
        assert!(t_oversized.is_response_id_invalidated());
        t_oversized
            .feed_server_text(r#"{"type":"response.completed","response":{"id":"resp_ok"}}"#)
            .unwrap();
        assert_eq!(t_oversized.response_id(), None);
        assert!(t_oversized.is_response_id_invalidated());
    }

    #[test]
    fn test_a5_m10_ws_stream_decoder_slice_zeroize_on_drain_retains_capacity() {
        let mut dec = WsStreamDecoder::new(false);
        let large_msg = "X".repeat(128 * 1024);
        let large_frame = encode_ws_message(&WsMessage::Text(large_msg.clone()), false).unwrap();
        let msgs = dec.feed(&large_frame).unwrap();
        assert_eq!(msgs, vec![WsMessage::Text(large_msg)]);
        assert!(dec.buf.is_empty());
        assert_eq!(dec.cursor, 0);
        let cap_after_large = dec.buf.capacity();
        assert!(cap_after_large >= 128 * 1024);

        // Empty drains and many small frames reuse buffer cleanly with slice-only zeroize.
        assert!(dec.feed(&[]).unwrap().is_empty());
        let small = encode_ws_message(&WsMessage::Text("hi".to_string()), false).unwrap();
        for _ in 0..200 {
            let out = dec.feed(&small).unwrap();
            assert_eq!(out, vec![WsMessage::Text("hi".to_string())]);
            assert!(dec.buf.is_empty());
            assert_eq!(dec.cursor, 0);
        }
        assert_eq!(dec.buf.capacity(), cap_after_large);
        drop(dec);
    }

    #[test]
    fn test_a5_m11_ws_validate_layout_linear_dense_secret_spans() {
        let mut raw = String::from(
            "GET /backend-api/codex/responses HTTP/1.1\r\n\
             Host: chatgpt.com\r\n\
             Connection: Upgrade\r\n\
             Upgrade: websocket\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
        );
        let mut secret_hdrs = 0usize;
        while raw.len() < 15_500 {
            raw.push_str(&format!("X-Api-Key: wssec{secret_hdrs:04}\r\n"));
            secret_hdrs += 1;
        }
        raw.push_str("\r\n");

        let split = parse_and_split_ws_upgrade(raw.as_bytes(), "chatgpt.com")
            .expect("dense secret-header WS upgrade Record 0 should validate in O(N)");
        assert_eq!(split.record0_layout.secret_spans.len(), secret_hdrs);
        let validated = validate_ws_upgrade_layout(&split.record0_layout, "chatgpt.com")
            .expect("Verifier O(N) WS upgrade validation should succeed");
        assert_eq!(validated.secret_header_names.len(), secret_hdrs);

        let mut bad_nul = split.record0_layout.clone();
        bad_nul.masked_inner_plaintext[0] = 0;
        assert!(validate_ws_upgrade_layout(&bad_nul, "chatgpt.com").is_err());

        let mut bad_overlap = split.record0_layout.clone();
        bad_overlap.secret_spans[0].start -= 2;
        bad_overlap.masked_inner_plaintext
            [bad_overlap.secret_spans[0].start..bad_overlap.secret_spans[0].end]
            .fill(0);
        assert!(validate_ws_upgrade_layout(&bad_overlap, "chatgpt.com").is_err());
    }

    #[test]
    fn test_r6_h1_m10_m11_codex_ws_tracker_lifecycle_model_and_response_done() {
        // 1. [R6-H-M10] Non-lifecycle events MUST NOT set or overwrite response_model.
        let mut t = CodexWsTurnTracker::new();
        t.feed_server_text(r#"{"type":"codex.rate_limits","model":"spoofed-low","response":{"model":"spoofed-nested"}}"#)
            .unwrap();
        assert_eq!(t.response_model(), None);
        assert_eq!(t.model_conflict(), None);

        t.feed_server_text(
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-6.2-astra","status":"in_progress"}}"#,
        )
        .unwrap();
        assert_eq!(t.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t.model_conflict(), None);

        // Non-lifecycle event with a different model MUST be ignored (no overwrite, no false conflict).
        t.feed_server_text(
            r#"{"type":"response.output_text.delta","delta":"hi","model":"spoofed-delta"}"#,
        )
        .unwrap();
        assert_eq!(t.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t.model_conflict(), None);

        // Authoritative lifecycle event with conflicting model latches conflict & clears model.
        let mut t_conflict = CodexWsTurnTracker::new();
        t_conflict
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-6.2-astra"}}"#,
            )
            .unwrap();
        assert!(t_conflict
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-4o-mini","status":"completed"}}"#,
            )
            .unwrap());
        assert_eq!(t_conflict.response_model(), None);
        assert!(
            t_conflict
                .model_conflict()
                .is_some_and(|c| c.contains("gpt-6.2-astra") && c.contains("gpt-4o-mini"))
        );

        // 2. [R6-H-H1] `response_id_invalidated()` reports authoritative absence on conflict/oversize.
        let mut t_inv = CodexWsTurnTracker::new();
        t_inv
            .feed_server_text(r#"{"type":"response.created","response":{"id":"resp_a"}}"#)
            .unwrap();
        assert!(!t_inv.response_id_invalidated());
        t_inv
            .feed_server_text(r#"{"type":"response.completed","response":{"id":"resp_b"}}"#)
            .unwrap();
        assert!(t_inv.response_id_invalidated());
        assert_eq!(t_inv.response_id(), None);

        // 3. [R6-H-M11] `response.done` handles completed / failed / cancelled / incomplete identically to `response.completed`.
        let mut t_done_ok = CodexWsTurnTracker::new();
        assert!(t_done_ok
            .feed_server_text(
                r#"{"type":"response.done","response":{"id":"resp_ok","model":"gpt-6.2-astra","status":"completed","output_text":"done text"}}"#
            )
            .unwrap());
        assert!(t_done_ok.is_complete());
        assert_eq!(t_done_ok.terminal_event_type(), Some("response.done"));
        assert_eq!(t_done_ok.status_code_equivalent(), 200);
        assert_eq!(t_done_ok.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t_done_ok.response_text_preview(), "done text");

        for bad_status in ["failed", "cancelled"] {
            let mut t_done_fail = CodexWsTurnTracker::new();
            let ev = serde_json::json!({
                "type": "response.done",
                "response": {
                    "id": "resp_fail",
                    "model": "gpt-6.2-astra",
                    "status": bad_status,
                    "error": { "message": "upstream aborted" }
                }
            })
            .to_string();
            assert!(t_done_fail.feed_server_text(&ev).unwrap());
            assert_eq!(t_done_fail.terminal_event_type(), Some("response.failed"));
            assert_eq!(t_done_fail.status_code_equivalent(), 500);
            assert_eq!(t_done_fail.response_text_preview(), "[error] upstream aborted");
        }

        for inc_status in ["incomplete", "in_progress", "queued"] {
            let mut t_done_inc = CodexWsTurnTracker::new();
            let ev = serde_json::json!({
                "type": "response.done",
                "response": {
                    "id": "resp_inc",
                    "model": "gpt-6.2-astra",
                    "status": inc_status,
                    "output_text": "partial"
                }
            })
            .to_string();
            assert!(t_done_inc.feed_server_text(&ev).unwrap());
            assert_eq!(t_done_inc.terminal_event_type(), Some("response.incomplete"));
            assert_eq!(t_done_inc.status_code_equivalent(), 206);
        }

        // `response.completed` with embedded `status: "failed"` also maps to failed (500).
        let mut t_comp_fail = CodexWsTurnTracker::new();
        assert!(t_comp_fail
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_cf","status":"failed","error":{"message":"boom"}}}"#
            )
            .unwrap());
        assert_eq!(t_comp_fail.terminal_event_type(), Some("response.failed"));
        assert_eq!(t_comp_fail.status_code_equivalent(), 500);
    }

    #[test]
    fn test_r6_m8_m9_l1_l2_l7_l10_ws_subprotocol_digests_close_latch_and_debug() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = compute_ws_accept_key(key);

        // 1. [R6-H-M8] Privacy-preserving SHA-384 subprotocol offer verification works even when
        //    Sec-WebSocket-Protocol is ZK-masked in Record 0!
        let raw_upgrade = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.sk-proj-secret12345\r\n",
            "\r\n",
        );
        let digests_from_raw =
            extract_offered_ws_protocol_sha384s_from_raw_head(raw_upgrade.as_bytes()).unwrap();
        let split = parse_and_split_ws_upgrade(raw_upgrade.as_bytes(), "chatgpt.com").unwrap();
        let digests_from_split = extract_offered_ws_protocol_sha384s_from_split(&split);
        let digests_from_hdrs = extract_offered_ws_protocol_sha384s(&[(
            "Sec-WebSocket-Protocol".into(),
            "realtime, openai-insecure-api-key.sk-proj-secret12345".into(),
        )]);
        assert_eq!(digests_from_raw.len(), 2);
        assert_eq!(digests_from_raw, digests_from_split);
        assert_eq!(digests_from_raw, digests_from_hdrs);

        // Also works on a Record0Layout-masked head where Authorization contains 0x00 masked bytes
        // while Sec-WebSocket-Protocol itself is unmasked, and rejects masked Sec-WebSocket-Protocol.
        let masked_other_hdr = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Authorization: Bearer \0\0\0\0\0\0\r\n",
            "Sec-WebSocket-Protocol: realtime\r\n",
            "\r\n",
        );
        assert_eq!(
            extract_offered_ws_protocol_sha384s_from_raw_head(masked_other_hdr.as_bytes()).unwrap(),
            vec![hash_ws_protocol_token_sha384("realtime")]
        );
        assert!(
            extract_offered_ws_protocol_sha384s_from_raw_head(
                &split.record0_layout.masked_inner_plaintext[..split.record0_layout.header_len]
            )
            .is_err(),
            "masked Sec-WebSocket-Protocol containing 0x00 must not silently parse"
        );

        let resp_ok = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             Sec-WebSocket-Protocol: realtime\r\n\
             \r\n"
        );
        let parsed_101 = parse_and_verify_ws_101_with_protocol_digests(
            resp_ok.as_bytes(),
            key,
            &digests_from_raw,
        )
        .unwrap()
        .expect("valid negotiated subprotocol");
        assert_eq!(parsed_101.negotiated_protocol(), Some("realtime"));

        // Unoffered protocol rejected.
        let resp_bad = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             Sec-WebSocket-Protocol: unoffered\r\n\
             \r\n"
        );
        assert!(
            parse_and_verify_ws_101_with_protocol_digests(
                resp_bad.as_bytes(),
                key,
                &digests_from_raw
            )
            .is_err()
        );

        // 2. [R6-H-L1] Incremental 101 parser finds \r\n\r\n split across 1-byte appends without rescanning.
        let mut inc_buf = Vec::new();
        let mut scan_off = 0usize;
        let mut got_inc = None;
        for &b in resp_ok.as_bytes() {
            inc_buf.push(b);
            if let Some(p) = parse_and_verify_ws_101_with_protocol_digests_incremental(
                &inc_buf,
                key,
                &digests_from_raw,
                &mut scan_off,
            )
            .unwrap()
            {
                got_inc = Some(p);
                break;
            }
        }
        assert_eq!(got_inc.unwrap().negotiated_protocol(), Some("realtime"));

        // 3. [R6-H-L2] WebSocket 101 MUST reject Content-Length: 0 (RFC 9110 §8.6).
        let resp_cl0 = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             Content-Length: 0\r\n\
             \r\n"
        );
        assert!(parse_and_verify_ws_101(resp_cl0.as_bytes(), key).is_err());

        // 4. [R6-H-M9] WsStreamDecoder rejects ANY data frame after Close (even in the same batch!).
        let close_frame = encode_ws_message(&WsMessage::Close(Some(1000), "bye".into()), false).unwrap();
        let text_frame = encode_ws_message(
            &WsMessage::Text(r#"{"type":"response.completed"}"#.into()),
            false,
        )
        .unwrap();
        let mut batched = close_frame.clone();
        batched.extend_from_slice(&text_frame);
        let mut dec_batch = WsStreamDecoder::new(false);
        assert!(
            dec_batch.feed(&batched).is_err(),
            "R6-H-M9: Text frame batched after Close MUST fail closed"
        );
        // Also fails when split across separate feed() calls.
        let mut dec_split = WsStreamDecoder::new(false);
        let msgs = dec_split.feed(&close_frame).unwrap();
        assert_eq!(msgs, vec![WsMessage::Close(Some(1000), "bye".into())]);
        assert!(dec_split.is_peer_closed());
        assert!(
            dec_split.feed(&text_frame).is_err(),
            "R6-H-M9: Text frame in subsequent read after Close MUST fail closed"
        );

        // 5. [R6-H-L7] Redacted Debug on Ws101Response, CodexWsTurnTracker, and WsStreamDecoder.
        let ws101_dbg = format!("{parsed_101:?}");
        assert!(!ws101_dbg.contains(&accept));
        assert!(ws101_dbg.contains("header_count"));

        let mut tracker_dbg = CodexWsTurnTracker::new();
        tracker_dbg
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_secret_id","model":"gpt-6.2-astra","output_text":"PRIVATE_WS_ANSWER_999"}}"#,
            )
            .unwrap();
        let td = format!("{tracker_dbg:?}");
        assert!(!td.contains("PRIVATE_WS_ANSWER_999"));
        assert!(!td.contains("resp_secret_id"));

        // 6. [R6-H-L10] Invalid bracketed IPv6 host rejected in WS upgrade.
        let bad_v6_ws = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: [::::]\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "\r\n",
        );
        assert!(parse_and_split_ws_upgrade(bad_v6_ws.as_bytes(), "[::::]").is_err());
    }

    #[tokio::test]
    async fn test_r7_m5_m7_l1_l2_ws_protocol_binding_malformed_status_close_frag_and_redaction() {
        use tokio::io::AsyncWriteExt as _;

        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = compute_ws_accept_key(key);

        // 1. [R7-H-M5] Record 0 with masked Sec-WebSocket-Protocol rejects echoed 101 subprotocol
        //    on the Verifier side, while still accepting 101 with NO echoed subprotocol.
        let raw_with_proto = concat!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n",
            "Host: chatgpt.com\r\n",
            "Connection: Upgrade\r\n",
            "Upgrade: websocket\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.sk-proj-secret12345\r\n",
            "\r\n",
        );
        let split_masked =
            parse_and_split_ws_upgrade(raw_with_proto.as_bytes(), "chatgpt.com").unwrap();
        assert!(record0_has_masked_ws_protocol(&split_masked.record0_layout));
        assert!(
            verified_offered_ws_protocol_sha384s_for_record0(&split_masked.record0_layout)
                .unwrap()
                .is_empty()
        );
        let resp_echo = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             Sec-WebSocket-Protocol: realtime\r\n\
             \r\n"
        );
        let mut off = 0usize;
        assert!(
            parse_and_verify_ws_101_for_record0_incremental(
                resp_echo.as_bytes(),
                &split_masked.record0_layout,
                key,
                &mut off,
            )
            .is_err(),
            "R7-H-M5: Verifier must reject echoed Sec-WebSocket-Protocol when offer is masked in Record 0"
        );
        let resp_no_proto = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\
             \r\n"
        );
        let mut off2 = 0usize;
        assert!(
            parse_and_verify_ws_101_for_record0_incremental(
                resp_no_proto.as_bytes(),
                &split_masked.record0_layout,
                key,
                &mut off2,
            )
            .unwrap()
            .is_some(),
            "R7-H-M5: 101 without echoed Sec-WebSocket-Protocol must succeed"
        );
        // Unmasked raw upgrade head helper (used by agy_proxy) extracts key + digests cleanly.
        let (extracted_key, extracted_digests) =
            extract_ws_key_and_protocol_digests_from_raw_head(raw_with_proto.as_bytes()).unwrap();
        assert_eq!(extracted_key, key);
        assert_eq!(extracted_digests.len(), 2);

        // 2. [R7-H-M7] Present non-string, blank, or unrecognized status maps to ("malformed_status", 500),
        //    while absent or null optional status still maps to 200.
        for ok_ev in [
            serde_json::json!({"type": "response.completed", "response": {"id": "r1"}}),
            serde_json::json!({"type": "response.completed", "response": {"id": "r1", "status": null}}),
            serde_json::json!({"type": "response.done", "response": {"id": "r1", "status": "completed"}}),
        ] {
            let ev_type = ok_ev["type"].as_str().unwrap();
            let (_, code) = map_codex_ws_terminal_event(ev_type, &ok_ev).unwrap();
            assert_eq!(code, 200);
        }
        for bad_ev in [
            serde_json::json!({"type": "response.completed", "response": {"status": ""}}),
            serde_json::json!({"type": "response.completed", "response": {"status": "   "}}),
            serde_json::json!({"type": "response.done", "response": {"status": 123}}),
            serde_json::json!({"type": "response.done", "response": {"status": true}}),
            serde_json::json!({"type": "response.completed", "response": {"status": {}}}),
            serde_json::json!({"type": "response.done", "status": []}),
            serde_json::json!({"type": "response.done", "response": {"status": "unexpected_state"}}),
            serde_json::json!({"type": "response.completed", "response": {"status": "completed"}, "status": ""}),
        ] {
            let ev_type = bad_ev["type"].as_str().unwrap();
            assert_eq!(
                map_codex_ws_terminal_event(ev_type, &bad_ev),
                Some(("malformed_status", 500)),
                "R7-H-M7: malformed/unrecognized status must map to (malformed_status, 500): {bad_ev}"
            );
            let mut tracker = CodexWsTurnTracker::new();
            assert!(tracker.feed_server_text(&bad_ev.to_string()).unwrap());
            assert_eq!(tracker.terminal_event_type(), Some("malformed_status"));
            assert_eq!(tracker.status_code_equivalent(), 500);
        }

        // 3. [R7-H-L1] Valid Close during an in-progress fragmented message clears & zeroizes
        //    frag_opcode/frag_buf so subsequent clean EOF returns Ok(None) instead of truncation.
        let mut frag_start_frame = vec![0x01u8, 0x05u8]; // FIN=0, Text, len=5
        frag_start_frame.extend_from_slice(b"hello");
        let close_frame =
            encode_ws_message(&WsMessage::Close(Some(1000), "done".into()), false).unwrap();

        let (mut writer, mut reader) = tokio::io::duplex(256);
        writer.write_all(&frag_start_frame).await.unwrap();
        writer.write_all(&close_frame).await.unwrap();
        drop(writer);

        let mut dec = WsStreamDecoder::new(false);
        let first = dec.read_next_message(&mut reader).await.unwrap();
        assert_eq!(first, Some(WsMessage::Close(Some(1000), "done".into())));
        assert!(
            !dec.has_buffered_incomplete(),
            "R7-H-L1: abandoned fragmentation state must be cleared on valid Close"
        );
        assert!(
            dec.read_next_message(&mut reader).await.unwrap().is_none(),
            "R7-H-L1: clean EOF after valid Close mid-fragmentation must return Ok(None)"
        );

        // 4. [R7-H-L2] validate_ws_upgrade_layout MUST NOT echo rejected Authorization prefix bytes.
        let leaked_prefix = "Token WS_SECRET_PREFIX_999 ";
        let mut masked = format!(
            "GET /backend-api/codex/responses HTTP/1.1\r\n\
             Host: chatgpt.com\r\n\
             Connection: Upgrade\r\n\
             Upgrade: websocket\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {key}\r\n\
             Authorization: {leaked_prefix}"
        )
        .into_bytes();
        let span_start = masked.len();
        masked.extend_from_slice(&[0u8; 8]);
        let span_end = masked.len();
        masked.extend_from_slice(b"\r\n\r\n");
        let header_len = masked.len();
        masked.push(CONTENT_APPLICATION_DATA);
        let bad_layout = Record0Layout {
            header_len,
            secret_spans: vec![SecretSpan {
                header_name: "authorization".into(),
                start: span_start,
                end: span_end,
            }],
            masked_inner_plaintext: masked,
        };
        let err = validate_ws_upgrade_layout(&bad_layout, "chatgpt.com")
            .expect_err("disallowed Authorization prefix must fail validation");
        let err_msg = format!("{err:#}");
        assert!(
            !err_msg.contains("WS_SECRET_PREFIX_999") && !err_msg.contains("Token "),
            "R7-H-L2: WS validation error must NEVER echo rejected Authorization prefix bytes: {err_msg}"
        );
        assert!(err_msg.contains("disallowed public prefix"));
    }

    #[test]
    fn test_r8_ws_m2_m3_raw_101_secret_headers_and_multi_protocol_leak_scan() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = compute_ws_accept_key(key);

        // 1. [R8-HTTP-M1/M2] Ws101Response::all_secret_response_headers preserves exact raw
        //    non-UTF-8 wire bytes (obs-text) and Set-Cookie header type context.
        let mut raw_101 = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n"
        )
        .into_bytes();
        raw_101.extend_from_slice(b"X-Auth-Token: ws101\xff\xfeRawToken\r\n");
        raw_101.extend_from_slice(
            b"Set-Cookie: ws_sid=wsCookie\x80Secret; Path=/; ExtAttr=PublicWsExt123\r\n\r\n",
        );
        let parsed = parse_and_verify_ws_101(&raw_101, key)
            .expect("valid 101 response")
            .expect("complete 101 response");
        let typed = parsed.all_secret_response_headers();
        assert!(typed.contains(&("x-auth-token".to_string(), b"ws101\xff\xfeRawToken".to_vec())));
        assert!(typed.contains(&(
            "set-cookie".to_string(),
            b"ws_sid=wsCookie\x80Secret; Path=/; ExtAttr=PublicWsExt123".to_vec(),
        )));

        let slices: Vec<crate::http::TypedSecretSlice<'_>> = typed
            .iter()
            .map(|(k, v)| crate::http::TypedSecretSlice {
                header_name: k.as_str(),
                value: v.as_slice(),
            })
            .collect();
        assert!(
            !crate::http::scan_for_typed_secret_leaks(&[("h", b"echo ws101\xff\xfeRawToken")], &slices)
                .is_empty()
        );
        assert!(
            crate::http::scan_for_typed_secret_leaks(&[("h", b"PublicWsExt123")], &slices)
                .is_empty()
        );

        // 2. [R8-HTTP-M3] Multi-offer Sec-WebSocket-Protocol split via parse_and_split_ws_upgrade
        //    matches collect_ws_protocol_token_sha384s AND detects individual reflected offers!
        let upgrade_req = format!(
            "GET /v1/realtime HTTP/1.1\r\n\
             Host: api.openai.com\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {key}\r\n\
             Sec-WebSocket-Protocol: realtime, opaque-ws-secret-alpha, second-ws-secret-beta\r\n\r\n"
        );
        let split = parse_and_split_ws_upgrade(upgrade_req.as_bytes(), "api.openai.com")
            .expect("valid WS upgrade");
        let digests = extract_offered_ws_protocol_sha384s_from_split(&split);
        assert_eq!(digests.len(), 3);
        assert!(digests.contains(&hash_ws_protocol_token_sha384("opaque-ws-secret-alpha")));
        assert!(digests.contains(&hash_ws_protocol_token_sha384("second-ws-secret-beta")));

        let typed_req = split.typed_secret_slices();
        assert!(
            !crate::http::scan_for_typed_secret_leaks(
                &[("receipt", b"leaked opaque-ws-secret-alpha here")],
                &typed_req
            )
            .is_empty(),
            "R8-HTTP-M3: individual Sec-WebSocket-Protocol offer #2 must be caught"
        );
        assert!(
            !crate::http::scan_for_typed_secret_leaks(
                &[("receipt", b"leaked second-ws-secret-beta here")],
                &typed_req
            )
            .is_empty(),
            "R8-HTTP-M3: individual Sec-WebSocket-Protocol offer #3 must be caught"
        );
    }

    #[test]
    fn test_r9_ws_m1_m3_dpop_masking_and_1xx_interim_responses() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = compute_ws_accept_key(key);

        // 1. [R9-HTTP-M1] RFC 9449 `DPoP` header on a WebSocket upgrade request MUST be masked in
        //    Record 0 and rejected if left unmasked.
        let dpop_jwt = "eyJ0eXAiOiJkcG9wK2p3dCIsImFsZyI6IkVTMjU2In0.eyJqdGkiOiJ3cy0xMjMifQ.wsDPoPSig999";
        let req_with_dpop = format!(
            "GET /v1/realtime HTTP/1.1\r\n\
             Host: api.openai.com\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {key}\r\n\
             DPoP: {dpop_jwt}\r\n\r\n"
        );
        let split = parse_and_split_ws_upgrade(req_with_dpop.as_bytes(), "api.openai.com")
            .expect("valid WS upgrade with DPoP");
        assert!(split.secret_header_names.contains(&"dpop".to_string()));
        assert!(
            !split
                .record0_layout
                .masked_inner_plaintext
                .windows(12)
                .any(|w| w == b"wsDPoPSig999"),
            "R9-HTTP-M1: DPoP proof JWT must never remain in masked WS Record 0"
        );
        let mut unmasked_ws = req_with_dpop.into_bytes();
        let ws_hdr_len = unmasked_ws.len();
        unmasked_ws.push(CONTENT_APPLICATION_DATA);
        let bad_ws_layout = Record0Layout {
            header_len: ws_hdr_len,
            secret_spans: Vec::new(),
            masked_inner_plaintext: unmasked_ws,
        };
        assert!(
            validate_ws_upgrade_layout(&bad_ws_layout, "api.openai.com").is_err(),
            "R9-HTTP-M1: unmasked DPoP header must fail validate_ws_upgrade_layout"
        );

        // 2. [R9-HTTP-M3] Bounded 1xx interim responses (100/102/103) before 101 Switching
        //    Protocols succeed in BOTH one-shot and incremental chunked parsing, preserve raw
        //    non-UTF-8 credential bytes from BOTH interim 1xx and final 101 heads, and accurately
        //    report total `raw_head` / `consumed_len` / `leftover`.
        let mut interim_103 = b"HTTP/1.1 103 Early Hints\r\nLink: </ws>; rel=preload\r\n".to_vec();
        interim_103.extend_from_slice(b"X-Auth-Token: interim\xff\xfeWsSecret\r\n");
        interim_103.extend_from_slice(b"Set-Cookie: pre_sid=pre\x80Cookie; Path=/\r\n\r\n");
        let interim_102 = b"HTTP/1.1 102 Processing\r\nX-Trace: step1\r\n\r\n";
        let mut head_101 = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n"
        )
        .into_bytes();
        head_101.extend_from_slice(b"X-Session-Token: final\xfe\xffWsToken\r\n\r\n");
        let trailing_frame = encode_ws_message(&WsMessage::Text("hi-after-103".into()), false)
            .expect("encode trailing frame");

        let mut combined = Vec::new();
        combined.extend_from_slice(&interim_103);
        combined.extend_from_slice(interim_102);
        let expected_101_offset = combined.len();
        combined.extend_from_slice(&head_101);
        let expected_consumed = combined.len();
        combined.extend_from_slice(&trailing_frame);

        let parsed_once = parse_and_verify_ws_101(&combined, key)
            .expect("103 + 102 + 101 must verify cleanly")
            .expect("complete 101 response");
        assert_eq!(parsed_once.status_line, "HTTP/1.1 101 Switching Protocols");
        assert_eq!(parsed_once.raw_head, combined[..expected_consumed]);
        assert_eq!(parsed_once.consumed_len(), expected_consumed);
        assert_eq!(parsed_once.raw_101_offset, expected_101_offset);
        assert_eq!(parsed_once.leftover, trailing_frame);

        // Incremental 3-byte trickle feed must yield identical results without rescanning bugs.
        let mut inc_buf = Vec::new();
        let mut scan_offset = 0usize;
        let mut parsed_inc = None;
        for chunk in combined.chunks(3) {
            inc_buf.extend_from_slice(chunk);
            if let Some(p) = parse_and_verify_ws_101_incremental(&inc_buf, key, &mut scan_offset)
                .expect("incremental 103 + 102 + 101 must verify cleanly")
            {
                parsed_inc = Some(p);
                break;
            }
        }
        let parsed_inc = parsed_inc.expect("incremental parser must complete on 101");
        assert_eq!(parsed_inc.raw_head, combined[..expected_consumed]);
        assert_eq!(parsed_inc.consumed_len(), expected_consumed);
        assert_eq!(parsed_inc.raw_101_offset, expected_101_offset);
        assert_eq!(scan_offset, expected_consumed);

        // Both interim 1xx AND final 101 raw credential bytes MUST appear in
        // `all_secret_response_headers()`, while `Debug` MUST remain redacted!
        let all_secrets = parsed_once.all_secret_response_headers();
        assert!(all_secrets.contains(&(
            "x-auth-token".to_string(),
            b"interim\xff\xfeWsSecret".to_vec(),
        )));
        assert!(all_secrets.contains(&(
            "set-cookie".to_string(),
            b"pre_sid=pre\x80Cookie; Path=/".to_vec(),
        )));
        assert!(all_secrets.contains(&(
            "x-session-token".to_string(),
            b"final\xfe\xffWsToken".to_vec(),
        )));
        let dbg = format!("{parsed_once:?}");
        assert!(!dbg.contains("WsSecret") && !dbg.contains("WsToken"));
        assert!(dbg.contains("interim_secret_header_count: 2"));

        // 3. Exact `MAX_WS_INTERIM_RESPONSES` (16) interims succeed; 17 fails closed.
        let mut sixteen = Vec::new();
        for _ in 0..MAX_WS_INTERIM_RESPONSES {
            sixteen.extend_from_slice(b"HTTP/1.1 103 Early Hints\r\n\r\n");
        }
        sixteen.extend_from_slice(&head_101);
        assert!(
            parse_and_verify_ws_101(&sixteen, key)
                .expect("exactly 16 interim heads must succeed")
                .is_some()
        );
        let mut seventeen = b"HTTP/1.1 103 Early Hints\r\n\r\n".to_vec();
        seventeen.extend_from_slice(&sixteen);
        assert!(
            parse_and_verify_ws_101(&seventeen, key).is_err(),
            "R9-HTTP-M3: exceeding MAX_WS_INTERIM_RESPONSES (17) must fail closed"
        );

        // 4. Malformed interim 1xx heads (Content-Length, Transfer-Encoding, obs-fold, bare LF,
        //    HTTP/1.0, or credential cap overflow) fail closed immediately even before 101 arrives.
        let malformed_interims: &[&[u8]] = &[
            b"HTTP/1.1 103 Early Hints\r\nContent-Length: 0\r\n\r\n",
            b"HTTP/1.1 103 Early Hints\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"HTTP/1.1 103 Early Hints\r\n X-Obs-Fold: bad\r\n\r\n",
            b"HTTP/1.1 103 Early Hints\nLink: </a.css>\r\n\r\n",
            b"HTTP/1.0 103 Early Hints\r\n\r\n",
            b"HTTP/1.1 103 Early Hints\r\n\r\nHTTP/1.1 200 OK\r\n\r\n",
        ];
        for bad in malformed_interims {
            assert!(
                parse_and_verify_ws_101(bad, key).is_err(),
                "R9-HTTP-M3: malformed interim head must fail closed: {:?}",
                String::from_utf8_lossy(bad)
            );
        }

        let mut cred_overflow_103 = b"HTTP/1.1 103 Early Hints\r\n".to_vec();
        for idx in 0..65 {
            cred_overflow_103.extend_from_slice(format!("X-Auth-Token: tok-{idx}\r\n").as_bytes());
        }
        cred_overflow_103.extend_from_slice(b"\r\n");
        assert!(
            parse_and_verify_ws_101(&cred_overflow_103, key).is_err(),
            "R9-HTTP-M3: >64 distinct interim 1xx credential headers must fail closed"
        );

        // Oversized interim + 101 exceeding MAX_WS_101_HEADER_BYTES fails closed.
        let mut oversized = b"HTTP/1.1 103 Early Hints\r\nX-Pad: ".to_vec();
        oversized.resize(oversized.len() + MAX_WS_101_HEADER_BYTES, b'A');
        oversized.extend_from_slice(b"\r\n\r\n");
        oversized.extend_from_slice(&head_101);
        assert!(parse_and_verify_ws_101(&oversized, key).is_err());
    }

    #[test]
    fn test_r10_ws_m8_h2_l2_l3_queued_lifecycle_query_guard_dedup_and_secret_capacity() {
        // 1. [R10-HTTP-M8] `response.queued` participates in authoritative model conflict
        //    detection and `response.id` continuity / invalidation tracking.
        let mut t_queued_ok = CodexWsTurnTracker::new();
        assert!(
            !t_queued_ok
                .feed_server_text(
                    r#"{"type":"response.queued","response":{"id":"resp_q1","model":"gpt-6.2-astra"}}"#
                )
                .unwrap()
        );
        assert_eq!(t_queued_ok.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t_queued_ok.response_id(), Some("resp_q1"));
        assert!(!t_queued_ok.response_id_invalidated());
        assert!(
            t_queued_ok
                .feed_server_text(
                    r#"{"type":"response.completed","response":{"id":"resp_q1","model":"gpt-6.2-astra","output_text":"ok"}}"#
                )
                .unwrap()
        );
        assert_eq!(t_queued_ok.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t_queued_ok.response_id(), Some("resp_q1"));
        assert!(t_queued_ok.model_conflict().is_none());
        assert!(!t_queued_ok.response_id_invalidated());

        // Queued model conflicting with later `response.completed` model must latch conflict.
        let mut t_queued_model_conflict = CodexWsTurnTracker::new();
        t_queued_model_conflict
            .feed_server_text(
                r#"{"type":"response.queued","response":{"id":"resp_q2","model":"gpt-5-mini"}}"#,
            )
            .unwrap();
        t_queued_model_conflict
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_q2","model":"gpt-6.2-astra"}}"#,
            )
            .unwrap();
        assert_eq!(t_queued_model_conflict.response_model(), None);
        assert!(
            t_queued_model_conflict.model_conflict().is_some(),
            "R10-HTTP-M8: response.queued model conflict must latch model_conflict"
        );

        // Queued response.id conflicting with later `response.completed` must invalidate continuity.
        let mut t_queued_id_conflict = CodexWsTurnTracker::new();
        t_queued_id_conflict
            .feed_server_text(
                r#"{"type":"response.queued","response":{"id":"resp_q_first","model":"gpt-6.2-astra"}}"#,
            )
            .unwrap();
        t_queued_id_conflict
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_q_second","model":"gpt-6.2-astra"}}"#,
            )
            .unwrap();
        assert_eq!(t_queued_id_conflict.response_id(), None);
        assert!(
            t_queued_id_conflict.response_id_invalidated(),
            "R10-HTTP-M8: conflicting response.queued id must set response_id_invalidated"
        );

        // Oversized response.id on `response.queued` must also latch `response_id_invalidated`.
        let mut t_queued_oversized = CodexWsTurnTracker::new();
        let long_id = "q".repeat(MAX_ANCHOR_RESPONSE_ID_BYTES + 1);
        let ev_long = serde_json::json!({
            "type": "response.queued",
            "response": { "id": long_id, "model": "gpt-6.2-astra" }
        })
        .to_string();
        t_queued_oversized.feed_server_text(&ev_long).unwrap();
        assert_eq!(t_queued_oversized.response_id(), None);
        assert!(t_queued_oversized.response_id_invalidated());

        // 2. [R10-HTTP-H2 / M7] Shared HTTP/WS query guard rejects newly added secret prefixes
        //    and unsecured RFC 7519 §6 JWTs in WebSocket upgrade targets (keys & values).
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let bad_ws_targets = [
            format!("/v1/realtime?beta={}Secret123456", concat!("sk-", "svcacct-")),
            format!("/v1/realtime?beta={}Secret123456", concat!("sk-", "admin-")),
            format!("/v1/realtime?beta={}Secret123456", concat!("sk-", "org-")),
            format!("/v1/realtime?beta={}123456789012-123456", concat!("xox", "b-")),
            format!("/v1/realtime?beta={}IOSFODNN7EXAMPLE", concat!("AS", "IA")),
            format!("/v1/realtime?{}Secret123456=1", concat!("rk_", "live_")),
            "/v1/realtime?ref=eyJhbGciOiJub25lIn0.eyJzdWIiOiJ1c2VyIn0.".to_string(),
        ];
        for target in &bad_ws_targets {
            let req = format!(
                "GET {target} HTTP/1.1\r\n\
                 Host: api.openai.com\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Key: {key}\r\n\r\n"
            );
            assert!(
                parse_and_split_ws_upgrade(req.as_bytes(), "api.openai.com").is_err(),
                "R10-HTTP-H2/M7: WS upgrade query must reject sensitive target"
            );
        }

        // 3. [R10-HTTP-L2] O(1) HashSet deduplication in `collect_ws_protocol_token_sha384s`
        //    preserves exact first-seen order across comma-separated lists and multiple headers.
        let mut proto_hdrs = Vec::new();
        let mut line1 = Vec::new();
        for i in 0..200 {
            line1.push(format!("proto-{i}"));
        }
        proto_hdrs.push(("Sec-WebSocket-Protocol".to_string(), line1.join(", ")));
        // Duplicate earlier tokens + new token in second header line.
        proto_hdrs.push((
            "Sec-WebSocket-Protocol".to_string(),
            "proto-0, proto-199, proto-new, proto-new".to_string(),
        ));
        let digests = extract_offered_ws_protocol_sha384s(&proto_hdrs);
        assert_eq!(digests.len(), 201);
        assert_eq!(digests[0], hash_ws_protocol_token_sha384("proto-0"));
        assert_eq!(digests[199], hash_ws_protocol_token_sha384("proto-199"));
        assert_eq!(digests[200], hash_ws_protocol_token_sha384("proto-new"));

        // 4. [R10-HTTP-L3] `parse_and_split_ws_upgrade` pre-reserves `secret_bytes` capacity to
        //    at least `raw_head.len()` so credential accumulation never reallocates.
        let mut ws_multi_sec = format!(
            "GET /v1/realtime HTTP/1.1\r\n\
             Host: api.openai.com\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: {key}\r\n"
        );
        for i in 0..20 {
            ws_multi_sec.push_str(&format!("X-Custom-Secret-{i}: ws-secret-val-{i:04}\r\n"));
        }
        ws_multi_sec.push_str("\r\n");
        let split = parse_and_split_ws_upgrade(ws_multi_sec.as_bytes(), "api.openai.com")
            .expect("multi-secret WS upgrade splits cleanly");
        assert!(
            split.secret_bytes.capacity() >= ws_multi_sec.len(),
            "R10-HTTP-L3: WS secret_bytes must be pre-reserved to >= raw_head.len()"
        );
    }

    #[test]
    fn test_r11_ws_h1_m6_l10_tracker_authoritative_model_canonical_cmp_and_preview_cap() {
        // 1. [R11-WS-H1] Non-authoritative top-level `model` on OpenAI Responses lifecycle events
        //    MUST NEVER grant positive `response_model()` attribution when `/response/model` is
        //    absent.
        for lifecycle_ev in [
            "response.created",
            "response.queued",
            "response.in_progress",
            "response.completed",
            "response.done",
            "response.incomplete",
            "response.failed",
        ] {
            let mut t = CodexWsTurnTracker::new();
            let ev = serde_json::json!({
                "type": lifecycle_ev,
                "model": "gpt-6.2-astra",
                "response": { "id": "resp_h1", "status": "completed", "output_text": "ok" }
            })
            .to_string();
            let _ = t.feed_server_text(&ev).unwrap();
            assert_eq!(
                t.response_model(),
                None,
                "R11-WS-H1: top-level model on {lifecycle_ev} must NOT set positive response_model"
            );
            assert_eq!(t.model_conflict(), None);
        }

        // A disagreeing non-authoritative top-level `model` vs `/response/model` still latches
        // `model_conflict` and clears `response_model()`.
        let mut t_top_conflict = CodexWsTurnTracker::new();
        t_top_conflict
            .feed_server_text(
                r#"{"type":"response.created","model":"gpt-5-mini","response":{"id":"resp_c1"}}"#,
            )
            .unwrap();
        assert_eq!(t_top_conflict.response_model(), None);
        t_top_conflict
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_c1","model":"gpt-6.2-astra","status":"completed"}}"#,
            )
            .unwrap();
        assert_eq!(t_top_conflict.response_model(), None);
        assert!(
            t_top_conflict.model_conflict().is_some(),
            "R11-WS-H1: conflicting top-level model vs /response/model must latch conflict"
        );

        // Same-event conflicting top-level `model` vs `/response/model` also latches conflict.
        let mut t_same_ev_conflict = CodexWsTurnTracker::new();
        t_same_ev_conflict
            .feed_server_text(
                r#"{"type":"response.completed","model":"gpt-4o-mini","response":{"id":"resp_c2","model":"gpt-6.2-astra","status":"completed"}}"#,
            )
            .unwrap();
        assert_eq!(t_same_ev_conflict.response_model(), None);
        assert!(t_same_ev_conflict.model_conflict().is_some());

        // Agreeing top-level `model` followed by authoritative `/response/model` sets positive model.
        let mut t_agree = CodexWsTurnTracker::new();
        t_agree
            .feed_server_text(
                r#"{"type":"response.created","model":"GPT-6.2-ASTRA","response":{"id":"resp_ok"}}"#,
            )
            .unwrap();
        assert_eq!(t_agree.response_model(), None);
        t_agree
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_ok","model":"gpt-6.2-astra","status":"completed","output_text":"ok"}}"#,
            )
            .unwrap();
        assert_eq!(t_agree.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t_agree.model_conflict(), None);

        // 2. [R11-WS-M6] Canonical model ID comparison avoids false conflicts on casing-only
        //    (and snapshot-date / prefix canonical-equivalent) changes while preserving raw spelling.
        let mut t_case = CodexWsTurnTracker::new();
        t_case
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_m6","model":"GPT-5"}}"#,
            )
            .unwrap();
        t_case
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_m6","model":"gpt-5","status":"completed"}}"#,
            )
            .unwrap();
        assert_eq!(t_case.model_conflict(), None);
        assert_eq!(
            t_case.response_model(),
            Some("GPT-5"),
            "R11-WS-M6: must preserve original raw spelling for display"
        );

        let mut t_snap = CodexWsTurnTracker::new();
        t_snap
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_m6b","model":"claude-opus-5-5-20261101"}}"#,
            )
            .unwrap();
        t_snap
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_m6b","model":"CLAUDE-OPUS-5-5","status":"completed"}}"#,
            )
            .unwrap();
        assert_eq!(t_snap.model_conflict(), None);
        assert_eq!(t_snap.response_model(), Some("claude-opus-5-5-20261101"));

        // Distinct canonical models MUST still conflict.
        let mut t_diff = CodexWsTurnTracker::new();
        t_diff
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_m6c","model":"GPT-5"}}"#,
            )
            .unwrap();
        t_diff
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_m6c","model":"gpt-4o-mini","status":"completed"}}"#,
            )
            .unwrap();
        assert_eq!(t_diff.response_model(), None);
        assert!(t_diff.model_conflict().is_some());

        // 3. [R11-WS-L10] Incremental capping of delta, done, terminal output, and error preview
        //    buffers prevents multi-megabyte duplicate plaintext retention.
        let mut t_delta = CodexWsTurnTracker::new();
        let chunk = "é".repeat(100); // 200 UTF-8 bytes, 100 chars
        for _ in 0..50 {
            let ev = serde_json::json!({
                "type": "response.output_text.delta",
                "delta": chunk
            })
            .to_string();
            t_delta.feed_server_text(&ev).unwrap();
        }
        let done_big = "D".repeat(10_000);
        t_delta
            .feed_server_text(
                &serde_json::json!({
                    "type": "response.output_text.done",
                    "text": done_big
                })
                .to_string(),
            )
            .unwrap();
        let final_big = "F".repeat(10_000);
        t_delta
            .feed_server_text(
                &serde_json::json!({
                    "type": "response.completed",
                    "response": { "id": "resp_l10", "model": "gpt-6.2-astra", "output_text": final_big }
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(t_delta.delta_text.chars().count(), PREVIEW_MAX_CHARS);
        assert_eq!(t_delta.done_text.chars().count(), PREVIEW_MAX_CHARS);
        assert_eq!(
            t_delta.final_output_text.as_deref().unwrap().chars().count(),
            PREVIEW_MAX_CHARS
        );
        assert_eq!(
            t_delta.response_text_preview(),
            "é".repeat(PREVIEW_MAX_CHARS)
        );

        // Multi-part `output[].content[].text` also caps incrementally at PREVIEW_MAX_CHARS.
        let mut t_parts = CodexWsTurnTracker::new();
        let part_big = "P".repeat(2000);
        t_parts
            .feed_server_text(
                &serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_l10p",
                        "model": "gpt-6.2-astra",
                        "output": [
                            { "type": "message", "content": [{ "text": "HEAD-" }, { "text": part_big }] },
                            { "type": "message", "content": [{ "text": part_big }] }
                        ]
                    }
                })
                .to_string(),
            )
            .unwrap();
        let parts_preview = t_parts.response_text_preview();
        assert_eq!(parts_preview.chars().count(), PREVIEW_MAX_CHARS);
        assert!(parts_preview.starts_with("HEAD-PPPPP"));
        assert_eq!(
            t_parts.final_output_text.as_deref().unwrap().chars().count(),
            PREVIEW_MAX_CHARS
        );

        // Huge terminal error message is also bounded incrementally.
        let mut t_err = CodexWsTurnTracker::new();
        let huge_err = format!("ERR-START-{}", "X".repeat(10_000));
        t_err
            .feed_server_text(
                &serde_json::json!({
                    "type": "response.failed",
                    "response": { "id": "resp_l10e", "error": { "message": huge_err } }
                })
                .to_string(),
            )
            .unwrap();
        assert!(
            t_err.error_message.as_deref().unwrap().chars().count()
                <= PREVIEW_MAX_CHARS.saturating_sub("[error] ".len())
        );
        let err_preview = t_err.response_text_preview();
        assert_eq!(err_preview.chars().count(), PREVIEW_MAX_CHARS);
        assert!(err_preview.starts_with("[error] ERR-START-"));
    }

    #[test]
    fn test_r12_ws_l1_l2_lifecycle_envelope_credit_and_strict_subprotocol_tokens() {
        // 1. [R12-WS-L1] `CodexWsTurnTracker::feed_server_text` gates positive `response_model()`
        //    attribution on `policy::is_valid_openai_responses_lifecycle_envelope` while preserving
        //    separate conflict observation.
        // 1a. Incompatible `object` discriminator on outer event or nested `response` must NOT
        //     grant positive `response_model()`.
        for invalid_ev in [
            r#"{"type":"response.created","object":"list","response":{"id":"r1","model":"gpt-6.2-astra"}}"#,
            r#"{"type":"response.created","response":{"id":"r1","object":"model","model":"gpt-6.2-astra"}}"#,
            r#"{"type":"response.completed","response":{"id":"r1","object":"chat.completion","model":"gpt-6.2-astra","status":"completed"}}"#,
            r#"{"type":"response.completed","choices":[],"response":{"id":"r1","model":"gpt-6.2-astra","status":"completed"}}"#,
            r#"{"type":"response.failed","response":{"id":"r1","model":"gpt-6.2-astra","status":"failed"}}"#,
            r#"{"type":"response.incomplete","response":{"id":"r1","model":"gpt-6.2-astra","status":"incomplete"}}"#,
        ] {
            let mut t = CodexWsTurnTracker::new();
            let _ = t.feed_server_text(invalid_ev).unwrap();
            assert_eq!(
                t.response_model(),
                None,
                "R12-WS-L1: invalid/incompatible lifecycle envelope must NOT grant positive model: {invalid_ev}"
            );
            assert_eq!(t.model_conflict(), None);
        }

        // 1b. Separate conflict observation STILL catches a model mismatch between an
        //     incompatible-object lifecycle event and a subsequent valid lifecycle event!
        let mut t_conflict = CodexWsTurnTracker::new();
        t_conflict
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"r2","object":"list","model":"gpt-5-mini"}}"#,
            )
            .unwrap();
        assert_eq!(t_conflict.response_model(), None);
        t_conflict
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"r2","object":"response","model":"gpt-6.2-astra","status":"completed","output_text":"ok"}}"#,
            )
            .unwrap();
        assert_eq!(t_conflict.response_model(), None);
        assert!(
            t_conflict.model_conflict().is_some(),
            "R12-WS-L1: conflicting model on incompatible-object lifecycle event must still latch conflict"
        );

        // 1c. Valid OpenAI Responses lifecycle envelope (with `"object":"response"`) grants positive model.
        let mut t_ok = CodexWsTurnTracker::new();
        t_ok.feed_server_text(
            r#"{"type":"response.created","object":"response","response":{"id":"r3","object":"response","model":"gpt-6.2-astra"}}"#,
        )
        .unwrap();
        assert_eq!(t_ok.response_model(), Some("gpt-6.2-astra"));
        assert_eq!(t_ok.model_conflict(), None);

        // 2. [R12-WS-L2] Strict raw-head subprotocol helpers MUST reject malformed nonempty tokens
        //    instead of silently skipping them and returning a partial offer list.
        let make_ws_head = |proto_val: &str| -> String {
            format!(
                "GET /v1/responses HTTP/1.1\r\n\
                 Host: api.openai.com\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 Sec-WebSocket-Protocol: {proto_val}\r\n\r\n"
            )
        };
        for bad_proto in [
            "realtime, bad token",
            "realtime, bad/token",
            "bad;param",
            "\"quoted\"",
            "realtime, (paren)",
        ] {
            let raw = make_ws_head(bad_proto);
            assert!(
                extract_offered_ws_protocol_sha384s_from_raw_head(raw.as_bytes()).is_err(),
                "R12-WS-L2: extract_offered_ws_protocol_sha384s_from_raw_head must reject {bad_proto:?}"
            );
            assert!(
                extract_ws_key_and_protocol_digests_from_raw_head(raw.as_bytes()).is_err(),
                "R12-WS-L2: extract_ws_key_and_protocol_digests_from_raw_head must reject {bad_proto:?}"
            );
        }

        // Empty comma elements alongside valid RFC 9110 tokens remain accepted.
        let valid_raw = make_ws_head("realtime, , chat.v1");
        let digests = extract_offered_ws_protocol_sha384s_from_raw_head(valid_raw.as_bytes())
            .expect("valid tokens with empty comma element must succeed");
        assert_eq!(
            digests,
            vec![
                hash_ws_protocol_token_sha384("realtime"),
                hash_ws_protocol_token_sha384("chat.v1"),
            ]
        );
        let (_, key_digests) =
            extract_ws_key_and_protocol_digests_from_raw_head(valid_raw.as_bytes())
                .expect("strict key+protocol helper must accept valid tokens");
        assert_eq!(key_digests, digests);
    }

    #[test]
    fn test_r13_ws_warmup_lifecycle_id_protocol_offer_and_cap() {
        // 1. [R13-Pol-M4] `CodexWsTurnTracker` defaults `allow_empty_warmup` to `false` (denying
        //    positive model credit on empty ordinary completions) and grants positive credit ONLY
        //    when warmup permission is explicitly enabled via `new_with_warmup(true)` /
        //    `set_allow_empty_warmup(true)`.
        let empty_completed = r#"{"type":"response.completed","response":{"id":"resp_warmup_1","object":"response","model":"gpt-6.2-astra","status":"completed","output":[]}}"#;
        let mut ordinary = CodexWsTurnTracker::new();
        assert!(!ordinary.allow_empty_warmup());
        assert!(ordinary.feed_server_text(empty_completed).unwrap());
        assert_eq!(
            ordinary.response_model(),
            None,
            "R13-Pol-M4: ordinary turn must not get positive model credit from empty response.completed"
        );

        let mut warmup = CodexWsTurnTracker::new_with_warmup(true);
        assert!(warmup.allow_empty_warmup());
        assert!(warmup.feed_server_text(empty_completed).unwrap());
        assert_eq!(
            warmup.response_model(),
            Some("gpt-6.2-astra"),
            "R13-Pol-M4: attested warmup turn must get positive model credit from empty response.completed"
        );

        let mut setter = CodexWsTurnTracker::new();
        setter.set_allow_empty_warmup(true);
        assert!(setter.feed_server_text(empty_completed).unwrap());
        assert_eq!(setter.response_model(), Some("gpt-6.2-astra"));

        // 2. [R13-WS-M6] Public `is_authoritative_response_lifecycle_event` includes
        //    `response.queued`, and `CodexWsTurnTracker` / `extract_authoritative_lifecycle_response_id`
        //    compare verbatim untrimmed response IDs.
        for ev in [
            "response.created",
            "response.in_progress",
            "response.queued",
            "response.completed",
            "response.done",
            "response.failed",
            "response.incomplete",
        ] {
            assert!(is_authoritative_response_lifecycle_event(ev));
        }
        assert!(!is_authoritative_response_lifecycle_event(
            "response.output_text.delta"
        ));
        let queued_val: Value = serde_json::json!({
            "type": "response.queued",
            "response": { "id": " resp_padded", "model": "gpt-6.2-astra" }
        });
        assert_eq!(
            extract_authoritative_lifecycle_response_id("response.queued", &queued_val),
            Some(" resp_padded")
        );
        let mut padded_conflict = CodexWsTurnTracker::new();
        padded_conflict
            .feed_server_text(
                r#"{"type":"response.queued","response":{"id":" resp_1","model":"gpt-6.2-astra"}}"#,
            )
            .unwrap();
        assert_eq!(padded_conflict.response_id(), Some(" resp_1"));
        padded_conflict
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_1","object":"response","model":"gpt-6.2-astra","status":"completed","output_text":"ok"}}"#,
            )
            .unwrap();
        assert_eq!(
            padded_conflict.response_id(),
            None,
            "R13-WS-M6: padded vs untrimmed response.id must invalidate verbatim comparison"
        );

        // 3. [R13-WS-L1] Consistent RFC 6455 §4.1 `Sec-WebSocket-Protocol` offer validation
        //    BEFORE masking in `parse_and_split_ws_upgrade` AND in strict digest extractors:
        //    reject malformed tokens, empty/comma-only headers, and duplicate tokens (single or
        //    repeated header lines).
        let make_ws_raw = |proto_lines: &str| -> String {
            format!(
                "GET /v1/responses HTTP/1.1\r\n\
                 Host: api.openai.com\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n\
                 {proto_lines}\r\n"
            )
        };
        for bad_lines in [
            "Sec-WebSocket-Protocol: realtime, bad token\r\n",
            "Sec-WebSocket-Protocol: \r\n",
            "Sec-WebSocket-Protocol: , , \r\n",
            "Sec-WebSocket-Protocol: realtime, realtime\r\n",
            "Sec-WebSocket-Protocol: realtime\r\nSec-WebSocket-Protocol: realtime\r\n",
            "Sec-WebSocket-Protocol: realtime\r\nSec-WebSocket-Protocol: ,\r\n",
        ] {
            let raw = make_ws_raw(bad_lines);
            assert!(
                parse_and_split_ws_upgrade(raw.as_bytes(), "api.openai.com").is_err(),
                "R13-WS-L1: parse_and_split_ws_upgrade must reject {bad_lines:?} before masking"
            );
            assert!(
                extract_offered_ws_protocol_sha384s_from_raw_head(raw.as_bytes()).is_err(),
                "R13-WS-L1: extract_offered_ws_protocol_sha384s_from_raw_head must reject {bad_lines:?}"
            );
            assert!(
                extract_ws_key_and_protocol_digests_from_raw_head(raw.as_bytes()).is_err(),
                "R13-WS-L1: extract_ws_key_and_protocol_digests_from_raw_head must reject {bad_lines:?}"
            );
        }
        // Distinct valid tokens across repeated headers (and case-distinct tokens) succeed.
        let ok_multi =
            make_ws_raw("Sec-WebSocket-Protocol: chat\r\nSec-WebSocket-Protocol: Chat, superchat\r\n");
        assert!(parse_and_split_ws_upgrade(ok_multi.as_bytes(), "api.openai.com").is_ok());
        assert_eq!(
            extract_offered_ws_protocol_sha384s_from_raw_head(ok_multi.as_bytes())
                .unwrap()
                .len(),
            3
        );

        // 4. [R13-WS-L2] `parse_and_verify_ws_101_with_protocol_digests_incremental` rejects
        //    unterminated 101 response heads at EXACTLY `MAX_WS_101_HEADER_BYTES` immediately
        //    (both initial block and after a 1xx interim block), while accepting exact-cap valid 101.
        let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let accept = compute_ws_accept_key(ws_key);
        let mut unterm_exact = Vec::with_capacity(MAX_WS_101_HEADER_BYTES);
        unterm_exact.extend_from_slice(b"HTTP/1.1 101 Switching Protocols\r\nX-Pad: ");
        unterm_exact.resize(MAX_WS_101_HEADER_BYTES, b'A');
        let mut scan_off = 0usize;
        assert!(
            parse_and_verify_ws_101_with_protocol_digests_incremental(
                &unterm_exact,
                ws_key,
                &[],
                &mut scan_off,
            )
            .is_err(),
            "R13-WS-L2: unterminated 101 at exact MAX_WS_101_HEADER_BYTES must reject immediately"
        );

        let mut unterm_after_1xx = Vec::with_capacity(MAX_WS_101_HEADER_BYTES);
        unterm_after_1xx.extend_from_slice(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 101 Switching Protocols\r\nX-Pad: ");
        unterm_after_1xx.resize(MAX_WS_101_HEADER_BYTES, b'B');
        let mut scan_off_1xx = 0usize;
        assert!(
            parse_and_verify_ws_101_with_protocol_digests_incremental(
                &unterm_after_1xx,
                ws_key,
                &[],
                &mut scan_off_1xx,
            )
            .is_err(),
            "R13-WS-L2: unterminated 101 after 1xx at exact MAX_WS_101_HEADER_BYTES must reject immediately"
        );

        let prefix_101 = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\nX-Pad: "
        );
        let suffix_101 = b"\r\n\r\n";
        let mut term_exact = Vec::with_capacity(MAX_WS_101_HEADER_BYTES);
        term_exact.extend_from_slice(prefix_101.as_bytes());
        term_exact.resize(MAX_WS_101_HEADER_BYTES - suffix_101.len(), b'C');
        term_exact.extend_from_slice(suffix_101);
        assert_eq!(term_exact.len(), MAX_WS_101_HEADER_BYTES);
        let mut scan_off_ok = 0usize;
        let parsed_101 = parse_and_verify_ws_101_with_protocol_digests_incremental(
            &term_exact,
            ws_key,
            &[],
            &mut scan_off_ok,
        )
        .expect("exact MAX_WS_101_HEADER_BYTES terminated 101 must succeed")
        .expect("complete 101");
        assert_eq!(parsed_101.raw_head.len(), MAX_WS_101_HEADER_BYTES);
    }

    #[test]
    fn test_r14_ws_m3_lifecycle_response_id_and_l4_canonical_protocol_offer() {
        // 1. [R14-WS-M3] Shared lifecycle response-ID observation across BOTH `/response/id` and
        //    top-level `/response_id`, rejecting non-string/blank/whitespace-only/oversized IDs
        //    and latching conflict when the two fields disagree.
        let both_match = serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp_same" },
            "response_id": "resp_same"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&both_match),
            LifecycleResponseId::Valid("resp_same".to_string())
        );
        assert_eq!(
            extract_authoritative_lifecycle_response_id("response.created", &both_match),
            Some("resp_same")
        );

        let top_only = serde_json::json!({
            "type": "response.created",
            "response_id": "resp_top_only"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&top_only),
            LifecycleResponseId::Valid("resp_top_only".to_string())
        );
        assert_eq!(
            extract_authoritative_lifecycle_response_id("response.created", &top_only),
            Some("resp_top_only")
        );

        let conflicting = serde_json::json!({
            "type": "response.created",
            "response": { "id": "resp_nested" },
            "response_id": "resp_top_diff"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&conflicting),
            LifecycleResponseId::Conflict
        );
        assert_eq!(
            extract_authoritative_lifecycle_response_id("response.created", &conflicting),
            None
        );

        // Non-string, empty, whitespace-only, null, absent, and non-lifecycle fields are rejected
        // (return `Absent` / `None`, never populating an anchor).
        for ignored in [
            serde_json::json!({"type": "response.created", "response": {"id": ""}}),
            serde_json::json!({"type": "response.created", "response": {"id": "   \t "}}),
            serde_json::json!({"type": "response.created", "response": {"id": 12345}}),
            serde_json::json!({"type": "response.created", "response_id": ""}),
            serde_json::json!({"type": "response.created", "response_id": "   "}),
            serde_json::json!({"type": "response.created", "response_id": true}),
            serde_json::json!({"type": "response.created", "response": {"id": null}, "response_id": null}),
            serde_json::json!({"type": "response.output_text.delta", "response": {"id": "a"}, "response_id": "b"}),
        ] {
            assert_eq!(
                observe_authoritative_lifecycle_response_id(&ignored),
                LifecycleResponseId::Absent,
                "R14-WS-M3: blank/non-string/non-lifecycle response ID must yield Absent: {ignored}"
            );
            assert_eq!(
                extract_authoritative_lifecycle_response_id("response.created", &ignored),
                None
            );
        }

        // Oversized (> MAX_ANCHOR_RESPONSE_ID_BYTES) ID yields Conflict.
        let oversized_id = serde_json::json!({
            "type": "response.created",
            "response": { "id": "x".repeat(MAX_ANCHOR_RESPONSE_ID_BYTES + 1) }
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&oversized_id),
            LifecycleResponseId::Conflict
        );
        assert_eq!(
            extract_authoritative_lifecycle_response_id("response.created", &oversized_id),
            None
        );

        // Live `CodexWsTurnTracker` observes top-level `/response_id` AND invalidates when
        // `/response/id` and `/response_id` disagree (either in the same frame or across frames).
        let mut tracker_same_frame = CodexWsTurnTracker::new();
        tracker_same_frame
            .feed_server_text(
                r#"{"type":"response.created","response":{"id":"resp_a"},"response_id":"resp_b"}"#,
            )
            .unwrap();
        assert_eq!(tracker_same_frame.response_id(), None);
        assert!(tracker_same_frame.response_id_invalidated());

        let mut tracker_cross_frame = CodexWsTurnTracker::new();
        tracker_cross_frame
            .feed_server_text(r#"{"type":"response.created","response":{"id":"resp_anchor"}}"#)
            .unwrap();
        assert_eq!(tracker_cross_frame.response_id(), Some("resp_anchor"));
        tracker_cross_frame
            .feed_server_text(
                r#"{"type":"response.completed","response":{"id":"resp_anchor","object":"response","model":"gpt-6.2-astra","status":"completed","output_text":"ok"},"response_id":"resp_mismatch"}"#,
            )
            .unwrap();
        assert_eq!(tracker_cross_frame.response_id(), None);
        assert!(tracker_cross_frame.response_id_invalidated());

        let mut tracker_top_only = CodexWsTurnTracker::new();
        tracker_top_only
            .feed_server_text(r#"{"type":"response.created","response_id":"   "}"#)
            .unwrap();
        assert_eq!(tracker_top_only.response_id(), None);
        tracker_top_only
            .feed_server_text(r#"{"type":"response.created","response_id":"resp_top_1"}"#)
            .unwrap();
        assert_eq!(tracker_top_only.response_id(), Some("resp_top_1"));
        assert!(!tracker_top_only.response_id_invalidated());
        tracker_top_only
            .feed_server_text(r#"{"type":"response.in_progress","response":{"id":"resp_nested_2"}}"#)
            .unwrap();
        assert_eq!(tracker_top_only.response_id(), None);
        assert!(tracker_top_only.response_id_invalidated());

        // 2. [R14-WS-L4] Valid multi-token `Sec-WebSocket-Protocol` offer separated by RFC 9110
        //    OWS horizontal tabs MUST serialize canonically with `", "` before masking and succeed.
        let tab_offer_raw = concat!(
            "GET /v1/responses HTTP/1.1\r\n",
            "Host: api.openai.com\r\n",
            "Upgrade: websocket\r\n",
            "Connection: Upgrade\r\n",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
            "Sec-WebSocket-Version: 13\r\n",
            "Sec-WebSocket-Protocol: realtime,\topenai-beta.realtime-v1\t,\tchat.v2\r\n",
            "\r\n"
        );
        let split = parse_and_split_ws_upgrade(tab_offer_raw.as_bytes(), "api.openai.com")
            .expect("R14-WS-L4: tab-separated Sec-WebSocket-Protocol tokens must succeed");
        let proto_slice = split
            .record0_layout
            .secret_spans
            .iter()
            .zip(split.secret_slices())
            .find(|(span, _)| span.header_name == "sec-websocket-protocol")
            .map(|(_, s)| s)
            .expect("sec-websocket-protocol secret span present");
        assert_eq!(
            proto_slice,
            b"realtime, openai-beta.realtime-v1, chat.v2",
            "R14-WS-L4: subprotocol tokens must be canonically serialized with ', '"
        );
        assert_eq!(
            extract_offered_ws_protocol_sha384s_from_split(&split),
            extract_offered_ws_protocol_sha384s_from_raw_head(tab_offer_raw.as_bytes()).unwrap(),
            "R14-WS-L4: offered protocol SHA-384 digests must match raw head after canonicalization"
        );
    }

    #[test]
    fn test_r15_ws_h1_observe_authoritative_lifecycle_response_id_for_type() {
        // Explicit SSE/WS `ev_type` + JSON without embedded `"type"` returns Valid/Absent/Conflict
        // without collapsing Conflict into Absent.
        let sse_valid = serde_json::json!({
            "response": { "id": "resp_sse_1" },
            "response_id": "resp_sse_1"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type("response.created", &sse_valid),
            LifecycleResponseId::Valid("resp_sse_1".to_string())
        );
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&sse_valid),
            LifecycleResponseId::Valid("resp_sse_1".to_string())
        );

        let sse_conflict = serde_json::json!({
            "response": { "id": "resp_nested_conflict" },
            "response_id": "resp_top_conflict"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type(
                "response.completed",
                &sse_conflict
            ),
            LifecycleResponseId::Conflict
        );
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&sse_conflict),
            LifecycleResponseId::Conflict
        );

        // Explicit non-lifecycle `ev_type` ignores even conflicting IDs on a typeless payload.
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type(
                "response.output_text.delta",
                &sse_conflict
            ),
            LifecycleResponseId::Absent
        );

        // Standalone JSON with explicit non-lifecycle `"type"` or non-string `"type"` yields Absent
        // even if `ev_type` is lifecycle.
        let inner_non_lifecycle = serde_json::json!({
            "type": "response.output_text.delta",
            "response": { "id": "resp_a" },
            "response_id": "resp_b"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&inner_non_lifecycle),
            LifecycleResponseId::Absent
        );
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type(
                "response.created",
                &inner_non_lifecycle
            ),
            LifecycleResponseId::Absent
        );

        let non_string_type = serde_json::json!({
            "type": 42,
            "response": { "id": "resp_a" },
            "response_id": "resp_b"
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id(&non_string_type),
            LifecycleResponseId::Absent
        );
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type(
                "response.created",
                &non_string_type
            ),
            LifecycleResponseId::Absent
        );

        // Oversized top-level `/response_id` with explicit lifecycle `ev_type` yields Conflict.
        let oversized_top = serde_json::json!({
            "response_id": "z".repeat(MAX_ANCHOR_RESPONSE_ID_BYTES + 1)
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type(
                "response.queued",
                &oversized_top
            ),
            LifecycleResponseId::Conflict
        );

        // Absent / blank / whitespace / non-string IDs yield Absent (distinct from Conflict).
        let blank_only = serde_json::json!({
            "response": { "id": "  " },
            "response_id": ""
        });
        assert_eq!(
            observe_authoritative_lifecycle_response_id_for_type("response.done", &blank_only),
            LifecycleResponseId::Absent
        );
    }
}
