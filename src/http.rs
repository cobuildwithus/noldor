//! HTTP/1.1 request splitting (preserving exact CLI header order into `Record0Layout`),
//! persistent keep-alive request reading, multi-turn prefix/suffix delta body codec,
//! incremental live-streaming HTTP/1.1 response tracker, receipt summaries, and leak scanning.

use std::{
    fmt,
    io::{self, Read as _},
    sync::OnceLock,
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncReadExt};
use zeroize::{Zeroize, Zeroizing};

use crate::types::{BodyPayload, Record0Layout, SecretSpan};

/// TLS 1.3 inner content type byte for ApplicationData (`0x17`).
const CONTENT_APPLICATION_DATA: u8 = 0x17;

/// Upper bound on HTTP request header block size (16 KiB, matching TLS 1.3 `MAX_TLS_PLAINTEXT`).
const MAX_HEADER_BYTES: usize = 16384;

/// Upper bound on HTTP response header block size (64 KiB).
const MAX_RESPONSE_HEADER_BYTES: usize = 64 * 1024;

/// Upper bound on HTTP request/response body size (64 MiB).
const MAX_BODY_BYTES: usize = 64 << 20;

/// Upper bound on decompressed gzip/zstd payload size for receipt summary parsing (64 MiB).
const MAX_DECOMPRESSED_BYTES: usize = 64 << 20;

/// Maximum zstd decoder window log (`2^25 = 32 MiB`) to prevent window-memory OOM bombs.
const ZSTD_WINDOW_LOG_MAX: u32 = 25;

/// Incremental body read chunk size (64 KiB) to avoid upfront allocation from untrusted lengths.
const READ_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum number of HTTP chunked trailer lines accepted.
const MAX_TRAILER_LINES: usize = 64;

/// Maximum total byte length of HTTP chunked trailers accepted (16 KiB).
const MAX_TRAILER_BYTES: usize = 16 * 1024;

/// Maximum number of interim `1xx` HTTP responses before a final response.
const MAX_INTERIM_RESPONSES: u8 = 8;

/// Maximum number of stacked non-identity `Content-Encoding` decompression layers.
const MAX_CONTENT_ENCODING_LAYERS: usize = 4;

/// Maximum number of concatenated gzip members allowed in one response/request body.
const MAX_GZIP_MEMBERS: usize = 1024;

/// Maximum total DEFLATE blocks allowed per gzip member.
const MAX_DEFLATE_BLOCKS: usize = 1_000_000;

/// Maximum empty (zero-output) DEFLATE blocks allowed per gzip member.
/// Streaming SSE responses compressed with per-chunk `Z_SYNC_FLUSH` (e.g. long
/// Claude Opus `xhigh` turns) emit an empty stored block per SSE event; 262,144
/// accommodates multi-minute streaming turns while still bounding empty-block bombs.
const MAX_EMPTY_DEFLATE_BLOCKS: usize = 262_144;

/// Maximum preview length (in Unicode scalar values) for request/response text summaries.
const PREVIEW_MAX_CHARS: usize = 240;

// ============================================================================
// 1. Secret header classification
// ============================================================================

/// Substrings that ALWAYS mark a header secret, even if the header name also contains `ratelimit`.
const ALWAYS_SECRET_HEADER_SUBSTRINGS: &[&str] = &[
    "api-key",
    "apikey",
    "cookie",
    "auth",
    "session",
    "jwt",
    "credential",
    "signature",
    "clearance",
    "private-key",
    "access-key",
    "tenant",
    "account",
    "organization",
    "org-id",
    "workspace",
    "attestation",
    "secret",
    "password",
    "device-id",
    "machine-id",
    "user-id",
    "client-id",
    "installation-id",
    "fingerprint",
    "csrf",
    "xsrf",
    "subscription-key",
    "app-key",
    "client-key",
    "master-key",
    "x-key",
    "bearer",
    "billing",
    "customer",
    "project",
    "email",
    "x-org",
];

/// Secret request header names whose values MUST be hidden inside `Record0Layout.secret_spans`
/// (never revealed in plaintext to the Verifier or written into receipts).
pub fn is_secret_request_header(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let norm = n.replace('_', "-");
    if matches!(
        norm.as_str(),
        "authorization"
            | "proxy-authorization"
            | "x-api-key"
            | "x-goog-api-key"
            | "x-goog-user-project"
            | "api-key"
            | "apikey"
            | "cookie"
            | "set-cookie"
            | "chatgpt-account-id"
            | "openai-organization"
            | "openai-project"
            | "anthropic-organization-id"
            | "anthropic-workspace-id"
            | "sec-websocket-protocol"
            | "oai-device-id"
            | "x-codex-turn-metadata"
            | "x-codex-turn-state"
            | "thread-id"
            | "x-codex-thread-id"
            | "x-codex-window-id"
            | "x-codex-installation-id"
            | "conversation-id"
            | "x-conversation-id"
            | "x-client-request-id"
            | "x-request-id"
            | "x-trace-id"
            | "x-goog-request-params"
            | "x-anthropic-billing-header"
            | "from"
            | "referer"
            | "origin"
            | "forwarded"
            | "x-forwarded-for"
            | "x-real-ip"
            | "cf-connecting-ip"
            | "true-client-ip"
            | "x-client-ip"
            | "traceparent"
            | "tracestate"
            | "x-cloud-trace-context"
            | "sentry-trace"
            | "baggage"
    ) {
        return true;
    }
    if norm.starts_with("x-stainless-") {
        return true;
    }
    if ALWAYS_SECRET_HEADER_SUBSTRINGS
        .iter()
        .any(|k| norm.contains(k))
    {
        return true;
    }
    // Rate-limit headers (e.g. `anthropic-ratelimit-tokens-remaining`) are ONLY exempt
    // from the `"token"` keyword when no other secret keyword matched above.
    norm.contains("token") && !norm.contains("ratelimit")
}

/// Returns `true` for masked request headers whose values are either low-entropy SDK runtime
/// metadata (`x-stainless-*`) or non-credential tracking/session IDs that provider CLIs
/// legitimately mirror inside JSON request bodies (such as Codex's `prompt_cache_key` or
/// `client_metadata["x-codex-turn-metadata"]`, which `PiiGuard` replaces with random per-run IDs).
///
/// These headers remain ZK-masked in `Record0Layout` (and scanned against `record0_masked`),
/// while body/receipt credential leak scanners exclude them to prevent false positives against
/// scrubbed ephemeral IDs or SDK version strings.
pub fn is_body_mirrored_or_low_entropy_masked_header(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.starts_with("x-stainless-")
        || matches!(
            n.as_str(),
            "x-codex-turn-metadata"
                | "x-codex-installation-id"
                | "x-installation-id"
                | "x-codex-window-id"
                | "x-codex-thread-id"
                | "thread-id"
                | "session_id"
                | "session-id"
                | "x-codex-session-id"
                | "x-claude-code-session-id"
                | "conversation_id"
                | "conversation-id"
                | "x-conversation-id"
                | "x-client-request-id"
                | "x-request-id"
                | "oai-device-id"
                | "x-device-id"
                | "device-id"
                | "x-machine-id"
                | "x-trace-id"
                | "x-user-id"
                | "x-goog-request-params"
        )
}

/// Secret response header names redacted when building shareable/saved receipts.
pub fn is_secret_response_header(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let norm = n.replace('_', "-");
    if matches!(
        norm.as_str(),
        "set-cookie"
            | "cookie"
            | "authorization"
            | "proxy-authorization"
            | "x-api-key"
            | "x-goog-api-key"
            | "x-goog-user-project"
            | "api-key"
            | "apikey"
            | "chatgpt-account-id"
            | "anthropic-organization-id"
            | "anthropic-workspace-id"
            | "openai-organization"
            | "openai-project"
            | "cf-ray"
            | "location"
            | "x-codex-turn-state"
            | "x-codex-plan-type"
            | "x-codex-credits"
            | "x-oai-request-id"
            | "request-id"
            | "x-request-id"
            | "traceresponse"
            | "x-cloudaicompanion-trace-id"
            | "x-models-etag"
            | "report-to"
            | "nel"
            | "sec-websocket-protocol"
            | "x-forwarded-for"
            | "cf-connecting-ip"
            | "true-client-ip"
            | "x-real-ip"
            | "x-client-ip"
            | "forwarded"
            | "traceparent"
            | "tracestate"
            | "x-cloud-trace-context"
            | "sentry-trace"
            | "baggage"
            | "oai-device-id"
    ) {
        return true;
    }
    if norm.starts_with("x-codex-") {
        return true;
    }
    if ALWAYS_SECRET_HEADER_SUBSTRINGS
        .iter()
        .any(|k| norm.contains(k))
    {
        return true;
    }
    norm.contains("token") || norm.contains("ratelimit") || norm.contains("rate-limit")
}

/// Extracts raw values of auth/identity response headers so post-turn secret-leak scanning
/// can verify none of them leaked into shareable receipts or metadata.
pub fn extract_secret_response_header_values(headers: &[(String, String)]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for (k, v) in headers {
        let lower = k.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "set-cookie"
                | "anthropic-organization-id"
                | "anthropic-workspace-id"
                | "openai-organization"
                | "openai-project"
                | "x-codex-turn-state"
                | "authorization"
                | "sec-websocket-protocol"
        ) {
            let trimmed = trim_http_ows(v);
            if !trimmed.is_empty() {
                let bytes = trimmed.as_bytes().to_vec();
                if !out.contains(&bytes) {
                    out.push(bytes);
                }
            }
        }
    }
    out
}

// ============================================================================
// 2. Unmodified header-order splitting & strict Verifier Record 0 validation
// ============================================================================

/// Parsed and split HTTP/1.1 request ready for Record 0 secret-span attestation + body records.
///
/// Implements redacted [`fmt::Debug`] (never prints `secret_bytes`) and zeroizes `secret_bytes`
/// on [`Drop`].
#[derive(Clone)]
pub struct SplitRequest {
    pub request_line: String,
    pub method: String,
    pub target: String,
    pub host: String,
    pub record0_layout: Record0Layout,
    pub secret_bytes: Vec<u8>,
    pub secret_header_names: Vec<String>,
    pub body: Vec<u8>,
    pub content_encoding: Option<String>,
    pub wire_header_bytes_count: usize,
}

impl SplitRequest {
    /// Returns the individual secret byte slices corresponding to each `SecretSpan` in
    /// `record0_layout.secret_spans` (saturating/bounds-checked; never panics).
    pub fn secret_slices(&self) -> Vec<&[u8]> {
        let mut out = Vec::with_capacity(self.record0_layout.secret_spans.len());
        let mut off = 0usize;
        for span in &self.record0_layout.secret_spans {
            let n = span.end.saturating_sub(span.start);
            let Some(end) = off.checked_add(n) else {
                break;
            };
            if end > self.secret_bytes.len() {
                break;
            }
            out.push(&self.secret_bytes[off..end]);
            off = end;
        }
        out
    }
    /// Returns secret slices strictly for high-value credential/auth headers (excluding
    /// low-entropy `x-stainless-*` metadata and body-mirrored tracking IDs), suitable for
    /// scanning request/response bodies and receipts without false positives.
    pub fn credential_secret_slices(&self) -> Vec<&[u8]> {
        let mut out = Vec::with_capacity(self.record0_layout.secret_spans.len());
        let mut off = 0usize;
        for span in &self.record0_layout.secret_spans {
            let n = span.end.saturating_sub(span.start);
            let Some(end) = off.checked_add(n) else {
                break;
            };
            if end > self.secret_bytes.len() {
                break;
            }
            if !is_body_mirrored_or_low_entropy_masked_header(&span.header_name) {
                out.push(&self.secret_bytes[off..end]);
            }
            off = end;
        }
        out
    }
}

impl fmt::Debug for SplitRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitRequest")
            .field("request_line", &self.request_line)
            .field("method", &self.method)
            .field("target", &self.target)
            .field("host", &self.host)
            .field("record0_layout", &self.record0_layout)
            .field(
                "secret_bytes",
                &format_args!("<REDACTED {} B>", self.secret_bytes.len()),
            )
            .field("secret_header_names", &self.secret_header_names)
            .field("body_len", &self.body.len())
            .field("content_encoding", &self.content_encoding)
            .field("wire_header_bytes_count", &self.wire_header_bytes_count)
            .finish()
    }
}

impl Drop for SplitRequest {
    fn drop(&mut self) {
        self.secret_bytes.zeroize();
    }
}

/// Strictly validated HTTP/1.1 request head extracted by the Verifier from `Record0Layout`.
#[derive(Debug, Clone)]
pub struct ValidatedRequestHead {
    pub request_line: String,
    pub method: String,
    pub target: String,
    pub host: String,
    pub content_encoding: Option<String>,
    pub secret_header_names: Vec<String>,
}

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

/// Parses a strict RFC 9110 `Content-Length` value: non-empty ASCII digits ONLY (no `+`, `-`, spaces).
fn parse_strict_content_length(val: &str) -> Result<usize> {
    if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid Content-Length (must be strict ASCII digits): {val:?}");
    }
    val.parse::<usize>()
        .with_context(|| format!("Content-Length overflow: {val:?}"))
}

fn validate_request_method(method: &str) -> Result<()> {
    if !matches!(
        method,
        "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "OPTIONS"
    ) {
        bail!("disallowed HTTP request method: {method:?}");
    }
    Ok(())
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

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Strictly percent-decodes a query component, rejecting malformed `%` sequences.
fn percent_decode_strict(s: &str) -> Result<Vec<u8>> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                bail!("malformed percent-encoding in query parameter");
            }
            let hi = hex_nibble(bytes[i + 1])
                .ok_or_else(|| anyhow::anyhow!("malformed percent-encoding in query parameter"))?;
            let lo = hex_nibble(bytes[i + 2])
                .ok_or_else(|| anyhow::anyhow!("malformed percent-encoding in query parameter"))?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(out)
}

const SENSITIVE_QUERY_KEY_SUBSTRINGS: &[&str] = &[
    "key",
    "token",
    "secret",
    "pass",
    "auth",
    "bearer",
    "session",
    "sid",
    "csrf",
    "xsrf",
    "sig",
    "credential",
    "cookie",
    "email",
    "user",
    "account",
    "org",
    "tenant",
    "workspace",
    "project",
    "billing",
    "customer",
    "device",
    "jwt",
];

const EMBEDDED_QUERY_SECRET_PREFIXES: &[&str] = &[
    "sk-ant-",
    "sk-proj-",
    "sk_live_",
    "AIza",
    "ya29.",
    "AKIA",
    "ghp_",
    "github_pat_",
];

fn contains_embedded_jwt(s: &str) -> bool {
    let mut rest = s;
    while let Some(idx) = rest.find("eyJ") {
        let candidate = &rest[idx..];
        let token_len = candidate
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'='))
            .count();
        let token = &candidate[..token_len];
        let mut parts = token.split('.');
        if let (Some(h), Some(p), Some(sig), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
            && h.len() >= 4
            && !p.is_empty()
            && !sig.is_empty()
        {
            return true;
        }
        rest = &candidate[3..];
    }
    false
}

fn contains_embedded_query_secret(s: &str) -> bool {
    EMBEDDED_QUERY_SECRET_PREFIXES
        .iter()
        .any(|pfx| s.contains(pfx))
        || contains_embedded_jwt(s)
}

pub(crate) fn check_no_sensitive_query_params(target: &str) -> Result<()> {
    let Some((_, query)) = target.split_once('?') else {
        return Ok(());
    };
    for pair in query.split(['&', ';']) {
        if pair.is_empty() {
            continue;
        }
        let (raw_key, raw_val) = match pair.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (pair, None),
        };
        let decoded_key_bytes = percent_decode_strict(raw_key)?;
        let decoded_key_orig = String::from_utf8_lossy(&decoded_key_bytes);
        let key = decoded_key_orig.to_ascii_lowercase();
        if SENSITIVE_QUERY_KEY_SUBSTRINGS
            .iter()
            .any(|sub| key.contains(sub))
            || contains_embedded_query_secret(&decoded_key_orig)
        {
            bail!(
                "sensitive query parameter {raw_key:?} in request target is rejected to prevent credential leaks; pass credentials via HTTP headers (e.g. Authorization or x-api-key) instead"
            );
        }
        if let Some(rv) = raw_val {
            let decoded_val_bytes = percent_decode_strict(rv)?;
            let decoded_val = String::from_utf8_lossy(&decoded_val_bytes);
            if contains_embedded_query_secret(&decoded_val) {
                bail!(
                    "query parameter {raw_key:?} carries a credential/token value and is rejected to prevent credential leaks; pass credentials via HTTP headers (e.g. Authorization or x-api-key) instead"
                );
            }
        }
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

/// Validates a `Connection` header value so ONLY `keep-alive` and `close` tokens are permitted
/// (prevents hop-by-hop smuggling such as `Connection: Host`).
fn validate_connection_tokens(val: &str) -> Result<()> {
    let mut saw_token = false;
    for tok in val.split(',') {
        let t = trim_http_ows(tok);
        if t.is_empty() {
            continue;
        }
        if !t.eq_ignore_ascii_case("keep-alive") && !t.eq_ignore_ascii_case("close") {
            bail!("disallowed Connection header token: {t:?}");
        }
        saw_token = true;
    }
    if !saw_token {
        bail!("empty Connection header value");
    }
    Ok(())
}

/// Parses comma-separated `Transfer-Encoding` tokens across one or more headers.
fn parse_transfer_encoding_tokens(te_values: &[&str]) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    for &val in te_values {
        let mut saw_any = false;
        for part in val.split(',') {
            let t = trim_http_ows(part);
            if t.is_empty() {
                continue;
            }
            if !t.bytes().all(is_http_tchar) {
                bail!("invalid Transfer-Encoding token: {t:?}");
            }
            tokens.push(t.to_ascii_lowercase());
            saw_any = true;
        }
        if !saw_any {
            bail!("empty Transfer-Encoding header value");
        }
    }
    Ok(tokens)
}

/// Strictly validates a chunk size line (before `\r\n`):
/// - Rejects bare CR/LF
/// - Rejects leading whitespace, `+`, `-`, `0x`
/// - Allows ONLY `1*HEXDIG` (max 16 digits) + optional trailing SP/HTAB immediately before `;`
/// - Validates chunk-extension bytes (if present) are `0x09` or `0x20..=0x7E`.
fn parse_chunk_size_line(line: &[u8]) -> Result<usize> {
    if line.iter().any(|&b| b == b'\r' || b == b'\n') {
        bail!("chunk size line contains bare CR/LF");
    }
    let (size_bytes, ext_opt) = match line.iter().position(|&b| b == b';') {
        Some(semi) => (&line[..semi], Some(&line[semi..])),
        None => (line, None),
    };
    if let Some(ext) = ext_opt
        && ext
            .iter()
            .any(|&b| !(b == 0x09 || (0x20..=0x7e).contains(&b)))
    {
        bail!("chunk extension contains invalid byte");
    }
    let hex_bytes = if ext_opt.is_some() {
        let mut end = size_bytes.len();
        while end > 0 && (size_bytes[end - 1] == b' ' || size_bytes[end - 1] == b'\t') {
            end -= 1;
        }
        &size_bytes[..end]
    } else {
        size_bytes
    };
    if hex_bytes.is_empty() || !hex_bytes.iter().all(|b| b.is_ascii_hexdigit()) {
        bail!(
            "invalid hex chunk size: {:?}",
            String::from_utf8_lossy(size_bytes)
        );
    }
    if hex_bytes.len() > 16 {
        bail!("chunk size hex exceeds 16 digits");
    }
    let hex_str = std::str::from_utf8(hex_bytes).expect("ASCII hex digits");
    usize::from_str_radix(hex_str, 16)
        .with_context(|| format!("invalid hex chunk size: {hex_str:?}"))
}

/// Validates a non-empty chunked trailer header line (no bare CR/LF, no obs-fold, strict `tchar` name).
fn validate_trailer_line(line: &[u8]) -> Result<()> {
    if line.is_empty() {
        bail!("empty trailer line");
    }
    if line.iter().any(|&b| b == b'\r' || b == b'\n') {
        bail!("trailer line contains bare CR/LF");
    }
    if line[0] == b' ' || line[0] == b'\t' {
        bail!("obs-fold continuation in chunked trailer is forbidden");
    }
    let Some(colon) = line.iter().position(|&b| b == b':') else {
        bail!("malformed chunked trailer line (missing ':')");
    };
    let name = &line[..colon];
    if name.is_empty() || !name.iter().all(|&b| is_http_tchar(b)) {
        bail!("invalid chunked trailer header name");
    }
    let val = &line[colon + 1..];
    if val
        .iter()
        .any(|&b| b == 0 || (b < 0x20 && b != 0x09) || b == 0x7f)
    {
        bail!("invalid control byte in chunked trailer value");
    }
    Ok(())
}

struct ParsedRequestHead {
    request_line: String,
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    host_count: usize,
    is_chunked: bool,
    content_length: Option<usize>,
}

/// Unified strict CRLF-only HTTP/1.1 request header parser shared by [`read_http_request`] and
/// [`parse_and_split_http_request`].
fn parse_strict_http_request_head(raw_head: &[u8]) -> Result<ParsedRequestHead> {
    if raw_head.len() > MAX_HEADER_BYTES {
        bail!("HTTP request headers exceed {MAX_HEADER_BYTES} bytes");
    }
    if raw_head.len() < 4 || &raw_head[raw_head.len() - 4..] != b"\r\n\r\n" {
        bail!("HTTP request headers must terminate with \\r\\n\\r\\n without trailing bytes");
    }

    let head_body = &raw_head[..raw_head.len() - 4];
    if find_sub(head_body, b"\r\n\r\n", 0).is_some() {
        bail!("HTTP request headers contain embedded \\r\\n\\r\\n");
    }

    let lines = split_strict_crlf_lines(head_body)?;
    if lines.is_empty() {
        bail!("empty HTTP request header block");
    }

    let (rl_start, rl_end) = lines[0];
    if rl_start == rl_end {
        bail!("empty HTTP request line");
    }
    let rl_bytes = &head_body[rl_start..rl_end];
    if !rl_bytes.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        bail!("HTTP request line contains invalid byte outside 0x20..=0x7E");
    }
    let rl_str = std::str::from_utf8(rl_bytes).expect("ASCII request line");
    let mut rl_parts = rl_str.split(' ');
    let method = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP method in request line: {rl_str:?}"))?;
    let target = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP target in request line: {rl_str:?}"))?;
    let version = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP version in request line: {rl_str:?}"))?;
    if rl_parts.next().is_some() {
        bail!("invalid HTTP request line (extra spaces): {rl_str:?}");
    }
    validate_request_method(method)?;
    validate_request_target(target)?;
    if version != "HTTP/1.1" {
        bail!("unsupported HTTP request version (only HTTP/1.1 is allowed): {version:?}");
    }
    let request_line = rl_str.to_string();
    let method = method.to_string();
    let target = target.to_string();

    let mut headers: Vec<(String, String)> = Vec::with_capacity(lines.len().saturating_sub(1));
    let mut host_count = 0usize;
    let mut auth_count = 0usize;
    let mut te_values: Vec<&str> = Vec::new();
    let mut content_length: Option<usize> = None;

    for &(line_start, line_end) in &lines[1..] {
        if line_start == line_end {
            bail!("empty line inside HTTP request header block");
        }
        let line = &head_body[line_start..line_end];
        if line[0] == b' ' || line[0] == b'\t' {
            bail!("obs-fold continuation header is forbidden in HTTP request");
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            bail!("malformed HTTP header line (missing ':')");
        };
        let name_bytes = &line[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
            bail!(
                "invalid HTTP header name (must be RFC 9110 tchar, no whitespace): {:?}",
                String::from_utf8_lossy(name_bytes)
            );
        }
        let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");

        let val_bytes = &line[colon + 1..];
        if !val_bytes
            .iter()
            .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
        {
            bail!("HTTP header {name:?} contains invalid byte outside HTAB / 0x20..=0x7E");
        }
        let raw_val = std::str::from_utf8(val_bytes).expect("ASCII header value");
        let val = trim_http_ows(raw_val);

        if name.eq_ignore_ascii_case("host") {
            host_count += 1;
            if host_count > 1 {
                bail!("duplicate Host header in HTTP request ({host_count})");
            }
        } else if name.eq_ignore_ascii_case("authorization") {
            auth_count += 1;
            if auth_count > 1 {
                bail!("duplicate Authorization header in HTTP request ({auth_count})");
            }
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            te_values.push(val);
        } else if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                bail!("duplicate Content-Length header in HTTP request");
            }
            let cl = parse_strict_content_length(val)?;
            if cl > MAX_BODY_BYTES {
                bail!("HTTP request Content-Length ({cl} B) exceeds limit ({MAX_BODY_BYTES} B)");
            }
            content_length = Some(cl);
        }

        headers.push((name.to_string(), val.to_string()));
    }

    let is_chunked = if te_values.is_empty() {
        false
    } else {
        if content_length.is_some() {
            bail!("HTTP request contains both Transfer-Encoding and Content-Length");
        }
        let tokens = parse_transfer_encoding_tokens(&te_values)?;
        if tokens.len() != 1 || tokens[0] != "chunked" {
            bail!("unsupported request Transfer-Encoding token list: {tokens:?}");
        }
        true
    };

    Ok(ParsedRequestHead {
        request_line,
        method,
        target,
        headers,
        host_count,
        is_chunked,
        content_length,
    })
}

/// Strictly validates Record 0's public HTTP/1.1 header template on the Verifier side:
/// - Calls `layout.validate()` (bounds `1..=16384`, trailing `0x17`, sorted non-overlapping zeroed spans).
/// - Requires exact `\r\n\r\n` terminator, no earlier `\r\n\r\n`, no bare CR/LF, no NUL outside `secret_spans`.
/// - Forbids any `SecretSpan` from overlapping the request line, header names, `:`, `\r\n`, or `\r\n\r\n`.
/// - Enforces strict HTTP/1.1 request line (method allowlist, origin-form target, no sensitive query params, `HTTP/1.1`).
/// - Enforces strict RFC 9110 `tchar` header names (no `.trim()`, no obs-fold, no space before `:`).
/// - Validates every non-secret byte of EVERY header value (including public prefix/gap/suffix bytes on secret headers) is `0x09` or `0x20..=0x7E`.
/// - Requires every `SecretSpan` to match a real secret header value (and on `authorization`, only empty / `"Bearer "` / `"Basic "` prefix), rejects non-secret headers in `secret_spans`, and rejects unmasked non-empty secret headers.
/// - Requires exact `Host` count == 1 matching `expected_host` (case-insensitive host, exact port if present).
/// - Unconditionally rejects `Transfer-Encoding`, `Expect`, `Upgrade`, `Proxy-Connection`, `Proxy-Authorization`, and `TE`.
/// - Restricts `Connection` tokens strictly to `keep-alive` and `close`.
/// - Allows at most 1 strict ASCII-digit `Content-Length` matching `expected_body_len` (required when `expected_body_len > 0`).
pub fn verifier_validate_record0_layout(
    layout: &crate::types::Record0Layout,
    expected_host: &str,
    expected_body_len: usize,
) -> Result<ValidatedRequestHead> {
    layout.validate()?;
    let (exp_host, exp_port) = parse_host_port(expected_host)
        .with_context(|| format!("invalid expected_host: {expected_host:?}"))?;
    if expected_body_len > MAX_BODY_BYTES {
        bail!(
            "expected_body_len ({expected_body_len} B) exceeds limit ({MAX_BODY_BYTES} B)"
        );
    }

    let head = &layout.masked_inner_plaintext[..layout.header_len];
    if head.len() < 4 || &head[head.len() - 4..] != b"\r\n\r\n" {
        bail!("Record 0 headers must terminate with \\r\\n\\r\\n");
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
        bail!("Record 0 headers contain embedded \\r\\n\\r\\n");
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
        .ok_or_else(|| anyhow::anyhow!("missing HTTP method in Record 0 request line"))?;
    let target = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP target in Record 0 request line"))?;
    let version = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP version in Record 0 request line"))?;
    if rl_parts.next().is_some() {
        bail!("invalid Record 0 HTTP request line (extra spaces): {rl_str:?}");
    }
    validate_request_method(method)?;
    validate_request_target(target)?;
    check_no_sensitive_query_params(target)?;
    if version != "HTTP/1.1" {
        bail!("invalid Record 0 HTTP version (only HTTP/1.1 is allowed): {version:?}");
    }
    let request_line = rl_str.to_string();
    let method = method.to_string();
    let target = target.to_string();

    let mut host_count = 0usize;
    let mut validated_host: Option<String> = None;
    let mut auth_count = 0usize;
    let mut content_length: Option<usize> = None;
    let mut content_encoding: Option<String> = None;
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

        // Validate EVERY non-secret byte across the entire header value region (including any
        // public prefix, gap, or suffix bytes on secret header lines).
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
                | "upgrade"
                | "proxy-connection"
                | "proxy-authorization"
                | "te"
        ) {
            bail!("forbidden HTTP header in Record 0: {name:?}");
        }

        if lower == "authorization" {
            auth_count += 1;
            if auth_count > 1 {
                bail!("duplicate Authorization header in Record 0");
            }
        }

        let line_spans: Vec<&SecretSpan> = layout
            .secret_spans
            .iter()
            .filter(|s| s.start < line_end && s.end > line_start)
            .collect();
        let is_secret = is_secret_request_header(&lower);

        if !line_spans.is_empty() {
            if !is_secret {
                bail!("SecretSpan placed inside non-secret header {name:?}");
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
                    bail!("Record 0 Authorization SecretSpan must cover the full credential after optional Bearer/Basic prefix");
                }
            } else if line_spans.len() != 1
                || line_spans[0].start != val_start
                || line_spans[0].end != val_end
            {
                bail!(
                    "Record 0 secret header {name:?} must be masked by a single full-value SecretSpan"
                );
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
            "connection" => {
                validate_connection_tokens(val)?;
            }
            "content-length" => {
                if content_length.is_some() {
                    bail!("duplicate Content-Length header in Record 0");
                }
                let cl = parse_strict_content_length(val)?;
                content_length = Some(cl);
            }
            "content-encoding" => {
                if !val.is_empty() {
                    if let Some(existing) = &mut content_encoding {
                        existing.push_str(", ");
                        existing.push_str(val);
                    } else {
                        content_encoding = Some(val.to_string());
                    }
                }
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
        bail!("Record 0 must contain exactly one Host header (found {host_count})");
    }

    if matches!(method.as_str(), "GET" | "HEAD" | "OPTIONS")
        && (expected_body_len > 0 || content_length.is_some_and(|cl| cl > 0))
    {
        bail!(
            "Record 0 {method} request must not carry a non-empty body (expected_body_len={expected_body_len}, content_length={content_length:?})"
        );
    }

    if expected_body_len > 0 {
        match content_length {
            Some(cl) if cl == expected_body_len => {}
            Some(cl) => bail!(
                "Record 0 Content-Length ({cl}) does not match expected body length ({expected_body_len})"
            ),
            None => bail!(
                "Record 0 missing Content-Length header for {expected_body_len}-byte body"
            ),
        }
    } else if let Some(cl) = content_length
        && cl != 0
    {
        bail!("Record 0 Content-Length ({cl}) does not match empty body (0)");
    }

    Ok(ValidatedRequestHead {
        request_line,
        method,
        target,
        host: validated_host.expect("host_count == 1"),
        content_encoding,
        secret_header_names,
    })
}

/// Parses an HTTP/1.1 request header block and splits secret header values into `Record0Layout`
/// while preserving the EXACT header order and header names sent by the CLI.
///
/// Minimal wire normalizations applied:
/// - Rewrites `Host` value in place to `upstream_host` (or inserts `Host: {upstream_host}\r\n`
///   immediately after the request line if absent).
/// - Validates `Connection` tokens (`keep-alive`/`close` only), normalizes to `keep-alive`,
///   and deduplicates multiple `Connection` headers.
/// - Drops hop-by-hop `Proxy-Connection`, `Proxy-Authorization`, and `Expect: 100-continue`.
/// - Replaces `Transfer-Encoding: chunked` in place with `Content-Length: {body.len()}` (since
///   `read_http_request` already dechunked `body`).
/// - Rejects sensitive query-string parameters (`?key=`, `?api_key=`, `?token=`, etc.).
/// - For every header matching `is_secret_request_header(name)`:
///   - If `authorization` and value starts with `"Bearer "` or `"Basic "` (case-insensitive),
///     keeps the scheme + space in the public template and marks only the credential bytes after it.
///   - Otherwise marks the entire trimmed header value as a `SecretSpan`.
///   - Zeroes those bytes in `masked_inner_plaintext`, appends the true bytes to `secret_bytes`
///     in sorted span order, and validates every secret byte is in `0x20..=0x7E`.
pub fn parse_and_split_http_request(
    raw_head: &[u8],
    body: Vec<u8>,
    upstream_host: &str,
) -> Result<SplitRequest> {
    parse_host_port(upstream_host)
        .with_context(|| format!("invalid upstream_host: {upstream_host:?}"))?;
    if body.len() > MAX_BODY_BYTES {
        bail!("HTTP request body ({} B) exceeds limit ({MAX_BODY_BYTES} B)", body.len());
    }

    let parsed = parse_strict_http_request_head(raw_head)?;
    check_no_sensitive_query_params(&parsed.target)?;

    if !parsed.is_chunked
        && let Some(cl) = parsed.content_length
        && cl != body.len()
    {
        bail!(
            "HTTP request Content-Length ({cl}) does not match body length ({})",
            body.len()
        );
    }

    let mut masked = Vec::with_capacity(raw_head.len().saturating_add(64));
    let mut secret_spans: Vec<SecretSpan> = Vec::new();
    let mut secret_bytes = Zeroizing::new(Vec::<u8>::new());
    let mut secret_header_names: Vec<String> = Vec::new();
    let mut content_encoding: Option<String> = None;
    let mut emitted_cl = false;
    let mut emitted_connection = false;

    masked.extend_from_slice(parsed.request_line.as_bytes());
    masked.extend_from_slice(b"\r\n");

    if parsed.host_count == 0 {
        masked.extend_from_slice(b"Host: ");
        masked.extend_from_slice(upstream_host.as_bytes());
        masked.extend_from_slice(b"\r\n");
    }

    for (name, val) in &parsed.headers {
        let lower = name.to_ascii_lowercase();

        if lower == "proxy-connection" || lower == "proxy-authorization" {
            continue;
        }

        if lower == "expect" {
            if val.eq_ignore_ascii_case("100-continue") {
                continue;
            }
            bail!("unsupported HTTP Expect header value: {val:?}");
        }

        if lower == "upgrade" || lower == "te" {
            bail!("unsupported hop-by-hop HTTP header: {name:?}");
        }

        if lower == "host" {
            masked.extend_from_slice(name.as_bytes());
            masked.extend_from_slice(b": ");
            masked.extend_from_slice(upstream_host.as_bytes());
            masked.extend_from_slice(b"\r\n");
            continue;
        }

        if lower == "connection" {
            validate_connection_tokens(val)?;
            if !emitted_connection {
                masked.extend_from_slice(name.as_bytes());
                masked.extend_from_slice(b": keep-alive\r\n");
                emitted_connection = true;
            }
            continue;
        }

        if lower == "transfer-encoding" {
            if !emitted_cl {
                masked.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
                emitted_cl = true;
            }
            continue;
        }

        if lower == "content-length" {
            emitted_cl = true;
            masked.extend_from_slice(name.as_bytes());
            masked.extend_from_slice(b": ");
            masked.extend_from_slice(val.as_bytes());
            masked.extend_from_slice(b"\r\n");
            continue;
        }

        if lower == "content-encoding" && !val.is_empty() {
            if let Some(existing) = &mut content_encoding {
                existing.push_str(", ");
                existing.push_str(val);
            } else {
                content_encoding = Some(val.clone());
            }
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

    if !emitted_cl && !body.is_empty() {
        masked.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }

    // End of HTTP header block.
    masked.extend_from_slice(b"\r\n");
    let header_len = masked.len();

    // TLS 1.3 inner content type byte (`0x17` = ApplicationData).
    masked.push(CONTENT_APPLICATION_DATA);

    let record0_layout = Record0Layout {
        header_len,
        secret_spans,
        masked_inner_plaintext: masked,
    };
    verifier_validate_record0_layout(&record0_layout, upstream_host, body.len())?;

    Ok(SplitRequest {
        request_line: parsed.request_line,
        method: parsed.method,
        target: parsed.target,
        host: upstream_host.to_string(),
        record0_layout,
        secret_bytes: std::mem::take(&mut *secret_bytes),
        secret_header_names,
        body,
        content_encoding,
        wire_header_bytes_count: header_len,
    })
}

// ============================================================================
// 3. Local HTTP/1.1 request reader (`read_http_request`)
// ============================================================================

/// Reads one complete HTTP/1.1 request `(raw_head, body)` from an async stream.
///
/// - Returns `Ok(None)` cleanly if EOF occurs before reading any byte (supports HTTP/1.1
///   keep-alive between the local CLI and our relay).
/// - Reads headers strictly bounded to `MAX_HEADER_BYTES` (16 KiB) without over-reading into a
///   subsequent keep-alive/pipelined request.
/// - Handles both `Content-Length` and `Transfer-Encoding: chunked` request bodies using
///   bounded incremental 64 KiB reads (never allocates upfront from untrusted lengths), returning
///   the exact dechunked body bytes.
pub async fn read_http_request<R: AsyncRead + Unpin>(
    r: &mut R,
) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
    let mut raw_head = Zeroizing::new(Vec::with_capacity(2048));
    let mut byte = [0u8; 1];

    loop {
        let n = r.read(&mut byte).await?;
        if n == 0 {
            if raw_head.is_empty() {
                return Ok(None);
            }
            bail!("EOF before HTTP header terminator");
        }
        if raw_head.len() >= MAX_HEADER_BYTES {
            bail!("HTTP request headers exceed {MAX_HEADER_BYTES} bytes");
        }
        raw_head.push(byte[0]);
        if raw_head.len() >= 4 && &raw_head[raw_head.len() - 4..] == b"\r\n\r\n" {
            break;
        }
    }

    let parsed = parse_strict_http_request_head(&raw_head)?;

    if parsed.is_chunked {
        let body = read_chunked_body_exact(r).await?;
        return Ok(Some((std::mem::take(&mut *raw_head), body)));
    }

    let cl = parsed.content_length.unwrap_or(0);
    if cl > MAX_BODY_BYTES {
        bail!("HTTP request body ({cl} B) exceeds limit ({MAX_BODY_BYTES} B)");
    }
    let mut body = Vec::new();
    if cl > 0 {
        read_exact_incremental(r, &mut body, cl)
            .await
            .with_context(|| format!("EOF reading {cl}-byte HTTP request body"))?;
    }
    Ok(Some((std::mem::take(&mut *raw_head), body)))
}

async fn read_exact_incremental<R: AsyncRead + Unpin>(
    r: &mut R,
    out: &mut Vec<u8>,
    len: usize,
) -> Result<()> {
    let mut remaining = len;
    let mut buf = [0u8; READ_CHUNK_BYTES];
    while remaining > 0 {
        let want = remaining.min(buf.len());
        let n = r.read(&mut buf[..want]).await?;
        if n == 0 {
            bail!("unexpected EOF reading HTTP body ({remaining} of {len} bytes remaining)");
        }
        out.extend_from_slice(&buf[..n]);
        remaining -= n;
    }
    Ok(())
}

async fn read_crlf_line<R: AsyncRead + Unpin>(r: &mut R, max_len: usize) -> Result<Vec<u8>> {
    let mut line = Vec::with_capacity(64);
    let mut byte = [0u8; 1];
    loop {
        let n = r.read(&mut byte).await?;
        if n == 0 {
            bail!("unexpected EOF inside chunked HTTP request body");
        }
        let b = byte[0];
        if line.last() == Some(&b'\r') {
            if b == b'\n' {
                line.pop();
                return Ok(line);
            }
            bail!("bare CR inside chunked framing line");
        }
        if b == b'\n' {
            bail!("bare LF inside chunked framing line");
        }
        if b != b'\r' && line.len() >= max_len {
            bail!("chunked framing line exceeds {max_len} bytes");
        }
        line.push(b);
    }
}

async fn read_chunked_body_exact<R: AsyncRead + Unpin>(r: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let size_line = read_crlf_line(r, 8192).await?;
        let chunk_size = parse_chunk_size_line(&size_line)?;

        if chunk_size == 0 {
            // Consume bounded optional trailer header lines until empty `\r\n`.
            let mut trailer_lines = 0usize;
            let mut trailer_bytes = 0usize;
            loop {
                let remaining_bytes = MAX_TRAILER_BYTES.saturating_sub(trailer_bytes);
                let trailer = read_crlf_line(r, remaining_bytes).await?;
                if trailer.is_empty() {
                    return Ok(out);
                }
                validate_trailer_line(&trailer)?;
                trailer_lines += 1;
                if trailer_lines > MAX_TRAILER_LINES {
                    bail!("chunked request trailers exceed {MAX_TRAILER_LINES} lines");
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len().saturating_add(2));
                if trailer_bytes > MAX_TRAILER_BYTES {
                    bail!("chunked request trailers exceed {MAX_TRAILER_BYTES} bytes");
                }
            }
        }

        let new_len = out
            .len()
            .checked_add(chunk_size)
            .ok_or_else(|| anyhow::anyhow!("chunked body length overflow"))?;
        if new_len > MAX_BODY_BYTES {
            bail!("chunked request body exceeds limit ({MAX_BODY_BYTES} B)");
        }

        read_exact_incremental(r, &mut out, chunk_size)
            .await
            .context("EOF inside chunked request data")?;

        let mut crlf = [0u8; 2];
        r.read_exact(&mut crlf)
            .await
            .context("EOF reading CRLF after chunk data")?;
        if &crlf != b"\r\n" {
            bail!("missing CRLF after chunk data");
        }
    }
}

// ============================================================================
// 4. Bounded Zstd Codec & Multi-turn Delta Codec (`encode_body_delta` / `decode_body_delta`)
// ============================================================================

/// Decompresses a zstd payload while enforcing strict caps on both decoder window memory
/// (`2^25 = 32 MiB`) and decompressed output size (`max_bytes`), preventing decompression bombs.
pub fn zstd_decode_bounded(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut decoder =
        zstd::stream::read::Decoder::new(input).context("initialize zstd stream decoder")?;
    decoder
        .window_log_max(ZSTD_WINDOW_LOG_MAX)
        .context("configure zstd window_log_max")?;

    let limit = (max_bytes as u64).saturating_add(1);
    let mut limited = decoder.take(limit);
    let mut out = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        match limited.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    bail!("zstd decoded payload exceeds limit ({max_bytes} B)");
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("zstd stream decompression failed"),
        }
    }
    Ok(out)
}

/// Encodes `new_body` using the smallest wire representation among `PrefixSuffixDelta`
/// (computed first when `prev_body` is available), `ZstdFull`, and `Raw`.
pub fn encode_body_delta(prev_body: Option<&[u8]>, new_body: &[u8]) -> BodyPayload {
    let raw = BodyPayload::Raw(new_body.to_vec());
    let mut best_size = payload_wire_size(&raw);
    let mut best = raw;
    let mut skip_zstd_full = false;

    if let Some(prev) = prev_body {
        let max_prefix = prev.len().min(new_body.len());
        let prefix_len = longest_common_prefix(&prev[..max_prefix], &new_body[..max_prefix]);

        let max_suffix = (prev.len() - prefix_len).min(new_body.len() - prefix_len);
        let suffix_len = longest_common_suffix(
            &prev[prev.len() - max_suffix..],
            &new_body[new_body.len() - max_suffix..],
        );

        let middle = &new_body[prefix_len..new_body.len() - suffix_len];
        let (middle_zstd, encoded_middle) = match zstd::encode_all(middle, 3) {
            Ok(z) if z.len() + 32 <= middle.len() => (true, z),
            _ => (false, middle.to_vec()),
        };
        let prev_body_sha256: [u8; 32] = Sha256::digest(prev).into();

        let delta = BodyPayload::PrefixSuffixDelta {
            prev_body_sha256,
            prefix_len,
            suffix_len,
            middle_zstd,
            middle: encoded_middle,
        };
        let delta_size = payload_wire_size(&delta);
        if delta_size < best_size {
            best_size = delta_size;
            best = delta;
        }

        // When the delta already reuses at least half of `new_body` and shrunk the payload
        // substantially, skip compressing the entire multi-megabyte `new_body` with zstd.
        let shared = prefix_len.saturating_add(suffix_len);
        if shared > 0
            && shared >= new_body.len() / 2
            && best_size <= (new_body.len() as u64) / 2 + 128
        {
            skip_zstd_full = true;
        }
    }

    if !skip_zstd_full
        && let Ok(zstd_full_bytes) = zstd::encode_all(new_body, 3)
    {
        let zstd_full = BodyPayload::ZstdFull(zstd_full_bytes);
        let zstd_size = payload_wire_size(&zstd_full);
        if zstd_size < best_size {
            best = zstd_full;
        }
    }

    best
}

/// Decodes a `BodyPayload` back into the exact byte-for-byte request body.
/// Strictly verifies `prev_body_sha256` on `PrefixSuffixDelta` and bounds all decoded sizes
/// to `MAX_BODY_BYTES`.
pub fn decode_body_delta(prev_body: Option<&[u8]>, payload: &BodyPayload) -> Result<Vec<u8>> {
    match payload {
        BodyPayload::Raw(bytes) => {
            if bytes.len() > MAX_BODY_BYTES {
                bail!(
                    "Raw body ({} B) exceeds limit ({MAX_BODY_BYTES} B)",
                    bytes.len()
                );
            }
            Ok(bytes.clone())
        }
        BodyPayload::ZstdFull(compressed) => {
            zstd_decode_bounded(compressed.as_slice(), MAX_BODY_BYTES)
                .context("zstd decode full body")
        }
        BodyPayload::PrefixSuffixDelta {
            prev_body_sha256,
            prefix_len,
            suffix_len,
            middle_zstd,
            middle,
        } => {
            let prev = prev_body.ok_or_else(|| {
                anyhow::anyhow!("PrefixSuffixDelta requires previous turn body")
            })?;
            let actual_sha: [u8; 32] = Sha256::digest(prev).into();
            if &actual_sha != prev_body_sha256 {
                bail!(
                    "PrefixSuffixDelta prev_body_sha256 mismatch: expected {}, got {}",
                    hex::encode(prev_body_sha256),
                    hex::encode(actual_sha)
                );
            }
            let covered = prefix_len.checked_add(*suffix_len).ok_or_else(|| {
                anyhow::anyhow!("PrefixSuffixDelta prefix_len + suffix_len overflow")
            })?;
            if covered > prev.len() {
                bail!(
                    "PrefixSuffixDelta prefix_len ({prefix_len}) + suffix_len ({suffix_len}) exceeds prev_body len ({})",
                    prev.len()
                );
            }
            let max_middle = MAX_BODY_BYTES.checked_sub(covered).ok_or_else(|| {
                anyhow::anyhow!(
                    "PrefixSuffixDelta prefix_len + suffix_len ({covered} B) exceeds limit ({MAX_BODY_BYTES} B)"
                )
            })?;

            let decoded_middle: Vec<u8>;
            let middle_slice: &[u8] = if *middle_zstd {
                decoded_middle = zstd_decode_bounded(middle.as_slice(), max_middle)
                    .context("zstd decode PrefixSuffixDelta middle")?;
                &decoded_middle
            } else {
                if middle.len() > max_middle {
                    bail!(
                        "PrefixSuffixDelta raw middle ({} B) causes reconstructed body to exceed limit ({MAX_BODY_BYTES} B)",
                        middle.len()
                    );
                }
                middle.as_slice()
            };

            let total_len = covered
                .checked_add(middle_slice.len())
                .ok_or_else(|| anyhow::anyhow!("PrefixSuffixDelta reconstructed length overflow"))?;
            if total_len > MAX_BODY_BYTES {
                bail!(
                    "PrefixSuffixDelta reconstructed body ({total_len} B) exceeds limit ({MAX_BODY_BYTES} B)"
                );
            }

            let mut out = Vec::with_capacity(total_len);
            out.extend_from_slice(&prev[..*prefix_len]);
            out.extend_from_slice(middle_slice);
            out.extend_from_slice(&prev[prev.len() - *suffix_len..]);
            Ok(out)
        }
    }
}

fn payload_wire_size(payload: &BodyPayload) -> u64 {
    bincode::serialized_size(payload).unwrap_or(u64::MAX)
}

fn longest_common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n && a[i..i + 8] == b[i..i + 8] {
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

fn longest_common_suffix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n
        && a[a.len() - i - 8..a.len() - i] == b[b.len() - i - 8..b.len() - i]
    {
        i += 8;
    }
    while i < n && a[a.len() - 1 - i] == b[b.len() - 1 - i] {
        i += 1;
    }
    i
}

// ============================================================================
// 5. Incremental Live-Streaming HTTP/1.1 Response Tracker
// ============================================================================

/// Summary of a completed HTTP/1.1 response, suitable for attestation receipts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedHttpResponse {
    pub status_line: String,
    pub status_code: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub response_model: Option<String>,
    pub response_text_preview: String,
    pub keep_alive: bool,
}

#[derive(Debug, Clone)]
enum ChunkPhase {
    ReadingSizeLine,
    ReadingData { remaining: usize },
    ReadingDataCrlf,
    ReadingTrailers,
    Done,
}

#[derive(Debug, Clone)]
struct ChunkedTracker {
    cursor: usize,
    scan_pos: usize,
    phase: ChunkPhase,
    decoded_body: Vec<u8>,
    trailer_lines: usize,
    trailer_bytes: usize,
}

#[derive(Debug, Clone)]
enum ResponseFraming {
    ReadingHeaders,
    ZeroBody,
    ContentLength(usize),
    Chunked(ChunkedTracker),
    UntilEof,
}

/// Incremental HTTP/1.1 response parser and framing tracker for live SSE streaming over
/// persistent keep-alive TLS 1.3 connections.
#[derive(Debug, Clone)]
pub struct HttpResponseStreamTracker {
    raw: Vec<u8>,
    framing: ResponseFraming,
    parse_offset: usize,
    header_scan_pos: usize,
    body_start: usize,
    status_line: Option<String>,
    status_code: Option<u16>,
    headers: Vec<(String, String)>,
    keep_alive: bool,
    complete: bool,
    poisoned: bool,
    request_is_head: bool,
    interim_count: u8,
    max_response_bytes: usize,
}

impl Default for HttpResponseStreamTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for HttpResponseStreamTracker {
    fn drop(&mut self) {
        self.raw.zeroize();
        if let ResponseFraming::Chunked(ref mut st) = self.framing {
            st.decoded_body.zeroize();
        }
        if let Some(ref mut sl) = self.status_line {
            sl.zeroize();
        }
        for (k, v) in &mut self.headers {
            k.zeroize();
            v.zeroize();
        }
    }
}

impl HttpResponseStreamTracker {
    pub fn new() -> Self {
        Self::for_method("")
    }

    /// Creates a response stream tracker aware of the HTTP request method (e.g., `HEAD` responses
    /// never carry a message body even if `Content-Length` or `Transfer-Encoding` is present).
    pub fn for_method(method: &str) -> Self {
        Self {
            raw: Vec::new(),
            framing: ResponseFraming::ReadingHeaders,
            parse_offset: 0,
            header_scan_pos: 0,
            body_start: 0,
            status_line: None,
            status_code: None,
            headers: Vec::new(),
            keep_alive: false,
            complete: false,
            poisoned: false,
            request_is_head: method.eq_ignore_ascii_case("HEAD"),
            interim_count: 0,
            max_response_bytes: MAX_BODY_BYTES,
        }
    }

    /// Returns `true` if the response body is delimited by transport EOF (no `Content-Length`
    /// and no `Transfer-Encoding: chunked`).
    pub fn is_until_eof(&self) -> bool {
        matches!(self.framing, ResponseFraming::UntilEof)
    }

    /// Feeds newly decrypted HTTP/1.1 response bytes into the incremental tracker.
    /// Any framing error permanently poisons the tracker, rejecting all subsequent calls.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<()> {
        if self.poisoned {
            bail!("HTTP response stream tracker is poisoned after a prior framing error");
        }
        let res = self.feed_inner(chunk);
        if res.is_err() {
            self.poisoned = true;
            self.complete = false;
            self.keep_alive = false;
        }
        res
    }

    fn feed_inner(&mut self, chunk: &[u8]) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self.complete {
            bail!(
                "received {} unexpected trailing bytes after complete HTTP response",
                chunk.len()
            );
        }

        let new_len = self
            .raw
            .len()
            .checked_add(chunk.len())
            .ok_or_else(|| anyhow::anyhow!("HTTP response byte length overflow"))?;
        if new_len > self.max_response_bytes {
            bail!(
                "HTTP response ({new_len} B) exceeds limit ({} B)",
                self.max_response_bytes
            );
        }

        self.raw.extend_from_slice(chunk);

        // Loop to consume any interim 1xx response headers (100/102/103/etc.) until the final
        // response header block is parsed or more bytes are needed.
        while matches!(self.framing, ResponseFraming::ReadingHeaders) {
            let search_from = self.header_scan_pos.max(self.parse_offset);
            let Some(head_end) = find_sub(&self.raw, b"\r\n\r\n", search_from) else {
                self.header_scan_pos = self.raw.len().saturating_sub(3).max(self.parse_offset);
                if self.raw.len() - self.parse_offset > MAX_RESPONSE_HEADER_BYTES {
                    bail!(
                        "HTTP response headers exceed {} bytes",
                        MAX_RESPONSE_HEADER_BYTES
                    );
                }
                return Ok(());
            };
            if (head_end + 4) - self.parse_offset > MAX_RESPONSE_HEADER_BYTES {
                bail!(
                    "HTTP response headers exceed {} bytes",
                    MAX_RESPONSE_HEADER_BYTES
                );
            }
            self.parse_response_headers(head_end)?;
        }

        self.advance_body()
    }

    /// Signals transport EOF (or TLS `close_notify`). Completes `UntilEof` responses;
    /// poisons the tracker if EOF occurs before headers or framed body complete.
    pub fn mark_eof(&mut self) {
        if self.poisoned {
            return;
        }
        match self.framing {
            ResponseFraming::UntilEof => {
                self.complete = true;
            }
            ResponseFraming::ZeroBody
            | ResponseFraming::ContentLength(_)
            | ResponseFraming::Chunked(_)
                if self.complete => {}
            _ => {
                self.poisoned = true;
                self.complete = false;
                self.keep_alive = false;
            }
        }
    }

    pub fn is_complete(&self) -> bool {
        self.complete && !self.poisoned
    }

    /// Returns `true` once the final HTTP response headers have been completely parsed
    /// (including after skipping any `1xx` interim responses), before the body finishes streaming.
    pub fn headers_complete(&self) -> bool {
        !self.poisoned && !matches!(self.framing, ResponseFraming::ReadingHeaders)
    }

    /// Returns the parsed final HTTP response headers as soon as headers complete (before the
    /// response body finishes streaming), or `None` if headers are incomplete or the tracker is poisoned.
    pub fn raw_response_headers(&self) -> Option<&[(String, String)]> {
        if self.headers_complete() {
            Some(&self.headers)
        } else {
            None
        }
    }

    pub fn status_code(&self) -> Option<u16> {
        self.status_code
    }

    pub fn is_keep_alive(&self) -> bool {
        self.keep_alive && !self.poisoned
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.raw
    }

    /// Produces a structured `ParsedHttpResponse` (dechunked and decompressed if `gzip`/`zstd`)
    /// once the response is complete. Propagates decompression errors instead of swallowing them.
    pub fn parsed_summary(&self) -> Result<ParsedHttpResponse> {
        if self.poisoned {
            bail!("HTTP response stream tracker is poisoned after a prior framing error");
        }
        if !self.complete {
            bail!("HTTP response is not yet complete");
        }
        let status_line = self
            .status_line
            .clone()
            .ok_or_else(|| anyhow::anyhow!("missing HTTP response status line"))?;
        let status_code = self
            .status_code
            .ok_or_else(|| anyhow::anyhow!("missing HTTP response status code"))?;

        let dechunked: Vec<u8> = match &self.framing {
            ResponseFraming::ReadingHeaders => bail!("HTTP response headers never completed"),
            ResponseFraming::ZeroBody => Vec::new(),
            ResponseFraming::ContentLength(cl) => {
                self.raw[self.body_start..self.body_start + *cl].to_vec()
            }
            ResponseFraming::Chunked(st) => st.decoded_body.clone(),
            ResponseFraming::UntilEof => self.raw[self.body_start..].to_vec(),
        };

        let content_encoding_joined: Option<String> = {
            let parts: Vec<&str> = self
                .headers
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
                .map(|(_, v)| v.as_str())
                .filter(|v| !trim_http_ows(v).is_empty())
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join(", "))
            }
        };
        let decoded_body =
            decode_content_encoding(&dechunked, content_encoding_joined.as_deref())
                .context("failed to decode HTTP response Content-Encoding")?;

        let content_type = self
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let (response_model, full_text) = response_model_text(content_type, &decoded_body);
        let response_text_preview = truncate_chars(&full_text, PREVIEW_MAX_CHARS);

        Ok(ParsedHttpResponse {
            status_line,
            status_code,
            headers: self.headers.clone(),
            body: decoded_body,
            response_model,
            response_text_preview,
            keep_alive: self.keep_alive,
        })
    }

    fn parse_response_headers(&mut self, head_end: usize) -> Result<()> {
        let head = &self.raw[self.parse_offset..head_end];
        let lines = split_strict_crlf_lines(head)?;
        if lines.is_empty() {
            bail!("empty HTTP response");
        }

        let (sl_start, sl_end) = lines[0];
        if sl_start == sl_end {
            bail!("empty HTTP response status line");
        }
        let sl_bytes = &head[sl_start..sl_end];
        if !sl_bytes
            .iter()
            .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
        {
            bail!("HTTP response status line contains invalid non-ASCII or control byte");
        }
        let status_line = std::str::from_utf8(sl_bytes)
            .expect("ASCII status line")
            .to_string();

        let is_http_1_0 = if status_line.starts_with("HTTP/1.1 ") {
            false
        } else if status_line.starts_with("HTTP/1.0 ") {
            true
        } else {
            bail!("unsupported HTTP response version (only HTTP/1.0 and HTTP/1.1 allowed): {status_line:?}");
        };
        if status_line.len() < 12 {
            bail!("truncated HTTP response status line: {status_line:?}");
        }
        let code_str = &status_line[9..12];
        if !code_str.bytes().all(|b| b.is_ascii_digit()) {
            bail!("invalid HTTP status code: {code_str:?}");
        }
        let status_code: u16 = code_str.parse()?;
        if !(100..=599).contains(&status_code) {
            bail!("out-of-range HTTP status code: {status_code}");
        }
        let reason_rest = &status_line[12..];
        if !reason_rest.is_empty() && !reason_rest.starts_with(' ') {
            bail!("invalid HTTP status line after status code: {status_line:?}");
        }

        let mut headers = Vec::with_capacity(lines.len().saturating_sub(1));
        let mut te_values: Vec<String> = Vec::new();
        let mut content_length: Option<usize> = None;
        let mut has_conn_close = false;
        let mut has_conn_keep_alive = false;

        for &(line_start, line_end) in &lines[1..] {
            if line_start == line_end {
                bail!("empty line inside HTTP response header block");
            }
            let line = &head[line_start..line_end];
            if line[0] == b' ' || line[0] == b'\t' {
                bail!("obs-fold continuation header is forbidden in HTTP response");
            }
            let Some(colon) = line.iter().position(|&b| b == b':') else {
                bail!("malformed HTTP response header line (missing ':')");
            };
            let name_bytes = &line[..colon];
            if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_tchar(b)) {
                bail!(
                    "invalid HTTP response header name: {:?}",
                    String::from_utf8_lossy(name_bytes)
                );
            }
            let name = std::str::from_utf8(name_bytes)
                .expect("ASCII tchar")
                .to_string();

            let val_bytes = &line[colon + 1..];
            if val_bytes
                .iter()
                .any(|&b| b == 0 || (b < 0x20 && b != 0x09) || b == 0x7f)
            {
                bail!("HTTP response header {name:?} contains control/NUL byte");
            }
            let val = trim_http_ows(&String::from_utf8_lossy(val_bytes)).to_string();

            if name.eq_ignore_ascii_case("transfer-encoding") {
                te_values.push(val.clone());
            } else if name.eq_ignore_ascii_case("content-length") {
                if content_length.is_some() {
                    bail!("duplicate response Content-Length header");
                }
                let cl = parse_strict_content_length(&val)?;
                if cl > self.max_response_bytes {
                    bail!(
                        "response Content-Length ({cl} B) exceeds limit ({} B)",
                        self.max_response_bytes
                    );
                }
                content_length = Some(cl);
            } else if name.eq_ignore_ascii_case("connection") {
                for tok in val.split(',') {
                    let t = trim_http_ows(tok);
                    if t.eq_ignore_ascii_case("close") {
                        has_conn_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        has_conn_keep_alive = true;
                    }
                }
            }

            headers.push((name, val));
        }

        // Handle interim 1xx responses before setting final framing.
        if status_code == 101 {
            bail!("HTTP 101 Switching Protocols is not supported");
        }
        if (100..200).contains(&status_code) {
            if !te_values.is_empty() || content_length.is_some() {
                bail!("interim {status_code} HTTP response must not carry Transfer-Encoding or Content-Length");
            }
            self.interim_count = self.interim_count.saturating_add(1);
            if self.interim_count > MAX_INTERIM_RESPONSES {
                bail!(
                    "too many interim 1xx HTTP responses (exceeded {MAX_INTERIM_RESPONSES})"
                );
            }
            self.parse_offset = head_end + 4;
            self.header_scan_pos = self.parse_offset;
            self.status_line = None;
            self.status_code = None;
            self.headers.clear();
            self.framing = ResponseFraming::ReadingHeaders;
            return Ok(());
        }

        // RFC 9112 §6.3: Reject responses carrying BOTH Transfer-Encoding and Content-Length.
        if !te_values.is_empty() && content_length.is_some() {
            bail!("HTTP response contains both Transfer-Encoding and Content-Length");
        }

        let is_chunked = if te_values.is_empty() {
            false
        } else {
            let te_refs: Vec<&str> = te_values.iter().map(String::as_str).collect();
            let tokens = parse_transfer_encoding_tokens(&te_refs)?;
            if tokens.len() != 1 || tokens[0] != "chunked" {
                bail!("unsupported response Transfer-Encoding token list: {tokens:?}");
            }
            true
        };

        let body_start = head_end + 4;
        self.body_start = body_start;
        self.status_line = Some(status_line);
        self.status_code = Some(status_code);
        self.headers = headers;

        let default_keep_alive = if has_conn_close {
            false
        } else if is_http_1_0 {
            has_conn_keep_alive
        } else {
            true
        };

        if self.request_is_head || status_code == 204 || status_code == 304 {
            self.framing = ResponseFraming::ZeroBody;
            self.keep_alive = default_keep_alive;
        } else if is_chunked {
            self.framing = ResponseFraming::Chunked(ChunkedTracker {
                cursor: body_start,
                scan_pos: body_start,
                phase: ChunkPhase::ReadingSizeLine,
                decoded_body: Vec::new(),
                trailer_lines: 0,
                trailer_bytes: 0,
            });
            self.keep_alive = default_keep_alive;
        } else if let Some(cl) = content_length {
            self.framing = ResponseFraming::ContentLength(cl);
            self.keep_alive = default_keep_alive;
        } else {
            self.framing = ResponseFraming::UntilEof;
            self.keep_alive = false;
        }

        Ok(())
    }

    fn advance_body(&mut self) -> Result<()> {
        let max_response_bytes = self.max_response_bytes;
        match &mut self.framing {
            ResponseFraming::ReadingHeaders => Ok(()),
            ResponseFraming::ZeroBody => {
                if self.raw.len() > self.body_start {
                    bail!(
                        "unexpected {} body bytes on {}-status zero-body response",
                        self.raw.len() - self.body_start,
                        self.status_code.unwrap_or(0)
                    );
                }
                self.complete = true;
                Ok(())
            }
            ResponseFraming::ContentLength(cl) => {
                let got = self.raw.len() - self.body_start;
                if got > *cl {
                    bail!("response body ({got} B) exceeds Content-Length ({cl} B)");
                }
                if got == *cl {
                    self.complete = true;
                }
                Ok(())
            }
            ResponseFraming::UntilEof => Ok(()),
            ResponseFraming::Chunked(st) => {
                loop {
                    match st.phase {
                        ChunkPhase::ReadingSizeLine => {
                            let search_from = st.scan_pos.max(st.cursor);
                            let Some(crlf_pos) = find_sub(&self.raw, b"\r\n", search_from) else {
                                st.scan_pos = self.raw.len().saturating_sub(1).max(st.cursor);
                                if self.raw.len() - st.cursor > 8192 {
                                    bail!("chunk size line exceeds 8192 bytes");
                                }
                                break;
                            };
                            if crlf_pos - st.cursor > 8192 {
                                bail!("chunk size line exceeds 8192 bytes");
                            }
                            let line = &self.raw[st.cursor..crlf_pos];
                            let size = parse_chunk_size_line(line)?;
                            st.cursor = crlf_pos + 2;
                            st.scan_pos = st.cursor;
                            if size == 0 {
                                st.phase = ChunkPhase::ReadingTrailers;
                            } else {
                                let next_total = st
                                    .decoded_body
                                    .len()
                                    .checked_add(size)
                                    .ok_or_else(|| anyhow::anyhow!("chunked response body overflow"))?;
                                if next_total > max_response_bytes {
                                    bail!(
                                        "chunked response body ({next_total} B) exceeds limit ({max_response_bytes} B)"
                                    );
                                }
                                st.phase = ChunkPhase::ReadingData { remaining: size };
                            }
                        }
                        ChunkPhase::ReadingData { ref mut remaining } => {
                            let avail = self.raw.len() - st.cursor;
                            if avail == 0 {
                                break;
                            }
                            let take = avail.min(*remaining);
                            st.decoded_body
                                .extend_from_slice(&self.raw[st.cursor..st.cursor + take]);
                            st.cursor += take;
                            *remaining -= take;
                            if *remaining == 0 {
                                st.phase = ChunkPhase::ReadingDataCrlf;
                            } else {
                                break;
                            }
                        }
                        ChunkPhase::ReadingDataCrlf => {
                            if self.raw.len() - st.cursor < 2 {
                                break;
                            }
                            if &self.raw[st.cursor..st.cursor + 2] != b"\r\n" {
                                bail!("missing CRLF after response chunk data");
                            }
                            st.cursor += 2;
                            st.scan_pos = st.cursor;
                            st.phase = ChunkPhase::ReadingSizeLine;
                        }
                        ChunkPhase::ReadingTrailers => {
                            let search_from = st.scan_pos.max(st.cursor);
                            let Some(crlf_pos) = find_sub(&self.raw, b"\r\n", search_from) else {
                                st.scan_pos = self.raw.len().saturating_sub(1).max(st.cursor);
                                if st.trailer_bytes.saturating_add(self.raw.len() - st.cursor)
                                    > MAX_TRAILER_BYTES
                                {
                                    bail!(
                                        "response chunk trailers exceed {MAX_TRAILER_BYTES} bytes"
                                    );
                                }
                                break;
                            };
                            if crlf_pos == st.cursor {
                                // Empty trailer line terminates the chunked body.
                                // Check for unexpected trailing bytes BEFORE marking complete!
                                st.cursor = crlf_pos + 2;
                                st.scan_pos = st.cursor;
                                if st.cursor < self.raw.len() {
                                    bail!(
                                        "received {} unexpected trailing bytes after terminal chunk",
                                        self.raw.len() - st.cursor
                                    );
                                }
                                st.phase = ChunkPhase::Done;
                                self.complete = true;
                                break;
                            }
                            let trailer_line = &self.raw[st.cursor..crlf_pos];
                            validate_trailer_line(trailer_line)?;
                            st.trailer_lines += 1;
                            if st.trailer_lines > MAX_TRAILER_LINES {
                                bail!(
                                    "response chunk trailers exceed {MAX_TRAILER_LINES} lines"
                                );
                            }
                            st.trailer_bytes =
                                st.trailer_bytes.saturating_add((crlf_pos + 2) - st.cursor);
                            if st.trailer_bytes > MAX_TRAILER_BYTES {
                                bail!(
                                    "response chunk trailers exceed {MAX_TRAILER_BYTES} bytes"
                                );
                            }
                            st.cursor = crlf_pos + 2;
                            st.scan_pos = st.cursor;
                        }
                        ChunkPhase::Done => {
                            break;
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

// ============================================================================
// 6. Receipt & parsing helpers
// ============================================================================

/// Extracts `(model, user_prompt_preview)` from a raw, gzip-compressed, or zstd-compressed
/// LLM API JSON request body. Supports both Anthropic `messages` and OpenAI/Codex `input`.
pub fn parse_request_model_and_summary(
    body: &[u8],
    content_encoding: Option<&str>,
) -> (Option<String>, String) {
    if body.is_empty() {
        return (None, String::new());
    }

    let decoded_owned: Vec<u8>;
    let json_bytes: &[u8] = match content_encoding {
        Some(enc) => match decode_content_encoding(body, Some(enc)) {
            Ok(v) => {
                decoded_owned = v;
                &decoded_owned
            }
            Err(_) => return (None, String::new()),
        },
        None => {
            if body.starts_with(&[0x1f, 0x8b]) {
                match gunzip(body) {
                    Ok(v) => {
                        decoded_owned = v;
                        &decoded_owned
                    }
                    Err(_) => return (None, String::new()),
                }
            } else if body.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
                match zstd_decode_bounded(body, MAX_DECOMPRESSED_BYTES) {
                    Ok(v) => {
                        decoded_owned = v;
                        &decoded_owned
                    }
                    Err(_) => return (None, String::new()),
                }
            } else {
                body
            }
        }
    };

    let Ok(val) = serde_json::from_slice::<Value>(json_bytes) else {
        return (None, String::new());
    };

    let model = val
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);

    let prompt = extract_request_prompt_text(&val)
        .map(|s| truncate_chars(s.trim(), PREVIEW_MAX_CHARS))
        .unwrap_or_default();

    (model, prompt)
}

fn is_metadata_boilerplate_block(trimmed: &str) -> bool {
    let starts_ci = |tag: &str| {
        trimmed
            .get(..tag.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(tag))
    };
    starts_ci("<system-reminder>")
        || starts_ci("<environment_context>")
        || starts_ci("<user_info>")
}

fn extract_request_prompt_text(val: &Value) -> Option<String> {
    // 1. Anthropic / OpenAI Chat Completions `messages` array (prefer latest `user` message).
    if let Some(messages) = val.get("messages").and_then(Value::as_array) {
        if let Some(text) = messages
            .iter()
            .rev()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .find_map(extract_content_field)
        {
            return Some(text);
        }
        if let Some(text) = messages.iter().rev().find_map(extract_content_field) {
            return Some(text);
        }
    }

    // 2. OpenAI / Codex Responses API `input` (string or array of message/input items).
    if let Some(input) = val.get("input") {
        if let Some(s) = input.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() && !is_metadata_boilerplate_block(trimmed) {
                return Some(s.to_string());
            }
        }
        if let Some(items) = input.as_array() {
            if let Some(text) = items
                .iter()
                .rev()
                .filter(|item| item.get("role").and_then(Value::as_str) == Some("user"))
                .find_map(extract_content_field)
            {
                return Some(text);
            }
            if let Some(text) = items.iter().rev().find_map(|item| {
                if let Some(s) = item.as_str() {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() && !is_metadata_boilerplate_block(trimmed) {
                        return Some(s.to_string());
                    }
                    return None;
                }
                extract_content_field(item)
            }) {
                return Some(text);
            }
        }
    }

    // 3. Gemini `contents` fallback.
    if let Some(contents) = val.get("contents").and_then(Value::as_array)
        && let Some(text) = contents.iter().rev().find_map(|c| {
            let parts = c.get("parts").and_then(Value::as_array)?;
            let joined: Vec<&str> = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty() && !is_metadata_boilerplate_block(s))
                .collect();
            if joined.is_empty() {
                None
            } else {
                Some(joined.join(" "))
            }
        })
    {
        return Some(text);
    }

    // 4. Legacy `prompt` string fallback.
    val.get("prompt")
        .and_then(Value::as_str)
        .filter(|s| {
            let trimmed = s.trim();
            !trimmed.is_empty() && !is_metadata_boilerplate_block(trimmed)
        })
        .map(str::to_string)
}

fn extract_content_field(item: &Value) -> Option<String> {
    let content = item.get("content")?;
    if let Some(s) = content.as_str() {
        let trimmed = s.trim();
        if !trimmed.is_empty() && !is_metadata_boilerplate_block(trimmed) {
            return Some(trimmed.to_string());
        }
        return None;
    }
    if let Some(blocks) = content.as_array() {
        let mut texts: Vec<&str> = Vec::new();
        for blk in blocks {
            if let Some(t) = blk.get("text").and_then(Value::as_str) {
                let trimmed = t.trim();
                if !trimmed.is_empty() && !is_metadata_boilerplate_block(trimmed) {
                    texts.push(trimmed);
                }
            }
        }
        if !texts.is_empty() {
            return Some(texts.join(" "));
        }
        // Fallback: tool_result blocks containing string `content`.
        for blk in blocks.iter().rev() {
            if let Some(t) = blk.get("content").and_then(Value::as_str) {
                let trimmed = t.trim();
                if !trimmed.is_empty() && !is_metadata_boilerplate_block(trimmed) {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

/// Strict allowlist of benign response headers whose values may appear unredacted in shareable
/// receipts. Every other header is redacted to the length-free literal `"<REDACTED>"`.
fn is_benign_receipt_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "content-type"
            | "content-encoding"
            | "date"
            | "cache-control"
            | "vary"
            | "anthropic-version"
            | "openai-version"
            | "upgrade"
            | "connection"
            | "sec-websocket-accept"
            | "sec-websocket-extensions"
    )
}

/// Redacts all non-allowlisted response headers to the length-free literal `"<REDACTED>"`
/// for inclusion in a shareable receipt.
pub fn redact_headers_for_receipt(headers: &[(String, String)]) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(k, v)| {
            if is_benign_receipt_header(k) {
                (k.clone(), v.clone())
            } else {
                (k.clone(), "<REDACTED>".to_string())
            }
        })
        .collect()
}

fn trim_ascii_ows_bytes(mut s: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = s.split_first() {
        if first == b' ' || first == b'\t' {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = s.split_last() {
        if last == b' ' || last == b'\t' {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn push_unique_candidate(out: &mut Vec<Vec<u8>>, val: Vec<u8>) {
    if val.len() >= 6 && !out.contains(&val) {
        out.push(val);
    }
}

fn push_unique_vec(out: &mut Vec<Vec<u8>>, val: Vec<u8>) {
    if !val.is_empty() && !out.contains(&val) {
        out.push(val);
    }
}

fn base64_decode_flexible(input: &[u8]) -> Option<Vec<u8>> {
    let trimmed = trim_ascii_ows_bytes(input);
    if trimmed.is_empty() {
        return None;
    }
    let no_pad = trimmed
        .strip_suffix(b"==")
        .or_else(|| trimmed.strip_suffix(b"="))
        .unwrap_or(trimmed);
    if no_pad.is_empty() || no_pad.len() % 4 == 1 {
        return None;
    }
    let mut vals = Vec::with_capacity(no_pad.len());
    for &b in no_pad {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        vals.push(v);
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6)
            | (vals[i + 3] as u32);
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
        out.push(n as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push((n >> 16) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6);
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
    }
    Some(out)
}

fn is_set_cookie_attr_name(name: &[u8]) -> bool {
    name.eq_ignore_ascii_case(b"path")
        || name.eq_ignore_ascii_case(b"domain")
        || name.eq_ignore_ascii_case(b"expires")
        || name.eq_ignore_ascii_case(b"max-age")
        || name.eq_ignore_ascii_case(b"samesite")
        || name.eq_ignore_ascii_case(b"priority")
}

fn is_set_cookie_flag(flag: &[u8]) -> bool {
    flag.eq_ignore_ascii_case(b"httponly")
        || flag.eq_ignore_ascii_case(b"secure")
        || flag.eq_ignore_ascii_case(b"partitioned")
}

fn is_base64_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'+' | b'/' | b'=')
}

fn parse_three_segment_jwt(cand: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    let mut parts = cand.split(|&b| b == b'.');
    let h = parts.next()?;
    let p = parts.next()?;
    let s = parts.next()?;
    if parts.next().is_some() || h.is_empty() || p.is_empty() || s.is_empty() {
        return None;
    }
    if !h.iter().all(|&b| is_base64_token_byte(b))
        || !p.iter().all(|&b| is_base64_token_byte(b))
        || !s.iter().all(|&b| is_base64_token_byte(b))
    {
        return None;
    }
    Some((h, p, s))
}

fn collect_jwt_claim_strings(val: &Value, depth: usize, out: &mut Vec<Vec<u8>>) {
    let Some(map) = val.as_object() else {
        return;
    };
    for (k, v) in map {
        if matches!(k.as_str(), "email" | "chatgpt_user_id" | "sub" | "name") {
            if let Some(s) = v.as_str() {
                let t = s.trim();
                if t.len() >= 6 {
                    push_unique_candidate(out, t.as_bytes().to_vec());
                }
            }
        } else if depth < 4 && v.is_object() {
            collect_jwt_claim_strings(v, depth + 1, out);
        }
    }
}

fn extract_jwt_claim_needles(payload_b64: &[u8], out: &mut Vec<Vec<u8>>) {
    let Some(raw) = base64_decode_flexible(payload_b64) else {
        return;
    };
    let decoded = Zeroizing::new(raw);
    let Ok(val) = serde_json::from_slice::<Value>(&decoded) else {
        return;
    };
    collect_jwt_claim_strings(&val, 0, out);
}

fn extract_basic_auth_needles(secret: &[u8], out: &mut Vec<Vec<u8>>) {
    let push_basic_decoded = |b64: &[u8], require_printable_colon: bool, out: &mut Vec<Vec<u8>>| {
        let Some(raw) = base64_decode_flexible(b64) else {
            return;
        };
        let decoded = Zeroizing::new(raw);
        if require_printable_colon {
            if decoded.len() < 8 || !decoded.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
                return;
            }
            let Some(colon) = decoded.iter().position(|&b| b == b':') else {
                return;
            };
            if colon == 0 || colon + 1 >= decoded.len() {
                return;
            }
        }
        if decoded.len() >= 8 {
            push_unique_candidate(out, decoded.to_vec());
        }
        if let Some(colon) = decoded.iter().position(|&b| b == b':') {
            let pw = &decoded[colon + 1..];
            if pw.len() >= 8 {
                push_unique_candidate(out, pw.to_vec());
            }
        }
    };

    let trimmed = trim_ascii_ows_bytes(secret);
    let rest = if trimmed.len() > 14 && trimmed[..14].eq_ignore_ascii_case(b"authorization:") {
        trim_ascii_ows_bytes(&trimmed[14..])
    } else {
        trimmed
    };

    if rest.len() > 6 && rest[..6].eq_ignore_ascii_case(b"basic ") {
        let b64 = trim_ascii_ows_bytes(&rest[6..]);
        push_basic_decoded(b64, false, out);
    } else {
        // Also handle standalone `<b64>` slices (e.g., from `SplitRequest::secret_slices()` where
        // `"Basic "` remained in the public header template).
        push_basic_decoded(trimmed, true, out);
    }
}

const API_KEY_PREFIXES: &[&[u8]] = &[
    b"sk-",
    b"ghp_",
    b"github_pat_",
    b"AKIA",
    b"AIza",
    b"ya29.",
];

fn extract_embedded_api_key_needles(buf: &[u8], out: &mut Vec<Vec<u8>>) {
    for &pfx in API_KEY_PREFIXES {
        let mut from = 0usize;
        while let Some(pos) = find_sub(buf, pfx, from) {
            if pos == 0 || !buf[pos - 1].is_ascii_alphanumeric() {
                let tail = &buf[pos..];
                let tok_len = tail
                    .iter()
                    .take_while(|&&b| {
                        !matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b';' | b'"' | b'\'' | b'<' | b'>')
                    })
                    .count();
                let tok = &tail[..tok_len];
                if tok.len() >= 12 {
                    push_unique_candidate(out, tok.to_vec());
                    push_unique_candidate(out, tok[..12].to_vec());
                }
            }
            from = pos + pfx.len();
        }
    }
}

fn percent_decode_lenient(hay: &[u8]) -> Option<Vec<u8>> {
    if !hay.contains(&b'%') {
        return None;
    }
    let mut out = Vec::with_capacity(hay.len());
    let mut changed = false;
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == b'%'
            && i + 2 < hay.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(hay[i + 1]), hex_nibble(hay[i + 2]))
        {
            out.push((hi << 4) | lo);
            changed = true;
            i += 3;
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    if changed { Some(out) } else { None }
}

fn parse_hex_u16(bytes: &[u8]) -> Option<u16> {
    if bytes.len() != 4 {
        return None;
    }
    let d0 = hex_nibble(bytes[0])? as u16;
    let d1 = hex_nibble(bytes[1])? as u16;
    let d2 = hex_nibble(bytes[2])? as u16;
    let d3 = hex_nibble(bytes[3])? as u16;
    Some((d0 << 12) | (d1 << 8) | (d2 << 4) | d3)
}

fn json_unescape_haystack(hay: &[u8]) -> Option<Vec<u8>> {
    if !hay.contains(&b'\\') {
        return None;
    }
    let mut out = Vec::with_capacity(hay.len());
    let mut changed = false;
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == b'\\' && i + 1 < hay.len() {
            match hay[i + 1] {
                b'u' if i + 6 <= hay.len() => {
                    if let Some(u1) = parse_hex_u16(&hay[i + 2..i + 6]) {
                        if (0xD800..=0xDBFF).contains(&u1)
                            && i + 12 <= hay.len()
                            && hay[i + 6] == b'\\'
                            && hay[i + 7] == b'u'
                            && let Some(u2) = parse_hex_u16(&hay[i + 8..i + 12])
                            && (0xDC00..=0xDFFF).contains(&u2)
                        {
                            let cp = 0x10000
                                + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) {
                                let mut utf8 = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                                changed = true;
                                i += 12;
                                continue;
                            }
                        } else if let Some(ch) = char::from_u32(u1 as u32) {
                            let mut utf8 = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                            changed = true;
                            i += 6;
                            continue;
                        }
                    }
                    out.push(hay[i]);
                    i += 1;
                }
                b'"' => {
                    out.push(b'"');
                    changed = true;
                    i += 2;
                }
                b'\\' => {
                    out.push(b'\\');
                    changed = true;
                    i += 2;
                }
                b'/' => {
                    out.push(b'/');
                    changed = true;
                    i += 2;
                }
                b'b' => {
                    out.push(0x08);
                    changed = true;
                    i += 2;
                }
                b'f' => {
                    out.push(0x0c);
                    changed = true;
                    i += 2;
                }
                b'n' => {
                    out.push(b'\n');
                    changed = true;
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    changed = true;
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    changed = true;
                    i += 2;
                }
                _ => {
                    out.push(hay[i]);
                    i += 1;
                }
            }
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    if changed { Some(out) } else { None }
}

fn url_encode_bytes(input: &[u8], uppercase: bool) -> Vec<u8> {
    const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
    let hex = if uppercase { HEX_UPPER } else { HEX_LOWER };
    let mut out = Vec::with_capacity(input.len());
    for &b in input {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b);
        } else {
            out.push(b'%');
            out.push(hex[(b >> 4) as usize]);
            out.push(hex[(b & 0x0f) as usize]);
        }
    }
    out
}

fn json_escape_bytes(input: &[u8], escape_html: bool, escape_slash: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    for &b in input {
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'/' if escape_slash => out.extend_from_slice(b"\\/"),
            b'<' if escape_html => out.extend_from_slice(b"\\u003c"),
            b'>' if escape_html => out.extend_from_slice(b"\\u003e"),
            b'&' if escape_html => out.extend_from_slice(b"\\u0026"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x00..=0x1f => {
                out.extend_from_slice(format!("\\u{b:04x}").as_bytes());
            }
            other => out.push(other),
        }
    }
    out
}

/// Scans `haystacks` (labeled byte buffers) for any leak of `secrets` (length >= 6 bytes)
/// in raw form, hex form (lowercase or uppercase), alignment-independent base64 substrings
/// (both standard and URL-safe alphabets), URL-encoded form, JSON-escaped form, percent-decoded
/// haystack copies, and JSON-unescaped haystack copies, including post-scheme tokens, Base64-decoded
/// Basic credentials, multi-cookie `;`/`=` values, JWT segments and payload identity claims
/// (`email`, `chatgpt_user_id`, `sub`, `name`), and 12-byte prefixes of high-entropy API key tokens.
///
/// Never includes secret bytes in the returned diagnostic strings.
pub fn scan_for_secret_leaks(haystacks: &[(&str, &[u8])], secrets: &[&[u8]]) -> Vec<String> {
    let mut leaks: Vec<String> = Vec::new();

    // Precompute percent-decoded and JSON-unescaped copies once per haystack.
    struct PreparedHaystack<'a> {
        label: &'a str,
        raw: &'a [u8],
        percent_decoded: Option<Vec<u8>>,
        json_unescaped: Option<Vec<u8>>,
        json_then_percent: Option<Vec<u8>>,
    }

    impl Drop for PreparedHaystack<'_> {
        fn drop(&mut self) {
            if let Some(ref mut v) = self.percent_decoded {
                v.zeroize();
            }
            if let Some(ref mut v) = self.json_unescaped {
                v.zeroize();
            }
            if let Some(ref mut v) = self.json_then_percent {
                v.zeroize();
            }
        }
    }

    let prepared_haystacks: Vec<PreparedHaystack<'_>> = haystacks
        .iter()
        .filter(|(_, hay)| !hay.is_empty())
        .map(|&(label, raw)| {
            let percent_decoded = percent_decode_lenient(raw);
            let json_unescaped = json_unescape_haystack(raw);
            let json_then_percent = json_unescaped
                .as_deref()
                .and_then(percent_decode_lenient);
            PreparedHaystack {
                label,
                raw,
                percent_decoded,
                json_unescaped,
                json_then_percent,
            }
        })
        .collect();

    if prepared_haystacks.is_empty() {
        return leaks;
    }

    for (secret_idx, &secret) in secrets.iter().enumerate() {
        if secret.len() < 6 {
            continue;
        }

        // 1. Collect base candidates: full secret, post-scheme token (trimming extra spaces),
        //    Base64-decoded Basic credentials, and multi-cookie `;`/`=` values (skipping
        //    non-secret `Set-Cookie` metadata attributes like `path`, `domain`, `HttpOnly`).
        let is_structured_cookie = secret.contains(&b';')
            && secret
                .split(|&b| b == b';')
                .any(|part| part.contains(&b'='));

        let mut base_candidates: Vec<Vec<u8>> = Vec::new();
        if !is_structured_cookie {
            push_unique_candidate(&mut base_candidates, secret.to_vec());
            if let Some(sp) = secret.iter().position(|&b| b == b' ') {
                let tail = trim_ascii_ows_bytes(&secret[sp + 1..]);
                push_unique_candidate(&mut base_candidates, tail.to_vec());
            }
        }

        extract_basic_auth_needles(secret, &mut base_candidates);

        if secret.contains(&b';') || secret.contains(&b'=') {
            for pair in secret.split(|&b| b == b';') {
                let pair = trim_ascii_ows_bytes(pair);
                if let Some(eq) = pair.iter().position(|&b| b == b'=') {
                    let key = trim_ascii_ows_bytes(&pair[..eq]);
                    if is_set_cookie_attr_name(key) {
                        continue;
                    }
                    let mut val = trim_ascii_ows_bytes(&pair[eq + 1..]);
                    if val.len() >= 2 && val.first() == Some(&b'"') && val.last() == Some(&b'"') {
                        val = &val[1..val.len() - 1];
                    }
                    push_unique_candidate(&mut base_candidates, val.to_vec());
                } else if !is_set_cookie_flag(pair) {
                    push_unique_candidate(&mut base_candidates, pair.to_vec());
                }
            }
        }

        // 2. Expand 3-segment JWT `.`-separated segments and decoded identity claims
        //    (`email`, `chatgpt_user_id`, `sub`, `name`), plus high-entropy API key 12-byte prefixes.
        let mut candidates: Vec<Vec<u8>> = base_candidates.clone();
        for cand in &base_candidates {
            if let Some((h, p, s)) = parse_three_segment_jwt(cand) {
                push_unique_candidate(&mut candidates, h.to_vec());
                push_unique_candidate(&mut candidates, p.to_vec());
                push_unique_candidate(&mut candidates, s.to_vec());
                extract_jwt_claim_needles(p, &mut candidates);
            }
            if API_KEY_PREFIXES.iter().any(|pfx| cand.starts_with(pfx)) && cand.len() >= 12 {
                push_unique_candidate(&mut candidates, cand[..12].to_vec());
            }
        }
        extract_embedded_api_key_needles(secret, &mut candidates);

        // 3. Add 16-byte slices for long candidates (>= 24 bytes).
        let mut expanded_snapshot = candidates.clone();
        for cand in &expanded_snapshot {
            if cand.len() >= 24 {
                for off in [0, cand.len() / 4, cand.len() / 2, cand.len() - 16] {
                    if off + 16 <= cand.len() {
                        push_unique_candidate(&mut candidates, cand[off..off + 16].to_vec());
                    }
                }
            }
        }
        for v in &mut expanded_snapshot {
            v.zeroize();
        }

        // Always keep the full raw secret as a whole-string needle even for structured cookies,
        // without slicing across cookie attribute metadata.
        if is_structured_cookie {
            push_unique_candidate(&mut candidates, secret.to_vec());
        }

        // 4. Precompute encoded needles once per secret.
        let mut raw_needles: Vec<Vec<u8>> = Vec::new();
        let mut hex_lower_needles: Vec<Vec<u8>> = Vec::new();
        let mut hex_upper_needles: Vec<Vec<u8>> = Vec::new();
        let mut b64_std_needles: Vec<Vec<u8>> = Vec::new();
        let mut b64_url_needles: Vec<Vec<u8>> = Vec::new();
        let mut url_needles: Vec<Vec<u8>> = Vec::new();
        let mut json_needles: Vec<Vec<u8>> = Vec::new();

        for c in &candidates {
            if c.len() < 6 {
                continue;
            }
            push_unique_vec(&mut raw_needles, c.clone());
            let hl = hex::encode(c);
            let hu = hl.to_ascii_uppercase();
            push_unique_vec(&mut hex_lower_needles, hl.into_bytes());
            push_unique_vec(&mut hex_upper_needles, hu.into_bytes());

            // Alignment-invariant base64 cores for all 3 possible byte offsets (0, 1, 2 mod 3).
            for shift in 0..3usize {
                let core = base64_invariant_core(c, shift);
                if core.len() >= 7 {
                    let url_core: Vec<u8> = core
                        .iter()
                        .map(|&b| match b {
                            b'+' => b'-',
                            b'/' => b'_',
                            other => other,
                        })
                        .collect();
                    push_unique_vec(&mut b64_std_needles, core);
                    push_unique_vec(&mut b64_url_needles, url_core);
                }
            }

            // URL-encoded variants (uppercase `%XX` and lowercase `%xx`), only when distinct from raw.
            let url_upper = url_encode_bytes(c, true);
            if url_upper.as_slice() != c.as_slice() {
                push_unique_vec(&mut url_needles, url_upper);
                let url_lower = url_encode_bytes(c, false);
                push_unique_vec(&mut url_needles, url_lower);
            }

            // JSON-escaped variants (standard, HTML-safe `<>&`, and slash-escaped `\/`).
            for (esc_html, esc_slash) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let je = json_escape_bytes(c, esc_html, esc_slash);
                if je.as_slice() != c.as_slice() {
                    push_unique_vec(&mut json_needles, je);
                }
            }
        }

        let any_match = |buf: &[u8], needles: &[Vec<u8>]| -> bool {
            needles.iter().any(|n| find_sub(buf, n, 0).is_some())
        };

        for ph in &prepared_haystacks {
            let label = ph.label;
            let hay = ph.raw;
            let hit_raw = any_match(hay, &raw_needles);
            if hit_raw {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (raw)"));
            }
            if any_match(hay, &hex_lower_needles) {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (hex)"));
            } else if any_match(hay, &hex_upper_needles) {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (hex-upper)"));
            }
            if any_match(hay, &b64_std_needles) {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (base64)"));
            } else if any_match(hay, &b64_url_needles) {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (base64-url)"));
            }
            if any_match(hay, &url_needles) {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (url-encoded)"));
            }
            if any_match(hay, &json_needles) {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (json-escaped)"));
            }

            let mut hit_decoded = false;
            if !hit_raw
                && let Some(pd) = ph.percent_decoded.as_deref()
                && (any_match(pd, &raw_needles)
                    || any_match(pd, &hex_lower_needles)
                    || any_match(pd, &hex_upper_needles)
                    || any_match(pd, &b64_std_needles)
                    || any_match(pd, &b64_url_needles))
            {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (percent-decoded)"));
                hit_decoded = true;
            }
            if !hit_raw
                && let Some(ju) = ph.json_unescaped.as_deref()
                && (any_match(ju, &raw_needles)
                    || any_match(ju, &hex_lower_needles)
                    || any_match(ju, &hex_upper_needles)
                    || any_match(ju, &b64_std_needles)
                    || any_match(ju, &b64_url_needles))
            {
                leaks.push(format!("{label}: leaked secret #{secret_idx} (json-unescaped)"));
                hit_decoded = true;
            }
            if !hit_raw
                && !hit_decoded
                && let Some(jp) = ph.json_then_percent.as_deref()
                && any_match(jp, &raw_needles)
            {
                leaks.push(format!(
                    "{label}: leaked secret #{secret_idx} (json-percent-decoded)"
                ));
            }
        }

        // Zeroize derived needle buffers before moving to next secret.
        for v in &mut base_candidates {
            v.zeroize();
        }
        for v in &mut candidates {
            v.zeroize();
        }
        for v in &mut raw_needles {
            v.zeroize();
        }
        for v in &mut hex_lower_needles {
            v.zeroize();
        }
        for v in &mut hex_upper_needles {
            v.zeroize();
        }
        for v in &mut b64_std_needles {
            v.zeroize();
        }
        for v in &mut b64_url_needles {
            v.zeroize();
        }
        for v in &mut url_needles {
            v.zeroize();
        }
        for v in &mut json_needles {
            v.zeroize();
        }
    }

    leaks
}

/// Computes the exact base64 substring of `[0; shift] || secret` whose 6-bit groups depend
/// ONLY on bytes inside `secret` (independent of any surrounding prefix/suffix bytes).
fn base64_invariant_core(secret: &[u8], shift: usize) -> Vec<u8> {
    let mut padded = Zeroizing::new(Vec::with_capacity(shift + secret.len()));
    padded.resize(shift, 0u8);
    padded.extend_from_slice(secret);

    let full = Zeroizing::new(base64_encode_standard(&padded));
    let start = match shift {
        0 => 0,
        1 => 2,
        2 => 3,
        _ => unreachable!(),
    };
    let end = ((shift + secret.len()) * 4) / 3;
    if end <= start || end > full.len() {
        return Vec::new();
    }
    full[start..end].to_vec()
}

fn base64_encode_standard(input: &[u8]) -> Vec<u8> {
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
    out
}

// ============================================================================
// Internal response SSE / JSON summary extraction
// ============================================================================

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn sse_events(body: &[u8]) -> Vec<Value> {
    let text = String::from_utf8_lossy(body);
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            let trimmed = rest.trim();
            if trimmed.is_empty() || trimmed == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                out.push(v);
            }
        }
    }
    out
}

fn response_model_text(content_type: &str, body: &[u8]) -> (Option<String>, String) {
    let mut model: Option<String> = None;
    let mut text = String::new();
    let ct_lower = content_type.to_ascii_lowercase();
    let looks_sse = body.starts_with(b"event:") || body.starts_with(b"data:");

    if ct_lower.contains("event-stream") || looks_sse {
        let mut err_msg: Option<String> = None;
        for ev in sse_events(body) {
            let t = ev.get("type").and_then(Value::as_str).unwrap_or("");
            if model.is_none() {
                for m in [
                    ev.pointer("/message/model"),
                    ev.pointer("/response/model"),
                    ev.get("model"),
                ]
                .into_iter()
                .flatten()
                {
                    if let Some(s) = m.as_str() {
                        model = Some(s.to_string());
                        break;
                    }
                }
            }
            match t {
                "content_block_delta" => {
                    if let Some(s) = ev.pointer("/delta/text").and_then(Value::as_str) {
                        text.push_str(s);
                    }
                }
                "response.output_text.delta" => {
                    if let Some(s) = ev.get("delta").and_then(Value::as_str) {
                        text.push_str(s);
                    }
                }
                "error" => {
                    if err_msg.is_none()
                        && let Some(e) = ev.pointer("/error/message").and_then(Value::as_str)
                    {
                        err_msg = Some(format!("[error] {e}"));
                    }
                }
                _ => {
                    if let Some(s) = ev
                        .pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                    {
                        text.push_str(s);
                    } else if let Some(s) = ev
                        .pointer("/candidates/0/content/parts/0/text")
                        .and_then(Value::as_str)
                    {
                        text.push_str(s);
                    }
                }
            }
        }
        if text.is_empty()
            && let Some(err) = err_msg
        {
            text = err;
        }
    } else if let Ok(v) = serde_json::from_slice::<Value>(body) {
        model = v
            .get("model")
            .or_else(|| v.pointer("/response/model"))
            .and_then(Value::as_str)
            .map(str::to_string);

        if let Some(e) = v.pointer("/error/message").and_then(Value::as_str) {
            text = format!("[error] {e}");
        } else if let Some(content) = v.get("content").and_then(Value::as_array) {
            for blk in content {
                if blk.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(s) = blk.get("text").and_then(Value::as_str)
                {
                    text.push_str(s);
                }
            }
        } else if let Some(s) = v.get("output_text").and_then(Value::as_str) {
            text.push_str(s);
        } else if let Some(output) = v.get("output").and_then(Value::as_array) {
            for item in output {
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    for part in parts {
                        if let Some(s) = part.get("text").and_then(Value::as_str) {
                            text.push_str(s);
                        }
                    }
                }
            }
        } else if let Some(s) = v
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
        {
            text.push_str(s);
        } else if let Some(s) = v
            .pointer("/candidates/0/content/parts/0/text")
            .and_then(Value::as_str)
        {
            text.push_str(s);
        }
    }

    (model, text)
}

// ============================================================================
// Content-Encoding decoding (zstd + pure-Rust RFC 1952 gzip / RFC 1951 DEFLATE)
// ============================================================================

fn decode_content_encoding(body: &[u8], content_encoding: Option<&str>) -> Result<Vec<u8>> {
    let Some(enc) = content_encoding else {
        return Ok(body.to_vec());
    };
    if body.is_empty() {
        return Ok(Vec::new());
    }
    let tokens: Vec<String> = enc
        .split(',')
        .map(|t| trim_http_ows(t).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return Ok(body.to_vec());
    }

    let non_identity = tokens.iter().filter(|t| t.as_str() != "identity").count();
    if non_identity > MAX_CONTENT_ENCODING_LAYERS {
        bail!(
            "Content-Encoding exceeds maximum stacked layers ({non_identity} > {MAX_CONTENT_ENCODING_LAYERS})"
        );
    }

    // RFC 9110 §8.4: codings are listed in the order applied; decode in reverse order (outermost first).
    let mut current = body.to_vec();
    for coding in tokens.iter().rev() {
        match coding.as_str() {
            "identity" => {}
            "zstd" => {
                current = zstd_decode_bounded(&current, MAX_DECOMPRESSED_BYTES)
                    .context("zstd decode body")?;
            }
            "gzip" | "x-gzip" => {
                current = gunzip(&current).context("gzip decode body")?;
            }
            other => {
                bail!("unsupported Content-Encoding {other:?}; only identity, gzip/x-gzip, and zstd are supported");
            }
        }
    }
    Ok(current)
}

/// Pure-Rust RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor (handles stored, fixed,
/// dynamic Huffman blocks, multi-member streams with isolated member windows, FHCRC,
/// and IEEE CRC-32 + ISIZE verification).
pub(crate) fn gunzip(data: &[u8]) -> Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut all_out = Vec::new();
    let mut member_count = 0usize;

    if data.len() < 18 {
        bail!("gzip stream too short ({} bytes)", data.len());
    }

    while pos < data.len() {
        member_count += 1;
        if member_count > MAX_GZIP_MEMBERS {
            bail!("gzip stream exceeds maximum member count ({MAX_GZIP_MEMBERS})");
        }
        let header_start = pos;
        if pos.checked_add(18).is_none_or(|end| end > data.len()) {
            bail!("truncated gzip member header");
        }
        if data[pos] != 0x1f || data[pos + 1] != 0x8b {
            bail!("invalid gzip magic bytes");
        }
        if data[pos + 2] != 0x08 {
            bail!("unsupported gzip compression method {}", data[pos + 2]);
        }
        let flg = data[pos + 3];
        if flg & 0xe0 != 0 {
            bail!("invalid gzip reserved header flags: {flg:#04x}");
        }
        pos += 10;

        if flg & 0x04 != 0 {
            // FEXTRA
            if pos.checked_add(2).is_none_or(|end| end > data.len()) {
                bail!("truncated gzip FEXTRA length");
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2;
            if pos.checked_add(xlen).is_none_or(|end| end > data.len()) {
                bail!("truncated gzip FEXTRA data");
            }
            pos += xlen;
        }
        if flg & 0x08 != 0 {
            // FNAME (NUL-terminated)
            let nul = data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated gzip FNAME"))?;
            pos += nul + 1;
        }
        if flg & 0x10 != 0 {
            // FCOMMENT (NUL-terminated)
            let nul = data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated gzip FCOMMENT"))?;
            pos += nul + 1;
        }
        if flg & 0x02 != 0 {
            // FHCRC: 16-bit LSB of IEEE CRC-32 over header bytes [header_start..pos].
            if pos.checked_add(2).is_none_or(|end| end > data.len()) {
                bail!("truncated gzip FHCRC");
            }
            let expected_hcrc = u16::from_le_bytes([data[pos], data[pos + 1]]);
            let actual_hcrc = (crc32_ieee(&data[header_start..pos]) & 0xffff) as u16;
            if actual_hcrc != expected_hcrc {
                bail!(
                    "gzip FHCRC mismatch: expected {expected_hcrc:#06x}, got {actual_hcrc:#06x}"
                );
            }
            pos += 2;
        }

        let member_start = all_out.len();
        let consumed = inflate_raw(&data[pos..], &mut all_out, member_start)?;
        pos = pos
            .checked_add(consumed)
            .ok_or_else(|| anyhow::anyhow!("gzip stream position overflow"))?;

        if pos.checked_add(8).is_none_or(|end| end > data.len()) {
            bail!("truncated gzip trailer");
        }
        let expected_crc =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expected_isize =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;

        let member_bytes = &all_out[member_start..];
        let actual_crc = crc32_ieee(member_bytes);
        let actual_isize = member_bytes.len() as u32;
        if actual_crc != expected_crc {
            bail!("gzip CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}");
        }
        if actual_isize != expected_isize {
            bail!("gzip ISIZE mismatch: expected {expected_isize}, got {actual_isize}");
        }
    }

    Ok(all_out)
}

const CRC32_IEEE_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    !crc
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn fill(&mut self, n: u32) {
        while self.bit_count < n && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_count < n {
            bail!("unexpected EOF in DEFLATE stream");
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let discard = self.bit_count & 7;
        self.bit_buf >>= discard;
        self.bit_count -= discard;
        let whole_bytes = (self.bit_count / 8) as usize;
        self.byte_pos -= whole_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    fn read_aligned_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .byte_pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("DEFLATE stored block offset overflow"))?;
        if end > self.data.len() {
            bail!("unexpected EOF in DEFLATE stored block");
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

struct HuffmanTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                bail!("DEFLATE Huffman code length > 15");
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut left: i32 = 1;
        for &c in &counts[1..=15] {
            left = (left << 1) - (c as i32);
            if left < 0 {
                bail!("oversubscribed DEFLATE Huffman tree");
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for len in 1..=15 {
            offsets[len] = total;
            total += counts[len] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for &c in &self.counts[1..=15] {
            code |= br.read_bits(1)? as i32;
            let count = c as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid DEFLATE Huffman code")
    }
}

fn fixed_huffman_tables() -> &'static (HuffmanTable, HuffmanTable) {
    static FIXED_TABLES: OnceLock<(HuffmanTable, HuffmanTable)> = OnceLock::new();
    FIXED_TABLES.get_or_init(|| {
        let mut ll = [0u8; 288];
        ll[..144].fill(8);
        ll[144..256].fill(9);
        ll[256..280].fill(7);
        ll[280..288].fill(8);
        let dl = [5u8; 32];
        (
            HuffmanTable::from_lengths(&ll).expect("valid RFC 1951 fixed litlen table"),
            HuffmanTable::from_lengths(&dl).expect("valid RFC 1951 fixed dist table"),
        )
    })
}

fn inflate_raw(input: &[u8], out: &mut Vec<u8>, member_start: usize) -> Result<usize> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(input);
    let mut total_blocks = 0usize;
    let mut empty_blocks = 0usize;

    loop {
        total_blocks += 1;
        if total_blocks > MAX_DEFLATE_BLOCKS {
            bail!("DEFLATE stream exceeds maximum block count ({MAX_DEFLATE_BLOCKS})");
        }
        let out_before_block = out.len();

        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored (uncompressed) block
                br.align_to_byte();
                let hdr = br.read_aligned_slice(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    bail!("corrupt DEFLATE stored block length");
                }
                let raw = br.read_aligned_slice(len as usize)?;
                if out
                    .len()
                    .checked_add(raw.len())
                    .is_none_or(|n| n > MAX_DECOMPRESSED_BYTES)
                {
                    bail!("DEFLATE output exceeds limit");
                }
                out.extend_from_slice(raw);
            }
            1 | 2 => {
                let dynamic_tables: (HuffmanTable, HuffmanTable);
                let (litlen_table, dist_table): (&HuffmanTable, &HuffmanTable) = if btype == 1 {
                    let (ll, dl) = fixed_huffman_tables();
                    (ll, dl)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    if hlit > 286 {
                        bail!("invalid DEFLATE HLIT: {hlit}");
                    }
                    let mut cl_lengths = [0u8; 19];
                    for &slot in &CL_ORDER[..hclen] {
                        cl_lengths[slot] = br.read_bits(3)? as u8;
                    }
                    let cl_table = HuffmanTable::from_lengths(&cl_lengths)?;
                    let total_codes = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total_codes);
                    while lengths.len() < total_codes {
                        let sym = cl_table.decode(&mut br)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last().ok_or_else(|| {
                                    anyhow::anyhow!("DEFLATE repeat code 16 with no prior length")
                                })?;
                                let repeat = br.read_bits(2)? as usize + 3;
                                if lengths.len() + repeat > total_codes {
                                    bail!("DEFLATE code length repeat overflow");
                                }
                                lengths.resize(lengths.len() + repeat, prev);
                            }
                            17 => {
                                let repeat = br.read_bits(3)? as usize + 3;
                                if lengths.len() + repeat > total_codes {
                                    bail!("DEFLATE zero-repeat 17 overflow");
                                }
                                lengths.resize(lengths.len() + repeat, 0);
                            }
                            18 => {
                                let repeat = br.read_bits(7)? as usize + 11;
                                if lengths.len() + repeat > total_codes {
                                    bail!("DEFLATE zero-repeat 18 overflow");
                                }
                                lengths.resize(lengths.len() + repeat, 0);
                            }
                            _ => bail!("invalid DEFLATE code-length symbol {sym}"),
                        }
                    }
                    if lengths[256] == 0 {
                        bail!("DEFLATE dynamic block missing end-of-block symbol 256");
                    }
                    dynamic_tables = (
                        HuffmanTable::from_lengths(&lengths[..hlit])?,
                        HuffmanTable::from_lengths(&lengths[hlit..])?,
                    );
                    (&dynamic_tables.0, &dynamic_tables.1)
                };

                loop {
                    let sym = litlen_table.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out
                            .len()
                            .checked_add(1)
                            .is_none_or(|n| n > MAX_DECOMPRESSED_BYTES)
                        {
                            bail!("DEFLATE output exceeds limit");
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_table.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            bail!("invalid DEFLATE distance symbol {di}");
                        }
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                        let member_out_len = out.len() - member_start;
                        if dist > member_out_len {
                            bail!(
                                "DEFLATE back-reference distance {dist} > current member output len {member_out_len}"
                            );
                        }
                        if out
                            .len()
                            .checked_add(length)
                            .is_none_or(|n| n > MAX_DECOMPRESSED_BYTES)
                        {
                            bail!("DEFLATE output exceeds limit");
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        bail!("invalid DEFLATE literal/length symbol {sym}");
                    }
                }
            }
            _ => bail!("invalid DEFLATE block type 3"),
        }

        if out.len() == out_before_block {
            empty_blocks += 1;
            if empty_blocks > MAX_EMPTY_DEFLATE_BLOCKS {
                bail!("DEFLATE stream exceeds maximum empty block count ({MAX_EMPTY_DEFLATE_BLOCKS})");
            }
        }

        if bfinal == 1 {
            break;
        }
    }

    br.align_to_byte();
    Ok(br.byte_pos)
}

// ============================================================================
// 7. Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_secret_header_classification_and_redaction() {
        assert!(is_secret_request_header("Authorization"));
        assert!(is_secret_request_header("authorization"));
        assert!(is_secret_request_header("x-api-key"));
        assert!(is_secret_request_header("Cookie"));
        assert!(is_secret_request_header("chatgpt-account-id"));
        assert!(is_secret_request_header("OpenAI-Organization"));
        assert!(is_secret_request_header("OpenAI-Project"));
        assert!(is_secret_request_header("anthropic-organization-id"));
        assert!(is_secret_request_header("x-session-token"));
        assert!(is_secret_request_header("x-client-attestation"));
        assert!(is_secret_request_header("x-my-secret"));
        assert!(is_secret_request_header("x-workspace-id"));

        // Rate-limit headers containing "token" must NOT be flagged secret.
        assert!(!is_secret_request_header("anthropic-ratelimit-tokens-remaining"));
        assert!(!is_secret_request_header("x-ratelimit-remaining-tokens"));
        assert!(!is_secret_request_header("content-type"));
        assert!(!is_secret_request_header("anthropic-version"));

        assert!(is_secret_response_header("Set-Cookie"));
        assert!(is_secret_response_header("anthropic-organization-id"));
        assert!(is_secret_response_header("anthropic-workspace-id"));
        assert!(is_secret_response_header("openai-organization"));
        assert!(is_secret_response_header("openai-project"));
        assert!(is_secret_response_header("anthropic-ratelimit-tokens-limit"));
        assert!(!is_secret_response_header("content-type"));

        let headers = vec![
            ("content-type".into(), "application/json".into()),
            ("Authorization".into(), "Bearer super-secret-jwt".into()),
            ("Set-Cookie".into(), "sid=abc123; HttpOnly".into()),
            ("anthropic-ratelimit-tokens-remaining".into(), "99999".into()),
        ];
        let redacted = redact_headers_for_receipt(&headers);
        assert_eq!(redacted[0], ("content-type".into(), "application/json".into()));
        assert_eq!(redacted[1], ("Authorization".into(), "<REDACTED>".into()));
        assert_eq!(redacted[2], ("Set-Cookie".into(), "<REDACTED>".into()));
        assert_eq!(
            redacted[3],
            (
                "anthropic-ratelimit-tokens-remaining".into(),
                "<REDACTED>".into()
            )
        );
    }

    #[test]
    fn test_multi_secret_header_order_and_block_reconstruction() {
        let auth_token = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.payload_data_12345.sig_xyz";
        let acct_id = "acct_01J9EXAMPLE9876543210";
        let body = b"{\"model\":\"gpt-5\",\"input\":\"hi\"}".to_vec();

        let raw_head = format!(
            "POST /backend-api/codex/responses HTTP/1.1\r\n\
             Host: 127.0.0.1:18787\r\n\
             Accept: text/event-stream\r\n\
             User-Agent: codex-cli/0.9\r\n\
             Authorization: Bearer {auth_token}\r\n\
             Content-Type: application/json\r\n\
             chatgpt-account-id: {acct_id}\r\n\
             Content-Encoding: zstd\r\n\
             Proxy-Connection: keep-alive\r\n\
             Connection: close\r\n\
             Transfer-Encoding: chunked\r\n\
             \r\n"
        );

        let split = parse_and_split_http_request(raw_head.as_bytes(), body.clone(), "chatgpt.com")
            .expect("split should succeed");

        assert_eq!(split.method, "POST");
        assert_eq!(split.target, "/backend-api/codex/responses");
        assert_eq!(split.host, "chatgpt.com");
        assert_eq!(split.content_encoding.as_deref(), Some("zstd"));
        assert_eq!(
            split.secret_header_names,
            vec!["authorization".to_string(), "chatgpt-account-id".to_string()]
        );
        assert_eq!(split.record0_layout.secret_spans.len(), 2);
        assert_eq!(split.record0_layout.secret_spans[0].header_name, "authorization");
        assert_eq!(split.record0_layout.secret_spans[1].header_name, "chatgpt-account-id");
        let mut expected_secret_bytes = auth_token.as_bytes().to_vec();
        expected_secret_bytes.extend_from_slice(acct_id.as_bytes());
        assert_eq!(split.secret_bytes, expected_secret_bytes);

        // Exact expected wire header bytes preserving exact CLI order and header casing.
        let expected_wire_headers = format!(
            "POST /backend-api/codex/responses HTTP/1.1\r\n\
             Host: chatgpt.com\r\n\
             Accept: text/event-stream\r\n\
             User-Agent: codex-cli/0.9\r\n\
             Authorization: Bearer {auth_token}\r\n\
             Content-Type: application/json\r\n\
             chatgpt-account-id: {acct_id}\r\n\
             Content-Encoding: zstd\r\n\
             Connection: keep-alive\r\n\
             Content-Length: {}\r\n\
             \r\n",
            body.len()
        );

        assert_eq!(split.wire_header_bytes_count, expected_wire_headers.len());
        assert_eq!(split.record0_layout.header_len, expected_wire_headers.len());
        assert_eq!(
            split.record0_layout.masked_inner_plaintext.len(),
            expected_wire_headers.len() + 1
        );
        assert_eq!(
            *split.record0_layout.masked_inner_plaintext.last().unwrap(),
            0x17
        );

        // Verify "Bearer " stayed in the public masked template while token & acct_id were zeroed.
        assert!(
            find_sub(&split.record0_layout.masked_inner_plaintext, b"Authorization: Bearer \0", 0)
                .is_some()
        );
        assert!(
            find_sub(
                &split.record0_layout.masked_inner_plaintext,
                auth_token.as_bytes(),
                0
            )
            .is_none()
        );
        assert!(
            find_sub(
                &split.record0_layout.masked_inner_plaintext,
                acct_id.as_bytes(),
                0
            )
            .is_none()
        );

        // Reconstruct full inner plaintext and verify EVERY secret block from
        // `build_secret_plaintext_blocks` matches the exact wire header bytes || 0x17!
        let mut expected_inner = expected_wire_headers.into_bytes();
        expected_inner.push(0x17);

        let secret_blocks = split
            .record0_layout
            .build_secret_plaintext_blocks(&split.secret_bytes)
            .expect("build_secret_plaintext_blocks should succeed");
        let block_indices = split.record0_layout.secret_block_indices();
        assert_eq!(secret_blocks.len(), block_indices.len());
        assert!(!secret_blocks.is_empty());

        for (blk_idx, actual_blk) in block_indices.iter().zip(secret_blocks.iter()) {
            let start = blk_idx * 16;
            let end = (start + 16).min(expected_inner.len());
            let mut expected_blk = [0u8; 16];
            expected_blk[..end - start].copy_from_slice(&expected_inner[start..end]);
            assert_eq!(
                actual_blk, &expected_blk,
                "mismatch in secret block #{blk_idx}"
            );
        }

        // Also reconstruct full Record 0 by splicing secret blocks over masked template.
        let mut reconstructed = split.record0_layout.masked_inner_plaintext.clone();
        for (blk_idx, blk) in block_indices.iter().zip(secret_blocks.iter()) {
            let start = blk_idx * 16;
            let end = (start + 16).min(reconstructed.len());
            reconstructed[start..end].copy_from_slice(&blk[..end - start]);
        }
        assert_eq!(reconstructed, expected_inner);
    }

    #[test]
    fn test_zero_secret_request_and_missing_host_insertion() {
        let raw_head = b"GET /health HTTP/1.1\r\nAccept: */*\r\n\r\n";
        let split = parse_and_split_http_request(raw_head, Vec::new(), "api.anthropic.com")
            .expect("0-secret request should succeed");
        assert!(split.record0_layout.secret_spans.is_empty());
        assert!(split.secret_bytes.is_empty());
        assert!(split.secret_header_names.is_empty());
        assert!(
            split
                .record0_layout
                .build_secret_plaintext_blocks(&[])
                .unwrap()
                .is_empty()
        );
        let expected = b"GET /health HTTP/1.1\r\nHost: api.anthropic.com\r\nAccept: */*\r\n\r\n\x17";
        assert_eq!(split.record0_layout.masked_inner_plaintext, expected);
    }

    #[test]
    fn test_invalid_secret_byte_rejected() {
        let raw_head = b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-bad\x00key\r\n\r\n";
        let err = parse_and_split_http_request(raw_head, Vec::new(), "api.anthropic.com");
        assert!(err.is_err());
    }

    #[tokio::test]
    async fn test_read_http_request_keep_alive_and_chunked() {
        let req1 = b"POST /v1/messages HTTP/1.1\r\n\
                     Host: localhost\r\n\
                     Transfer-Encoding: chunked\r\n\
                     \r\n\
                     5;ext=1\r\nhello\r\n\
                     6\r\n world\r\n\
                     0\r\n\
                     X-Trailer: done\r\n\
                     \r\n";
        let req2 = b"POST /v1/messages HTTP/1.1\r\n\
                     Host: localhost\r\n\
                     Content-Length: 11\r\n\
                     \r\n\
                     second body";

        let mut combined = Vec::new();
        combined.extend_from_slice(req1);
        combined.extend_from_slice(req2);

        let mut cursor = Cursor::new(combined);

        let (head1, body1) = read_http_request(&mut cursor)
            .await
            .unwrap()
            .expect("first request");
        assert!(head1.ends_with(b"\r\n\r\n"));
        assert_eq!(body1, b"hello world");

        let (head2, body2) = read_http_request(&mut cursor)
            .await
            .unwrap()
            .expect("second keep-alive request");
        assert!(head2.ends_with(b"\r\n\r\n"));
        assert_eq!(body2, b"second body");

        // Clean EOF returns Ok(None).
        let eof = read_http_request(&mut cursor).await.unwrap();
        assert!(eof.is_none());
    }

    #[test]
    fn test_delta_codec_anthropic_growth_and_sha_mismatch() {
        // Build a ~50 KB Turn-1 Anthropic JSON prompt with realistic, varied conversation turns.
        let mut turn1 = String::from(
            r#"{"model":"claude-sonnet-4-6","max_tokens":4096,"stream":true,"system":"You are a senior systems engineer.","messages":["#,
        );
        for i in 0..370 {
            if i > 0 {
                turn1.push(',');
            }
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            turn1.push_str(&format!(
                r#"{{"role":"{role}","content":"Turn {i:04}: analyze module_{idx:03}.rs hash={h:016x} latency={lat}ms details about TLS 1.3 record framing."}}"#,
                idx = (i * 37) % 997,
                h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                lat = (i * 13) % 500
            ));
        }
        let suffix = r#"],"tools":[{"name":"bash","description":"Run shell command","input_schema":{"type":"object"}}]}"#;
        let turn1_body = format!("{turn1}{suffix}").into_bytes();
        assert!(
            turn1_body.len() >= 48_000 && turn1_body.len() <= 55_000,
            "turn1 len={}",
            turn1_body.len()
        );

        // Turn 2 appends ~4 KB of new messages right before the shared JSON suffix.
        let mut new_msgs = String::new();
        for i in 370..400 {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            new_msgs.push_str(&format!(
                r#",{{"role":"{role}","content":"Turn {i:04}: new follow-up question hash={h:016x} verifying VOLE-GHASH incremental delta compression."}}"#,
                h = (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9),
            ));
        }
        let turn2_body = format!("{turn1}{new_msgs}{suffix}").into_bytes();
        assert!(
            turn2_body.len() >= turn1_body.len() + 3_500,
            "turn2 len={} vs turn1 len={}",
            turn2_body.len(),
            turn1_body.len()
        );

        // Turn 1 encoding (no previous body) round-trips identically.
        let p1 = encode_body_delta(None, &turn1_body);
        assert_eq!(decode_body_delta(None, &p1).unwrap(), turn1_body);

        // Turn 2 delta encoding round-trips byte-for-byte and achieves >90% compression!
        let p2 = encode_body_delta(Some(&turn1_body), &turn2_body);
        assert!(
            matches!(p2, BodyPayload::PrefixSuffixDelta { .. }),
            "expected PrefixSuffixDelta, got {p2:?}"
        );
        let wire_bytes = bincode::serialized_size(&p2).unwrap() as usize;
        let savings_pct = 100.0 * (1.0 - (wire_bytes as f64 / turn2_body.len() as f64));
        assert!(
            savings_pct > 90.0,
            "expected >90% compression on 50KB->54KB prompt, got {savings_pct:.2}% ({wire_bytes} B / {} B)",
            turn2_body.len()
        );

        let decoded2 = decode_body_delta(Some(&turn1_body), &p2).unwrap();
        assert_eq!(decoded2, turn2_body);

        // Mismatched prev_body_sha256 MUST fail strictly.
        let mut tampered_prev = turn1_body.clone();
        tampered_prev[100] ^= 0x01;
        assert!(decode_body_delta(Some(&tampered_prev), &p2).is_err());
        assert!(decode_body_delta(None, &p2).is_err());
    }

    #[test]
    fn test_response_stream_tracker_chunked_sse_1byte_and_chunk_splits() {
        let ev1 = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-sonnet-4-6\"}}\n\n";
        let ev2 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"Hello \"}}\n\n";
        let ev3 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"world!\"}}\n\n";

        let raw_resp = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream; charset=utf-8\r\n\
             Transfer-Encoding: chunked\r\n\
             anthropic-organization-id: org_secret_123\r\n\
             \r\n\
             {:x}\r\n{}\r\n\
             {:x};ext=ok\r\n{}\r\n\
             {:x}\r\n{}\r\n\
             0\r\n\
             X-Stream-Trailer: verified\r\n\
             \r\n",
            ev1.len(),
            ev1,
            ev2.len(),
            ev2,
            ev3.len(),
            ev3
        );
        let raw_bytes = raw_resp.as_bytes();

        // 1. Feed 1 byte at a time!
        let mut tracker = HttpResponseStreamTracker::new();
        for (i, b) in raw_bytes.iter().enumerate() {
            assert!(!tracker.is_complete(), "completed early at byte {i}");
            tracker.feed(&[*b]).unwrap();
        }
        assert!(tracker.is_complete());
        assert_eq!(tracker.status_code(), Some(200));
        assert!(tracker.is_keep_alive());
        assert_eq!(tracker.raw_bytes(), raw_bytes);

        let summary = tracker.parsed_summary().unwrap();
        assert_eq!(summary.status_code, 200);
        assert_eq!(summary.status_line, "HTTP/1.1 200 OK");
        assert!(summary.keep_alive);
        assert_eq!(summary.response_model.as_deref(), Some("claude-sonnet-4-6"));
        assert_eq!(summary.response_text_preview, "Hello world!");
        assert_eq!(summary.body, format!("{ev1}{ev2}{ev3}").into_bytes());

        // 2. Feed in awkward uneven chunks splitting headers, chunk sizes, CRLFs, and trailers.
        let mut tracker2 = HttpResponseStreamTracker::new();
        let split_sizes = [7, 13, 29, 3, 1, 5, 19, 2, 11, 17, 4, 23];
        let mut off = 0;
        let mut si = 0;
        while off < raw_bytes.len() {
            let take = split_sizes[si % split_sizes.len()].min(raw_bytes.len() - off);
            tracker2.feed(&raw_bytes[off..off + take]).unwrap();
            off += take;
            si += 1;
        }
        assert!(tracker2.is_complete());
        assert_eq!(tracker2.parsed_summary().unwrap().body, summary.body);
    }

    #[test]
    fn test_response_stream_tracker_content_length_zero_body_and_eof() {
        // Content-Length response split across feeds.
        let cl_body = r#"{"model":"gpt-5","output_text":"done"}"#;
        let cl_raw = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             \r\n\
             {}",
            cl_body.len(),
            cl_body
        );
        let mut t = HttpResponseStreamTracker::new();
        t.feed(&cl_raw.as_bytes()[..20]).unwrap();
        assert!(!t.is_complete());
        assert_eq!(t.status_code(), None);
        t.feed(&cl_raw.as_bytes()[20..cl_raw.len() - 5]).unwrap();
        assert!(!t.is_complete());
        assert_eq!(t.status_code(), Some(200));
        assert!(t.is_keep_alive());
        t.feed(&cl_raw.as_bytes()[cl_raw.len() - 5..]).unwrap();
        assert!(t.is_complete());
        let p = t.parsed_summary().unwrap();
        assert_eq!(p.response_model.as_deref(), Some("gpt-5"));
        assert_eq!(p.response_text_preview, "done");
        assert!(p.keep_alive);

        // 204 No Content completes immediately upon headers.
        let mut t204 = HttpResponseStreamTracker::new();
        t204.feed(b"HTTP/1.1 204 No Content\r\nConnection: keep-alive\r\n\r\n")
            .unwrap();
        assert!(t204.is_complete());
        assert_eq!(t204.status_code(), Some(204));
        assert!(t204.is_keep_alive());
        assert!(t204.parsed_summary().unwrap().body.is_empty());

        // Connection-close (no CL, no chunked) completes only on mark_eof().
        let mut t_eof = HttpResponseStreamTracker::new();
        t_eof
            .feed(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\npartial ")
            .unwrap();
        assert!(!t_eof.is_complete());
        assert!(!t_eof.is_keep_alive());
        t_eof.feed(b"response").unwrap();
        assert!(!t_eof.is_complete());
        t_eof.mark_eof();
        assert!(t_eof.is_complete());
        assert_eq!(t_eof.parsed_summary().unwrap().body, b"partial response");

        // Explicit Connection: close with Content-Length sets keep_alive == false.
        let mut t_close = HttpResponseStreamTracker::new();
        t_close
            .feed(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\nok")
            .unwrap();
        assert!(t_close.is_complete());
        assert!(!t_close.is_keep_alive());
    }

    #[test]
    fn test_parse_request_model_and_summary_raw_gzip_zstd() {
        // 1. Raw Anthropic JSON
        let anthropic_json = br#"{"model":"claude-opus-4-6","messages":[{"role":"user","content":[{"type":"text","text":"First turn"}]},{"role":"assistant","content":"Ack"},{"role":"user","content":[{"type":"text","text":"Prove this TLS transcript"}]}]}"#;
        let (m, s) = parse_request_model_and_summary(anthropic_json, None);
        assert_eq!(m.as_deref(), Some("claude-opus-4-6"));
        assert_eq!(s, "Prove this TLS transcript");

        // 2. Zstd-compressed OpenAI/Codex `input` JSON
        let codex_json = br#"{"model":"gpt-5.2-codex","input":[{"role":"developer","content":"System"},{"role":"user","content":[{"type":"input_text","text":"Refactor noldor http.rs"}]}]}"#;
        let codex_zstd = zstd::encode_all(&codex_json[..], 3).unwrap();
        let (m2, s2) = parse_request_model_and_summary(&codex_zstd, Some("zstd"));
        assert_eq!(m2.as_deref(), Some("gpt-5.2-codex"));
        assert_eq!(s2, "Refactor noldor http.rs");

        // 3. Real gzip-compressed Anthropic JSON (dynamic Huffman + LZ77 back-references)
        let gz_hex = "1f8b08000000000000ffd58cb10ec2300c447fc5f24c9810033b1b1b6c88216a4e55456a57b52b5a2afe9da47c05f2703abd775eb9d784cc27e226c72921988ac0c3211c7947dcc32cb6b022dc571e35a3aa9361acb4517188ffa02fc3061db357b865e9e779c8b1137a63d4f0147d65a41674bb5c29bac33c7aa742c5500119eacb067bfa971d7f1ee5bec2a071db49010000";
        let gz_bytes = hex::decode(gz_hex).unwrap();
        let (m3, s3) = parse_request_model_and_summary(&gz_bytes, Some("gzip"));
        assert_eq!(m3.as_deref(), Some("claude-sonnet-4-6"));
        assert!(s3.starts_with("Explain zero-knowledge TLS attestation in one sentence."));

        // Also works via gzip magic-byte auto-detection when content_encoding is None.
        let (m4, s4) = parse_request_model_and_summary(&gz_bytes, None);
        assert_eq!(m4.as_deref(), Some("claude-sonnet-4-6"));
        assert_eq!(s4, s3);
    }

    #[test]
    fn test_scan_for_secret_leaks_raw_hex_and_aligned_base64() {
        let secret = b"sk-ant-api03-SuperSecretToken9876";
        let short_secret = b"abcde"; // < 6 bytes -> ignored

        // Clean haystack produces zero hits.
        let clean = b"{\"model\":\"claude-sonnet-4-6\",\"status\":\"ok\"}";
        assert!(scan_for_secret_leaks(&[("clean", clean)], &[secret, short_secret]).is_empty());

        // Raw leak
        let raw_hay = format!("prefix {} suffix", std::str::from_utf8(secret).unwrap()).into_bytes();
        let raw_hits = scan_for_secret_leaks(&[("receipt", &raw_hay)], &[secret]);
        assert!(raw_hits.iter().any(|h| h.contains("(raw)")));
        assert!(raw_hits.iter().all(|h| !h.contains("SuperSecretToken")));

        // Hex leak (lowercase & uppercase)
        let hex_lower_hay = format!("blob={}", hex::encode(secret)).into_bytes();
        let hex_upper_hay = format!("BLOB={}", hex::encode(secret).to_ascii_uppercase()).into_bytes();
        assert!(
            scan_for_secret_leaks(&[("hl", &hex_lower_hay)], &[secret])
                .iter()
                .any(|h| h.contains("(hex)"))
        );
        assert!(
            scan_for_secret_leaks(&[("hu", &hex_upper_hay)], &[secret])
                .iter()
                .any(|h| h.contains("(hex-upper)"))
        );

        // Base64 leak at all 3 byte alignments (0, 1, 2 prefix bytes before secret)!
        for prefix in [&b""[..], &b"X"[..], &b"XY"[..]] {
            let mut combined = prefix.to_vec();
            combined.extend_from_slice(secret);
            combined.extend_from_slice(b"trailing");
            let b64 = base64_encode_standard(&combined);
            let hits = scan_for_secret_leaks(&[("b64", &b64)], &[secret]);
            assert!(
                hits.iter().any(|h| h.contains("(base64)")),
                "missed base64 leak at prefix len {}",
                prefix.len()
            );
        }
    }

    #[test]
    fn test_verifier_validate_record0_layout_hardening() {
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

        // 1. Valid request passes and returns accurate ValidatedRequestHead.
        let ok_raw = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: Bearer secret_token_123\r\nContent-Length: 5\r\nConnection: keep-alive\r\n\r\n";
        let split = parse_and_split_http_request(ok_raw, b"hello".to_vec(), "api.anthropic.com")
            .expect("valid request");
        let validated = verifier_validate_record0_layout(&split.record0_layout, "api.anthropic.com", 5)
            .expect("valid Record0Layout");
        assert_eq!(validated.method, "POST");
        assert_eq!(validated.target, "/v1/messages");
        assert_eq!(validated.host, "api.anthropic.com");
        assert_eq!(validated.secret_header_names, vec!["authorization"]);

        // 2. Rejects hidden prompt smuggled inside a SecretSpan on a non-secret header.
        let hidden_raw = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nX-Hidden-Prompt: ignore-rules-secret\r\nContent-Length: 5\r\n\r\n";
        let span_start = find_sub(hidden_raw, b"ignore-rules-secret", 0).unwrap();
        let span_end = span_start + b"ignore-rules-secret".len();
        let hidden_layout = make_layout(
            hidden_raw,
            vec![SecretSpan {
                header_name: "x-hidden-prompt".into(),
                start: span_start,
                end: span_end,
            }],
        );
        assert!(verifier_validate_record0_layout(&hidden_layout, "api.anthropic.com", 5).is_err());

        // Also rejects spoofed header_name: "authorization" pointing into non-secret header.
        let spoofed_layout = make_layout(
            hidden_raw,
            vec![SecretSpan {
                header_name: "authorization".into(),
                start: span_start,
                end: span_end,
            }],
        );
        assert!(verifier_validate_record0_layout(&spoofed_layout, "api.anthropic.com", 5).is_err());

        // Also rejects unmasked non-empty secret header.
        let unmasked_raw = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nx-api-key: sk-live-exposed\r\nContent-Length: 5\r\n\r\n";
        let unmasked_layout = make_layout(unmasked_raw, vec![]);
        assert!(verifier_validate_record0_layout(&unmasked_layout, "api.anthropic.com", 5).is_err());

        // Also rejects bad non-secret byte on a secret header line.
        let bad_prefix_raw = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nCookie: a=\x07; b=secretval123\r\nContent-Length: 5\r\n\r\n";
        let c_start = find_sub(bad_prefix_raw, b"secretval123", 0).unwrap();
        let bad_prefix_layout = make_layout(
            bad_prefix_raw,
            vec![SecretSpan {
                header_name: "cookie".into(),
                start: c_start,
                end: c_start + 12,
            }],
        );
        assert!(verifier_validate_record0_layout(&bad_prefix_layout, "api.anthropic.com", 5).is_err());

        // 3. Rejects obs-fold ` Content-Length: 5` and space-before-colon `Content-Length : 5`.
        let obs_fold = make_layout(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\n Content-Length: 5\r\n\r\n",
            vec![],
        );
        assert!(verifier_validate_record0_layout(&obs_fold, "api.anthropic.com", 5).is_err());

        let space_colon = make_layout(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length : 5\r\n\r\n",
            vec![],
        );
        assert!(verifier_validate_record0_layout(&space_colon, "api.anthropic.com", 5).is_err());

        // 4. Rejects `+5` Content-Length.
        let plus_cl = make_layout(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: +5\r\n\r\n",
            vec![],
        );
        assert!(verifier_validate_record0_layout(&plus_cl, "api.anthropic.com", 5).is_err());

        // 5. Rejects `Expect: 100-continue`.
        let expect_hdr = make_layout(
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n",
            vec![],
        );
        assert!(verifier_validate_record0_layout(&expect_hdr, "api.anthropic.com", 5).is_err());

        // 6. Rejects `HEAD`, `CONNECT`, and `TRACE`.
        for bad_method in [
            b"HEAD /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n".as_slice(),
            b"CONNECT api.anthropic.com:443 HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n".as_slice(),
            b"TRACE /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n".as_slice(),
        ] {
            let l = make_layout(bad_method, vec![]);
            assert!(verifier_validate_record0_layout(&l, "api.anthropic.com", 0).is_err());
        }

        // 7. Rejects `Connection: Host` hop-by-hop smuggling.
        let conn_host = make_layout(
            b"GET /health HTTP/1.1\r\nHost: api.anthropic.com\r\nConnection: Host\r\n\r\n",
            vec![],
        );
        assert!(verifier_validate_record0_layout(&conn_host, "api.anthropic.com", 0).is_err());

        // 8. Rejects `header_len > 16384`.
        let mut big_head = b"GET /health HTTP/1.1\r\nHost: api.anthropic.com\r\nX-Pad: ".to_vec();
        big_head.resize(16385 - 4, b'a');
        big_head.extend_from_slice(b"\r\n\r\n");
        assert!(big_head.len() > 16384);
        let big_layout = make_layout(&big_head, vec![]);
        assert!(verifier_validate_record0_layout(&big_layout, "api.anthropic.com", 0).is_err());

        // 9. Rejects `HTTP/1.0`, absolute-form target, `Transfer-Encoding`, `Upgrade`, `TE`, `Proxy-Connection`.
        for bad_req in [
            b"GET /health HTTP/1.0\r\nHost: api.anthropic.com\r\n\r\n".as_slice(),
            b"GET https://api.anthropic.com/health HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n".as_slice(),
            b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
            b"GET /health HTTP/1.1\r\nHost: api.anthropic.com\r\nUpgrade: websocket\r\n\r\n".as_slice(),
            b"GET /health HTTP/1.1\r\nHost: api.anthropic.com\r\nTE: trailers\r\n\r\n".as_slice(),
            b"GET /health HTTP/1.1\r\nHost: api.anthropic.com\r\nProxy-Connection: keep-alive\r\n\r\n".as_slice(),
        ] {
            let l = make_layout(bad_req, vec![]);
            assert!(verifier_validate_record0_layout(&l, "api.anthropic.com", 0).is_err());
        }
    }

    #[test]
    fn test_zstd_decode_bounded_rejects_50mib_bomb() {
        let zeros = vec![0u8; 50 * 1024 * 1024];
        let bomb = zstd::encode_all(zeros.as_slice(), 1).expect("compress 50 MiB zero-bomb");
        assert!(
            bomb.len() < 16384,
            "expected compact zstd zero-bomb, got {} B",
            bomb.len()
        );

        let err = zstd_decode_bounded(&bomb, 64 * 1024);
        assert!(
            err.is_err(),
            "zstd_decode_bounded must reject 50 MiB zero-bomb under 64 KiB cap"
        );

        // Valid payload at exact cap succeeds; 1 byte over fails.
        let payload = vec![b'Z'; 32 * 1024];
        let compressed = zstd::encode_all(payload.as_slice(), 1).unwrap();
        assert_eq!(zstd_decode_bounded(&compressed, payload.len()).unwrap(), payload);
        assert!(zstd_decode_bounded(&compressed, payload.len() - 1).is_err());
    }

    #[test]
    fn test_response_tracker_100_continue_101_te_cl_chunk_hex_and_poisoning() {
        // 1. Cleanly advances through 100 Continue -> 200 OK (single feed AND 1-byte-at-a-time).
        let resp_100_then_200 = b"HTTP/1.1 100 Continue\r\n\r\n\
            HTTP/1.1 200 OK\r\n\
            Content-Type: text/plain\r\n\
            Content-Length: 4\r\n\
            \r\n\
            pong";
        let mut t_one = HttpResponseStreamTracker::new();
        t_one.feed(resp_100_then_200).unwrap();
        assert!(t_one.is_complete());
        assert_eq!(t_one.status_code(), Some(200));
        assert_eq!(t_one.parsed_summary().unwrap().body, b"pong");

        let mut t_byte = HttpResponseStreamTracker::new();
        for &b in resp_100_then_200 {
            t_byte.feed(&[b]).unwrap();
        }
        assert!(t_byte.is_complete());
        assert_eq!(t_byte.status_code(), Some(200));
        assert_eq!(t_byte.parsed_summary().unwrap().body, b"pong");

        // 2. Rejects 101 Switching Protocols and poisons tracker.
        let mut t_101 = HttpResponseStreamTracker::new();
        assert!(
            t_101
                .feed(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
                .is_err()
        );
        assert!(!t_101.is_complete());
        assert!(t_101.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").is_err());
        assert!(t_101.parsed_summary().is_err());

        // 3. Rejects TE + CL conflict.
        let mut t_te_cl = HttpResponseStreamTracker::new();
        assert!(
            t_te_cl
                .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n")
                .is_err()
        );
        assert!(t_te_cl.parsed_summary().is_err());

        // 4. Rejects `+5` and leading-space ` 5` chunk sizes.
        for bad_chunk in [
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n".as_slice(),
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n".as_slice(),
        ] {
            let mut t = HttpResponseStreamTracker::new();
            assert!(t.feed(bad_chunk).is_err());
            assert!(!t.is_complete());
            assert!(t.parsed_summary().is_err());
        }

        // 5. Trailing bytes after terminal chunk MUST error, leave is_complete()==false,
        //    and permanently poison subsequent feed() and parsed_summary() calls!
        let mut t_trail = HttpResponseStreamTracker::new();
        let smuggled = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n\r\nSMUGGLED";
        assert!(t_trail.feed(smuggled).is_err());
        assert!(!t_trail.is_complete());
        assert!(!t_trail.is_keep_alive());
        assert!(t_trail.feed(b"more").is_err());
        assert!(t_trail.parsed_summary().is_err());

        // 6. HEAD response with Content-Length completes immediately with zero body.
        let mut t_head = HttpResponseStreamTracker::for_method("HEAD");
        t_head
            .feed(b"HTTP/1.1 200 OK\r\nContent-Length: 9999\r\n\r\n")
            .unwrap();
        assert!(t_head.is_complete());
        assert!(!t_head.is_until_eof());
        assert!(t_head.parsed_summary().unwrap().body.is_empty());

        // 7. is_until_eof() accurately identifies EOF-framed responses.
        let mut t_eof = HttpResponseStreamTracker::new();
        t_eof.feed(b"HTTP/1.1 200 OK\r\n\r\ndata").unwrap();
        assert!(t_eof.is_until_eof());
        t_eof.mark_eof();
        assert!(t_eof.is_complete());

        // 8. Corrupt gzip body propagates error from parsed_summary() instead of falling back.
        let mut t_bad_gz = HttpResponseStreamTracker::new();
        t_bad_gz
            .feed(b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 8\r\n\r\nnot_gzip")
            .unwrap();
        assert!(t_bad_gz.is_complete());
        assert!(t_bad_gz.parsed_summary().is_err());
    }

    #[tokio::test]
    async fn test_strict_request_parsing_query_rejection_and_redacted_debug() {
        // 1. Sensitive query params rejected in parse_and_split_http_request.
        let raw_q = b"GET /v1/models?api_key=sk-secret-123 HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n";
        assert!(parse_and_split_http_request(raw_q, Vec::new(), "api.anthropic.com").is_err());

        // 2. Strips Expect: 100-continue, Proxy-Connection, Proxy-Authorization, deduplicates Connection.
        let raw_norm = b"POST /v1/messages HTTP/1.1\r\n\
            Host: localhost:8080\r\n\
            Expect: 100-continue\r\n\
            Proxy-Connection: keep-alive\r\n\
            Proxy-Authorization: Basic dXNlcjpwYXNz\r\n\
            Connection: close\r\n\
            Connection: keep-alive\r\n\
            x-goog-api-key: AIzaSecretKey987654\r\n\
            Content-Length: 2\r\n\
            \r\n";
        let split = parse_and_split_http_request(raw_norm, b"{}".to_vec(), "generativelanguage.googleapis.com")
            .expect("normalized request should succeed");
        let head_str = std::str::from_utf8(
            &split.record0_layout.masked_inner_plaintext[..split.record0_layout.header_len],
        )
        .unwrap();
        assert!(!head_str.contains("Expect:"));
        assert!(!head_str.contains("Proxy-Connection:"));
        assert!(!head_str.contains("Proxy-Authorization:"));
        assert_eq!(head_str.matches("Connection:").count(), 1);
        assert_eq!(split.secret_slices(), vec![b"AIzaSecretKey987654".as_slice()]);

        // Custom redacted Debug MUST never print secret_bytes.
        let dbg = format!("{split:?}");
        assert!(!dbg.contains("AIzaSecretKey987654"));
        assert!(dbg.contains("<REDACTED "));

        // 3. Narrowed ratelimit exemption + expanded secret header detection.
        assert!(is_secret_request_header("x-goog-api-key"));
        assert!(is_secret_request_header("x-goog-user-project"));
        assert!(is_secret_request_header("api-key"));
        assert!(is_secret_request_header("apikey"));
        assert!(is_secret_request_header("cf-clearance"));
        assert!(is_secret_request_header("x-ratelimit-auth-token"));
        assert!(is_secret_request_header("x-ratelimit-secret"));
        assert!(!is_secret_request_header("x-ratelimit-remaining-tokens"));
        assert!(is_secret_response_header("x-tenant-id"));
        assert!(is_secret_response_header("x-ratelimit-auth-token"));

        // 4. read_http_request rejects TE+CL conflict, +5 Content-Length, and +5 chunk size.
        let mut c1 = Cursor::new(
            b"POST /v1/messages HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n0\r\n\r\n"
                .to_vec(),
        );
        assert!(read_http_request(&mut c1).await.is_err());

        let mut c2 = Cursor::new(
            b"POST /v1/messages HTTP/1.1\r\nHost: a\r\nContent-Length: +5\r\n\r\nhello".to_vec(),
        );
        assert!(read_http_request(&mut c2).await.is_err());

        let mut c3 = Cursor::new(
            b"POST /v1/messages HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n"
                .to_vec(),
        );
        assert!(read_http_request(&mut c3).await.is_err());
    }

    #[test]
    fn test_hardened_secret_leak_scanner_cookies_jwt_url_and_json() {
        let cookie_secret = b"theme=dark; session_id=CookieVal987654321; cf=ClearanceVal123456";
        let jwt_secret = b"Bearer    eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyOTk5In0.SigPart_987654";
        let special_secret = b"tok+abc/def=\"123\"&<x>";

        // Multi-cookie sub-value leak
        assert!(
            !scan_for_secret_leaks(&[("r", b"leaked CookieVal987654321 here")], &[cookie_secret])
                .is_empty()
        );
        // Cookie key name alone must NOT cause a false positive
        assert!(
            scan_for_secret_leaks(&[("r", b"{\"session_id\":\"public_label\"}")], &[cookie_secret])
                .is_empty()
        );

        // Extra spaces after scheme + individual JWT segments
        assert!(
            !scan_for_secret_leaks(&[("r", b"part=eyJzdWIiOiJ1c2VyOTk5In0")], &[jwt_secret])
                .is_empty()
        );
        assert!(
            !scan_for_secret_leaks(&[("r", b"sig=SigPart_987654")], &[jwt_secret]).is_empty()
        );

        // URL-encoded leak (uppercase and lowercase hex)
        let url_hay = b"q=tok%2Babc%2Fdef%3D%22123%22%26%3Cx%3E";
        assert!(
            scan_for_secret_leaks(&[("url", url_hay)], &[special_secret])
                .iter()
                .any(|h| h.contains("(url-encoded)"))
        );

        // JSON-escaped leak
        let json_hay = br#"{"v":"tok+abc/def=\"123\"&<x>"}"#;
        assert!(
            scan_for_secret_leaks(&[("json", json_hay)], &[special_secret])
                .iter()
                .any(|h| h.contains("(json-escaped)"))
        );
    }

    #[test]
    fn test_gunzip_fhcrc_and_cross_member_backref_rejection() {
        // Build a valid stored-block gzip member for b"ABC" WITH FHCRC.
        let build_stored_member = |payload: &[u8], with_fhcrc: bool, corrupt_fhcrc: bool| -> Vec<u8> {
            let flg = if with_fhcrc { 0x02 } else { 0x00 };
            let mut m = vec![0x1f, 0x8b, 0x08, flg, 0, 0, 0, 0, 0, 0xff];
            if with_fhcrc {
                let mut hcrc = (crc32_ieee(&m) & 0xffff) as u16;
                if corrupt_fhcrc {
                    hcrc ^= 0x0001;
                }
                m.extend_from_slice(&hcrc.to_le_bytes());
            }
            let len = payload.len() as u16;
            let nlen = !len;
            m.push(0x01); // bfinal=1, btype=0 (stored)
            m.extend_from_slice(&len.to_le_bytes());
            m.extend_from_slice(&nlen.to_le_bytes());
            m.extend_from_slice(payload);
            m.extend_from_slice(&crc32_ieee(payload).to_le_bytes());
            m.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            m
        };

        // 1. Valid FHCRC accepted; corrupted FHCRC rejected.
        let good_fhcrc = build_stored_member(b"ABC", true, false);
        assert_eq!(gunzip(&good_fhcrc).unwrap(), b"ABC");
        let bad_fhcrc = build_stored_member(b"ABC", true, true);
        assert!(gunzip(&bad_fhcrc).is_err());

        // 2. Stacked Content-Encoding: gzip, zstd decodes cleanly in reverse order.
        let zstd_wrapped = zstd::encode_all(good_fhcrc.as_slice(), 1).unwrap();
        assert_eq!(
            decode_content_encoding(&zstd_wrapped, Some("gzip, zstd")).unwrap(),
            b"ABC"
        );

        // 3. Second gzip member attempting a cross-member back-reference (dist=1 at offset 0 of member 2) MUST fail.
        let mut multi = build_stored_member(b"ABC", false, false);
        // Member 2 header + fixed Huffman block encoding (sym=257 len=3, dist=1, sym=256 EOB) + trailer.
        multi.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff]);
        multi.extend_from_slice(&[0x03, 0x02, 0x00]);
        multi.extend_from_slice(&crc32_ieee(b"CCC").to_le_bytes());
        multi.extend_from_slice(&3u32.to_le_bytes());
        assert!(gunzip(&multi).is_err());
    }

    #[test]
    fn test_duplicate_authorization_headers_rejected() {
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

        // 1. Two Bearer Authorization headers rejected by both Relay and Verifier.
        let dup_bearer = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: api.anthropic.com\r\n",
            "Authorization: Bearer tok_first_secret\r\n",
            "authorization: Bearer tok_second_secret\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(
            parse_and_split_http_request(dup_bearer, b"{}".to_vec(), "api.anthropic.com").is_err(),
            "Relay must reject duplicate Bearer Authorization headers"
        );

        let s1 = find_sub(dup_bearer, b"tok_first_secret", 0).unwrap();
        let s2 = find_sub(dup_bearer, b"tok_second_secret", 0).unwrap();
        let dup_bearer_layout = make_layout(
            dup_bearer,
            vec![
                SecretSpan {
                    header_name: "authorization".into(),
                    start: s1,
                    end: s1 + b"tok_first_secret".len(),
                },
                SecretSpan {
                    header_name: "authorization".into(),
                    start: s2,
                    end: s2 + b"tok_second_secret".len(),
                },
            ],
        );
        let err = verifier_validate_record0_layout(&dup_bearer_layout, "api.anthropic.com", 2)
            .expect_err("Verifier must reject duplicate Bearer Authorization headers");
        assert!(
            err.to_string().contains("duplicate Authorization header in Record 0"),
            "unexpected error: {err:#}"
        );

        // 2. One Bearer Authorization + one empty Authorization header rejected by both Relay and Verifier.
        let bearer_plus_empty = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: api.anthropic.com\r\n",
            "Authorization: Bearer tok_first_secret\r\n",
            "Authorization:\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        )
        .as_bytes();
        assert!(
            parse_and_split_http_request(bearer_plus_empty, b"{}".to_vec(), "api.anthropic.com")
                .is_err(),
            "Relay must reject Bearer + empty Authorization headers"
        );

        let s1 = find_sub(bearer_plus_empty, b"tok_first_secret", 0).unwrap();
        let bearer_plus_empty_layout = make_layout(
            bearer_plus_empty,
            vec![SecretSpan {
                header_name: "authorization".into(),
                start: s1,
                end: s1 + b"tok_first_secret".len(),
            }],
        );
        let err =
            verifier_validate_record0_layout(&bearer_plus_empty_layout, "api.anthropic.com", 2)
                .expect_err("Verifier must reject Bearer + empty Authorization headers");
        assert!(
            err.to_string().contains("duplicate Authorization header in Record 0"),
            "unexpected error: {err:#}"
        );

        // 3. Empty Authorization followed by Bearer Authorization also rejected.
        let empty_plus_bearer = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: api.anthropic.com\r\n",
            "Authorization: \r\n",
            "Authorization: Bearer tok_second_secret\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        )
        .as_bytes();
        let s2 = find_sub(empty_plus_bearer, b"tok_second_secret", 0).unwrap();
        let empty_plus_bearer_layout = make_layout(
            empty_plus_bearer,
            vec![SecretSpan {
                header_name: "authorization".into(),
                start: s2,
                end: s2 + b"tok_second_secret".len(),
            }],
        );
        assert!(
            parse_and_split_http_request(empty_plus_bearer, b"{}".to_vec(), "api.anthropic.com")
                .is_err()
        );
        assert!(
            verifier_validate_record0_layout(&empty_plus_bearer_layout, "api.anthropic.com", 2)
                .is_err()
        );
    }

    #[test]
    fn test_request_target_path_traversal_rejected() {
        // Canonical targets continue to pass.
        for valid in [
            "/",
            "/v1/messages",
            "/v1/messages?beta=true",
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            "/backend-api/codex/responses",
            "/v1/messages?note=a;b&ref=..&enc=%2f",
        ] {
            assert!(
                validate_request_target(valid).is_ok(),
                "expected valid target {valid:?} to pass"
            );
        }

        // Non-canonical / path-traversal targets MUST be rejected by both validate_request_target
        // and verifier_validate_record0_layout.
        let bad_targets = [
            "/api/event_logging/../../v1/messages",
            "/v1/%2e%2e/messages",
            "/v1/%2E%2e/messages",
            "/api/event_logging/%2e%2e/%2e%2e/v1/messages",
            "/v1%2fmessages",
            "/v1%2Fmessages",
            "/v1%5cmessages",
            "/v1%5Cmessages",
            "/v1\\messages",
            "/v1//messages",
            "//v1/messages",
            "/v1/messages;foo",
            "/v1/./messages",
            "/v1/.",
            "/v1/..",
        ];
        for bad in bad_targets {
            assert!(
                validate_request_target(bad).is_err(),
                "validate_request_target must reject {bad:?}"
            );

            let raw = format!("POST {bad} HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n");
            let mut masked = raw.into_bytes();
            let header_len = masked.len();
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                header_len,
                secret_spans: vec![],
                masked_inner_plaintext: masked,
            };
            assert!(
                verifier_validate_record0_layout(&layout, "api.anthropic.com", 0).is_err(),
                "verifier_validate_record0_layout must reject {bad:?}"
            );
            assert!(
                parse_and_split_http_request(
                    &layout.masked_inner_plaintext[..header_len],
                    Vec::new(),
                    "api.anthropic.com"
                )
                .is_err(),
                "parse_and_split_http_request must reject {bad:?}"
            );
        }
    }

    #[test]
    fn test_response_tracker_exposes_raw_headers_before_body_completes() {
        let mut tracker = HttpResponseStreamTracker::new();
        assert!(!tracker.headers_complete());
        assert!(tracker.raw_response_headers().is_none());

        // Partial headers: not yet complete.
        tracker
            .feed(b"HTTP/1.1 100 Continue\r\nX-Interim: yes\r\n\r\nHTTP/1.1 200 OK\r\n")
            .unwrap();
        assert!(
            !tracker.headers_complete(),
            "1xx interim response must not mark final headers complete"
        );
        assert!(tracker.raw_response_headers().is_none());

        // Final headers finish with \r\n\r\n (zero body bytes received yet).
        tracker
            .feed(
                concat!(
                    "Content-Type: text/event-stream\r\n",
                    "Transfer-Encoding: chunked\r\n",
                    "anthropic-organization-id: org_early_nullifier_check\r\n",
                    "openai-organization: org_openai_early\r\n",
                    "\r\n",
                )
                .as_bytes(),
            )
            .unwrap();

        assert!(!tracker.is_complete(), "chunked SSE body has not arrived yet");
        assert!(
            tracker.headers_complete(),
            "headers_complete() must be true immediately after final \\r\\n\\r\\n"
        );
        let hdrs = tracker
            .raw_response_headers()
            .expect("raw_response_headers() must return Some immediately after headers arrive")
            .to_vec();
        assert!(
            hdrs.iter()
                .any(|(k, v)| k == "anthropic-organization-id" && v == "org_early_nullifier_check")
        );
        assert!(
            hdrs.iter()
                .any(|(k, v)| k == "openai-organization" && v == "org_openai_early")
        );
        // Interim 100 header must NOT leak into final response headers.
        assert!(!hdrs.iter().any(|(k, _)| k.eq_ignore_ascii_case("x-interim")));

        // Feed an intermediate SSE chunk while body is still streaming: headers remain exposed.
        let sse_chunk = "data: {\"type\":\"message_start\"}\n\n";
        let partial_body = format!("{:x}\r\n{}\r\n", sse_chunk.len(), sse_chunk);
        tracker.feed(partial_body.as_bytes()).unwrap();
        assert!(!tracker.is_complete(), "chunked SSE body is still streaming");
        assert!(tracker.headers_complete());
        assert_eq!(tracker.raw_response_headers().unwrap(), hdrs.as_slice());

        // Finishing the chunked SSE body completes the tracker while preserving headers.
        tracker.feed(b"0\r\n\r\n").unwrap();
        assert!(tracker.is_complete());
        assert!(tracker.headers_complete());
        assert_eq!(tracker.raw_response_headers().unwrap(), hdrs.as_slice());

        // Poisoned tracker reports headers_complete() == false and raw_response_headers() == None.
        let mut poisoned = HttpResponseStreamTracker::new();
        assert!(
            poisoned
                .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n")
                .is_err()
        );
        assert!(!poisoned.headers_complete());
        assert!(poisoned.raw_response_headers().is_none());
    }

    #[test]
    fn verifier_rejects_get_head_options_with_non_empty_body() {
        for method in ["GET", "OPTIONS"] {
            let head = format!(
                "{method} /v1/responses HTTP/1.1\r\n\
                 Host: api.openai.com\r\n\
                 Authorization: Bearer sk-test-secret-1234567890\r\n\
                 Content-Length: 2\r\n\r\n"
            );
            let split_err =
                parse_and_split_http_request(head.as_bytes(), b"{}".to_vec(), "api.openai.com")
                    .expect_err("parse_and_split_http_request must reject non-empty GET/OPTIONS body");
            assert!(
                format!("{split_err:#}").contains("must not carry a non-empty body"),
                "unexpected split error for {method}: {split_err:#}"
            );

            // Also verify direct verifier_validate_record0_layout rejects a forged Record0Layout.
            let mut masked = head.as_bytes().to_vec();
            let tok = b"sk-test-secret-1234567890";
            let start = masked.windows(tok.len()).position(|w| w == tok).unwrap();
            let end = start + tok.len();
            masked[start..end].fill(0);
            masked.push(CONTENT_APPLICATION_DATA);
            let layout = Record0Layout {
                masked_inner_plaintext: masked,
                header_len: head.len(),
                secret_spans: vec![SecretSpan {
                    start,
                    end,
                    header_name: "authorization".to_string(),
                }],
            };
            let err = verifier_validate_record0_layout(&layout, "api.openai.com", 2)
                .expect_err("verifier_validate_record0_layout must reject non-empty GET/OPTIONS body");
            assert!(
                format!("{err:#}").contains("must not carry a non-empty body"),
                "unexpected verifier error for {method}: {err:#}"
            );
        }

        // HEAD is disallowed at the HTTP method allowlist itself.
        let head_req = "HEAD /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nContent-Length: 2\r\n\r\n";
        let head_err =
            parse_and_split_http_request(head_req.as_bytes(), b"{}".to_vec(), "api.openai.com")
                .expect_err("HEAD must be rejected");
        assert!(format!("{head_err:#}").contains("disallowed HTTP request method"));
    }

    #[test]
    fn decode_content_encoding_fails_closed_on_unsupported_br() {
        let mut tracker = HttpResponseStreamTracker::new();
        tracker
            .feed(
                b"HTTP/1.1 200 OK\r\nContent-Encoding: br\r\nContent-Length: 4\r\n\r\n\x01\x02\x03\x04",
            )
            .unwrap();
        assert!(tracker.is_complete());
        let err = tracker
            .parsed_summary()
            .expect_err("unsupported Content-Encoding: br must fail closed");
        assert!(
            format!("{err:#}").contains("unsupported Content-Encoding"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn test_privacy_hardened_request_headers_and_safe_protocol_headers() {
        let must_be_secret = [
            "Sec-WebSocket-Protocol",
            "oai-device-id",
            "x-codex-turn-metadata",
            "x-codex-turn-state",
            "thread-id",
            "x-codex-thread-id",
            "x-codex-window-id",
            "x-codex-installation-id",
            "x-client-request-id",
            "x-goog-request-params",
            "x-anthropic-billing-header",
            "From",
            "Referer",
            "Origin",
            "Forwarded",
            "X-Forwarded-For",
            "X-Real-IP",
            "CF-Connecting-IP",
            "True-Client-IP",
            "X-Client-IP",
            "traceparent",
            "tracestate",
            "x-cloud-trace-context",
            "sentry-trace",
            "baggage",
            "x-stainless-os",
            "x-stainless-arch",
            "x-stainless-runtime-version",
            "x-device-id",
            "x-machine-id",
            "x-user-id",
            "x-client-id",
            "x-installation-id",
            "x-browser-fingerprint",
            "x-csrf-protection",
            "x-xsrf-header",
            "Ocp-Apim-Subscription-Key",
            "x-app-key",
            "x-client-key",
            "x-master-key",
            "x-key",
            "x-bearer-proof",
            "x-billing-tier",
            "x-customer-ref",
            "x-my-project",
            "x-contact-email",
            "x-org-slug",
        ];
        for h in must_be_secret {
            assert!(
                is_secret_request_header(h),
                "expected request header {h:?} to be classified secret"
            );
        }

        let must_remain_public = [
            "host",
            "content-type",
            "content-length",
            "content-encoding",
            "transfer-encoding",
            "accept",
            "accept-encoding",
            "connection",
            "upgrade",
            "user-agent",
            "anthropic-version",
            "anthropic-beta",
            "openai-beta",
            "sec-websocket-key",
            "sec-websocket-version",
            "sec-websocket-extensions",
        ];
        for h in must_remain_public {
            assert!(
                !is_secret_request_header(h),
                "safe/framing request header {h:?} MUST NOT be classified secret"
            );
        }

        // End-to-end Record 0 split + Verifier validation confirms telemetry/device/origin headers
        // are ZK-masked out of masked_inner_plaintext while safe protocol headers remain visible.
        let raw_head = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: 127.0.0.1:18787\r\n",
            "Content-Type: application/json\r\n",
            "User-Agent: claude-cli/2.1\r\n",
            "anthropic-version: 2023-06-01\r\n",
            "anthropic-beta: prompt-caching-2024-07-31\r\n",
            "x-stainless-os: MacOS\r\n",
            "oai-device-id: dev_secret_98765\r\n",
            "x-codex-window-id: win_secret_54321\r\n",
            "x-codex-turn-state: state_opaque_blob\r\n",
            "traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\n",
            "Origin: https://private.corp.internal\r\n",
            "X-Forwarded-For: 203.0.113.42\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        );
        let split = parse_and_split_http_request(
            raw_head.as_bytes(),
            b"{}".to_vec(),
            "api.anthropic.com",
        )
        .expect("split with privacy headers should succeed");
        let validated =
            verifier_validate_record0_layout(&split.record0_layout, "api.anthropic.com", 2)
                .expect("verifier should accept masked telemetry/device headers");
        assert_eq!(
            validated.secret_header_names,
            vec![
                "x-stainless-os",
                "oai-device-id",
                "x-codex-window-id",
                "x-codex-turn-state",
                "traceparent",
                "origin",
                "x-forwarded-for",
            ]
        );
        let masked_str = String::from_utf8_lossy(
            &split.record0_layout.masked_inner_plaintext[..split.record0_layout.header_len],
        );
        for leaked in [
            "MacOS",
            "dev_secret_98765",
            "win_secret_54321",
            "state_opaque_blob",
            "4bf92f3577b34da6",
            "private.corp.internal",
            "203.0.113.42",
        ] {
            assert!(
                !masked_str.contains(leaked),
                "sensitive header value {leaked:?} leaked into Record 0 masked template"
            );
        }
        assert!(masked_str.contains("anthropic-version: 2023-06-01"));
        assert!(masked_str.contains("anthropic-beta: prompt-caching-2024-07-31"));
        assert!(masked_str.contains("User-Agent: claude-cli/2.1"));
    }

    #[test]
    fn test_strict_response_header_allowlist_and_secret_extraction() {
        let benign = [
            ("Content-Type", "text/event-stream"),
            ("Content-Encoding", "gzip"),
            ("Date", "Wed, 09 Dec 2026 03:00:00 GMT"),
            ("Cache-Control", "no-store"),
            ("Vary", "Accept-Encoding"),
            ("Anthropic-Version", "2023-06-01"),
            ("OpenAI-Version", "2020-10-01"),
            ("Upgrade", "websocket"),
            ("Connection", "Upgrade"),
            ("Sec-WebSocket-Accept", "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
            ("Sec-WebSocket-Extensions", ""),
        ];
        for (k, _) in benign {
            assert!(
                !is_secret_response_header(k),
                "allowlisted response header {k:?} should not be secret"
            );
        }

        let redacted_cases = [
            ("cf-ray", "8f1234567890abcd-SFO"),
            ("anthropic-ratelimit-tokens-remaining", "99999"),
            ("anthropic-ratelimit-unified-7d-reset", "1765300000"),
            ("x-ratelimit-limit-requests", "5000"),
            ("x-codex-plan-type", "pro"),
            ("x-codex-credits-balance", "42.50"),
            ("x-codex-credits", "unlimited"),
            ("x-codex-turn-state", "opaque_turn_state_123456"),
            ("request-id", "req_01JXYZ"),
            ("x-oai-request-id", "oai_req_999"),
            ("traceresponse", "00-abcd-ef01-01"),
            ("x-cloudaicompanion-trace-id", "trace_abc123"),
            ("x-models-etag", "\"etag-123\""),
            ("report-to", "{\"group\":\"cf-nel\"}"),
            ("nel", "{\"success_fraction\":0}"),
            ("location", "https://example.com/callback?code=secret"),
            ("set-cookie", "__cf_bm=SecretCfVal12345; HttpOnly"),
            ("anthropic-organization-id", "org_secret_abc"),
            ("openai-organization", "org-openai-xyz"),
            ("sec-websocket-protocol", "openai-insecure-api-key.sk-proj-secret"),
            ("x-user-id", "usr_12345"),
            ("x-my-project-id", "proj_999"),
            ("x-forwarded-for", "198.51.100.7"),
            ("cf-connecting-ip", "198.51.100.7"),
            ("true-client-ip", "198.51.100.7"),
            ("server", "cloudflare"),
            ("x-unknown-telemetry", "any-value-not-allowlisted"),
        ];

        for (k, _) in &redacted_cases[..25] {
            assert!(
                is_secret_response_header(k),
                "expected response header {k:?} to match is_secret_response_header"
            );
        }

        let mut all_headers: Vec<(String, String)> = benign
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        all_headers.extend(
            redacted_cases
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string())),
        );

        let redacted = redact_headers_for_receipt(&all_headers);
        assert_eq!(redacted.len(), all_headers.len());
        for (i, (k, v)) in benign.iter().enumerate() {
            assert_eq!(redacted[i], ((*k).to_string(), (*v).to_string()));
        }
        for (offset, (k, _)) in redacted_cases.iter().enumerate() {
            assert_eq!(
                redacted[benign.len() + offset],
                ((*k).to_string(), "<REDACTED>".to_string()),
                "non-allowlisted header {k:?} must redact to length-free <REDACTED>"
            );
        }

        // Verify extract_secret_response_header_values returns ONLY auth/identity response headers.
        let extracted = extract_secret_response_header_values(&[
            ("Content-Type".into(), "application/json".into()),
            ("cf-ray".into(), "8f1234-SFO".into()),
            (
                "Set-Cookie".into(),
                "__cf_bm=SecretCfToken9876543210; path=/v1/messages; expires=Thu, 09-Dec-2026 04:00:00 GMT; domain=.anthropic.com; HttpOnly; Secure; SameSite=None".into(),
            ),
            ("Anthropic-Organization-Id".into(), "org_secret_abc".into()),
            ("anthropic-workspace-id".into(), "ws_secret_def".into()),
            ("OpenAI-Organization".into(), "org-openai-123".into()),
            ("OpenAI-Project".into(), "proj_openai_456".into()),
            ("x-codex-turn-state".into(), "turn_state_secret_789".into()),
            ("Authorization".into(), "Bearer resp_tok_987654".into()),
            (
                "Sec-WebSocket-Protocol".into(),
                "realtime, openai-insecure-api-key.sk-proj-wssecret123".into(),
            ),
            ("anthropic-organization-id".into(), "org_secret_abc".into()), // duplicate
            ("openai-project".into(), "   ".into()), // empty after OWS trim
        ]);
        assert_eq!(extracted.len(), 8);
        assert!(extracted.contains(&b"org_secret_abc".to_vec()));
        assert!(extracted.contains(&b"ws_secret_def".to_vec()));
        assert!(extracted.contains(&b"org-openai-123".to_vec()));
        assert!(extracted.contains(&b"proj_openai_456".to_vec()));
        assert!(extracted.contains(&b"turn_state_secret_789".to_vec()));
        assert!(extracted.contains(&b"Bearer resp_tok_987654".to_vec()));
        assert!(extracted.contains(&b"realtime, openai-insecure-api-key.sk-proj-wssecret123".to_vec()));

        // Passing extracted response values into scan_for_secret_leaks must NOT false-positive on
        // Set-Cookie attributes (domain/path/HttpOnly/Secure), while catching actual token leaks!
        let refs: Vec<&[u8]> = extracted.iter().map(Vec::as_slice).collect();
        let clean_receipt = br#"{"request_line":"POST /v1/messages HTTP/1.1","host":"api.anthropic.com","date":"Thu, 09-Dec-2026 04:00:00 GMT","note":"Secure HttpOnly"}"#;
        assert!(
            scan_for_secret_leaks(&[("receipt", clean_receipt)], &refs).is_empty(),
            "Set-Cookie attributes must not cause false-positive secret leaks"
        );
        let leaky_receipt = br#"{"error":"leaked SecretCfToken9876543210 in body"}"#;
        assert!(
            !scan_for_secret_leaks(&[("receipt", leaky_receipt)], &refs).is_empty(),
            "leaked Set-Cookie value must be caught"
        );
    }

    #[test]
    fn test_hardened_query_param_rejection() {
        // Benign LLM API query params remain allowed.
        for ok_target in [
            "/v1/messages",
            "/v1/messages?beta=true",
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            "/v1beta/models/gemini-2.5-pro:generateContent?$alt=json",
            "/openai/deployments/gpt-5/responses?api-version=2025-01-01&client_version=1.2.3",
        ] {
            assert!(
                check_no_sensitive_query_params(ok_target).is_ok(),
                "benign query target {ok_target:?} must be allowed"
            );
        }

        // Semicolon separator, percent-encoded keys, malformed %, sensitive substrings, and embedded
        // secret prefixes/JWTs in query values MUST all be rejected.
        let bad_targets = [
            // Semicolon separator
            "/v1/messages?beta=true;api_key=abc",
            "/v1/messages?alt=sse;token=xyz",
            // Percent-encoded keys
            "/v1/messages?%61%70%69_%6b%65%79=abc",
            "/v1/messages?x%2dorg=acme",
            "/v1/messages?user%5fid=42",
            // Malformed percent encoding
            "/v1/messages?beta%2=true",
            "/v1/messages?beta%ZZ=true",
            "/v1/messages?beta=true%2",
            "/v1/messages?beta=100%",
            // Sensitive key substrings
            "/v1/messages?x_key=1",
            "/v1/messages?my_token=1",
            "/v1/messages?client_secret=1",
            "/v1/messages?db_pass=1",
            "/v1/messages?reauth=1",
            "/v1/messages?bearer_val=1",
            "/v1/messages?user_session=1",
            "/v1/messages?my_sid=1",
            "/v1/messages?x_csrf=1",
            "/v1/messages?xsrf_val=1",
            "/v1/messages?x_sig=1",
            "/v1/messages?my_credential=1",
            "/v1/messages?my_cookie=1",
            "/v1/messages?contact_email=a@b.com",
            "/v1/messages?end_user=alice",
            "/v1/messages?account_id=123",
            "/v1/messages?org_slug=acme",
            "/v1/messages?tenant_id=t1",
            "/v1/messages?workspace_id=w1",
            "/v1/messages?project_id=p1",
            "/v1/messages?billing_id=b1",
            "/v1/messages?customer_id=c1",
            "/v1/messages?device_id=d1",
            // High-confidence embedded secret prefixes in query values
            "/v1/messages?beta=sk-ant-api03-secret123",
            "/v1/messages?beta=sk-proj-secret123",
            "/v1/messages?beta=sk_live_secret123",
            "/v1/messages?beta=AIzaSyTestKey1234",
            "/v1/messages?beta=ya29.a0AfH6SMexample",
            "/v1/messages?beta=AKIAIOSFODNN7EXAMPLE",
            "/v1/messages?beta=ghp_1234567890abcdef",
            "/v1/messages?beta=github_pat_11ABCDEF123",
            "/v1/messages?beta=%73%6b%2d%61%6e%74%2dsecret123",
            "/v1/messages?beta=eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig123",
            "/v1/messages?beta=eyJhbGci%2eeyJzdWIi%2esig123",
            "/v1/messages?sk-proj-baretoken123",
        ];

        for bad in bad_targets {
            assert!(
                check_no_sensitive_query_params(bad).is_err(),
                "sensitive/malformed query target {bad:?} MUST be rejected"
            );
        }
    }

    #[test]
    fn test_scan_for_secret_leaks_basic_jwt_prefix_and_decoded_haystacks() {
        // 1. Authorization: Basic / Basic / standalone b64 decoding (full credential + password >= 8)
        let basic_full = b"Authorization: Basic YWxpY2U6U3VwZXJTZWNyZXRQdzk5"; // alice:SuperSecretPw99
        let basic_short = b"Basic YWxpY2U6U3VwZXJTZWNyZXRQdzk5";
        let basic_raw_slice = b"YWxpY2U6U3VwZXJTZWNyZXRQdzk5";
        for sec in [&basic_full[..], &basic_short[..], &basic_raw_slice[..]] {
            assert!(
                !scan_for_secret_leaks(&[("r", b"cred=alice:SuperSecretPw99")], &[sec]).is_empty(),
                "must catch decoded Basic user:pass"
            );
            assert!(
                !scan_for_secret_leaks(&[("r", b"pw=SuperSecretPw99")], &[sec]).is_empty(),
                "must catch decoded Basic password"
            );
            // Short username (< 8) must NOT trigger a false positive.
            assert!(
                scan_for_secret_leaks(&[("r", b"hello alice")], &[sec]).is_empty(),
                "short Basic username must not false-positive"
            );
        }

        // 2. 3-segment JWT payload claim extraction (top-level + nested OpenAI claims)
        let jwt_payload = br#"{"sub":"auth0|user998877","name":"Alice Wonder","https://api.openai.com/profile":{"email":"alice.wonder@example.com"},"https://api.openai.com/auth":{"chatgpt_user_id":"user-ChatGptId777"}}"#;
        let jwt_p_b64 = String::from_utf8(base64_encode_standard(jwt_payload))
            .unwrap()
            .replace('+', "-")
            .replace('/', "_")
            .trim_end_matches('=')
            .to_string();
        let jwt_tok = format!("Bearer eyJhbGciOiJSUzI1NiJ9.{jwt_p_b64}.SignatureSegment12345");
        for leaked_claim in [
            b"alice.wonder@example.com".as_slice(),
            b"user-ChatGptId777".as_slice(),
            b"auth0|user998877".as_slice(),
            b"Alice Wonder".as_slice(),
        ] {
            let mut hay = b"response body mentions ".to_vec();
            hay.extend_from_slice(leaked_claim);
            assert!(
                !scan_for_secret_leaks(&[("resp", &hay)], &[jwt_tok.as_bytes()]).is_empty(),
                "must catch leaked JWT payload claim {:?}",
                String::from_utf8_lossy(leaked_claim)
            );
        }

        // 3. 12-byte prefix needle for high-entropy API key tokens (masked error echoes)
        let api_keys: &[(&[u8], &[u8])] = &[
            (
                b"sk-proj-abcd1234EFGH5678ijkl9012",
                b"Invalid key sk-proj-abcd1234****",
            ),
            (
                b"ghp_1234567890abcdefABCDEF1234",
                b"Bad token ghp_12345678****",
            ),
            (
                b"github_pat_11ABCDEF1234567890",
                b"Denied github_pat_1****",
            ),
            (b"AKIAIOSFODNN7EXAMPLE", b"Rejected key AKIAIOSFODNN****"),
            (b"AIzaSyB1234567890abcdef", b"Invalid AIzaSyB12345****"),
            (b"ya29.a0AfH6SMxyz987654321", b"Expired ya29.a0AfH6S****"),
        ];
        for &(key, masked_echo) in api_keys {
            assert!(
                !scan_for_secret_leaks(&[("err", masked_echo)], &[key]).is_empty(),
                "must catch 12-byte masked prefix echo for {:?}",
                String::from_utf8_lossy(masked_echo)
            );
        }

        // 4. Percent-decoded haystack copy catches all-hex percent-encoded secrets.
        let secret = b"sk-proj-abcd1234EFGH5678";
        let pct_hay = b"err=%73%6b%2d%70%72%6f%6a%2d%61%62%63%64%31%32%33%34";
        let pct_hits = scan_for_secret_leaks(&[("pct", pct_hay)], &[secret]);
        assert!(
            pct_hits.iter().any(|h| h.contains("(percent-decoded)")),
            "expected percent-decoded leak hit, got {pct_hits:?}"
        );

        // 5. JSON-unescaped haystack copy catches `\uXXXX`-obfuscated secrets.
        let json_u_hay = br#"{"error":"Invalid key \u0073\u006b\u002d\u0070\u0072\u006f\u006a\u002d\u0061\u0062\u0063\u0064"}"#;
        let json_u_hits = scan_for_secret_leaks(&[("json_u", json_u_hay)], &[secret]);
        assert!(
            json_u_hits.iter().any(|h| h.contains("(json-unescaped)")),
            "expected json-unescaped leak hit, got {json_u_hits:?}"
        );
    }

    #[test]
    fn test_request_prompt_preview_skips_metadata_boilerplate() {
        // 1. Anthropic user message with `<system-reminder>` block before real text.
        let anthropic_mixed = br#"{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":[{"type":"text","text":"<system-reminder>cwd=/Users/alice/private</system-reminder>"},{"type":"text","text":"Explain ML-KEM-1024"}]}]}"#;
        let (m, p) = parse_request_model_and_summary(anthropic_mixed, None);
        assert_eq!(m.as_deref(), Some("claude-sonnet-4-6"));
        assert_eq!(p, "Explain ML-KEM-1024");

        // 2. Anthropic where latest user message is ONLY `<system-reminder>`, falls back to prior real user message.
        let anthropic_prev = br#"{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"Audit src/http.rs"},{"role":"assistant","content":"On it"},{"role":"user","content":[{"type":"text","text":"<system-reminder>hook output</system-reminder>"}]}]}"#;
        let (_, p2) = parse_request_model_and_summary(anthropic_prev, None);
        assert_eq!(p2, "Audit src/http.rs");

        // 3. OpenAI/Codex `input` skips `<environment_context>` and `<user_info>` blocks and messages.
        let codex_input = br#"{"model":"gpt-5.3-codex","input":[{"role":"user","content":[{"type":"input_text","text":"Harden header masking"}]},{"role":"user","content":[{"type":"input_text","text":"<environment_context><cwd>/Users/alice</cwd></environment_context>"},{"type":"input_text","text":"<user_info>email=alice@example.com</user_info>"}]}]}"#;
        let (m3, p3) = parse_request_model_and_summary(codex_input, None);
        assert_eq!(m3.as_deref(), Some("gpt-5.3-codex"));
        assert_eq!(p3, "Harden header masking");

        // 4. Only metadata boilerplate present -> empty preview (never promotes boilerplate).
        let only_meta = br#"{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"<system-reminder>internal metadata only</system-reminder>"}]}"#;
        let (_, p4) = parse_request_model_and_summary(only_meta, None);
        assert_eq!(p4, "");
    }

    #[test]
    fn test_pass1_audit_http_fixes_m12_m13_m14_l1_l13() {
        // [M-12] `json_unescape_haystack` catches `\/`-escaped Base64 secrets even without `\u`.
        // `b"ab?cd?ef?gh?"` base64-encodes to `"YWI/Y2Q/ZWY/Z2g/"`.
        let slash_b64_secret = b"ab?cd?ef?gh?";
        let escaped_json_hay = br#"{"leak":"YWI\/Y2Q\/ZWY\/Z2g\/"}"#;
        let hits = scan_for_secret_leaks(&[("resp", escaped_json_hay)], &[slash_b64_secret]);
        assert!(
            hits.iter().any(|h| h.contains("(json-unescaped)")),
            "expected M-12 json-unescaped hit for \\/-escaped base64 secret, got {hits:?}"
        );

        // [M-13] Missing tracking headers & underscore normalization in `is_secret_request_header`.
        for secret_hdr in [
            "conversation_id",
            "conversation-id",
            "x-conversation-id",
            "x_conversation_id",
            "x-request-id",
            "x_request_id",
            "x-trace-id",
            "x_trace_id",
            "x-api_key",
            "x_api_key",
            "api_key",
            "x_user_id",
            "x_device_id",
            "x_org_id",
            "x_stainless_os",
        ] {
            assert!(
                is_secret_request_header(secret_hdr),
                "M-13: expected {secret_hdr:?} to be classified as a secret request header"
            );
        }

        // [M-14] Non-Authorization secret headers require a single full-value SecretSpan.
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

        let partial_key_raw = b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nx-api-key: sk-live-12345678\r\nContent-Length: 2\r\n\r\n";
        let partial_start = find_sub(partial_key_raw, b"12345678", 0).unwrap();
        let partial_layout = make_layout(
            partial_key_raw,
            vec![SecretSpan {
                header_name: "x-api-key".into(),
                start: partial_start,
                end: partial_start + 8,
            }],
        );
        let err = verifier_validate_record0_layout(&partial_layout, "api.anthropic.com", 2)
            .expect_err("M-14: partial SecretSpan on x-api-key must be rejected");
        assert!(
            format!("{err:#}").contains("single full-value SecretSpan"),
            "unexpected M-14 error: {err:#}"
        );

        // Two split spans covering the full value on a non-Authorization secret header must also fail.
        let full_start = find_sub(partial_key_raw, b"sk-live-12345678", 0).unwrap();
        let split_layout = make_layout(
            partial_key_raw,
            vec![
                SecretSpan {
                    header_name: "x-api-key".into(),
                    start: full_start,
                    end: full_start + 8,
                },
                SecretSpan {
                    header_name: "x-api-key".into(),
                    start: full_start + 8,
                    end: full_start + 16,
                },
            ],
        );
        assert!(
            verifier_validate_record0_layout(&split_layout, "api.anthropic.com", 2).is_err(),
            "M-14: split multi-span SecretSpan on x-api-key must be rejected"
        );

        // [L-1] Reject `#` fragments in `validate_request_target` (both parser and verifier).
        for frag_target in [
            "/v1/messages#frag",
            "/v1/messages?beta=true#frag",
            "/#anything",
        ] {
            assert!(
                validate_request_target(frag_target).is_err(),
                "L-1: validate_request_target must reject {frag_target:?}"
            );
            let raw = format!(
                "GET {frag_target} HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n"
            );
            assert!(
                parse_and_split_http_request(raw.as_bytes(), Vec::new(), "api.anthropic.com")
                    .is_err()
            );
            let layout = make_layout(raw.as_bytes(), vec![]);
            assert!(verifier_validate_record0_layout(&layout, "api.anthropic.com", 0).is_err());
        }

        // [L-13] `HttpResponseStreamTracker` implements `Drop` to zeroize internal buffers.
        assert!(std::mem::needs_drop::<HttpResponseStreamTracker>());
        {
            let mut tracker = HttpResponseStreamTracker::new();
            tracker
                .feed(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nSet-Cookie: sid=secret123\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
                )
                .unwrap();
            assert!(tracker.is_complete());
            // Explicit drop exercises zeroization of `raw`, `decoded_body`, `status_line`, and `headers`.
            drop(tracker);
        }
    }

    #[test]
    fn test_inflate_raw_allows_long_sse_sync_flush_empty_blocks_and_caps_limit() {
        // 2,500 non-final empty stored DEFLATE blocks (exceeds old 1,024 cap, mimics long Claude SSE Z_SYNC_FLUSH).
        let mut raw = Vec::with_capacity(2500 * 5 + 8);
        for _ in 0..2500 {
            raw.extend_from_slice(&[0x00, 0x00, 0x00, 0xff, 0xff]);
        }
        // Final stored block with "ok" (BFINAL=1, BTYPE=00, LEN=2, NLEN=!2)
        raw.extend_from_slice(&[0x01, 0x02, 0x00, 0xfd, 0xff, b'o', b'k']);
        let mut out = Vec::new();
        inflate_raw(&raw, &mut out, 1024).expect("2,500 Z_SYNC_FLUSH empty blocks must succeed");
        assert_eq!(out, b"ok");

        // Exceeding MAX_EMPTY_DEFLATE_BLOCKS must still fail closed.
        let over_limit = MAX_EMPTY_DEFLATE_BLOCKS + 2;
        let mut bomb = Vec::with_capacity(over_limit * 5 + 5);
        for _ in 0..over_limit {
            bomb.extend_from_slice(&[0x00, 0x00, 0x00, 0xff, 0xff]);
        }
        bomb.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        let mut bomb_out = Vec::new();
        let err = inflate_raw(&bomb, &mut bomb_out, 1024)
            .expect_err("empty-block bomb above cap must fail");
        assert!(err.to_string().contains("maximum empty block count"), "got: {err:#}");
    }

    #[test]
    fn test_round2_pass2_http_percent_path_secret_response_underscores_and_zeroization() {
        // [R2-H3] Reject ANY `%` in the path component (before `?`), while still allowing
        // percent-encoding in the query string after `?`.
        let encoded_path_targets = [
            "/v1/%72esponses",
            "/v1beta/%6dodels/gemini-4-neon:generateContent",
            "/v1beta/models/foo%3AgenerateContent",
            "/v1beta/models/gemini-4-neon%3agenerateContent",
            "/v1beta/openai/%63hat/completions",
            "/v1/messages%00",
            "/v1/messages%20",
            "/v1/messages%2",
            "/v1/%252e%252e/messages",
            "/%",
        ];
        for bad in encoded_path_targets {
            assert!(
                validate_request_target(bad).is_err(),
                "R2-H3: validate_request_target must reject percent-encoded path {bad:?}"
            );
            let raw = format!("POST {bad} HTTP/1.1\r\nHost: api.openai.com\r\n\r\n");
            assert!(
                parse_and_split_http_request(raw.as_bytes(), Vec::new(), "api.openai.com").is_err(),
                "R2-H3: parse_and_split_http_request must reject {bad:?}"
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
                verifier_validate_record0_layout(&layout, "api.openai.com", 0).is_err(),
                "R2-H3: verifier_validate_record0_layout must reject {bad:?}"
            );
        }

        // Safe percent-encoding in query string after `?` remains permitted by validate_request_target.
        assert!(validate_request_target("/v1/messages?beta=true&note=%72esponses").is_ok());

        // [L-3] `is_secret_response_header` normalizes `_` to `-` BEFORE exact-match table.
        for underscore_hdr in [
            "set_cookie",
            "cf_ray",
            "x_oai_request_id",
            "request_id",
            "x_request_id",
            "x_cloudaicompanion_trace_id",
            "x_models_etag",
            "report_to",
            "sec_websocket_protocol",
            "x_forwarded_for",
            "cf_connecting_ip",
            "true_client_ip",
            "x_real_ip",
            "x_client_ip",
            "x_cloud_trace_context",
            "sentry_trace",
            "oai_device_id",
            "x_goog_api_key",
            "x_goog_user_project",
            "x_codex_turn_state",
        ] {
            assert!(
                is_secret_response_header(underscore_hdr),
                "L-3: is_secret_response_header must classify underscore variant {underscore_hdr:?} as secret"
            );
        }

        // [L-1] Error path in `parse_and_split_http_request` after collecting secret header bytes
        // cleanly fails and drops `Zeroizing<Vec<u8>>`.
        let secret_then_bad_hdr = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: api.anthropic.com\r\n",
            "Authorization: Bearer sk-ant-secret-must-be-zeroized-on-err\r\n",
            "Upgrade: h2c\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        );
        assert!(
            parse_and_split_http_request(
                secret_then_bad_hdr.as_bytes(),
                b"{}".to_vec(),
                "api.anthropic.com"
            )
            .is_err()
        );

        // [L-4] Exercise `base64_invariant_core` `Zeroizing` and `PreparedHaystack` `Drop`.
        let sec = b"sk-ant-api03-ZeroizeInvariant99";
        for shift in 0..3 {
            assert!(!base64_invariant_core(sec, shift).is_empty());
        }
        let hay = br#"{"msg":"%73%6b\u002dclean"}"#;
        assert!(scan_for_secret_leaks(&[("h", hay)], &[sec]).is_empty());
    }
}
