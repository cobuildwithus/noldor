//! HTTP/1.1 request splitting (preserving exact CLI header order into `Record0Layout`),
//! persistent keep-alive request reading, multi-turn prefix/suffix delta body codec,
//! incremental live-streaming HTTP/1.1 response tracker, receipt summaries, and leak scanning.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    io::{self, Read as _},
    net::Ipv6Addr,
    sync::OnceLock,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use hmac::{Hmac, Mac as _};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    time::timeout,
};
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

/// Maximum cumulative wire bytes (chunk framing, extensions, data, CRLFs, and trailers) accepted
/// while reading a chunked HTTP request body (`MAX_BODY_BYTES + 16 MiB`).
const MAX_CHUNKED_WIRE_BYTES: usize = MAX_BODY_BYTES + 16 * 1024 * 1024;

/// Maximum cumulative raw wire bytes accepted for one HTTP response (interim + final headers plus
/// body / chunk framing overhead), kept separate from `MAX_BODY_BYTES` so a valid response whose
/// `Content-Length == MAX_BODY_BYTES` is not rejected once its header bytes are included.
const MAX_RESPONSE_WIRE_BYTES: usize =
    MAX_CHUNKED_WIRE_BYTES + (MAX_INTERIM_RESPONSES as usize + 1) * MAX_RESPONSE_HEADER_BYTES;

/// Minimum credential/password slice length tracked by secret leak scanning.
pub(crate) const MIN_SECRET_SLICE_LEN: usize = 6;

/// Maximum number of non-terminal chunks accepted in a chunked HTTP request body.
const MAX_HTTP_CHUNKS: usize = 262_144;

/// Upper bound on decompressed gzip/zstd payload size for receipt summary parsing (64 MiB).
const MAX_DECOMPRESSED_BYTES: usize = 64 << 20;

/// Maximum number of SSE events inspected when building a response receipt summary.
const MAX_SUMMARY_EVENTS: usize = 16_384;

/// Maximum number of derived secret candidate needles retained per secret header value.
const MAX_SECRET_CANDIDATES: usize = 256;

/// Maximum total raw candidate bytes accumulated per secret header value (64 KiB).
const MAX_SECRET_CANDIDATE_TOTAL_BYTES: usize = 64 * 1024;

/// Maximum total encoded needle bytes (raw + hex + base64 + URL + JSON) per secret header (1 MiB).
const MAX_ENCODED_CANDIDATE_BYTES: usize = 1024 * 1024;
/// Maximum distinct deduplicated raw candidate slices retained across all secrets in one scan.
const MAX_UNIQUE_CANDIDATES: usize = 1024;
/// Maximum aggregate raw bytes across all distinct deduplicated candidates in one scan (256 KiB).
const MAX_TOTAL_RAW_BYTES: usize = 256 * 1024;
/// Maximum aggregate encoded needle bytes (and Aho-Corasick trie nodes) across all secrets (2 MiB).
const MAX_TOTAL_ENCODED_BYTES: usize = 2 * 1024 * 1024;
/// Maximum source headers, candidate-to-source associations, and Aho-Corasick output tags per scan.
const MAX_SCANNER_TAGS: usize = 128 * 1024;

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

/// Maximum number of distinct credential header entries accumulated across interim `1xx`
/// response blocks and chunked trailers on one [`HttpResponseStreamTracker`].
const MAX_ACCUMULATED_RESPONSE_SECRETS: usize = 64;

/// Maximum aggregate value bytes accumulated across interim `1xx` response blocks and chunked
/// trailers on one [`HttpResponseStreamTracker`] (64 KiB).
const MAX_ACCUMULATED_RESPONSE_SECRET_BYTES: usize = 64 * 1024;

/// Maximum number of stacked non-identity `Content-Encoding` decompression layers.
pub(crate) const MAX_CONTENT_ENCODING_LAYERS: usize = 4;

/// Maximum number of concatenated gzip members allowed in one response/request body.
const MAX_GZIP_MEMBERS: usize = 1024;

/// Maximum total DEFLATE blocks allowed per gzip member.
const MAX_DEFLATE_BLOCKS: usize = 1_000_000;

/// Maximum empty (zero-output) DEFLATE blocks allowed per gzip member.
/// Streaming SSE responses compressed with per-chunk `Z_SYNC_FLUSH` (e.g. long
/// Claude Opus `xhigh` turns) emit an empty stored block per SSE event; 262,144
/// accommodates multi-minute streaming turns while still bounding empty-block bombs.
pub(crate) const MAX_EMPTY_DEFLATE_BLOCKS: usize = 262_144;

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
            | "dpop"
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

/// Returns `true` for masked request headers whose values are either explicitly allowlisted
/// low-entropy Stainless SDK telemetry headers or non-credential tracking/session IDs that
/// provider CLIs legitimately mirror inside JSON request bodies (such as Codex's
/// `prompt_cache_key` or `client_metadata["x-codex-turn-metadata"]`, which `PiiGuard` replaces
/// with random per-run IDs).
///
/// These headers remain ZK-masked in `Record0Layout` (and scanned against `record0_masked`),
/// while body/receipt credential leak scanners exclude them to prevent false positives against
/// scrubbed ephemeral IDs or SDK version strings. Credential-named headers such as
/// `x-stainless-auth` or `x-stainless-token` are NEVER excluded.
pub fn is_body_mirrored_or_low_entropy_masked_header(name: &str) -> bool {
    let norm = name.to_ascii_lowercase().replace('_', "-");
    matches!(
        norm.as_str(),
        "x-stainless-lang"
            | "x-stainless-package-version"
            | "x-stainless-os"
            | "x-stainless-arch"
            | "x-stainless-runtime"
            | "x-stainless-runtime-version"
            | "x-stainless-retry-count"
            | "x-stainless-timeout"
            | "x-stainless-helper-method"
            | "x-stainless-async"
            | "x-stainless-read-timeout"
            | "x-stainless-raw-response"
            | "x-codex-turn-metadata"
            | "x-codex-installation-id"
            | "x-installation-id"
            | "x-codex-window-id"
            | "x-codex-thread-id"
            | "thread-id"
            | "session-id"
            | "x-codex-session-id"
            | "x-claude-code-session-id"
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

/// Shared normalized predicate for credential / identity-bearing response header names
/// (expecting lowercased ASCII with `_` normalized to `-`).
///
/// Shared between [`is_secret_response_header`] (redaction) and
/// [`extract_secret_response_header_values`] (post-turn receipt leak scanning) so every
/// credential/auth/token/cookie/session/key/secret family is BOTH redacted AND scanned.
fn is_credential_response_header_name(norm: &str) -> bool {
    if matches!(
        norm,
        "authorization"
            | "proxy-authorization"
            | "dpop"
            | "x-api-key"
            | "api-key"
            | "apikey"
            | "x-goog-api-key"
            | "x-goog-user-project"
            | "cookie"
            | "set-cookie"
            | "openai-organization"
            | "openai-project"
            | "anthropic-organization-id"
            | "anthropic-workspace-id"
            | "chatgpt-account-id"
            | "x-codex-turn-state"
            | "sec-websocket-protocol"
    ) {
        return true;
    }
    if ALWAYS_SECRET_HEADER_SUBSTRINGS
        .iter()
        .any(|k| norm.contains(k))
    {
        return true;
    }
    norm.contains("token") && !norm.contains("ratelimit") && !norm.contains("rate-limit")
}

/// Secret response header names redacted when building shareable/saved receipts.
pub fn is_secret_response_header(name: &str) -> bool {
    let norm = name.to_ascii_lowercase().replace('_', "-");
    if is_credential_response_header_name(&norm) {
        return true;
    }
    if matches!(
        norm.as_str(),
        "cf-ray"
            | "location"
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
    norm.contains("ratelimit") || norm.contains("rate-limit")
}

/// Computes a collision-resistant length-prefixed SHA-256 deduplication key for a
/// `(normalized_header_name, trimmed_raw_value_bytes)` credential pair without storing raw
/// secret copies in a hash table.
pub(crate) fn secret_header_dedup_digest(norm_name: &str, trimmed_val: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((norm_name.len() as u64).to_le_bytes());
    h.update(norm_name.as_bytes());
    h.update((trimmed_val.len() as u64).to_le_bytes());
    h.update(trimmed_val);
    h.finalize().into()
}

fn secret_value_dedup_digest(val: &[u8]) -> [u8; 32] {
    Sha256::digest(val).into()
}

fn push_response_secret_entries<F>(
    header_name: &str,
    raw_val: &[u8],
    mut emit: F,
) -> Result<()>
where
    F: FnMut(&str, &[u8]) -> Result<()>,
{
    let norm = header_name.to_ascii_lowercase().replace('_', "-");
    if is_credential_response_header_name(&norm) {
        let trimmed = trim_ascii_ows_bytes(raw_val);
        if !trimmed.is_empty() {
            emit(&norm, trimmed)?;
        }
    } else if norm == "location" {
        // [R14-HTTP-H2 / R14-HTTP-M6 / R15-HTTP-M3] Extract recognized OAuth/API credential
        // parameters from redirect `Location` URL query strings and fragments (preserving exact
        // lossless raw octets AND each parameter's exact `cred.param_kind` in both the emitted
        // entry and its deduplication key) so redirect-delivered codes/tokens enter credential
        // history with their true OAuth type BEFORE forwarding.
        let trimmed = trim_ascii_ows_bytes(raw_val);
        for cred in extract_typed_oauth_credentials_from_location_bytes(trimmed) {
            if !cred.bytes.is_empty() {
                emit(cred.param_kind, cred.bytes.as_slice())?;
            }
        }
    }
    Ok(())
}

/// Extracts typed `(normalized_header_name, trimmed_raw_value_bytes)` pairs for auth/identity
/// response headers directly from raw HTTP header value bytes (BEFORE any lossy UTF-8 string
/// conversion), preserving exact wire bytes including RFC 9110 `obs-text` (`0x80..=0xFF`).
///
/// Also extracts recognized OAuth/API credential parameters from redirect `Location` query
/// strings and fragments under their exact normalized `param_kind` (e.g. `"oauth-access-token"`,
/// `"oauth-id-token"`, `"oauth-code"`) (`[R14-HTTP-H2 / R15-HTTP-M3]`).
pub fn extract_secret_response_headers_raw<'a>(
    headers: impl IntoIterator<Item = (&'a str, &'a [u8])>,
) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    for (k, raw_v) in headers {
        let _ = push_response_secret_entries(k, raw_v, |label, val_bytes| {
            if seen.insert(secret_header_dedup_digest(label, val_bytes)) {
                out.push((label.to_string(), val_bytes.to_vec()));
            }
            Ok(())
        });
    }
    out
}

/// Extracts typed `(normalized_header_name, trimmed_value_bytes)` pairs for auth/identity
/// response headers (preserving `"set-cookie"` vs `"cookie"` vs `"authorization"` vs generic
/// header context) so post-turn secret-leak scanning can parse `Set-Cookie` attributes separately
/// from request `Cookie` pairs and `Authorization: Basic` credentials.
pub fn extract_secret_response_headers(headers: &[(String, String)]) -> Vec<(String, Vec<u8>)> {
    extract_secret_response_headers_raw(headers.iter().map(|(k, v)| (k.as_str(), v.as_bytes())))
}

/// Extracts raw values of auth/identity response headers so post-turn secret-leak scanning
/// can verify none of them leaked into shareable receipts or metadata.
pub fn extract_secret_response_header_values(headers: &[(String, String)]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    for (_, bytes) in extract_secret_response_headers(headers) {
        if seen.insert(secret_value_dedup_digest(&bytes)) {
            out.push(bytes);
        }
    }
    out
}

/// Extracts typed response credential entries (`(normalized_header_name, value_bytes)`) with
/// explicit `Set-Cookie` vs non-cookie header awareness, suitable for building
/// [`TypedSecretSlice`] inputs to [`scan_for_typed_secret_leaks`].
pub fn response_credential_values(headers: &[(String, String)]) -> Vec<(String, Vec<u8>)> {
    extract_secret_response_headers(headers)
}

// ============================================================================
// 2. Unmodified header-order splitting & strict Verifier Record 0 validation
// ============================================================================

/// Secret byte slice annotated with its normalized HTTP header name (or `""` when untyped),
/// preserving request `Cookie` vs response `Set-Cookie` vs `Authorization` scheme context
/// through secret-leak candidate extraction.
///
/// Implements redacted [`fmt::Debug`] (never prints `value` bytes).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TypedSecretSlice<'a> {
    pub header_name: &'a str,
    pub value: &'a [u8],
}

impl fmt::Debug for TypedSecretSlice<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedSecretSlice")
            .field("header_name", &self.header_name)
            .field("value", &format_args!("<REDACTED {} B>", self.value.len()))
            .finish()
    }
}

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
    /// Per-span full header value (preserving public `Authorization` scheme prefixes like
    /// `"Basic "` / `"Bearer "` that remained in `record0_layout.masked_inner_plaintext`),
    /// stored ONLY for spans with a non-empty public prefix and automatically zeroized on drop.
    pub(crate) secret_span_full_values: Vec<Option<Zeroizing<Vec<u8>>>>,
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

    /// Returns all secret slices annotated with their normalized header name and full
    /// `Authorization` scheme prefix (`Basic ` / `Bearer `) when split into Record 0 public bytes.
    pub fn typed_secret_slices(&self) -> Vec<TypedSecretSlice<'_>> {
        let mut out = Vec::with_capacity(self.record0_layout.secret_spans.len());
        let mut off = 0usize;
        for (idx, span) in self.record0_layout.secret_spans.iter().enumerate() {
            let n = span.end.saturating_sub(span.start);
            let Some(end) = off.checked_add(n) else {
                break;
            };
            if end > self.secret_bytes.len() {
                break;
            }
            let value = self
                .secret_span_full_values
                .get(idx)
                .and_then(|opt| opt.as_deref())
                .map(Vec::as_slice)
                .unwrap_or(&self.secret_bytes[off..end]);
            out.push(TypedSecretSlice {
                header_name: span.header_name.as_str(),
                value,
            });
            off = end;
        }
        out
    }

    /// Returns typed secret slices strictly for high-value credential/auth headers (excluding
    /// low-entropy `x-stainless-*` metadata and body-mirrored tracking IDs), preserving header
    /// names (`cookie`, `authorization`, etc.) and `Authorization` scheme prefixes (`Basic ` /
    /// `Bearer `) for accurate RFC 7617 / RFC 6265 leak scanning.
    pub fn credential_typed_secret_slices(&self) -> Vec<TypedSecretSlice<'_>> {
        let mut out = Vec::with_capacity(self.record0_layout.secret_spans.len());
        let mut off = 0usize;
        for (idx, span) in self.record0_layout.secret_spans.iter().enumerate() {
            let n = span.end.saturating_sub(span.start);
            let Some(end) = off.checked_add(n) else {
                break;
            };
            if end > self.secret_bytes.len() {
                break;
            }
            if !is_body_mirrored_or_low_entropy_masked_header(&span.header_name) {
                let value = self
                    .secret_span_full_values
                    .get(idx)
                    .and_then(|opt| opt.as_deref())
                    .map(Vec::as_slice)
                    .unwrap_or(&self.secret_bytes[off..end]);
                out.push(TypedSecretSlice {
                    header_name: span.header_name.as_str(),
                    value,
                });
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
pub(crate) fn is_http_tchar(b: u8) -> bool {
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
pub(crate) fn trim_http_ows(s: &str) -> &str {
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
        bail!("invalid Content-Length (must be strict ASCII digits)");
    }
    val.parse::<usize>()
        .map_err(|_| anyhow::anyhow!("Content-Length overflow"))
}

fn validate_request_method(method: &str) -> Result<()> {
    if !matches!(
        method,
        "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "OPTIONS"
    ) {
        bail!("disallowed HTTP request method");
    }
    Ok(())
}

pub(crate) fn validate_request_target(target: &str) -> Result<()> {
    if !target.starts_with('/') || !target.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        bail!("invalid HTTP origin-form request target");
    }
    if target.contains('#') {
        bail!("HTTP origin-form request target must not contain '#'");
    }
    let path = target.split_once('?').map_or(target, |(p, _)| p);
    if path.contains("//") {
        bail!("non-canonical HTTP request target path (duplicate '//')");
    }
    if path.contains('\\') {
        bail!("non-canonical HTTP request target path (backslash)");
    }
    if path.contains(';') {
        bail!("non-canonical HTTP request target path (path parameter ';')");
    }
    if path.split('/').any(|seg| seg == "." || seg == "..") {
        bail!("non-canonical HTTP request target path (dot segment)");
    }
    if path.contains('%') {
        bail!("non-canonical HTTP request target path (percent-encoding in path is forbidden)");
    }
    Ok(())
}

pub(crate) fn hex_nibble(b: u8) -> Option<u8> {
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

/// Exact (case-insensitive, after percent-decoding) query parameter names rejected because they
/// carry OAuth authorization codes or PKCE verifiers (without false-positiving on e.g. `encode`).
const SENSITIVE_QUERY_EXACT_KEYS: &[&str] = &["code", "code_verifier", "code-verifier"];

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

/// High-confidence API key/token prefixes rejected in HTTP and WebSocket query keys/values
/// (`[R10-HTTP-H2]`). Prefixes are split with `concat!` so source literals never trip secret
/// scanners. Note `sk-ant-` covers `sk-ant-admin01-`, `sk-ant-api03-`, `sk-ant-oat01-`, and
/// `sk-ant-ort01-`.
const EMBEDDED_QUERY_SECRET_PREFIXES: &[&str] = &[
    // Anthropic API keys & OAuth tokens
    concat!("sk-", "ant-"),
    // OpenAI API keys (project, service-account, admin, organization)
    concat!("sk-", "proj-"),
    concat!("sk-", "svcacct-"),
    concat!("sk-", "admin-"),
    concat!("sk-", "org-"),
    // Stripe live / restricted / webhook keys
    concat!("sk_", "live_"),
    concat!("rk_", "live_"),
    concat!("wh", "sec_"),
    // Google / GCP API keys & OAuth tokens
    concat!("AI", "za"),
    concat!("ya", "29."),
    concat!("GOC", "SPX-"),
    // AWS long-lived access key IDs (`ASIA...` temporary STS keys are matched separately below
    // so benign values such as `?region=ASIA` do not false-positive)
    concat!("AK", "IA"),
    // GitHub personal / OAuth / app / fine-grained tokens
    concat!("gh", "p_"),
    concat!("gh", "o_"),
    concat!("gh", "u_"),
    concat!("gh", "s_"),
    concat!("gh", "r_"),
    concat!("github_", "pat_"),
    // Slack bot / user / app / refresh / session tokens
    concat!("xox", "b-"),
    concat!("xox", "p-"),
    concat!("xox", "a-"),
    concat!("xox", "r-"),
    concat!("xox", "s-"),
    concat!("xap", "p-"),
];

/// Maximum decoded byte length of a candidate JWT protected header inspected by
/// [`contains_embedded_jwt`] (2 KiB).
const MAX_JWT_HEADER_DECODED_BYTES: usize = 2048;

/// Maximum Base64URL-encoded byte length corresponding to [`MAX_JWT_HEADER_DECODED_BYTES`]
/// (`ceil(2048 / 3) * 4 = 2732`).
const MAX_JWT_HEADER_ENCODED_BYTES: usize = MAX_JWT_HEADER_DECODED_BYTES.div_ceil(3) * 4;

/// Maximum number of delimiter-prefixed plausible JOSE suffixes inspected per dotted segment
/// before failing closed (`[R10-HTTP-M7]`).
const MAX_JOSE_SUFFIX_INSPECTIONS: usize = 8;

/// Recognized RFC 7515 / RFC 7516 / RFC 7519 JOSE header parameter names used to structurally
/// identify a Base64URL-encoded JSON protected header object without false positives on ordinary
/// dotted tokens.
const RECOGNIZED_JOSE_HEADER_KEYS: &[&str] = &[
    "alg",
    "typ",
    "kid",
    "enc",
    "jwk",
    "jku",
    "x5u",
    "x5c",
    "x5t",
    "x5t#S256",
    "cty",
    "crit",
    "zip",
];

fn is_jwt_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'=')
}

fn is_plausible_b64url_json_object_start(slice: &[u8]) -> bool {
    if slice.len() < 4 {
        return false;
    }
    match (slice[0], slice[1]) {
        // `{` (0x7B = 011110_11): 1st sextet 30 ('e'), 2nd sextet 48..=63.
        (b'e', b'w'..=b'z' | b'0'..=b'9' | b'-' | b'_') => true,
        // ' ' (0x20 = 001000_00): 1st sextet 8 ('I'), 2nd sextet 0..=15.
        (b'I', b'A'..=b'P') => true,
        // '\t' (0x09) or '\n' (0x0A): 1st sextet 2 ('C'), 2nd sextet 16..=47.
        (b'C', b'Q'..=b'Z' | b'a'..=b'v') => true,
        // '\r' (0x0D): 1st sextet 3 ('D'), 2nd sextet 16..=31.
        (b'D', b'Q'..=b'Z' | b'a'..=b'f') => true,
        // UTF-8 BOM 0xEF 0xBB 0xBF -> "77u_".
        (b'7', b'7') => slice.starts_with(b"77u_"),
        _ => false,
    }
}

enum Base64UrlDecodeOutcome {
    Decoded(Zeroizing<Vec<u8>>),
    OverBudget,
    Invalid,
}

fn decode_b64url_sextet(b: u8) -> Option<u32> {
    match b {
        b'A'..=b'Z' => Some((b - b'A') as u32),
        b'a'..=b'z' => Some((b - b'a' + 26) as u32),
        b'0'..=b'9' => Some((b - b'0' + 52) as u32),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

/// Returns `true` iff `input` is a syntactically valid RFC 4648 §5 Base64URL segment (optional
/// canonical trailing `=` / `==` padding, no interior `=`, non-empty decoded payload).
fn is_valid_b64url_segment(input: &[u8], min_len: usize) -> bool {
    if input.len() < min_len {
        return false;
    }
    let no_pad = if let Some(stripped) = input.strip_suffix(b"==") {
        if input.len() % 4 != 0 {
            return false;
        }
        stripped
    } else if let Some(stripped) = input.strip_suffix(b"=") {
        if input.len() % 4 != 0 {
            return false;
        }
        stripped
    } else {
        input
    };
    if no_pad.len() < 2 || no_pad.len() % 4 == 1 {
        return false;
    }
    no_pad
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

/// Strictly decodes RFC 4648 §5 Base64URL bytes (with optional trailing `=` / `==` padding)
/// up to `max_decoded_bytes` decoded bytes, distinguishing syntactically valid over-budget inputs
/// from invalid Base64URL so callers can fail closed (`[R10-HTTP-M7]`).
fn base64url_decode_bounded(input: &[u8], max_decoded_bytes: usize) -> Base64UrlDecodeOutcome {
    if input.len() < 4 {
        return Base64UrlDecodeOutcome::Invalid;
    }
    let no_pad = if let Some(stripped) = input.strip_suffix(b"==") {
        if input.len() % 4 != 0 {
            return Base64UrlDecodeOutcome::Invalid;
        }
        stripped
    } else if let Some(stripped) = input.strip_suffix(b"=") {
        if input.len() % 4 != 0 {
            return Base64UrlDecodeOutcome::Invalid;
        }
        stripped
    } else {
        input
    };
    if no_pad.is_empty() || no_pad.len() % 4 == 1 {
        return Base64UrlDecodeOutcome::Invalid;
    }
    let decoded_len = (no_pad.len() / 4) * 3
        + match no_pad.len() % 4 {
            0 => 0,
            2 => 1,
            3 => 2,
            _ => unreachable!(),
        };
    if decoded_len == 0 {
        return Base64UrlDecodeOutcome::Invalid;
    }
    if input.len() > MAX_JWT_HEADER_ENCODED_BYTES || decoded_len > max_decoded_bytes {
        return if no_pad.iter().all(|&b| decode_b64url_sextet(b).is_some()) {
            Base64UrlDecodeOutcome::OverBudget
        } else {
            Base64UrlDecodeOutcome::Invalid
        };
    }

    let mut out = Zeroizing::new(Vec::with_capacity(decoded_len));
    let mut i = 0usize;
    while i + 4 <= no_pad.len() {
        let (Some(a), Some(b), Some(c), Some(d)) = (
            decode_b64url_sextet(no_pad[i]),
            decode_b64url_sextet(no_pad[i + 1]),
            decode_b64url_sextet(no_pad[i + 2]),
            decode_b64url_sextet(no_pad[i + 3]),
        ) else {
            return Base64UrlDecodeOutcome::Invalid;
        };
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
        out.push(n as u8);
        i += 4;
    }
    match no_pad.len() - i {
        0 => {}
        2 => {
            let (Some(a), Some(b)) = (
                decode_b64url_sextet(no_pad[i]),
                decode_b64url_sextet(no_pad[i + 1]),
            ) else {
                return Base64UrlDecodeOutcome::Invalid;
            };
            let n = (a << 18) | (b << 12);
            out.push((n >> 16) as u8);
        }
        3 => {
            let (Some(a), Some(b), Some(c)) = (
                decode_b64url_sextet(no_pad[i]),
                decode_b64url_sextet(no_pad[i + 1]),
                decode_b64url_sextet(no_pad[i + 2]),
            ) else {
                return Base64UrlDecodeOutcome::Invalid;
            };
            let n = (a << 18) | (b << 12) | (c << 6);
            out.push((n >> 16) as u8);
            out.push((n >> 8) as u8);
        }
        _ => unreachable!(),
    }
    Base64UrlDecodeOutcome::Decoded(out)
}

/// Checks the first 64 Base64URL chars (48 decoded bytes) of an over-budget candidate so
/// oversized JSON-object JOSE headers (including BOM / leading-whitespace padded headers) fail
/// closed without false-positiving on random long Base64URL tokens (`[R10-HTTP-M7]`).
fn over_budget_prefix_looks_like_json_object(candidate: &[u8]) -> bool {
    let prefix_len = candidate.len().min(64) & !3;
    if prefix_len < 4 {
        return false;
    }
    let Base64UrlDecodeOutcome::Decoded(decoded) =
        base64url_decode_bounded(&candidate[..prefix_len], 48)
    else {
        return false;
    };
    let mut rest = decoded
        .as_slice()
        .strip_prefix(&[0xef, 0xbb, 0xbf])
        .unwrap_or(decoded.as_slice());
    while let Some((&b, tail)) = rest.split_first() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            rest = tail;
        } else {
            break;
        }
    }
    // Entire 48-byte decoded prefix was BOM / JSON whitespace -> plausible padded JSON object.
    let Some((&first, after_brace)) = rest.split_first() else {
        return true;
    };
    if first != b'{' {
        return false;
    }
    let mut after = after_brace;
    while let Some((&b, tail)) = after.split_first() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            after = tail;
        } else {
            break;
        }
    }
    // After `{` + optional JSON whitespace, valid JSON objects begin with `"` or `}` (or continue
    // with whitespace past the 48-byte prefix).
    after.is_empty() || matches!(after[0], b'"' | b'}')
}

fn is_jose_protected_header_b64url(candidate: &[u8]) -> bool {
    if !is_plausible_b64url_json_object_start(candidate) {
        return false;
    }
    match base64url_decode_bounded(candidate, MAX_JWT_HEADER_DECODED_BYTES) {
        Base64UrlDecodeOutcome::Decoded(decoded) => {
            let raw_decoded: &[u8] = decoded.as_slice();
            let json_bytes = raw_decoded
                .strip_prefix(&[0xef, 0xbb, 0xbf])
                .unwrap_or(raw_decoded);
            match crate::policy::parse_json_value_no_duplicate_keys(json_bytes) {
                Ok(Value::Object(map)) => RECOGNIZED_JOSE_HEADER_KEYS
                    .iter()
                    .any(|key| map.contains_key(*key)),
                Ok(_) => false,
                Err(_) => {
                    // [R11-HTTP-M4 / R14-HTTP-M5] Fail closed whenever a decoded object-shaped
                    // (`{...}`) JOSE protected-header candidate fails duplicate-key-rejecting JSON
                    // parsing for ANY reason (including recursion limits, out-of-range JSON
                    // numbers, duplicate keys, node-budget exhaustion, or object syntax errors),
                    // matching `extract_jwt_claim_needles` without false-positiving on truncated
                    // non-object prefixes such as `eyJhbG` (`{"al`).
                    let mut trimmed = json_bytes;
                    while let Some((&b, tail)) = trimmed.split_first() {
                        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                            trimmed = tail;
                        } else {
                            break;
                        }
                    }
                    while let Some((&b, init)) = trimmed.split_last() {
                        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                            trimmed = init;
                        } else {
                            break;
                        }
                    }
                    trimmed.len() >= 2 && trimmed[0] == b'{' && trimmed[trimmed.len() - 1] == b'}'
                }
            }
        }
        // [R10-HTTP-M7] Fail closed when a syntactically valid Base64URL candidate whose decoded
        // prefix starts like a JSON object exceeds the 2 KiB structural decode budget.
        Base64UrlDecodeOutcome::OverBudget => over_budget_prefix_looks_like_json_object(candidate),
        Base64UrlDecodeOutcome::Invalid => false,
    }
}

/// Structurally recognizes a Base64URL-encoded RFC 7515 / 7516 / 7519 JOSE protected header
/// (direct or delimiter-prefixed with `_`, `-`, or `=`), failing closed whenever the 2 KiB
/// decode budget or per-segment suffix inspection budget is exhausted on plausible JOSE inputs
/// (`[R10-HTTP-M7]`).
fn segment_carries_structural_jose_header(h_slice: &[u8]) -> bool {
    if h_slice.len() < 4 {
        return false;
    }
    if is_jose_protected_header_b64url(h_slice) {
        return true;
    }
    // Skip any prefix positions before an interior `=` (since a Base64URL suffix cannot contain
    // interior `=`), while still inspecting immediately after the last interior `=` (e.g. `k=ew...`).
    let no_pad_end = if h_slice.ends_with(b"==") {
        h_slice.len().saturating_sub(2)
    } else if h_slice.ends_with(b"=") {
        h_slice.len().saturating_sub(1)
    } else {
        h_slice.len()
    };
    let start_pos = h_slice[..no_pad_end]
        .iter()
        .rposition(|&b| b == b'=')
        .unwrap_or(0);
    let max_delim_pos = h_slice.len().saturating_sub(4);
    let mut attempts = 0usize;
    for pos in start_pos..max_delim_pos {
        if matches!(h_slice[pos], b'_' | b'-' | b'=') {
            let suffix = &h_slice[pos + 1..];
            if is_plausible_b64url_json_object_start(suffix) {
                if is_jose_protected_header_b64url(suffix) {
                    return true;
                }
                attempts += 1;
                if attempts >= MAX_JOSE_SUFFIX_INSPECTIONS {
                    // [R10-HTTP-M7] Inspection budget exhausted on plausible JOSE candidates;
                    // fail closed rather than classifying an uninspected candidate as safe.
                    return true;
                }
            }
        }
    }
    false
}

fn segment_carries_jose_header(h_slice: &[u8]) -> bool {
    if h_slice.len() < 4 {
        return false;
    }
    // 1. Fast prefix/embedded `eyJ` heuristic leaving >= 4 bytes before the first dot.
    if find_sub(&h_slice[..h_slice.len() - 1], b"eyJ", 0).is_some() {
        return true;
    }
    // 2. Bounded structural RFC 7515/7516/7519 Base64URL JOSE JSON header recognition (catches
    //    whitespace-padded, newline-formatted, BOM-prefixed, arbitrarily serialized, and
    //    over-budget JOSE protected headers that do not start with `eyJ`).
    segment_carries_structural_jose_header(h_slice)
}

/// Returns `true` iff `(h, p)` forms the header and payload segments of a structurally valid
/// RFC 7519 §6 unsecured 3-segment JWT (`h.p.` with an empty 3rd signature segment): `p` is valid
/// Base64URL and `h` structurally decodes to a JOSE protected header (or exhausts the bounded
/// decode / recursion / suffix inspection limits). Shared by query screening and header leak
/// claim extraction (`[R10-HTTP-M7 / R11-HTTP-M5]`).
fn is_structural_unsecured_jwt_segments(h: &[u8], p: &[u8]) -> bool {
    h.len() >= 4
        && is_valid_b64url_segment(p, 2)
        && segment_carries_structural_jose_header(h)
}

/// Detects an embedded compact JWT — signed 3-segment JWS (`hdr.payload.sig`), RFC 7519 §6
/// unsecured 3-segment JWT (`hdr.payload.` with empty signature when `hdr` structurally decodes to
/// a JOSE header object or exhausts JOSE inspection budget and `payload` is valid Base64URL), AND
/// 5-segment compact JWE (`hdr.enc_key.iv.ct.tag`, RFC 7516 §§5.1, 7.1, including direct-encryption
/// JWE `hdr..iv.ct.tag` and empty-plaintext AEAD JWE `hdr..iv..tag`) — across EVERY 3- and
/// 5-segment sliding window of each dotted run in ONE strict `O(N)` forward pass over `s`.
fn contains_embedded_jwt(s: &str) -> bool {
    let bytes = s.as_bytes();
    let is_jws_window = |h: (usize, usize), p: (usize, usize), sig: (usize, usize)| -> bool {
        if p.0 >= p.1 || h.1 < h.0 + 4 {
            return false;
        }
        if sig.0 < sig.1 {
            segment_carries_jose_header(&bytes[h.0..h.1])
        } else {
            // [R10-HTTP-M7] RFC 7519 §6 unsecured JWT (`hdr.payload.` with empty 3rd segment):
            // require valid Base64URL payload + structurally verified (or budget-overflow) JOSE
            // header so truncated non-JSON strings like `eyJ1.p.` never false-positive.
            is_structural_unsecured_jwt_segments(&bytes[h.0..h.1], &bytes[p.0..p.1])
        }
    };
    let is_jwe_window = |h: (usize, usize),
                         enc_key: (usize, usize),
                         iv: (usize, usize),
                         ct: (usize, usize),
                         tag: (usize, usize)|
     -> bool {
        // When both `enc_key` and `iv` are non-empty, `is_jws_window(h, enc_key, iv)` already
        // evaluated `h` two segments earlier; checking only the empty-`enc_key` (direct JWE,
        // RFC 7516 §5.1) and empty-`iv` shapes guarantees each segment's JOSE header is checked
        // at most once across the entire string while catching every compact JWE form.
        let valid_jwe_shape = tag.0 < tag.1
            && ((enc_key.0 == enc_key.1 && iv.0 < iv.1)
                || (enc_key.0 < enc_key.1 && iv.0 == iv.1 && ct.0 < ct.1));
        valid_jwe_shape && h.1 >= h.0 + 4 && segment_carries_jose_header(&bytes[h.0..h.1])
    };
    let check_windows = |prev4: Option<(usize, usize)>,
                         prev3: Option<(usize, usize)>,
                         prev2: Option<(usize, usize)>,
                         prev1: Option<(usize, usize)>,
                         curr: (usize, usize)|
     -> bool {
        if let (Some(h), Some(p)) = (prev2, prev1)
            && is_jws_window(h, p, curr)
        {
            return true;
        }
        if let (Some(h), Some(enc_key), Some(iv), Some(ct)) = (prev4, prev3, prev2, prev1)
            && is_jwe_window(h, enc_key, iv, ct, curr)
        {
            return true;
        }
        false
    };

    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && !is_jwt_token_byte(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let mut seg_start = i;
        let mut prev4: Option<(usize, usize)> = None;
        let mut prev3: Option<(usize, usize)> = None;
        let mut prev2: Option<(usize, usize)> = None;
        let mut prev1: Option<(usize, usize)> = None;
        while i < bytes.len() && is_jwt_token_byte(bytes[i]) {
            if bytes[i] == b'.' {
                let curr = (seg_start, i);
                if check_windows(prev4, prev3, prev2, prev1, curr) {
                    return true;
                }
                prev4 = prev3;
                prev3 = prev2;
                prev2 = prev1;
                prev1 = Some(curr);
                seg_start = i + 1;
            }
            i += 1;
        }
        let curr = (seg_start, i);
        if check_windows(prev4, prev3, prev2, prev1, curr) {
            return true;
        }
    }
    false
}

/// Detects AWS STS temporary access key IDs (`ASIA` followed by >= 8 uppercase ASCII alphanumerics)
/// without false-positiving on benign region names such as `?region=ASIA` or `?tz=ASIA/Tokyo`.
fn has_aws_temp_key_prefix(s: &str) -> bool {
    let pfx = concat!("AS", "IA");
    let bytes = s.as_bytes();
    let mut off = 0usize;
    while let Some(rel) = s[off..].find(pfx) {
        let start = off + rel;
        let tail_start = start + pfx.len();
        if tail_start + 8 <= bytes.len()
            && bytes[tail_start..tail_start + 8]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return true;
        }
        off = tail_start;
    }
    false
}

fn contains_embedded_query_secret(s: &str) -> bool {
    EMBEDDED_QUERY_SECRET_PREFIXES
        .iter()
        .any(|pfx| s.contains(pfx))
        || has_aws_temp_key_prefix(s)
        || !crate::sandbox::detect_embedded_secrets(s).is_empty()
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
        if SENSITIVE_QUERY_EXACT_KEYS.contains(&key.as_str())
            || SENSITIVE_QUERY_KEY_SUBSTRINGS
                .iter()
                .any(|sub| key.contains(sub))
            || contains_embedded_query_secret(&decoded_key_orig)
        {
            bail!(
                "sensitive query parameter in request target is rejected to prevent credential leaks; pass credentials via HTTP headers (e.g. Authorization or x-api-key) instead"
            );
        }
        if let Some(rv) = raw_val {
            let decoded_val_bytes = percent_decode_strict(rv)?;
            let decoded_val = String::from_utf8_lossy(&decoded_val_bytes);
            if contains_embedded_query_secret(&decoded_val) {
                bail!(
                    "sensitive query parameter value carries a credential/token and is rejected to prevent credential leaks; pass credentials via HTTP headers (e.g. Authorization or x-api-key) instead"
                );
            }
        }
    }
    Ok(())
}

/// Typed credential parameter extracted from an HTTP request target query string or redirect
/// `Location` URL query/fragment, preserving BOTH the exact normalized parameter kind and
/// lossless percent-decoded raw octets (`[R14-HTTP-H2 / R14-HTTP-M6]`).
///
/// Implements redacted [`fmt::Debug`] (never prints `bytes`).
#[derive(Clone, PartialEq, Eq)]
pub struct ExtractedQueryCredential {
    pub param_kind: &'static str,
    pub bytes: Zeroizing<Vec<u8>>,
    pub raw_utf8_invalid: bool,
}

impl fmt::Debug for ExtractedQueryCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtractedQueryCredential")
            .field("param_kind", &self.param_kind)
            .field("bytes", &format_args!("<REDACTED {} B>", self.bytes.len()))
            .field("raw_utf8_invalid", &self.raw_utf8_invalid)
            .finish()
    }
}

fn form_urlencoded_decode_lenient(hay: &[u8]) -> Zeroizing<Vec<u8>> {
    let mut out = Zeroizing::new(Vec::with_capacity(hay.len()));
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if hay[i] == b'%'
            && i + 2 < hay.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(hay[i + 1]), hex_nibble(hay[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    out
}

fn classify_oauth_query_param_kind(raw_key: &[u8]) -> Option<&'static str> {
    let decoded_key_buf = form_urlencoded_decode_lenient(raw_key);
    let key_norm = String::from_utf8_lossy(&decoded_key_buf)
        .to_ascii_lowercase()
        .replace('-', "_");
    match key_norm.as_str() {
        "access_token" => Some("oauth-access-token"),
        "id_token" => Some("oauth-id-token"),
        "refresh_token" => Some("oauth-refresh-token"),
        "api_key" | "key" => Some("oauth-api-key"),
        "client_secret" => Some("oauth-client-secret"),
        "code" => Some("oauth-code"),
        "code_verifier" => Some("oauth-code-verifier"),
        "token" => Some("oauth-generic-token"),
        _ => None,
    }
}

fn push_unique_query_credential(
    param_kind: &'static str,
    bytes: Zeroizing<Vec<u8>>,
    out: &mut Vec<ExtractedQueryCredential>,
) {
    if bytes.is_empty() {
        return;
    }
    if out.iter().any(|existing| {
        existing.param_kind == param_kind && existing.bytes.as_slice() == bytes.as_slice()
    }) {
        return;
    }
    let raw_utf8_invalid = std::str::from_utf8(&bytes).is_err();
    out.push(ExtractedQueryCredential {
        param_kind,
        bytes,
        raw_utf8_invalid,
    });
}

fn push_decoded_query_credential(
    param_kind: &'static str,
    raw_val: &[u8],
    out: &mut Vec<ExtractedQueryCredential>,
) {
    if raw_val.is_empty() {
        return;
    }
    // [R15-HTTP-M4] Capture the standard WHATWG `application/x-www-form-urlencoded` interpretation
    // byte-for-byte (`+` decoded as ASCII space `0x20`, `%XX` decoded losslessly so `%2B` yields
    // literal `+`).
    let form_bytes = form_urlencoded_decode_lenient(raw_val);
    push_unique_query_credential(param_kind, form_bytes, out);
    // Defensively capture the literal-`+` RFC 3986 percent-decoded interpretation additionally
    // whenever `raw_val` contains a literal `+` so neither form-decoding nor non-form consumers
    // can diverge from credential history.
    if raw_val.contains(&b'+') {
        let literal_plus_bytes = match percent_decode_lenient(raw_val) {
            Some(buf) => buf,
            None => Zeroizing::new(raw_val.to_vec()),
        };
        push_unique_query_credential(param_kind, literal_plus_bytes, out);
    }
}

fn extract_typed_oauth_credential_pair(
    pair: &[u8],
    allow_nested_query: bool,
    out: &mut Vec<ExtractedQueryCredential>,
) {
    if pair.is_empty() {
        return;
    }
    let Some(eq_pos) = pair.iter().position(|&b| b == b'=') else {
        return;
    };
    let raw_key = &pair[..eq_pos];
    let raw_val = &pair[eq_pos + 1..];
    if raw_val.is_empty() {
        return;
    }
    if let Some(param_kind) = classify_oauth_query_param_kind(raw_key) {
        push_decoded_query_credential(param_kind, raw_val, out);
    } else if allow_nested_query {
        // Support SPA hash-router redirects such as `#/callback?code=...&access_token=...`
        // and `#next=/callback?code=...`.
        if let Some(qpos) = raw_key.iter().rposition(|&b| b == b'?') {
            if let Some(param_kind) = classify_oauth_query_param_kind(&raw_key[qpos + 1..]) {
                push_decoded_query_credential(param_kind, raw_val, out);
            }
        } else if let Some(qpos) = raw_val.iter().position(|&b| b == b'?') {
            extract_typed_oauth_credentials_from_param_bytes(&raw_val[qpos + 1..], false, out);
        }
    }
}

fn extract_typed_oauth_credentials_from_param_bytes(
    params: &[u8],
    allow_nested_query: bool,
    out: &mut Vec<ExtractedQueryCredential>,
) {
    // [R15-HTTP-M4] Split strictly on `&` per WHATWG `application/x-www-form-urlencoded` so raw
    // `;` characters are preserved as value data; if a `&`-delimited pair also contains `;`,
    // additionally capture the legacy `;`-separated interpretation without losing the standard
    // form value.
    for pair in params.split(|&b| b == b'&') {
        if pair.is_empty() {
            continue;
        }
        extract_typed_oauth_credential_pair(pair, allow_nested_query, out);
        if pair.contains(&b';') {
            for legacy_pair in pair.split(|&b| b == b';') {
                extract_typed_oauth_credential_pair(legacy_pair, allow_nested_query, out);
            }
        }
    }
}

/// Extracts all recognized OAuth / API credential query parameters from an HTTP request target
/// (e.g. `/oauth2/v1/tokeninfo?access_token=...`), preserving BOTH the exact normalized
/// parameter kind (`"oauth-access-token"`, `"oauth-id-token"`, `"oauth-refresh-token"`,
/// `"oauth-api-key"`, `"oauth-client-secret"`, `"oauth-code"`, `"oauth-code-verifier"`,
/// `"oauth-generic-token"`) AND lossless percent-decoded raw octets in [`Zeroizing<Vec<u8>>`]
/// (`[R13-HTTP-M3 / R14-HTTP-M6]`).
pub fn extract_typed_oauth_query_credentials_from_target(
    target: &str,
) -> Vec<ExtractedQueryCredential> {
    let without_frag = target.split_once('#').map_or(target, |(t, _)| t);
    let Some((_, query)) = without_frag.split_once('?') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    extract_typed_oauth_credentials_from_param_bytes(query.as_bytes(), false, &mut out);
    out
}

/// Extracts all recognized OAuth / API credential parameters from a raw `Location` redirect
/// header value across BOTH its URL query string (`?...`) AND its fragment (`#...`, including
/// hash-router queries like `#/callback?code=...`), preserving exact lossless percent-decoded
/// raw octets (`[R14-HTTP-H2 / R14-HTTP-M6]`).
pub fn extract_typed_oauth_credentials_from_location_bytes(
    location_raw: &[u8],
) -> Vec<ExtractedQueryCredential> {
    let (before_frag, frag_opt) = match location_raw.iter().position(|&b| b == b'#') {
        Some(pos) => (&location_raw[..pos], Some(&location_raw[pos + 1..])),
        None => (location_raw, None),
    };
    let mut out = Vec::new();
    if let Some(qpos) = before_frag.iter().position(|&b| b == b'?') {
        extract_typed_oauth_credentials_from_param_bytes(&before_frag[qpos + 1..], false, &mut out);
    }
    if let Some(frag) = frag_opt {
        extract_typed_oauth_credentials_from_param_bytes(frag, true, &mut out);
    }
    out
}

/// Compatibility wrapper returning lossy UTF-8 strings for recognized OAuth / API credential
/// query parameters extracted by [`extract_typed_oauth_query_credentials_from_target`].
/// Prefer [`extract_typed_oauth_query_credentials_from_target`] for lossless byte preservation
/// and per-parameter credential typing (`[R13-HTTP-M3 / R14-HTTP-M6]`).
pub fn extract_oauth_query_credential_values_from_target(target: &str) -> Vec<Zeroizing<String>> {
    extract_typed_oauth_query_credentials_from_target(target)
        .into_iter()
        .map(|mut cred| {
            let bytes = std::mem::take(&mut *cred.bytes);
            match String::from_utf8(bytes) {
                Ok(s) => Zeroizing::new(s),
                Err(err) => {
                    let raw_bytes = Zeroizing::new(err.into_bytes());
                    Zeroizing::new(String::from_utf8_lossy(&raw_bytes).into_owned())
                }
            }
        })
        .collect()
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
pub(crate) fn parse_host_port(s: &str) -> Result<(&str, Option<&str>)> {
    if s.is_empty() || s.len() > 255 {
        bail!("invalid host length");
    }
    if let Some(rest) = s.strip_prefix('[') {
        let Some(close) = rest.find(']') else {
            bail!("unclosed IPv6 bracket in host");
        };
        let ipv6 = &rest[..close];
        if ipv6.parse::<Ipv6Addr>().is_err() {
            bail!("invalid IPv6 literal in host");
        }
        let after = &rest[close + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            validate_port_str(p)?;
            Some(p)
        } else {
            bail!("invalid trailing characters after IPv6 host");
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
            bail!("invalid host name");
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
                bail!("invalid Transfer-Encoding token");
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

/// Validates RFC 9112 §7.1.1 chunk extensions strictly:
/// `*( BWS ";" BWS chunk-ext-name [ BWS "=" BWS ( token / quoted-string ) ] )`
/// (ASCII-only `0x09 | 0x20..=0x7E`, no empty names, no unterminated quoted strings).
fn validate_chunk_extensions(ext: &[u8]) -> Result<()> {
    let skip_bws = |s: &[u8], i: &mut usize| {
        while *i < s.len() && (s[*i] == b' ' || s[*i] == b'\t') {
            *i += 1;
        }
    };

    let mut i = 0usize;
    while i < ext.len() {
        if ext[i] != b';' {
            bail!("malformed chunk extension (expected ';')");
        }
        i += 1;
        skip_bws(ext, &mut i);

        // chunk-ext-name = 1*tchar
        let name_start = i;
        while i < ext.len() && is_http_tchar(ext[i]) {
            i += 1;
        }
        if i == name_start {
            bail!("malformed chunk extension (empty or invalid extension name)");
        }
        skip_bws(ext, &mut i);

        if i < ext.len() && ext[i] == b'=' {
            i += 1;
            skip_bws(ext, &mut i);
            if i >= ext.len() {
                bail!("malformed chunk extension (missing value after '=')");
            }
            if ext[i] == b'"' {
                // quoted-string = DQUOTE *( qdtext / quoted-pair ) DQUOTE
                i += 1;
                let mut closed = false;
                while i < ext.len() {
                    let b = ext[i];
                    if b == b'\\' {
                        i += 1;
                        if i >= ext.len() {
                            bail!("unterminated escape in chunk extension quoted-string");
                        }
                        let esc = ext[i];
                        if !(esc == 0x09 || (0x20..=0x7e).contains(&esc)) {
                            bail!("invalid escaped byte in chunk extension quoted-string");
                        }
                        i += 1;
                    } else if b == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    } else if b == 0x09 || (0x20..=0x7e).contains(&b) {
                        i += 1;
                    } else {
                        bail!("invalid byte in chunk extension quoted-string");
                    }
                }
                if !closed {
                    bail!("unterminated quoted-string in chunk extension");
                }
            } else {
                // token = 1*tchar
                let val_start = i;
                while i < ext.len() && is_http_tchar(ext[i]) {
                    i += 1;
                }
                if i == val_start {
                    bail!("malformed chunk extension (invalid token value)");
                }
            }
            skip_bws(ext, &mut i);
        }

        if i < ext.len() && ext[i] != b';' {
            bail!("malformed chunk extension (unexpected trailing byte)");
        }
    }
    Ok(())
}

/// Strictly validates a chunk size line (before `\r\n`):
/// - Rejects bare CR/LF
/// - Rejects leading whitespace, `+`, `-`, `0x`
/// - Allows ONLY `1*HEXDIG` (max 16 digits) + optional trailing SP/HTAB immediately before `;`
/// - Validates chunk-extension syntax strictly per RFC 9112 §7.1.1.
fn parse_chunk_size_line(line: &[u8]) -> Result<usize> {
    if line.iter().any(|&b| b == b'\r' || b == b'\n') {
        bail!("chunk size line contains bare CR/LF");
    }
    let (size_bytes, ext_opt) = match line.iter().position(|&b| b == b';') {
        Some(semi) => (&line[..semi], Some(&line[semi..])),
        None => (line, None),
    };
    if let Some(ext) = ext_opt {
        validate_chunk_extensions(ext)?;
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
        bail!("invalid hex chunk size");
    }
    if hex_bytes.len() > 16 {
        bail!("chunk size hex exceeds 16 digits");
    }
    let hex_str = std::str::from_utf8(hex_bytes).expect("ASCII hex digits");
    usize::from_str_radix(hex_str, 16)
        .map_err(|_| anyhow::anyhow!("invalid hex chunk size"))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectHeader {
    Continue100,
    Unsupported,
}

pub(crate) struct ParsedRequestHead<'a> {
    pub(crate) request_line: &'a str,
    pub(crate) method: &'a str,
    pub(crate) target: &'a str,
    pub(crate) headers: Vec<(&'a str, &'a str)>,
    host_count: usize,
    pub(crate) is_chunked: bool,
    pub(crate) content_length: Option<usize>,
    expect: Option<ExpectHeader>,
}

/// Unified strict CRLF-only HTTP/1.1 request header parser shared by [`read_http_request`],
/// [`read_http_request_with_expect`], and [`parse_and_split_http_request`].
///
/// Borrows all validated header slices directly from `raw_head` (creating zero temporary heap
/// `String` copies of secret header values) and emits ONLY fixed diagnostic error strings
/// (never echoing raw request targets, query strings, or request lines).
fn parse_strict_http_request_head(raw_head: &[u8]) -> Result<ParsedRequestHead<'_>> {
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
        .ok_or_else(|| anyhow::anyhow!("missing HTTP method in request line"))?;
    let target = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP target in request line"))?;
    let version = rl_parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing HTTP version in request line"))?;
    if rl_parts.next().is_some() {
        bail!("invalid HTTP request line (extra spaces)");
    }
    validate_request_method(method)?;
    validate_request_target(target)?;
    if version != "HTTP/1.1" {
        bail!("unsupported HTTP request version (only HTTP/1.1 is allowed)");
    }

    let mut headers: Vec<(&str, &str)> = Vec::with_capacity(lines.len().saturating_sub(1));
    let mut host_count = 0usize;
    let mut auth_count = 0usize;
    let mut te_values: Vec<&str> = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut expect: Option<ExpectHeader> = None;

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
            bail!("invalid HTTP header name (must be RFC 9110 tchar, no whitespace)");
        }
        let name = std::str::from_utf8(name_bytes).expect("ASCII tchar");

        let val_bytes = &line[colon + 1..];
        if !val_bytes
            .iter()
            .all(|&b| b == 0x09 || (0x20..=0x7e).contains(&b))
        {
            bail!("HTTP header value contains invalid byte outside HTAB / 0x20..=0x7E");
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
        } else if name.eq_ignore_ascii_case("expect") && !val.is_empty() {
            if val.eq_ignore_ascii_case("100-continue") {
                if expect.is_none() {
                    expect = Some(ExpectHeader::Continue100);
                }
            } else {
                expect = Some(ExpectHeader::Unsupported);
            }
        }

        headers.push((name, val));
    }

    let is_chunked = if te_values.is_empty() {
        false
    } else {
        if content_length.is_some() {
            bail!("HTTP request contains both Transfer-Encoding and Content-Length");
        }
        let tokens = parse_transfer_encoding_tokens(&te_values)?;
        if tokens.len() != 1 || tokens[0] != "chunked" {
            bail!("unsupported request Transfer-Encoding token list");
        }
        true
    };

    Ok(ParsedRequestHead {
        request_line: rl_str,
        method,
        target,
        headers,
        host_count,
        is_chunked,
        content_length,
        expect,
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
    let is_secret_byte = layout.secret_byte_bitmap();
    for (pos, &b) in head.iter().enumerate() {
        if b == 0 && !is_secret_byte[pos] {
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
        bail!("invalid Record 0 HTTP request line (extra spaces)");
    }
    validate_request_method(method)?;
    validate_request_target(target)?;
    check_no_sensitive_query_params(target)?;
    if version != "HTTP/1.1" {
        bail!("invalid Record 0 HTTP version (only HTTP/1.1 is allowed)");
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

        // Validate EVERY non-secret byte across the entire header value region (including any
        // public prefix, gap, or suffix bytes on secret header lines).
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
                | "upgrade"
                | "proxy-connection"
                | "proxy-authorization"
                | "keep-alive"
                | "te"
                | "trailer"
                | "trailers"
        ) {
            bail!("forbidden HTTP header in Record 0: {name:?}");
        }

        if lower == "authorization" {
            auth_count += 1;
            if auth_count > 1 {
                bail!("duplicate Authorization header in Record 0");
            }
        }

        // Advance monotonic span cursor over strictly sorted, non-overlapping secret spans
        // so matching spans per header line is O(1) amortized (O(N) total across Record 0).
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
        let is_secret = is_secret_request_header(&lower);

        if !line_spans.is_empty() {
            if !is_secret {
                bail!("SecretSpan placed inside non-secret header {name:?}");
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
    check_no_sensitive_query_params(parsed.target)?;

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
    // [R10-HTTP-L3] Pre-reserve the already-bounded raw head length before appending credentials
    // so `secret_bytes` never reallocates and drops an unwiped backing buffer during growth.
    let mut secret_bytes = Zeroizing::new(Vec::<u8>::with_capacity(raw_head.len()));
    let mut secret_span_full_values: Vec<Option<Zeroizing<Vec<u8>>>> = Vec::new();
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

    for &(name, val) in &parsed.headers {
        let lower = name.to_ascii_lowercase();

        if matches!(
            lower.as_str(),
            "proxy-connection" | "proxy-authorization" | "keep-alive" | "trailer" | "trailers"
        ) {
            continue;
        }

        if lower == "expect" {
            if val.is_empty() || val.eq_ignore_ascii_case("100-continue") {
                continue;
            }
            bail!("unsupported HTTP Expect header value");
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
                content_encoding = Some(val.to_string());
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
        request_line: parsed.request_line.to_string(),
        method: parsed.method.to_string(),
        target: parsed.target.to_string(),
        host: upstream_host.to_string(),
        record0_layout,
        secret_bytes: std::mem::take(&mut *secret_bytes),
        secret_span_full_values,
        secret_header_names,
        body,
        content_encoding,
        wire_header_bytes_count: header_len,
    })
}

// ============================================================================
// 3. Local HTTP/1.1 request reader (`read_http_request`)
// ============================================================================

/// Structured error returned by [`read_http_request_with_expect`] so callers can cleanly map
/// idle timeouts, `417 Expectation Failed`, transport I/O errors, and malformed HTTP requests
/// without ever echoing raw request bytes into logs.
#[derive(Debug)]
pub enum HttpRequestReadError {
    /// Per-read idle timeout elapsed without receiving progress from the peer.
    IdleTimeout,
    /// Client sent an unsupported non-empty `Expect` header (respond `417 Expectation Failed`).
    ExpectationFailed,
    /// Underlying async transport I/O error.
    Io(io::Error),
    /// Malformed HTTP/1.1 request syntax or framing error (fixed sanitized diagnostic).
    Malformed(anyhow::Error),
}

impl HttpRequestReadError {
    /// Fixed static diagnostic reason code suitable for structured warning logs without risking
    /// raw request-target or query-string leakage.
    pub fn reason_code(&self) -> &'static str {
        match self {
            Self::IdleTimeout => "idle_read_timeout",
            Self::ExpectationFailed => "expectation_failed",
            Self::Io(_) => "transport_io_error",
            Self::Malformed(_) => "malformed_http_request",
        }
    }
}

impl fmt::Display for HttpRequestReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdleTimeout => f.write_str("HTTP request read idle timeout"),
            Self::ExpectationFailed => f.write_str("unsupported HTTP Expect header"),
            Self::Io(err) => write!(f, "HTTP request I/O error: {err}"),
            Self::Malformed(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for HttpRequestReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

async fn read_with_idle_timeout<R: AsyncRead + Unpin>(
    r: &mut R,
    dst: &mut [u8],
    idle_timeout: Option<Duration>,
) -> std::result::Result<usize, HttpRequestReadError> {
    match idle_timeout {
        Some(limit) => match timeout(limit, r.read(dst)).await {
            Ok(Ok(n)) => Ok(n),
            Ok(Err(err)) => Err(HttpRequestReadError::Io(err)),
            Err(_) => Err(HttpRequestReadError::IdleTimeout),
        },
        None => r.read(dst).await.map_err(HttpRequestReadError::Io),
    }
}

/// Reads ONLY an HTTP/1.1 request head (up to `\r\n\r\n`, bounded to `MAX_HEADER_BYTES` with
/// zero over-read into any request body) into caller-owned `raw_head`.
///
/// Leaving partial bytes in `raw_head` on timeout, EOF, I/O error, oversized head, or async
/// cancellation allows callers (such as `AgyLoopbackProxy` and local relay listeners) to detect
/// partial unread heads and fail closed (`[R13-HTTP-H1]`).
///
/// Returns:
/// - `Ok(true)` once the complete `\r\n\r\n`-terminated head has been read into `raw_head`.
/// - `Ok(false)` on clean transport EOF before any byte of the request arrived.
/// - `Err(_)` on idle timeout, transport I/O error, premature EOF mid-head, or oversized head.
pub async fn read_http_head_into_with_timeout<R: AsyncRead + Unpin>(
    r: &mut R,
    raw_head: &mut Zeroizing<Vec<u8>>,
    idle_timeout: Option<Duration>,
) -> std::result::Result<bool, HttpRequestReadError> {
    raw_head.zeroize();
    raw_head.clear();
    // [R11-HTTP-L9] Pre-reserve the full `MAX_HEADER_BYTES` (16 KiB) budget upfront so
    // credential-bearing request headers never reallocate and release an unwiped buffer before
    // `Zeroizing` drops.
    if raw_head.capacity() < MAX_HEADER_BYTES {
        raw_head.reserve(MAX_HEADER_BYTES);
    }
    let mut byte = [0u8; 1];

    loop {
        let n = read_with_idle_timeout(r, &mut byte, idle_timeout).await?;
        if n == 0 {
            if raw_head.is_empty() {
                return Ok(false);
            }
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "EOF before HTTP header terminator"
            )));
        }
        raw_head.push(byte[0]);
        if raw_head.len() >= 4 && &raw_head[raw_head.len() - 4..] == b"\r\n\r\n" {
            return Ok(true);
        }
        // [R12-HTTP-L5] Once the cap is reached without a complete `\r\n\r\n` terminator, a valid
        // head can no longer fit; reject immediately instead of issuing another read that could
        // wait for the idle timeout or consume an extra byte.
        if raw_head.len() >= MAX_HEADER_BYTES {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "HTTP request headers exceed {MAX_HEADER_BYTES} bytes"
            )));
        }
    }
}

async fn read_http_head_with_timeout<R: AsyncRead + Unpin>(
    r: &mut R,
    idle_timeout: Option<Duration>,
) -> std::result::Result<Option<Zeroizing<Vec<u8>>>, HttpRequestReadError> {
    let mut raw_head = Zeroizing::new(Vec::with_capacity(MAX_HEADER_BYTES));
    if read_http_head_into_with_timeout(r, &mut raw_head, idle_timeout).await? {
        Ok(Some(raw_head))
    } else {
        Ok(None)
    }
}

/// Result of reading and strictly validating ONLY an HTTP/1.1 request head without sending
/// `100 Continue` or reading any upload body bytes (R8-Proxy-M5).
pub(crate) struct ReadHttpRequestHead {
    pub raw_head: Zeroizing<Vec<u8>>,
    pub is_chunked: bool,
    pub content_length: Option<usize>,
}

/// Keep method, target and header values borrowed from the caller's zeroizing buffer.
pub(crate) fn parse_request_head_for_read(
    raw_head: &[u8],
) -> std::result::Result<ParsedRequestHead<'_>, HttpRequestReadError> {
    let parsed =
        parse_strict_http_request_head(raw_head).map_err(HttpRequestReadError::Malformed)?;
    if parsed.expect == Some(ExpectHeader::Unsupported) {
        return Err(HttpRequestReadError::ExpectationFailed);
    }
    Ok(parsed)
}

/// Strictly validates an already-read raw HTTP/1.1 request head (`<= 16 KiB`) without
/// acknowledging `Expect: 100-continue` or reading any request body bytes (`[R13-HTTP-H1]`).
pub(crate) fn parse_http_request_head_only(
    raw_head: Zeroizing<Vec<u8>>,
) -> std::result::Result<ReadHttpRequestHead, HttpRequestReadError> {
    let parsed = parse_request_head_for_read(&raw_head)?;
    Ok(ReadHttpRequestHead {
        is_chunked: parsed.is_chunked,
        content_length: parsed.content_length,
        raw_head,
    })
}

/// Formats one or more validated chunked request trailer header lines (`name: value` or
/// `name: value\r\n...`) as a canonical HTTP/1.1 request-head-shaped block
/// (`POST / HTTP/1.1\r\n<trailers>\r\n`, ending in `\r\n\r\n`) inside a zeroizing buffer suitable
/// for passing directly to request-head credential recorders (`[R14-HTTP-H1]`).
pub fn format_request_trailer_head(raw_trailer_lines: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    if raw_trailer_lines.is_empty() {
        return None;
    }
    const PREFIX: &[u8] = b"POST / HTTP/1.1\r\n";
    let needs_crlf = !raw_trailer_lines.ends_with(b"\r\n");
    let extra = if needs_crlf { 4 } else { 2 };
    let mut head = Zeroizing::new(Vec::with_capacity(
        PREFIX.len() + raw_trailer_lines.len() + extra,
    ));
    head.extend_from_slice(PREFIX);
    head.extend_from_slice(raw_trailer_lines);
    if needs_crlf {
        head.extend_from_slice(b"\r\n");
    }
    head.extend_from_slice(b"\r\n");
    Some(head)
}

/// Validates an already-read raw HTTP/1.1 request head, handles `Expect: 100-continue` (or rejects
/// unsupported `Expect` values with `HttpRequestReadError::ExpectationFailed`), reads the exact
/// chunked or `Content-Length` body from `stream`, and invokes `on_trailer` for every chunked
/// request trailer line IMMEDIATELY as it is parsed (`[R14-HTTP-H1]`).
///
/// - Each validated trailer line is passed to `on_trailer` as a canonical HTTP/1.1 request-head
///   block (`POST / HTTP/1.1\r\n<trailer_line>\r\n\r\n`) backed by a zeroizing buffer.
/// - If `on_trailer` returns `Err(_)`, reading aborts immediately.
/// - If reading or validating the chunked trailer section fails (truncation, timeout, I/O error,
///   malformed trailer syntax, or trailer line/byte/wire cap overflow) before the terminating
///   empty `\r\n`, `on_trailer` is notified with an empty slice (`&[]`) before returning the
///   error so fail-closed credential recorders latch incomplete capture immediately.
pub async fn read_http_request_body_after_head_with_trailer_hook<S, F>(
    stream: &mut S,
    mut raw_head: Zeroizing<Vec<u8>>,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
    on_trailer: F,
) -> std::result::Result<(Vec<u8>, Vec<u8>), HttpRequestReadError>
where
    S: AsyncRead + AsyncWrite + Unpin,
    F: FnMut(&[u8]) -> Result<()>,
{
    let parsed = parse_request_head_for_read(&raw_head)?;
    let body = read_parsed_request_body_with_trailer_hook(
        stream,
        &parsed,
        idle_read_timeout,
        interim_write_timeout,
        on_trailer,
    )
    .await?;
    Ok((std::mem::take(&mut *raw_head), body))
}

/// Read only the body of a validated head. Credential recording and head parsing must
/// finish before acknowledging Expect or polling the upload stream.
pub(crate) async fn read_parsed_request_body_with_trailer_hook<S, F>(
    stream: &mut S,
    parsed: &ParsedRequestHead<'_>,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
    on_trailer: F,
) -> std::result::Result<Vec<u8>, HttpRequestReadError>
where
    S: AsyncRead + AsyncWrite + Unpin,
    F: FnMut(&[u8]) -> Result<()>,
{
    if parsed.expect == Some(ExpectHeader::Continue100) {
        let write_fut = async {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
            stream.flush().await
        };
        match interim_write_timeout {
            Some(limit) => match timeout(limit, write_fut).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => return Err(HttpRequestReadError::Io(err)),
                Err(_) => return Err(HttpRequestReadError::IdleTimeout),
            },
            None => write_fut.await.map_err(HttpRequestReadError::Io)?,
        }
    }

    if parsed.is_chunked {
        return read_chunked_body_exact_with_timeout_and_trailer_hook(
            stream,
            idle_read_timeout,
            on_trailer,
        )
        .await;
    }

    let cl = parsed.content_length.unwrap_or(0);
    let mut body = Vec::new();
    if cl > 0 {
        let mut scratch = Zeroizing::new(vec![0u8; cl.min(READ_CHUNK_BYTES)]);
        read_exact_incremental_with_timeout(stream, &mut body, cl, idle_read_timeout, &mut scratch)
            .await?;
    }
    Ok(body)
}

/// Validates an already-read raw HTTP/1.1 request head, handles `Expect: 100-continue` (or rejects
/// unsupported `Expect` values with `HttpRequestReadError::ExpectationFailed`), and reads the
/// exact chunked or `Content-Length` body from `stream` (`[R13-HTTP-H1]`).
pub async fn read_http_request_body_after_head<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    raw_head: Zeroizing<Vec<u8>>,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
) -> std::result::Result<(Vec<u8>, Vec<u8>), HttpRequestReadError> {
    read_http_request_body_after_head_with_trailer_hook(
        stream,
        raw_head,
        idle_read_timeout,
        interim_write_timeout,
        |_| Ok(()),
    )
    .await
}

/// Reads one complete HTTP/1.1 request `(raw_head, body)` from a bidirectional local stream,
/// invoking `on_head(&raw_head)` IMMEDIATELY upon receiving the `\r\n\r\n` head terminator —
/// BEFORE `Expect` validation, `100 Continue`, or reading any request body bytes — and invoking
/// `on_trailer` for every chunked request trailer line as it is parsed (`[R13-HTTP-H1 / R14-HTTP-H1]`).
pub async fn read_http_request_with_expect_and_hooks<S, FH, FT>(
    stream: &mut S,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
    on_head: FH,
    on_trailer: FT,
) -> std::result::Result<Option<(Vec<u8>, Vec<u8>)>, HttpRequestReadError>
where
    S: AsyncRead + AsyncWrite + Unpin,
    FH: FnOnce(&[u8]) -> Result<()>,
    FT: FnMut(&[u8]) -> Result<()>,
{
    let Some(raw_head) = read_http_head_with_timeout(stream, idle_read_timeout).await? else {
        return Ok(None);
    };
    on_head(&raw_head).map_err(HttpRequestReadError::Malformed)?;
    read_http_request_body_after_head_with_trailer_hook(
        stream,
        raw_head,
        idle_read_timeout,
        interim_write_timeout,
        on_trailer,
    )
    .await
    .map(Some)
}

/// Reads one complete HTTP/1.1 request `(raw_head, body)` from a bidirectional local stream,
/// invoking `on_head(&raw_head)` IMMEDIATELY upon receiving the `\r\n\r\n` head terminator —
/// BEFORE `Expect` validation, `100 Continue`, or reading any request body bytes (`[R13-HTTP-H1]`).
pub async fn read_http_request_with_expect_and_head_hook<S, F>(
    stream: &mut S,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
    on_head: F,
) -> std::result::Result<Option<(Vec<u8>, Vec<u8>)>, HttpRequestReadError>
where
    S: AsyncRead + AsyncWrite + Unpin,
    F: FnOnce(&[u8]) -> Result<()>,
{
    read_http_request_with_expect_and_hooks(
        stream,
        idle_read_timeout,
        interim_write_timeout,
        on_head,
        |_| Ok(()),
    )
    .await
}

/// Reads one complete HTTP/1.1 request `(raw_head, body)` from a bidirectional local stream,
/// handling `Expect: 100-continue` immediately after validating headers (before reading the body)
/// and enforcing `idle_read_timeout` per individual read operation so active large uploads never
/// time out while stalled clients close promptly.
///
/// - If `Expect` is `100-continue` (case-insensitive), writes `HTTP/1.1 100 Continue\r\n\r\n`
///   and flushes before reading the body.
/// - If `Expect` has any other non-empty value, returns `Err(HttpRequestReadError::ExpectationFailed)`
///   before reading any body bytes so the caller can reply `HTTP/1.1 417 Expectation Failed`.
pub async fn read_http_request_with_expect<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    idle_read_timeout: Option<Duration>,
    interim_write_timeout: Option<Duration>,
) -> std::result::Result<Option<(Vec<u8>, Vec<u8>)>, HttpRequestReadError> {
    let Some(raw_head) = read_http_head_with_timeout(stream, idle_read_timeout).await? else {
        return Ok(None);
    };
    read_http_request_body_after_head(stream, raw_head, idle_read_timeout, interim_write_timeout)
        .await
        .map(Some)
}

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
    let map_err = |err: HttpRequestReadError| -> anyhow::Error {
        match err {
            HttpRequestReadError::Io(io_err) => anyhow::Error::new(io_err),
            HttpRequestReadError::Malformed(e) => e,
            HttpRequestReadError::ExpectationFailed => {
                anyhow::anyhow!("unsupported HTTP Expect header value")
            }
            HttpRequestReadError::IdleTimeout => anyhow::anyhow!("HTTP request read idle timeout"),
        }
    };

    let Some(raw_head) = read_http_head_with_timeout(r, None)
        .await
        .map_err(map_err)?
    else {
        return Ok(None);
    };
    let ReadHttpRequestHead {
        mut raw_head,
        is_chunked,
        content_length,
    } = parse_http_request_head_only(raw_head).map_err(map_err)?;

    if is_chunked {
        let body = read_chunked_body_exact_with_timeout(r, None)
            .await
            .map_err(map_err)?;
        return Ok(Some((std::mem::take(&mut *raw_head), body)));
    }

    let cl = content_length.unwrap_or(0);
    if cl > MAX_BODY_BYTES {
        bail!("HTTP request body ({cl} B) exceeds limit ({MAX_BODY_BYTES} B)");
    }
    let mut body = Vec::new();
    if cl > 0 {
        let mut scratch = Zeroizing::new(vec![0u8; cl.min(READ_CHUNK_BYTES)]);
        read_exact_incremental_with_timeout(r, &mut body, cl, None, &mut scratch)
            .await
            .map_err(map_err)
            .with_context(|| format!("EOF reading {cl}-byte HTTP request body"))?;
    }
    Ok(Some((std::mem::take(&mut *raw_head), body)))
}

async fn read_exact_incremental_with_timeout<R: AsyncRead + Unpin>(
    r: &mut R,
    out: &mut Vec<u8>,
    len: usize,
    idle_timeout: Option<Duration>,
    scratch: &mut [u8],
) -> std::result::Result<(), HttpRequestReadError> {
    debug_assert!(!scratch.is_empty());
    let mut remaining = len;
    while remaining > 0 {
        let want = remaining.min(scratch.len());
        let n = read_with_idle_timeout(r, &mut scratch[..want], idle_timeout).await?;
        if n == 0 {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "unexpected EOF reading HTTP body ({remaining} of {len} bytes remaining)"
            )));
        }
        out.extend_from_slice(&scratch[..n]);
        remaining -= n;
    }
    Ok(())
}

async fn read_crlf_line_into_with_timeout<R: AsyncRead + Unpin>(
    r: &mut R,
    line: &mut Zeroizing<Vec<u8>>,
    max_len: usize,
    idle_timeout: Option<Duration>,
) -> std::result::Result<(), HttpRequestReadError> {
    line.zeroize();
    let mut byte = [0u8; 1];
    loop {
        let n = read_with_idle_timeout(r, &mut byte, idle_timeout).await?;
        if n == 0 {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "unexpected EOF inside chunked HTTP request body"
            )));
        }
        let b = byte[0];
        if line.last() == Some(&b'\r') {
            if b == b'\n' {
                line.pop();
                return Ok(());
            }
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "bare CR inside chunked framing line"
            )));
        }
        if b == b'\n' {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "bare LF inside chunked framing line"
            )));
        }
        if b != b'\r' && line.len() >= max_len {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "chunked framing line exceeds {max_len} bytes"
            )));
        }
        line.push(b);
    }
}

async fn read_chunked_body_exact_with_timeout<R: AsyncRead + Unpin>(
    r: &mut R,
    idle_timeout: Option<Duration>,
) -> std::result::Result<Vec<u8>, HttpRequestReadError> {
    read_chunked_body_exact_with_timeout_and_trailer_hook(r, idle_timeout, |_| Ok(())).await
}

async fn read_chunked_body_exact_with_timeout_and_trailer_hook<R, F>(
    r: &mut R,
    idle_timeout: Option<Duration>,
    mut on_trailer: F,
) -> std::result::Result<Vec<u8>, HttpRequestReadError>
where
    R: AsyncRead + Unpin,
    F: FnMut(&[u8]) -> Result<()>,
{
    let mut out = Vec::new();
    let mut wire_bytes = 0usize;
    let mut chunk_count = 0usize;
    let mut size_line = Zeroizing::new(Vec::with_capacity(64));
    // [R10-HTTP-M10] Allocate a single 64-KiB scratch buffer once per chunked request (lazily on
    // the first non-empty chunk) instead of re-zeroing 64 KiB on every data chunk.
    let mut scratch: Option<Zeroizing<Vec<u8>>> = None;
    loop {
        let remaining_wire = MAX_CHUNKED_WIRE_BYTES.saturating_sub(wire_bytes);
        if remaining_wire < 2 {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "chunked request wire bytes ({wire_bytes} B) exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
            )));
        }
        let max_line_by_wire = remaining_wire - 2;
        let max_line_len = 8192usize.min(max_line_by_wire);
        read_crlf_line_into_with_timeout(r, &mut size_line, max_line_len, idle_timeout)
            .await
            .map_err(|e| match e {
                HttpRequestReadError::Malformed(inner)
                    if max_line_by_wire < 8192
                        && format!("{inner:#}").contains("chunked framing line exceeds") =>
                {
                    HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked request wire bytes exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
                    ))
                }
                HttpRequestReadError::Malformed(inner) => HttpRequestReadError::Malformed(inner),
                other => other,
            })?;
        let line_wire = size_line.len().checked_add(2).ok_or_else(|| {
            HttpRequestReadError::Malformed(anyhow::anyhow!("chunked wire length overflow"))
        })?;
        wire_bytes = wire_bytes.checked_add(line_wire).ok_or_else(|| {
            HttpRequestReadError::Malformed(anyhow::anyhow!("chunked wire length overflow"))
        })?;
        if wire_bytes > MAX_CHUNKED_WIRE_BYTES {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "chunked request wire bytes ({wire_bytes} B) exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
            )));
        }
        let chunk_size =
            parse_chunk_size_line(&size_line).map_err(HttpRequestReadError::Malformed)?;

        if chunk_size == 0 {
            // [R14-HTTP-H1 / R15-HTTP-L7] Consume bounded optional trailer header lines until
            // empty `\r\n`, recording every validated trailer line immediately via `on_trailer`
            // (inside a pre-reserved zeroizing buffer sized to the exact bounded trailer line
            // maximum plus 1 byte for the pending `\r` so `push` can never reallocate and release
            // an unwiped credential-bearing buffer) and notifying incomplete capture
            // (`on_trailer(&[])`) on any trailer read/truncation/validation/cap failure.
            let mut trailer_lines = 0usize;
            let mut trailer_bytes = 0usize;
            let trailer_cap = MAX_TRAILER_BYTES
                .min(
                    MAX_CHUNKED_WIRE_BYTES
                        .saturating_sub(wire_bytes)
                        .saturating_sub(2),
                )
                .saturating_add(1);
            let mut trailer = Zeroizing::new(Vec::with_capacity(trailer_cap));
            loop {
                let remaining_wire = MAX_CHUNKED_WIRE_BYTES.saturating_sub(wire_bytes);
                if remaining_wire < 2 {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked request wire bytes ({wire_bytes} B) exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
                    )));
                }
                let max_trailer_by_wire = remaining_wire - 2;
                let max_trailer_by_cap = MAX_TRAILER_BYTES.saturating_sub(trailer_bytes);
                let remaining_bytes = max_trailer_by_cap.min(max_trailer_by_wire);
                if let Err(err) =
                    read_crlf_line_into_with_timeout(r, &mut trailer, remaining_bytes, idle_timeout)
                        .await
                {
                    let _ = on_trailer(&[]);
                    return Err(match err {
                        HttpRequestReadError::Malformed(inner)
                            if max_trailer_by_wire < max_trailer_by_cap
                                && format!("{inner:#}")
                                    .contains("chunked framing line exceeds") =>
                        {
                            HttpRequestReadError::Malformed(anyhow::anyhow!(
                                "chunked request wire bytes exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
                            ))
                        }
                        HttpRequestReadError::Malformed(inner) => {
                            HttpRequestReadError::Malformed(inner)
                        }
                        other => other,
                    });
                }
                let Some(trailer_wire) = trailer.len().checked_add(2) else {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked wire length overflow"
                    )));
                };
                let Some(next_wire_bytes) = wire_bytes.checked_add(trailer_wire) else {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked wire length overflow"
                    )));
                };
                wire_bytes = next_wire_bytes;
                if wire_bytes > MAX_CHUNKED_WIRE_BYTES {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked request wire bytes ({wire_bytes} B) exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
                    )));
                }
                if trailer.is_empty() {
                    return Ok(out);
                }
                if let Err(err) = validate_trailer_line(&trailer) {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(err));
                }
                trailer_lines += 1;
                if trailer_lines > MAX_TRAILER_LINES {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked request trailers exceed {MAX_TRAILER_LINES} lines"
                    )));
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer_wire);
                if trailer_bytes > MAX_TRAILER_BYTES {
                    let _ = on_trailer(&[]);
                    return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                        "chunked request trailers exceed {MAX_TRAILER_BYTES} bytes"
                    )));
                }
                if let Some(trailer_head) = format_request_trailer_head(&trailer) {
                    on_trailer(&trailer_head).map_err(HttpRequestReadError::Malformed)?;
                }
            }
        }

        chunk_count += 1;
        if chunk_count > MAX_HTTP_CHUNKS {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "chunked request exceeds maximum chunk count ({MAX_HTTP_CHUNKS})"
            )));
        }

        let new_len = out.len().checked_add(chunk_size).ok_or_else(|| {
            HttpRequestReadError::Malformed(anyhow::anyhow!("chunked body length overflow"))
        })?;
        if new_len > MAX_BODY_BYTES {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "chunked request body exceeds limit ({MAX_BODY_BYTES} B)"
            )));
        }

        let chunk_wire = chunk_size.checked_add(2).ok_or_else(|| {
            HttpRequestReadError::Malformed(anyhow::anyhow!("chunked wire length overflow"))
        })?;
        wire_bytes = wire_bytes.checked_add(chunk_wire).ok_or_else(|| {
            HttpRequestReadError::Malformed(anyhow::anyhow!("chunked wire length overflow"))
        })?;
        if wire_bytes > MAX_CHUNKED_WIRE_BYTES {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "chunked request wire bytes ({wire_bytes} B) exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
            )));
        }

        let buf = scratch.get_or_insert_with(|| Zeroizing::new(vec![0u8; READ_CHUNK_BYTES]));
        read_exact_incremental_with_timeout(r, &mut out, chunk_size, idle_timeout, buf).await?;

        let mut crlf = [0u8; 2];
        let mut got = 0usize;
        while got < 2 {
            let n = read_with_idle_timeout(r, &mut crlf[got..], idle_timeout).await?;
            if n == 0 {
                return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                    "EOF reading CRLF after chunk data"
                )));
            }
            got += n;
        }
        if &crlf != b"\r\n" {
            return Err(HttpRequestReadError::Malformed(anyhow::anyhow!(
                "missing CRLF after chunk data"
            )));
        }
    }
}

#[cfg(test)]
async fn read_chunked_body_exact<R: AsyncRead + Unpin>(r: &mut R) -> Result<Vec<u8>> {
    read_chunked_body_exact_with_timeout(r, None)
        .await
        .map_err(|err| match err {
            HttpRequestReadError::Io(io_err) => anyhow::Error::new(io_err),
            HttpRequestReadError::Malformed(e) => e,
            HttpRequestReadError::ExpectationFailed => {
                anyhow::anyhow!("unsupported HTTP Expect header value")
            }
            HttpRequestReadError::IdleTimeout => anyhow::anyhow!("HTTP request read idle timeout"),
        })
}

// ============================================================================
// 4. Bounded Zstd Codec & Multi-turn Delta Codec (`encode_body_delta` / `decode_body_delta`)
// ============================================================================

/// Decompresses a zstd payload while enforcing strict caps on both decoder window memory
/// (`2^25 = 32 MiB`) and decompressed output size (`max_bytes`), preventing decompression bombs.
pub fn zstd_decode_bounded(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    // The bounded input slice already implements BufRead. A second reader
    // would allocate and copy compressed bytes before every decode.
    let mut decoder = zstd::stream::read::Decoder::with_buffer(input)
        .context("initialize zstd stream decoder")?;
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
    const MIN_SAVINGS: usize = 32;
    // Bincode's fixed-width length prefix costs the same for every raw
    // body. Copy the input only when neither compressed representation wins.
    let mut best_size =
        payload_wire_size(&BodyPayload::Raw(Vec::new())).saturating_add(new_body.len() as u64);
    let mut best = None;
    let mut skip_zstd_full = false;

    if let Some(prev) = prev_body {
        let max_prefix = prev.len().min(new_body.len());
        let prefix_len = longest_common_prefix(&prev[..max_prefix], &new_body[..max_prefix]);

        let max_suffix = (prev.len() - prefix_len).min(new_body.len() - prefix_len);
        let suffix_len = longest_common_suffix(
            &prev[prev.len() - max_suffix..],
            &new_body[new_body.len() - max_suffix..],
        );

        // Below this threshold the shared bytes cannot even pay for the previous-body digest.
        let shared = prefix_len + suffix_len;
        if shared >= MIN_SAVINGS {
            let middle = &new_body[prefix_len..new_body.len() - suffix_len];
            let (middle_zstd, encoded_middle) = if middle.len() >= MIN_SAVINGS
                && let Ok(z) = zstd::encode_all(middle, 3)
                && z.len() + MIN_SAVINGS <= middle.len()
            {
                (true, z)
            } else {
                (false, middle.to_vec())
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
                best = Some(delta);
            }

            // When the delta already reuses at least half of `new_body` and shrunk the payload
            // substantially, skip compressing the entire multi-megabyte `new_body` with zstd.
            skip_zstd_full =
                shared >= new_body.len() / 2 && best_size <= (new_body.len() as u64) / 2 + 128;
        }
    }

    if !skip_zstd_full
        && let Ok(zstd_full_bytes) = zstd::encode_all(new_body, 3)
    {
        let zstd_full = BodyPayload::ZstdFull(zstd_full_bytes);
        let zstd_size = payload_wire_size(&zstd_full);
        if zstd_size < best_size {
            best = Some(zstd_full);
        }
    }

    best.unwrap_or_else(|| BodyPayload::Raw(new_body.to_vec()))
}

/// The daemon owns its inbound payload. Move raw data directly into the
/// guarded request buffer and scrub encoded inputs as soon as decoding ends.
pub(crate) fn decode_body_delta_owned(
    prev_body: Option<&[u8]>,
    payload: BodyPayload,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut payload = Zeroizing::new(payload);
    if let BodyPayload::Raw(bytes) = &mut *payload
        && bytes.len() <= MAX_BODY_BYTES
    {
        return Ok(Zeroizing::new(std::mem::take(bytes)));
    }
    decode_body_delta(prev_body, &payload).map(Zeroizing::new)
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
#[derive(Clone, Serialize, Deserialize)]
pub struct ParsedHttpResponse {
    pub status_line: String,
    pub status_code: u16,
    pub headers: Vec<(String, String)>,
    /// Typed `(normalized_header_name, raw_value_bytes)` credential entries captured verbatim from
    /// the final HTTP response header block BEFORE lossy UTF-8 string conversion (never exposed in
    /// `Debug`).
    #[serde(default)]
    pub raw_final_secret_headers: Vec<(String, Vec<u8>)>,
    /// Credential/auth header values collected from accepted interim `1xx` response blocks and
    /// validated chunked trailers (bounded accumulator; never exposed in `Debug`).
    #[serde(default)]
    pub extra_secret_header_values: Vec<Vec<u8>>,
    /// Typed `(normalized_header_name, value_bytes)` credential entries collected from accepted
    /// interim `1xx` response blocks and validated chunked trailers (never exposed in `Debug`).
    #[serde(default)]
    pub extra_secret_headers: Vec<(String, Vec<u8>)>,
    pub body: Vec<u8>,
    pub response_model: Option<String>,
    /// `true` when authoritative lifecycle events reported conflicting models OR when bounded
    /// SSE/NDJSON summary caps left trailing input unexamined (so callers MUST NOT fall back to
    /// secondary model extraction).
    #[serde(default)]
    pub response_model_conflict: bool,
    pub response_text_preview: String,
    pub keep_alive: bool,
}

/// A completed response can use the wire buffer directly unless dechunking
/// or decompression produced a separate body. Both are scrubbed on drop.
pub(crate) enum CompletedHttpBody {
    InWire {
        wire: Zeroizing<Vec<u8>>,
        range: std::ops::Range<usize>,
    },
    Decoded {
        wire: Zeroizing<Vec<u8>>,
        body: Zeroizing<Vec<u8>>,
    },
}

impl std::ops::Deref for CompletedHttpBody {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::InWire { wire, range } => &wire[range.clone()],
            Self::Decoded { body, .. } => body,
        }
    }
}

impl CompletedHttpBody {
    pub(crate) fn into_wire(self) -> Zeroizing<Vec<u8>> {
        match self {
            Self::InWire { wire, .. } | Self::Decoded { wire, .. } => wire,
        }
    }
}

impl ParsedHttpResponse {
    /// Returns all deduplicated credential/auth response header values collected across final
    /// response headers, accepted interim `1xx` response blocks, and validated chunked trailers,
    /// preserving exact raw wire bytes captured before lossy UTF-8 conversion.
    pub fn all_secret_response_header_values(&self) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut seen: HashSet<[u8; 32]> = HashSet::new();
        for (_, val) in self.all_secret_response_headers() {
            if !val.is_empty() && seen.insert(secret_value_dedup_digest(&val)) {
                out.push(val);
            }
        }
        for val in &self.extra_secret_header_values {
            if !val.is_empty() && seen.insert(secret_value_dedup_digest(val)) {
                out.push(val.clone());
            }
        }
        out
    }

    /// Returns all deduplicated typed `(normalized_header_name, raw_value_bytes)` credential
    /// entries collected across final response headers, accepted interim `1xx` response blocks,
    /// and validated chunked trailers (preserving exact wire bytes captured before lossy UTF-8
    /// conversion), ready for [`scan_for_typed_secret_leaks`].
    pub fn all_secret_response_headers(&self) -> Vec<(String, Vec<u8>)> {
        let mut out = if !self.raw_final_secret_headers.is_empty() {
            self.raw_final_secret_headers.clone()
        } else {
            extract_secret_response_headers(&self.headers)
        };
        let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(out.len());
        for (name, val) in &out {
            seen.insert(secret_header_dedup_digest(name, val));
        }
        for (name, val) in &self.extra_secret_headers {
            if !val.is_empty() && seen.insert(secret_header_dedup_digest(name, val)) {
                out.push((name.clone(), val.clone()));
            }
        }
        out
    }
}

impl fmt::Debug for ParsedHttpResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParsedHttpResponse")
            .field("status_line", &self.status_line)
            .field("status_code", &self.status_code)
            .field("header_count", &self.headers.len())
            .field(
                "raw_final_secret_header_count",
                &self.raw_final_secret_headers.len(),
            )
            .field("extra_secret_header_count", &self.extra_secret_headers.len())
            .field("body_len", &self.body.len())
            .field("response_model", &self.response_model)
            .field("response_model_conflict", &self.response_model_conflict)
            .field("response_text_preview_len", &self.response_text_preview.len())
            .field("keep_alive", &self.keep_alive)
            .finish()
    }
}

#[derive(Debug, Clone)]
enum ChunkPhase {
    ReadingSizeLine,
    ReadingData { remaining: usize },
    ReadingDataCrlf,
    ReadingTrailers,
    Done,
}

#[derive(Clone)]
struct ChunkedTracker {
    cursor: usize,
    scan_pos: usize,
    phase: ChunkPhase,
    decoded_body: Vec<u8>,
    /// Cumulative decoded body bytes seen across all chunks (maintained even in framing-only mode
    /// when `decoded_body` is not populated).
    decoded_body_len: usize,
    trailer_lines: usize,
    trailer_bytes: usize,
    /// Stream-absolute byte offset where validated chunked trailers begin (immediately after the
    /// terminal `0[;ext]\r\n` chunk size line).
    trailers_start: Option<usize>,
    /// Validated raw chunked trailer header lines (`name: value\r\n...`), strictly bounded to
    /// `MAX_TRAILER_BYTES` and captured even in framing-only mode so proxies and relays can
    /// record trailer credentials (`Set-Cookie`, etc.) BEFORE forwarding trailer bytes downstream
    /// (`[R13-HTTP-H2]`).
    raw_trailer_block: Vec<u8>,
}

#[derive(Clone)]
enum ResponseFraming {
    ReadingHeaders,
    ZeroBody,
    ContentLength(usize),
    Chunked(ChunkedTracker),
    UntilEof,
}

pub(crate) fn record_accumulated_response_secret(
    acc: &mut Vec<(String, Vec<u8>)>,
    seen: &mut HashSet<[u8; 32]>,
    total_bytes: &mut usize,
    header_name: &str,
    raw_val: &[u8],
) -> Result<()> {
    push_response_secret_entries(header_name, raw_val, |label, val_bytes| {
        let digest = secret_header_dedup_digest(label, val_bytes);
        if seen.contains(&digest) {
            return Ok(());
        }
        if acc.len() >= MAX_ACCUMULATED_RESPONSE_SECRETS {
            bail!(
                "accumulated response credential headers exceed maximum entry count ({MAX_ACCUMULATED_RESPONSE_SECRETS})"
            );
        }
        let next_total = total_bytes.checked_add(val_bytes.len()).ok_or_else(|| {
            anyhow::anyhow!("accumulated response credential header byte length overflow")
        })?;
        if next_total > MAX_ACCUMULATED_RESPONSE_SECRET_BYTES {
            bail!(
                "accumulated response credential header bytes ({next_total} B) exceed limit ({MAX_ACCUMULATED_RESPONSE_SECRET_BYTES} B)"
            );
        }
        *total_bytes = next_total;
        seen.insert(digest);
        acc.push((label.to_string(), val_bytes.to_vec()));
        Ok(())
    })
}

struct ZeroizingSecretHeaders(Vec<(String, Vec<u8>)>);

impl Drop for ZeroizingSecretHeaders {
    fn drop(&mut self) {
        for (k, v) in &mut self.0 {
            k.zeroize();
            v.zeroize();
        }
    }
}

/// Incremental HTTP/1.1 response parser and framing tracker for live SSE streaming over
/// persistent keep-alive TLS 1.3 connections.
#[derive(Clone)]
pub struct HttpResponseStreamTracker {
    raw: Vec<u8>,
    framing: ResponseFraming,
    parse_offset: usize,
    header_scan_pos: usize,
    /// Stream-absolute byte offset where the final HTTP response body begins.
    body_start: usize,
    status_line: Option<String>,
    status_code: Option<u16>,
    headers: Vec<(String, String)>,
    /// Typed `(normalized_header_name, raw_value_bytes)` credential entries captured verbatim from
    /// the final HTTP response header block before lossy UTF-8 string conversion.
    final_secret_headers: Vec<(String, Vec<u8>)>,
    /// Bounded accumulator of typed `(normalized_header_name, value_bytes)` credential headers
    /// observed in accepted interim `1xx` response blocks and validated chunked trailers.
    accumulated_extra_secret_headers: Vec<(String, Vec<u8>)>,
    accumulated_extra_secret_seen: HashSet<[u8; 32]>,
    accumulated_extra_secret_bytes: usize,
    /// When `true` ([`Self::new_framing_only`]), tracks response headers, chunk framing, EOF, and
    /// keep-alive without retaining decoded chunked body copies or forbidding wire release via
    /// [`Self::release_forwarded_wire`].
    framing_only: bool,
    /// Stream-absolute `(start, end)` byte ranges for every validated HTTP response header block
    /// (interim `1xx` heads and the final response head) as soon as each block completes parsing,
    /// preserved even if a later framing/body error poisons the tracker (`[R15-Proxy-M2]`).
    completed_head_ranges: Vec<(usize, usize)>,
    /// Cumulative prefix bytes released from `self.raw` via [`Self::release_forwarded_wire`]
    /// (always `0` in retaining mode).
    drained_wire_bytes: usize,
    /// Total wire bytes fed into this tracker (`drained_wire_bytes + raw.len()`).
    total_wire_bytes: usize,
    keep_alive: bool,
    complete: bool,
    poisoned: bool,
    request_is_head: bool,
    interim_count: u8,
    max_body_bytes: usize,
    max_wire_bytes: usize,
}

impl fmt::Debug for HttpResponseStreamTracker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let framing_kind = match &self.framing {
            ResponseFraming::ReadingHeaders => "ReadingHeaders",
            ResponseFraming::ZeroBody => "ZeroBody",
            ResponseFraming::ContentLength(_) => "ContentLength",
            ResponseFraming::Chunked(_) => "Chunked",
            ResponseFraming::UntilEof => "UntilEof",
        };
        f.debug_struct("HttpResponseStreamTracker")
            .field("raw_len", &self.raw.len())
            .field("drained_wire_bytes", &self.drained_wire_bytes)
            .field("total_wire_bytes", &self.total_wire_bytes)
            .field("framing_only", &self.framing_only)
            .field("framing", &framing_kind)
            .field("status_code", &self.status_code)
            .field("header_count", &self.headers.len())
            .field("final_secret_header_count", &self.final_secret_headers.len())
            .field(
                "accumulated_extra_secret_count",
                &self.accumulated_extra_secret_headers.len(),
            )
            .field("keep_alive", &self.keep_alive)
            .field("complete", &self.complete)
            .field("poisoned", &self.poisoned)
            .finish()
    }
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
            st.raw_trailer_block.zeroize();
        }
        if let Some(ref mut sl) = self.status_line {
            sl.zeroize();
        }
        for (k, v) in &mut self.headers {
            k.zeroize();
            v.zeroize();
        }
        for (k, v) in &mut self.final_secret_headers {
            k.zeroize();
            v.zeroize();
        }
        for (k, v) in &mut self.accumulated_extra_secret_headers {
            k.zeroize();
            v.zeroize();
        }
        self.accumulated_extra_secret_seen.clear();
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
            final_secret_headers: Vec::new(),
            accumulated_extra_secret_headers: Vec::new(),
            accumulated_extra_secret_seen: HashSet::new(),
            accumulated_extra_secret_bytes: 0,
            framing_only: false,
            completed_head_ranges: Vec::new(),
            drained_wire_bytes: 0,
            total_wire_bytes: 0,
            keep_alive: false,
            complete: false,
            poisoned: false,
            request_is_head: method.eq_ignore_ascii_case("HEAD"),
            interim_count: 0,
            max_body_bytes: MAX_BODY_BYTES,
            max_wire_bytes: MAX_RESPONSE_WIRE_BYTES,
        }
    }

    /// Creates a framing-only HTTP/1.1 response tracker (R8-Proxy-M9) that validates response
    /// headers, chunked framing, body/wire caps, EOF, and keep-alive WITHOUT accumulating decoded
    /// chunked body copies and allowing callers to release forwarded wire bytes incrementally via
    /// [`Self::release_forwarded_wire`].
    pub fn new_framing_only(method: &str) -> Self {
        let mut tracker = Self::for_method(method);
        tracker.framing_only = true;
        tracker
    }

    /// Returns `true` if this tracker was constructed in framing-only mode.
    pub fn is_framing_only(&self) -> bool {
        self.framing_only
    }

    #[cfg(test)]
    fn with_limits(method: &str, max_body_bytes: usize, max_wire_bytes: usize) -> Self {
        let mut s = Self::for_method(method);
        s.max_body_bytes = max_body_bytes;
        s.max_wire_bytes = max_wire_bytes;
        s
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
            .total_wire_bytes
            .checked_add(chunk.len())
            .ok_or_else(|| anyhow::anyhow!("HTTP response byte length overflow"))?;
        if new_len > self.max_wire_bytes {
            bail!(
                "HTTP response wire size ({new_len} B) exceeds limit ({} B)",
                self.max_wire_bytes
            );
        }

        self.raw.extend_from_slice(chunk);
        self.total_wire_bytes = new_len;

        // Loop to consume any interim 1xx response headers (100/102/103/etc.) until the final
        // response header block is parsed or more bytes are needed.
        while matches!(self.framing, ResponseFraming::ReadingHeaders) {
            let search_from = self.header_scan_pos.max(self.parse_offset);
            let Some(head_end) = find_sub(&self.raw, b"\r\n\r\n", search_from) else {
                self.header_scan_pos = self.raw.len().saturating_sub(3).max(self.parse_offset);
                // [R13-HTTP-L2] Reject immediately once an unterminated response head reaches the
                // cap (`>=`), since a complete `\r\n\r\n`-terminated head can no longer fit.
                if self.raw.len() - self.parse_offset >= MAX_RESPONSE_HEADER_BYTES {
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
    /// response body finishes streaming), or `None` if headers are incomplete, in framing-only mode,
    /// or the tracker is poisoned.
    pub fn raw_response_headers(&self) -> Option<&[(String, String)]> {
        if !self.framing_only && self.headers_complete() {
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

    /// Returns the number of prefix wire bytes already released in framing-only mode (always `0`
    /// in retaining mode).
    pub fn drained_wire_len(&self) -> usize {
        self.drained_wire_bytes
    }

    /// Returns the cumulative number of wire bytes fed into this tracker (including bytes released
    /// via [`Self::release_forwarded_wire`]).
    pub fn total_wire_bytes(&self) -> usize {
        self.total_wire_bytes
    }

    /// Returns a slice of retained wire bytes for the stream-absolute byte range
    /// `abs_start..abs_end`, or `None` if the range falls outside the currently retained buffer.
    pub fn wire_slice(&self, abs_start: usize, abs_end: usize) -> Option<&[u8]> {
        if abs_start > abs_end {
            return None;
        }
        let rel_start = abs_start.checked_sub(self.drained_wire_bytes)?;
        let rel_end = abs_end.checked_sub(self.drained_wire_bytes)?;
        self.raw.get(rel_start..rel_end)
    }

    /// Releases and zeroizes already-forwarded validated wire bytes up to stream-absolute offset
    /// `abs_end` when running in framing-only mode ([`Self::new_framing_only`]), keeping peak proxy
    /// streaming memory bounded to the active read/framing window. No-op in retaining mode or if
    /// poisoned.
    pub fn release_forwarded_wire(&mut self, abs_end: usize) {
        if !self.framing_only || self.poisoned {
            return;
        }
        let max_releasable = self.validated_wire_len();
        let target_abs = abs_end.min(max_releasable);
        let Some(n) = target_abs.checked_sub(self.drained_wire_bytes) else {
            return;
        };
        if n == 0 {
            return;
        }
        debug_assert!(n <= self.raw.len());
        self.raw[..n].zeroize();
        self.raw.drain(..n);
        self.drained_wire_bytes += n;
        self.parse_offset = self.parse_offset.saturating_sub(n);
        self.header_scan_pos = self.header_scan_pos.saturating_sub(n);
        if let ResponseFraming::Chunked(ref mut st) = self.framing {
            st.cursor = st.cursor.saturating_sub(n);
            st.scan_pos = st.scan_pos.saturating_sub(n);
        }
        if self.raw.is_empty() && self.raw.capacity() > 64 * 1024 {
            self.raw.shrink_to(64 * 1024);
        }
    }

    /// Returns the stream-absolute byte offset where the final HTTP response body begins
    /// (immediately after the final header block's `\r\n\r\n`), or `None` while still reading
    /// headers or if poisoned.
    pub fn body_start(&self) -> Option<usize> {
        if self.headers_complete() {
            Some(self.body_start)
        } else {
            None
        }
    }

    /// Returns `true` if the final HTTP response uses `Transfer-Encoding: chunked`.
    pub fn is_chunked(&self) -> bool {
        !self.poisoned && matches!(self.framing, ResponseFraming::Chunked(_))
    }

    /// For a chunked HTTP response, returns the stream-absolute byte offset where the trailer
    /// section starts (immediately after the terminal `0[;ext]\r\n` chunk size line), once the
    /// terminal chunk size line has been validated.
    pub fn chunked_trailers_start(&self) -> Option<usize> {
        if self.poisoned {
            return None;
        }
        match &self.framing {
            ResponseFraming::Chunked(st) => st.trailers_start,
            _ => None,
        }
    }

    /// Returns the validated raw chunked trailer header lines (`name: value\r\n...`) once a
    /// chunked HTTP response has completed with at least one trailer line (`[R13-HTTP-H2]`).
    pub fn completed_chunked_raw_trailers(&self) -> Option<&[u8]> {
        if self.poisoned || !self.complete {
            return None;
        }
        match &self.framing {
            ResponseFraming::Chunked(st) if !st.raw_trailer_block.is_empty() => {
                Some(&st.raw_trailer_block)
            }
            _ => None,
        }
    }

    /// Formats the completed, validated chunked trailer header lines as a canonical HTTP/1.1
    /// response-head-shaped block (`HTTP/1.1 <status> OK\r\n<trailers>\r\n`, ending in
    /// `\r\n\r\n`) suitable for passing directly to response-head credential recorders BEFORE
    /// releasing trailer bytes downstream (`[R13-HTTP-H2]`).
    ///
    /// Returns `None` if the response is not a completed chunked response with at least one
    /// trailer line, or if the tracker is poisoned.
    pub fn completed_chunked_trailer_head(&self) -> Option<Zeroizing<Vec<u8>>> {
        let raw_trailers = self.completed_chunked_raw_trailers()?;
        let status = self.status_code.unwrap_or(200);
        let status_prefix = format!("HTTP/1.1 {status:03} OK\r\n");
        let mut head = Zeroizing::new(Vec::with_capacity(
            status_prefix.len() + raw_trailers.len() + 2,
        ));
        head.extend_from_slice(status_prefix.as_bytes());
        head.extend_from_slice(raw_trailers);
        head.extend_from_slice(b"\r\n");
        Some(head)
    }

    /// Takes and zeroizes the completed chunked trailer head block produced by
    /// [`Self::completed_chunked_trailer_head`] (`[R13-HTTP-H2]`).
    pub fn take_completed_trailer_head(&mut self) -> Option<Zeroizing<Vec<u8>>> {
        let head = self.completed_chunked_trailer_head()?;
        if let ResponseFraming::Chunked(ref mut st) = self.framing {
            st.raw_trailer_block.zeroize();
            st.raw_trailer_block.clear();
        }
        Some(head)
    }

    /// Returns stream-absolute `(start, end)` wire byte ranges for every completely parsed
    /// response header block (interim `1xx` heads and the final head), even if a subsequent
    /// body/trailer framing error or EOF poisoned the tracker (`[R15-Proxy-M2]`).
    pub fn completed_head_ranges(&self) -> &[(usize, usize)] {
        &self.completed_head_ranges
    }

    /// Takes and zeroizes any validated chunked trailer lines accumulated so far as a canonical
    /// HTTP/1.1 response-head-shaped block (`HTTP/1.1 <status> OK\r\n<trailers>\r\n`), even if
    /// the chunked trailer section has not yet completed or the tracker has been poisoned by a
    /// subsequent framing error or transport EOF (`[R15-Proxy-M2]`).
    pub fn take_validated_trailer_head(&mut self) -> Option<Zeroizing<Vec<u8>>> {
        let status = self.status_code.unwrap_or(200);
        let ResponseFraming::Chunked(ref mut st) = self.framing else {
            return None;
        };
        if st.raw_trailer_block.is_empty() {
            return None;
        }
        let status_prefix = format!("HTTP/1.1 {status:03} OK\r\n");
        let mut head = Zeroizing::new(Vec::with_capacity(
            status_prefix.len() + st.raw_trailer_block.len() + 2,
        ));
        head.extend_from_slice(status_prefix.as_bytes());
        head.extend_from_slice(&st.raw_trailer_block);
        head.extend_from_slice(b"\r\n");
        st.raw_trailer_block.zeroize();
        st.raw_trailer_block.clear();
        Some(head)
    }

    /// Returns all deduplicated typed `(normalized_header_name, raw_value_bytes)` credential
    /// entries accumulated across accepted interim `1xx` headers, final response headers, and
    /// validated chunked trailers (preserving exact raw wire bytes captured before UTF-8 conversion).
    pub fn accumulated_secret_headers(&self) -> Vec<(String, Vec<u8>)> {
        let mut out = self.final_secret_headers.clone();
        let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(out.len());
        for (name, val) in &out {
            seen.insert(secret_header_dedup_digest(name, val));
        }
        for (name, val) in &self.accumulated_extra_secret_headers {
            if !val.is_empty() && seen.insert(secret_header_dedup_digest(name, val)) {
                out.push((name.clone(), val.clone()));
            }
        }
        out
    }

    /// Returns all deduplicated credential/auth response header values accumulated across
    /// accepted interim `1xx` headers, final response headers, and validated chunked trailers.
    pub fn accumulated_secret_header_values(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut seen: HashSet<[u8; 32]> = HashSet::new();
        for (_, val) in self.accumulated_secret_headers() {
            if !val.is_empty() && seen.insert(secret_value_dedup_digest(&val)) {
                out.push(val);
            }
        }
        out
    }

    /// Returns the stream-absolute number of leading wire bytes that belong to completely
    /// validated interim (`1xx`) or final HTTP response header block(s) plus validated body
    /// bytes. While an interim/final response head or chunk framing syntax (size line, data CRLF,
    /// trailer line) is still incomplete, unvalidated trailing bytes remain buffered and are not
    /// released until validation succeeds.
    pub fn validated_wire_len(&self) -> usize {
        if self.poisoned {
            return 0;
        }
        match &self.framing {
            ResponseFraming::ReadingHeaders => self.drained_wire_bytes + self.parse_offset,
            ResponseFraming::Chunked(st) => self.drained_wire_bytes + st.cursor,
            ResponseFraming::ZeroBody
            | ResponseFraming::ContentLength(_)
            | ResponseFraming::UntilEof => self.total_wire_bytes,
        }
    }

    /// Produces a structured `ParsedHttpResponse` (dechunked and decompressed if `gzip`/`zstd`)
    /// once the response is complete. Propagates decompression errors instead of swallowing them.
    pub fn parsed_summary(&self) -> Result<ParsedHttpResponse> {
        let (mut summary, body) = self.summary_and_body()?;
        summary.body = body.into_owned();
        Ok(summary)
    }

    /// Return the body separately from the metadata so the caller can
    /// either borrow it or transfer the original allocation.
    fn summary_and_body(&self) -> Result<(ParsedHttpResponse, Cow<'_, [u8]>)> {
        if self.framing_only {
            bail!("HTTP response stream tracker is in framing-only mode (summary unavailable)");
        }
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

        let dechunked: &[u8] = match &self.framing {
            ResponseFraming::ReadingHeaders => bail!("HTTP response headers never completed"),
            ResponseFraming::ZeroBody => &[],
            ResponseFraming::ContentLength(cl) => &self.raw[self.body_start..self.body_start + *cl],
            ResponseFraming::Chunked(st) => &st.decoded_body,
            ResponseFraming::UntilEof => &self.raw[self.body_start..],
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
        let decoded_body = decode_content_encoding(dechunked, content_encoding_joined.as_deref())
            .context("failed to decode HTTP response Content-Encoding")?;

        let content_type = self
            .headers
            .iter()
            .rev()
            .find(|(k, v)| {
                k.eq_ignore_ascii_case("content-type")
                    && !v.split(';').next().unwrap_or(v).trim().is_empty()
            })
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let summary = summarize_response_body(content_type, &decoded_body);
        let response_text_preview = truncate_chars(&summary.text, PREVIEW_MAX_CHARS);

        let mut extra_secret_header_values: Vec<Vec<u8>> =
            Vec::with_capacity(self.accumulated_extra_secret_headers.len());
        let mut seen_extra_values: HashSet<[u8; 32]> =
            HashSet::with_capacity(self.accumulated_extra_secret_headers.len());
        for (_, v) in &self.accumulated_extra_secret_headers {
            if seen_extra_values.insert(secret_value_dedup_digest(v)) {
                extra_secret_header_values.push(v.clone());
            }
        }

        let metadata = ParsedHttpResponse {
            status_line,
            status_code,
            headers: self.headers.clone(),
            raw_final_secret_headers: self.final_secret_headers.clone(),
            extra_secret_header_values,
            extra_secret_headers: self.accumulated_extra_secret_headers.clone(),
            body: Vec::new(),
            response_model: summary.model,
            response_model_conflict: summary.model_conflict,
            response_text_preview,
            keep_alive: self.keep_alive,
        };
        Ok((metadata, decoded_body))
    }

    /// Validate framing and content decoding before handing off any bytes.
    /// Keep a second, original wire buffer only for a deferred release.
    pub(crate) fn into_summary_and_body(
        mut self,
        keep_wire: bool,
    ) -> Result<(ParsedHttpResponse, CompletedHttpBody)> {
        let (metadata, decoded) = self.summary_and_body()?;
        let body = match decoded {
            Cow::Owned(bytes) => Zeroizing::new(bytes),
            Cow::Borrowed(bytes) => {
                let len = bytes.len();
                if let ResponseFraming::Chunked(st) = &mut self.framing {
                    Zeroizing::new(std::mem::take(&mut st.decoded_body))
                } else {
                    let range = self.body_start..self.body_start + len;
                    let wire = Zeroizing::new(std::mem::take(&mut self.raw));
                    return Ok((metadata, CompletedHttpBody::InWire { wire, range }));
                }
            }
        };
        let wire = if keep_wire {
            Zeroizing::new(std::mem::take(&mut self.raw))
        } else {
            Zeroizing::default()
        };
        Ok((metadata, CompletedHttpBody::Decoded { wire, body }))
    }

    fn parse_response_headers(&mut self, head_end: usize) -> Result<()> {
        let framing_only = self.framing_only;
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

        if status_code == 101 {
            bail!("HTTP 101 Switching Protocols is not supported");
        }
        let is_interim = (100..200).contains(&status_code);
        if is_interim && self.interim_count >= MAX_INTERIM_RESPONSES {
            bail!("too many interim 1xx HTTP responses (exceeded {MAX_INTERIM_RESPONSES})");
        }

        let retain_headers = !framing_only && !is_interim;
        let mut headers = if retain_headers {
            Vec::with_capacity(lines.len().saturating_sub(1))
        } else {
            Vec::new()
        };
        let mut block_raw_secrets = ZeroizingSecretHeaders(Vec::new());
        let mut block_raw_secret_seen: HashSet<[u8; 32]> = HashSet::new();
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
            let name_str = std::str::from_utf8(name_bytes).expect("ASCII tchar");

            let val_bytes = &line[colon + 1..];
            if val_bytes
                .iter()
                .any(|&b| b == 0 || (b < 0x20 && b != 0x09) || b == 0x7f)
            {
                bail!("HTTP response header {name_str:?} contains control/NUL byte");
            }

            if is_interim {
                if name_str.eq_ignore_ascii_case("transfer-encoding")
                    || name_str.eq_ignore_ascii_case("content-length")
                {
                    bail!(
                        "interim {status_code} HTTP response must not carry Transfer-Encoding or Content-Length"
                    );
                }
                // [R7-H-M4 / R8-HTTP-H1 / R8-HTTP-M2 / R9-HTTP-M8] Retain exact raw credential
                // bytes from interim 1xx blocks with O(1) hash deduplication and enforce the
                // 64-entry / 64-KiB interim cap inline as each credential field is recognized.
                if !framing_only {
                    record_accumulated_response_secret(
                        &mut self.accumulated_extra_secret_headers,
                        &mut self.accumulated_extra_secret_seen,
                        &mut self.accumulated_extra_secret_bytes,
                        name_str,
                        val_bytes,
                    )?;
                }
                continue;
            }

            // [R8-HTTP-M2 / R9-HTTP-M8 / R14-HTTP-H2] Capture raw credential header value bytes
            // (and redirect `Location` credential parameters) BEFORE lossy UTF-8 text conversion
            // using O(1) hash-based deduplication so exact wire bytes (including RFC 9110 obs-text)
            // are preserved without O(N^2) scanning.
            if !framing_only {
                let _ = push_response_secret_entries(name_str, val_bytes, |label, val_bytes| {
                    if block_raw_secret_seen.insert(secret_header_dedup_digest(label, val_bytes)) {
                        block_raw_secrets
                            .0
                            .push((label.to_string(), val_bytes.to_vec()));
                    }
                    Ok(())
                });
            }

            let val = trim_http_ows(&String::from_utf8_lossy(val_bytes)).to_string();

            if name_str.eq_ignore_ascii_case("transfer-encoding") {
                te_values.push(val.clone());
            } else if name_str.eq_ignore_ascii_case("content-length") {
                if content_length.is_some() {
                    bail!("duplicate response Content-Length header");
                }
                let cl = parse_strict_content_length(&val)?;
                content_length = Some(cl);
            } else if name_str.eq_ignore_ascii_case("connection") {
                for tok in val.split(',') {
                    let t = trim_http_ows(tok);
                    if t.eq_ignore_ascii_case("close") {
                        has_conn_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        has_conn_keep_alive = true;
                    }
                }
            }

            if retain_headers {
                headers.push((name_str.to_string(), val));
            }
        }

        // Complete accepted interim 1xx response before waiting for the next header block.
        if is_interim {
            self.completed_head_ranges.push((
                self.drained_wire_bytes + self.parse_offset,
                self.drained_wire_bytes + head_end + 4,
            ));
            self.interim_count = self.interim_count.saturating_add(1);
            self.parse_offset = head_end + 4;
            self.header_scan_pos = self.parse_offset;
            self.status_line = None;
            self.status_code = None;
            self.headers.clear();
            self.final_secret_headers.clear();
            self.framing = ResponseFraming::ReadingHeaders;
            return Ok(());
        }

        // RFC 9110 §8.6 & RFC 9112 §6.1: 204 No Content MUST NOT carry Content-Length or Transfer-Encoding.
        if status_code == 204 && (!te_values.is_empty() || content_length.is_some()) {
            bail!("HTTP 204 No Content response must not carry Transfer-Encoding or Content-Length");
        }

        // RFC 9112 §6.1: HTTP/1.0 responses MUST NOT carry Transfer-Encoding.
        if is_http_1_0 && !te_values.is_empty() {
            bail!("HTTP/1.0 response must not carry Transfer-Encoding");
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
                bail!("unsupported response Transfer-Encoding token list");
            }
            true
        };

        let body_start_buf = head_end + 4;
        self.body_start = self.drained_wire_bytes + body_start_buf;
        self.status_line = Some(status_line);
        self.status_code = Some(status_code);
        self.headers = headers;
        self.final_secret_headers = std::mem::take(&mut block_raw_secrets.0);

        let default_keep_alive = if has_conn_close {
            false
        } else if is_http_1_0 {
            has_conn_keep_alive
        } else {
            true
        };

        if self.request_is_head || status_code == 204 || status_code == 304 {
            // Bodyless responses (`HEAD`, `204`, `304`) never read a message body on the wire, so
            // representation `Content-Length` metadata on `HEAD`/`304` is NOT capped to `max_body_bytes`.
            self.framing = ResponseFraming::ZeroBody;
            self.keep_alive = default_keep_alive;
        } else if is_chunked {
            self.framing = ResponseFraming::Chunked(ChunkedTracker {
                cursor: body_start_buf,
                scan_pos: body_start_buf,
                phase: ChunkPhase::ReadingSizeLine,
                decoded_body: Vec::new(),
                decoded_body_len: 0,
                trailer_lines: 0,
                trailer_bytes: 0,
                trailers_start: None,
                raw_trailer_block: Vec::new(),
            });
            self.keep_alive = default_keep_alive;
        } else if let Some(cl) = content_length {
            if cl > self.max_body_bytes {
                bail!(
                    "response Content-Length ({cl} B) exceeds limit ({} B)",
                    self.max_body_bytes
                );
            }
            self.framing = ResponseFraming::ContentLength(cl);
            self.keep_alive = default_keep_alive;
        } else {
            self.framing = ResponseFraming::UntilEof;
            self.keep_alive = false;
        }

        self.completed_head_ranges.push((
            self.drained_wire_bytes + self.parse_offset,
            self.drained_wire_bytes + body_start_buf,
        ));

        Ok(())
    }

    fn advance_body(&mut self) -> Result<()> {
        let max_body_bytes = self.max_body_bytes;
        let framing_only = self.framing_only;
        let total_wire_bytes = self.total_wire_bytes;
        let drained_wire_bytes = self.drained_wire_bytes;
        match &mut self.framing {
            ResponseFraming::ReadingHeaders => Ok(()),
            ResponseFraming::ZeroBody => {
                if total_wire_bytes > self.body_start {
                    bail!(
                        "unexpected {} body bytes on {}-status zero-body response",
                        total_wire_bytes - self.body_start,
                        self.status_code.unwrap_or(0)
                    );
                }
                self.complete = true;
                Ok(())
            }
            ResponseFraming::ContentLength(cl) => {
                let got = total_wire_bytes - self.body_start;
                if got > *cl {
                    bail!("response body ({got} B) exceeds Content-Length ({cl} B)");
                }
                if got == *cl {
                    self.complete = true;
                }
                Ok(())
            }
            ResponseFraming::UntilEof => {
                let body_len = total_wire_bytes - self.body_start;
                if body_len > max_body_bytes {
                    bail!(
                        "HTTP response body ({body_len} B) exceeds limit ({max_body_bytes} B)"
                    );
                }
                Ok(())
            }
            ResponseFraming::Chunked(st) => {
                let chunked_wire_len = total_wire_bytes - self.body_start;
                if chunked_wire_len > MAX_CHUNKED_WIRE_BYTES {
                    bail!(
                        "chunked response wire bytes ({chunked_wire_len} B) exceed limit ({MAX_CHUNKED_WIRE_BYTES} B)"
                    );
                }
                loop {
                    match st.phase {
                        ChunkPhase::ReadingSizeLine => {
                            let search_from = st.scan_pos.max(st.cursor);
                            let Some(crlf_pos) = find_sub(&self.raw, b"\r\n", search_from) else {
                                st.scan_pos = self.raw.len().saturating_sub(1).max(st.cursor);
                                let pending_len = self.raw.len() - st.cursor;
                                // Exclude a lone trailing '\r' whose matching '\n' may arrive in
                                // the next read so exact 8,192-byte size lines never depend on
                                // read boundaries.
                                let effective_len =
                                    if pending_len > 0 && self.raw.last() == Some(&b'\r') {
                                        pending_len - 1
                                    } else {
                                        pending_len
                                    };
                                if effective_len > 8192 {
                                    bail!("chunk size line exceeds 8192 bytes");
                                }
                                break;
                            };
                            if crlf_pos - st.cursor > 8192 {
                                bail!("chunk size line exceeds 8192 bytes");
                            }
                            let line = &self.raw[st.cursor..crlf_pos];
                            let size = parse_chunk_size_line(line)?;
                            if size == 0 {
                                st.cursor = crlf_pos + 2;
                                st.scan_pos = st.cursor;
                                st.trailers_start = Some(drained_wire_bytes + st.cursor);
                                st.phase = ChunkPhase::ReadingTrailers;
                            } else {
                                let next_total = st
                                    .decoded_body_len
                                    .checked_add(size)
                                    .ok_or_else(|| anyhow::anyhow!("chunked response body overflow"))?;
                                if next_total > max_body_bytes {
                                    bail!(
                                        "chunked response body ({next_total} B) exceeds limit ({max_body_bytes} B)"
                                    );
                                }
                                st.cursor = crlf_pos + 2;
                                st.scan_pos = st.cursor;
                                st.phase = ChunkPhase::ReadingData { remaining: size };
                            }
                        }
                        ChunkPhase::ReadingData { ref mut remaining } => {
                            let avail = self.raw.len() - st.cursor;
                            if avail == 0 {
                                break;
                            }
                            let take = avail.min(*remaining);
                            if !framing_only {
                                st.decoded_body
                                    .extend_from_slice(&self.raw[st.cursor..st.cursor + take]);
                            }
                            st.decoded_body_len += take;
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
                                let pending_len = self.raw.len() - st.cursor;
                                // Exclude a lone trailing '\r' (which may begin the final blank
                                // "\r\n" terminator after exactly MAX_TRAILER_BYTES).
                                let effective_pending =
                                    if pending_len > 0 && self.raw.last() == Some(&b'\r') {
                                        pending_len - 1
                                    } else {
                                        pending_len
                                    };
                                if st.trailer_bytes.saturating_add(effective_pending)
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
                                // Check for unexpected trailing bytes BEFORE advancing `st.cursor`
                                // or marking complete!
                                let next_cursor = crlf_pos + 2;
                                if next_cursor < self.raw.len() {
                                    bail!(
                                        "received {} unexpected trailing bytes after terminal chunk",
                                        self.raw.len() - next_cursor
                                    );
                                }
                                st.cursor = next_cursor;
                                st.scan_pos = st.cursor;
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
                            // [R7-H-M4 / R8-HTTP-H1 / R13-HTTP-H2] Retain exact raw credential/auth
                            // header value bytes AND the bounded raw trailer block even in
                            // framing-only mode so streaming proxies/relays record trailer
                            // credentials (`Set-Cookie`, etc.) BEFORE forwarding trailers downstream
                            // and fail closed on cap overflow.
                            if let Some(colon) = trailer_line.iter().position(|&b| b == b':')
                                && let Ok(name) = std::str::from_utf8(&trailer_line[..colon])
                            {
                                record_accumulated_response_secret(
                                    &mut self.accumulated_extra_secret_headers,
                                    &mut self.accumulated_extra_secret_seen,
                                    &mut self.accumulated_extra_secret_bytes,
                                    name,
                                    &trailer_line[colon + 1..],
                                )?;
                            }
                            st.raw_trailer_block.extend_from_slice(trailer_line);
                            st.raw_trailer_block.extend_from_slice(b"\r\n");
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

    let encoding = content_encoding.or_else(|| {
        if body.starts_with(&[0x1f, 0x8b]) {
            Some("gzip")
        } else if body.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            Some("zstd")
        } else {
            None
        }
    });
    let Ok(json_bytes) = decode_content_encoding(body, encoding) else {
        return (None, String::new());
    };
    let trimmed_json = json_bytes
        .strip_prefix(&[0xef, 0xbb, 0xbf])
        .unwrap_or(&json_bytes);
    let Ok(val) = crate::policy::parse_json_value_no_duplicate_keys(trimmed_json) else {
        return (None, String::new());
    };
    request_model_and_summary_from_value(&val)
}

pub(crate) fn request_model_and_summary_from_value(val: &Value) -> (Option<String>, String) {
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);

    let prompt = extract_request_prompt_text(val)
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

pub(crate) fn trim_ascii_ows_bytes(mut s: &[u8]) -> &[u8] {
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

fn fresh_secret_dedup_key() -> Zeroizing<[u8; 32]> {
    let mut key = Zeroizing::new([0u8; 32]);
    if SystemRandom::new().fill(&mut *key).is_err() {
        rand::fill(&mut *key);
    }
    key
}

fn keyed_secret_dedup_digest(key: &[u8; 32], val: &[u8]) -> [u8; 32] {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("HMAC-SHA256 accepts any key length");
    mac.update(b"noldor/secret-dedup/v1\0");
    mac.update(&(val.len() as u64).to_le_bytes());
    mac.update(val);
    mac.finalize().into_bytes().into()
}

struct SecretCandidateSet {
    items: Vec<Vec<u8>>,
    dedup_key: Zeroizing<[u8; 32]>,
    by_digest: HashMap<[u8; 32], Vec<usize>>,
    total_bytes: usize,
    budget_exceeded: bool,
    incomplete_inspection: bool,
}

impl Default for SecretCandidateSet {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            dedup_key: fresh_secret_dedup_key(),
            by_digest: HashMap::new(),
            total_bytes: 0,
            budget_exceeded: false,
            incomplete_inspection: false,
        }
    }
}

impl Drop for SecretCandidateSet {
    fn drop(&mut self) {
        for v in &mut self.items {
            v.zeroize();
        }
    }
}

impl SecretCandidateSet {
    fn push_slice_with_budget(&mut self, val: &[u8]) -> bool {
        if val.len() < MIN_SECRET_SLICE_LEN {
            return true;
        }
        if self.budget_exceeded {
            return false;
        }
        let digest = keyed_secret_dedup_digest(&self.dedup_key, val);
        let indices = self.by_digest.entry(digest).or_default();
        if indices.iter().any(|&i| self.items[i] == val) {
            return true;
        }
        if self.items.len() >= MAX_SECRET_CANDIDATES
            || self.total_bytes.saturating_add(val.len()) > MAX_SECRET_CANDIDATE_TOTAL_BYTES
        {
            self.budget_exceeded = true;
            return false;
        }
        self.total_bytes += val.len();
        indices.push(self.items.len());
        self.items.push(val.to_vec());
        true
    }
}

#[derive(Default)]
struct EncodedNeedles {
    raw: Vec<Vec<u8>>,
    hex_lower: Vec<Vec<u8>>,
    hex_upper: Vec<Vec<u8>>,
    b64_std: Vec<Vec<u8>>,
    b64_url: Vec<Vec<u8>>,
    url: Vec<Vec<u8>>,
    json: Vec<Vec<u8>>,
}

impl Drop for EncodedNeedles {
    fn drop(&mut self) {
        for list in [
            &mut self.raw,
            &mut self.hex_lower,
            &mut self.hex_upper,
            &mut self.b64_std,
            &mut self.b64_url,
            &mut self.url,
            &mut self.json,
        ] {
            for v in list.iter_mut() {
                v.zeroize();
            }
        }
    }
}

const LEAK_KIND_RAW: u8 = 1 << 0;
const LEAK_KIND_HEX_LOWER: u8 = 1 << 1;
const LEAK_KIND_HEX_UPPER: u8 = 1 << 2;
const LEAK_KIND_B64_STD: u8 = 1 << 3;
const LEAK_KIND_B64_URL: u8 = 1 << 4;
const LEAK_KIND_URL: u8 = 1 << 5;
const LEAK_KIND_JSON: u8 = 1 << 6;
const LEAK_KIND_DECODED_MASK: u8 = LEAK_KIND_RAW
    | LEAK_KIND_HEX_LOWER
    | LEAK_KIND_HEX_UPPER
    | LEAK_KIND_B64_STD
    | LEAK_KIND_B64_URL;

#[derive(Clone, Copy, PartialEq, Eq)]
struct LeakMatchTag {
    secret_idx: u32,
    kind: u8,
}

struct AcNode {
    edges: Vec<(u8, u32)>,
    fail: u32,
    dict_link: u32,
    output_start: u32,
    output_len: u32,
}

#[inline]
fn ac_lookup_edge(edges: &[(u8, u32)], b: u8) -> Option<u32> {
    if edges.len() <= 8 {
        for &(k, next) in edges {
            if k == b {
                return Some(next);
            }
            if k > b {
                break;
            }
        }
        None
    } else {
        edges
            .binary_search_by_key(&b, |&(k, _)| k)
            .ok()
            .map(|pos| edges[pos].1)
    }
}

struct SecretAhoCorasickBuilder {
    nodes: Vec<AcNode>,
    node_outputs: Vec<Vec<LeakMatchTag>>,
}

impl Drop for SecretAhoCorasickBuilder {
    fn drop(&mut self) {
        for node in &mut self.nodes {
            for (b, next) in &mut node.edges {
                b.zeroize();
                next.zeroize();
            }
            node.edges.clear();
        }
    }
}

impl SecretAhoCorasickBuilder {
    fn new() -> Self {
        Self {
            nodes: vec![AcNode {
                edges: Vec::new(),
                fail: 0,
                dict_link: 0,
                output_start: 0,
                output_len: 0,
            }],
            node_outputs: vec![Vec::new()],
        }
    }

    fn insert(&mut self, pattern: &[u8], sources: &[usize], kind: u8) -> bool {
        if pattern.is_empty() {
            return true;
        }
        let mut state: usize = 0;
        for &b in pattern {
            match self.nodes[state].edges.binary_search_by_key(&b, |&(k, _)| k) {
                Ok(pos) => {
                    state = self.nodes[state].edges[pos].1 as usize;
                }
                Err(insert_pos) => {
                    if self.nodes.len() > MAX_TOTAL_ENCODED_BYTES {
                        return false;
                    }
                    let next_id = self.nodes.len() as u32;
                    self.nodes[state].edges.insert(insert_pos, (b, next_id));
                    self.nodes.push(AcNode {
                        edges: Vec::new(),
                        fail: 0,
                        dict_link: 0,
                        output_start: 0,
                        output_len: 0,
                    });
                    self.node_outputs.push(Vec::new());
                    state = next_id as usize;
                }
            }
        }
        let outs = &mut self.node_outputs[state];
        // Work is bounded by the number of emitted associations. Duplicate tags from
        // coincident encodings simply set the same bit in the per-source hit mask.
        outs.extend(sources.iter().map(|&idx| LeakMatchTag {
            secret_idx: idx as u32,
            kind,
        }));
        true
    }

    fn build(mut self) -> SecretAhoCorasick {
        let mut nodes = std::mem::take(&mut self.nodes);
        let node_outputs = std::mem::take(&mut self.node_outputs);

        let mut root_goto = [0u32; 256];
        let mut queue: VecDeque<u32> = VecDeque::new();

        for &(b, child) in &nodes[0].edges {
            root_goto[b as usize] = child;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let u_idx = u as usize;
            let edge_count = nodes[u_idx].edges.len();
            for ei in 0..edge_count {
                let (b, v) = nodes[u_idx].edges[ei];
                let mut f = nodes[u_idx].fail;
                let fail_target = loop {
                    if f == 0 {
                        break root_goto[b as usize];
                    }
                    if let Some(next) = ac_lookup_edge(&nodes[f as usize].edges, b) {
                        break next;
                    }
                    f = nodes[f as usize].fail;
                };
                let v_idx = v as usize;
                nodes[v_idx].fail = fail_target;
                let ft_idx = fail_target as usize;
                nodes[v_idx].dict_link = if !node_outputs[ft_idx].is_empty() {
                    fail_target
                } else {
                    nodes[ft_idx].dict_link
                };
                queue.push_back(v);
            }
        }

        let mut outputs: Vec<LeakMatchTag> = Vec::new();
        for (idx, outs) in node_outputs.into_iter().enumerate() {
            if !outs.is_empty() {
                nodes[idx].output_start = outputs.len() as u32;
                nodes[idx].output_len = outs.len() as u32;
                outputs.extend(outs);
            }
        }

        SecretAhoCorasick {
            root_goto,
            nodes,
            outputs,
        }
    }
}

/// Pure-Rust sparse-edge Aho-Corasick multi-pattern matcher with dictionary suffix links and
/// generation-stamped output deduplication (`O(N + total_outputs)` per haystack pass) plus full
/// `Drop` zeroization of all pattern transition bytes.
struct SecretAhoCorasick {
    root_goto: [u32; 256],
    nodes: Vec<AcNode>,
    outputs: Vec<LeakMatchTag>,
}

impl Drop for SecretAhoCorasick {
    fn drop(&mut self) {
        self.root_goto.zeroize();
        for node in &mut self.nodes {
            for (b, next) in &mut node.edges {
                b.zeroize();
                next.zeroize();
            }
            node.edges.clear();
            node.fail.zeroize();
            node.dict_link.zeroize();
        }
    }
}

impl SecretAhoCorasick {
    fn is_empty(&self) -> bool {
        self.outputs.is_empty()
    }

    fn scan_into(
        &self,
        hay: &[u8],
        kind_filter: u8,
        hit_masks: &mut [u8],
        seen_gen: &mut [u32],
        cur_gen: &mut u32,
    ) {
        if self.outputs.is_empty() || hay.is_empty() {
            return;
        }
        if *cur_gen == u32::MAX {
            seen_gen.fill(0);
            *cur_gen = 1;
        } else {
            *cur_gen += 1;
        }
        let pass_gen = *cur_gen;

        let mut state: u32 = 0;
        for &b in hay {
            state = loop {
                if state == 0 {
                    break self.root_goto[b as usize];
                }
                if let Some(next) = ac_lookup_edge(&self.nodes[state as usize].edges, b) {
                    break next;
                }
                state = self.nodes[state as usize].fail;
            };

            let s_idx = state as usize;
            let mut out_state = if self.nodes[s_idx].output_len > 0 {
                state
            } else {
                self.nodes[s_idx].dict_link
            };
            while out_state != 0 {
                let o_idx = out_state as usize;
                if seen_gen[o_idx] == pass_gen {
                    break;
                }
                seen_gen[o_idx] = pass_gen;
                let node = &self.nodes[o_idx];
                let start = node.output_start as usize;
                let end = start + node.output_len as usize;
                for tag in &self.outputs[start..end] {
                    let bits = tag.kind & kind_filter;
                    if bits != 0 {
                        hit_masks[tag.secret_idx as usize] |= bits;
                    }
                }
                out_state = node.dict_link;
            }
        }
    }
}

fn push_encoded_needle(
    list: &mut Vec<Vec<u8>>,
    total_bytes: &mut usize,
    budget_exceeded: &mut bool,
    mut val: Vec<u8>,
) -> bool {
    if *budget_exceeded {
        val.zeroize();
        return false;
    }
    if val.is_empty() || list.contains(&val) {
        val.zeroize();
        return true;
    }
    if total_bytes
        .checked_add(val.len())
        .is_none_or(|n| n > MAX_ENCODED_CANDIDATE_BYTES)
    {
        val.zeroize();
        *budget_exceeded = true;
        return false;
    }
    *total_bytes += val.len();
    list.push(val);
    true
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

fn parse_three_segment_jwt(cand: &[u8]) -> Option<(&[u8], &[u8], Option<&[u8]>)> {
    let mut parts = cand.split(|&b| b == b'.');
    let h = parts.next()?;
    let p = parts.next()?;
    let s = parts.next()?;
    if parts.next().is_some() || h.is_empty() || p.is_empty() {
        return None;
    }
    if s.is_empty() {
        // [R11-HTTP-M5] Recognize RFC 7519 §6 unsecured 3-segment JWTs (`header.payload.` with
        // empty signature segment) using the same structural JOSE header + Base64URL payload check
        // as query screening so identity claims in their payload are still scanned for leaks.
        if h.iter().all(|&b| is_base64_token_byte(b)) && is_structural_unsecured_jwt_segments(h, p) {
            return Some((h, p, None));
        }
        return None;
    }
    if !h.iter().all(|&b| is_base64_token_byte(b))
        || !p.iter().all(|&b| is_base64_token_byte(b))
        || !s.iter().all(|&b| is_base64_token_byte(b))
    {
        return None;
    }
    Some((h, p, Some(s)))
}

fn collect_jwt_claim_strings(
    val: &Value,
    depth: usize,
    in_identity_key: bool,
    out: &mut SecretCandidateSet,
) {
    if out.budget_exceeded || out.incomplete_inspection {
        return;
    }
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if out.budget_exceeded || out.incomplete_inspection {
                    return;
                }
                let is_identity_key = matches!(
                    k.as_str(),
                    "email" | "chatgpt_user_id" | "sub" | "name" | "preferred_username"
                );
                match v {
                    Value::String(s) if is_identity_key => {
                        let t = s.trim();
                        if t.len() >= MIN_SECRET_SLICE_LEN
                            && !out.push_slice_with_budget(t.as_bytes())
                        {
                            return;
                        }
                    }
                    Value::Object(child_map) => {
                        if depth < 4 {
                            collect_jwt_claim_strings(v, depth + 1, false, out);
                        } else if !child_map.is_empty() {
                            // [R12-HTTP-M1 / R13-HTTP-M4] Fail closed rather than silently
                            // skipping nested JWT claims past the traversal depth cap.
                            out.incomplete_inspection = true;
                            return;
                        }
                    }
                    Value::Array(child_arr) => {
                        if depth < 4 {
                            collect_jwt_claim_strings(v, depth + 1, is_identity_key, out);
                        } else if !child_arr.is_empty() {
                            // [R13-HTTP-M4] Fail closed rather than silently skipping nonempty
                            // arrays past the traversal depth cap.
                            out.incomplete_inspection = true;
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
        Value::Array(arr) => {
            for elem in arr {
                if out.budget_exceeded || out.incomplete_inspection {
                    return;
                }
                match elem {
                    Value::String(s) if in_identity_key => {
                        let t = s.trim();
                        if t.len() >= MIN_SECRET_SLICE_LEN
                            && !out.push_slice_with_budget(t.as_bytes())
                        {
                            return;
                        }
                    }
                    Value::Object(child_map) => {
                        if depth < 4 {
                            collect_jwt_claim_strings(elem, depth + 1, false, out);
                        } else if !child_map.is_empty() {
                            // [R13-HTTP-M4] Fail closed rather than silently skipping nonempty
                            // objects inside arrays past the traversal depth cap.
                            out.incomplete_inspection = true;
                            return;
                        }
                    }
                    Value::Array(child_arr) => {
                        if depth < 4 {
                            collect_jwt_claim_strings(elem, depth + 1, in_identity_key, out);
                        } else if !child_arr.is_empty() {
                            // [R13-HTTP-M4] Fail closed rather than silently skipping nested
                            // nonempty arrays past the traversal depth cap.
                            out.incomplete_inspection = true;
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn extract_jwt_claim_needles(payload_b64: &[u8], out: &mut SecretCandidateSet) {
    if out.budget_exceeded || out.incomplete_inspection {
        return;
    }
    let Some(raw) = base64_decode_flexible(payload_b64) else {
        return;
    };
    let decoded = Zeroizing::new(raw);
    let json_bytes = decoded
        .strip_prefix(&[0xef, 0xbb, 0xbf])
        .unwrap_or(decoded.as_slice());
    let val = match crate::policy::parse_json_value_no_duplicate_keys(json_bytes) {
        Ok(val) => val,
        Err(_err) => {
            // [R12-HTTP-M1 / R13-HTTP-M5 / R14-HTTP-M4] Fail closed whenever a decoded
            // object-shaped JWT payload fails duplicate-key-rejecting JSON parsing for ANY reason
            // (including duplicate object keys, recursion limits, numeric out-of-range limits,
            // node-budget exhaustion, or syntax errors) rather than silently overwriting or
            // discarding payload identity claims (`email`, `sub`, `chatgpt_user_id`, etc.).
            let starts_with_object = json_bytes
                .iter()
                .copied()
                .find(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                == Some(b'{');
            if starts_with_object {
                out.incomplete_inspection = true;
            }
            return;
        }
    };
    collect_jwt_claim_strings(&val, 0, false, out);
}

fn extract_basic_auth_needles(secret: &[u8], out: &mut SecretCandidateSet) {
    let push_basic_decoded =
        |b64: &[u8], require_utf8_colon: bool, out: &mut SecretCandidateSet| {
            if out.budget_exceeded {
                return;
            }
            let Some(raw) = base64_decode_flexible(b64) else {
                return;
            };
            let decoded = Zeroizing::new(raw);
            if require_utf8_colon {
                if decoded.len() < MIN_SECRET_SLICE_LEN {
                    return;
                }
                // Allow RFC 7617 UTF-8 `user:password` credentials (without C0/C1/DEL control
                // chars) while rejecting arbitrary binary blobs.
                let Ok(decoded_str) = std::str::from_utf8(&decoded) else {
                    return;
                };
                if decoded_str.chars().any(char::is_control) {
                    return;
                }
                let Some(colon) = decoded.iter().position(|&b| b == b':') else {
                    return;
                };
                if colon + 1 >= decoded.len() {
                    return;
                }
            }
            if decoded.len() >= MIN_SECRET_SLICE_LEN && !out.push_slice_with_budget(&decoded) {
                return;
            }
            if let Some(colon) = decoded.iter().position(|&b| b == b':') {
                let pw = &decoded[colon + 1..];
                if pw.len() >= MIN_SECRET_SLICE_LEN {
                    let _ = out.push_slice_with_budget(pw);
                }
            }
        };

    let trimmed = trim_ascii_ows_bytes(secret);
    let rest = if trimmed.len() > 20 && trimmed[..20].eq_ignore_ascii_case(b"proxy-authorization:")
    {
        trim_ascii_ows_bytes(&trimmed[20..])
    } else if trimmed.len() > 14 && trimmed[..14].eq_ignore_ascii_case(b"authorization:") {
        trim_ascii_ows_bytes(&trimmed[14..])
    } else {
        trimmed
    };

    if rest.len() > 6 && rest[..6].eq_ignore_ascii_case(b"basic ") {
        // Known RFC 7617 Basic scheme: decode unconditionally (supporting UTF-8, ISO-8859-1,
        // and empty-username `:password` credentials without ASCII-only heuristics).
        let b64 = trim_ascii_ows_bytes(&rest[6..]);
        push_basic_decoded(b64, false, out);
    } else {
        // Untyped fallback for standalone `<b64>` slices (e.g., from `SplitRequest::secret_slices()`
        // where `"Basic "` remained in the public header template).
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

fn is_api_key_token_delim(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b'\r' | b'\n' | b',' | b';' | b'"' | b'\'' | b'<' | b'>'
    )
}

fn extract_embedded_api_key_needles(
    buf: &[u8],
    out: &mut SecretCandidateSet,
) {
    // Scan ALL candidate key boundaries across every token in ONE single forward pass, emitting a
    // bounded fixed-length 12-byte needle per distinct match (deduplicated in O(1) so repeated
    // prefixes like `sk-sk-sk-...` stay O(N), while distinct later keys in the same token are
    // never silently dropped and overflow triggers fail-closed budget exhaustion).
    let mut i = 0usize;
    while i < buf.len() {
        if out.budget_exceeded {
            return;
        }
        while i < buf.len() && is_api_key_token_delim(buf[i]) {
            i += 1;
        }
        let tok_start = i;
        while i < buf.len() && !is_api_key_token_delim(buf[i]) {
            i += 1;
        }
        let token = &buf[tok_start..i];
        if token.len() < 12 {
            continue;
        }

        let max_start = token.len() - 12;
        for rel in 0..=max_start {
            if out.budget_exceeded {
                return;
            }
            if rel == 0 || !token[rel - 1].is_ascii_alphanumeric() {
                let tail = &token[rel..];
                if API_KEY_PREFIXES.iter().any(|pfx| tail.starts_with(pfx))
                    && !out.push_slice_with_budget(&tail[..12])
                {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
fn extract_secret_candidates(secret: &[u8]) -> SecretCandidateSet {
    extract_typed_secret_candidates_with_budget(None, secret)
}

fn is_public_http_auth_scheme(bytes: &[u8]) -> bool {
    let trimmed = trim_ascii_ows_bytes(bytes);
    const SCHEMES: &[&[u8]] = &[
        b"bearer",
        b"basic",
        b"digest",
        b"hoba",
        b"mutual",
        b"negotiate",
        b"oauth",
        b"scram-sha-256",
        b"vapid",
    ];
    SCHEMES.iter().any(|s| trimmed.eq_ignore_ascii_case(s))
}

fn extract_typed_secret_candidates_with_budget(
    header_name: Option<&str>,
    secret: &[u8],
) -> SecretCandidateSet {
    let mut candidates = SecretCandidateSet::default();
    if secret.len() < MIN_SECRET_SLICE_LEN {
        return candidates;
    }

    let norm_header = header_name
        .filter(|h| !h.is_empty())
        .map(|h| h.to_ascii_lowercase().replace('_', "-"));
    let is_request_cookie = norm_header.as_deref() == Some("cookie");
    let is_response_set_cookie = norm_header.as_deref() == Some("set-cookie");
    let is_ws_protocol = norm_header.as_deref() == Some("sec-websocket-protocol");
    let is_auth_challenge = matches!(
        norm_header.as_deref(),
        Some("www-authenticate" | "proxy-authenticate")
    );
    let is_untyped = norm_header.is_none();

    // [R8-HTTP-L3] Scheme-only `WWW-Authenticate` / `Proxy-Authenticate` challenges (e.g.
    // `WWW-Authenticate: Bearer` or `WWW-Authenticate: Bearer, Digest`) contain only public
    // HTTP authentication scheme keywords and must not become standalone secret candidates.
    if is_auth_challenge
        && secret.split(|&b| b == b',').all(|part| {
            let trimmed = trim_ascii_ows_bytes(part);
            trimmed.is_empty() || is_public_http_auth_scheme(trimmed)
        })
    {
        return candidates;
    }

    let push_candidate = |candidates: &mut SecretCandidateSet, slice: &[u8]| -> bool {
        if is_auth_challenge && is_public_http_auth_scheme(slice) {
            return true;
        }
        candidates.push_slice_with_budget(slice)
    };

    // 1. Collect base candidates: full secret, post-scheme token (trimming extra spaces),
    //    `Sec-WebSocket-Protocol` comma-separated offers (R8-HTTP-M3), Base64-decoded Basic
    //    credentials, and cookie/Set-Cookie values parsed strictly according to header context
    //    (RFC 6265 §4.1.1 vs §4.2.1).
    let is_structured_cookie = if is_ws_protocol {
        false
    } else if is_request_cookie || is_response_set_cookie {
        secret.contains(&b';') || secret.contains(&b'=')
    } else {
        secret.contains(&b';')
            && secret
                .split(|&b| b == b';')
                .any(|part| part.contains(&b'='))
    };

    if is_ws_protocol {
        if !candidates.push_slice_with_budget(secret) {
            return candidates;
        }
        for part in secret.split(|&b| b == b',') {
            let tok = trim_ascii_ows_bytes(part);
            if !tok.is_empty() && !candidates.push_slice_with_budget(tok) {
                return candidates;
            }
        }
    } else if !is_structured_cookie {
        if !push_candidate(&mut candidates, secret) {
            return candidates;
        }
        if let Some(sp) = secret.iter().position(|&b| b == b' ') {
            let tail = trim_ascii_ows_bytes(&secret[sp + 1..]);
            if !push_candidate(&mut candidates, tail) {
                return candidates;
            }
        }
    }

    extract_basic_auth_needles(secret, &mut candidates);
    if candidates.budget_exceeded {
        return candidates;
    }

    if is_response_set_cookie {
        // RFC 6265 §4.1.1: ONLY the first `;`-delimited component of `Set-Cookie` is the
        // `cookie-pair` (`name=value`); every subsequent component is a `Set-Cookie` metadata
        // attribute (`Path`, `Domain`, `Expires`, `Max-Age`, `SameSite`, `HttpOnly`, `Secure`,
        // etc.) and must be skipped. The first pair is NEVER skipped even if its cookie name
        // happens to match a `Set-Cookie` attribute name (e.g., `Set-Cookie: Path=secret; Path=/`).
        if let Some(first_pair) = secret.split(|&b| b == b';').next() {
            let pair = trim_ascii_ows_bytes(first_pair);
            if let Some(eq) = pair.iter().position(|&b| b == b'=') {
                let mut val = trim_ascii_ows_bytes(&pair[eq + 1..]);
                if val.len() >= 2 && val.first() == Some(&b'"') && val.last() == Some(&b'"') {
                    val = &val[1..val.len() - 1];
                }
                if !candidates.push_slice_with_budget(val) {
                    return candidates;
                }
            } else if !candidates.push_slice_with_budget(pair) {
                return candidates;
            }
        }
    } else if !is_ws_protocol && (is_request_cookie || secret.contains(&b';') || secret.contains(&b'='))
    {
        // RFC 6265 §4.2.1: Request `Cookie` headers contain ONLY `cookie-name=cookie-value`
        // pairs (never `Set-Cookie` attributes), so cookies named `Path`, `Domain`, `HttpOnly`,
        // etc. MUST NEVER be skipped. For untyped callers (`scan_for_secret_leaks`), skip
        // `Set-Cookie` attributes ONLY after the first `;` (`idx > 0`), since `Set-Cookie`
        // attributes cannot appear at `idx == 0`.
        for (idx, pair) in secret.split(|&b| b == b';').enumerate() {
            let pair = trim_ascii_ows_bytes(pair);
            if let Some(eq) = pair.iter().position(|&b| b == b'=') {
                let key = trim_ascii_ows_bytes(&pair[..eq]);
                if is_untyped && idx > 0 && is_set_cookie_attr_name(key) {
                    continue;
                }
                let mut val = trim_ascii_ows_bytes(&pair[eq + 1..]);
                if val.len() >= 2 && val.first() == Some(&b'"') && val.last() == Some(&b'"') {
                    val = &val[1..val.len() - 1];
                }
                if !push_candidate(&mut candidates, val) {
                    return candidates;
                }
            } else {
                if is_untyped && idx > 0 && is_set_cookie_flag(pair) {
                    continue;
                }
                if !push_candidate(&mut candidates, pair) {
                    return candidates;
                }
            }
        }
    }

    // 2. Expand 3-segment JWT `.`-separated segments (both signed JWS and RFC 7519 §6 unsecured
    //    `header.payload.` JWTs) and decoded identity claims (`email`, `chatgpt_user_id`, `sub`,
    //    `name`, `preferred_username`), plus high-entropy API key 12-byte prefixes.
    let base_count = candidates.items.len();
    for idx in 0..base_count {
        if candidates.budget_exceeded || candidates.incomplete_inspection {
            return candidates;
        }
        let cand = Zeroizing::new(candidates.items[idx].clone());
        if let Some((h, p, sig)) = parse_three_segment_jwt(&cand) {
            if !candidates.push_slice_with_budget(h)
                || !candidates.push_slice_with_budget(p)
                || sig.is_some_and(|s| !candidates.push_slice_with_budget(s))
            {
                return candidates;
            }
            extract_jwt_claim_needles(p, &mut candidates);
            if candidates.budget_exceeded || candidates.incomplete_inspection {
                return candidates;
            }
        }
        if API_KEY_PREFIXES.iter().any(|pfx| cand.starts_with(pfx))
            && cand.len() >= 12
            && !candidates.push_slice_with_budget(&cand[..12])
        {
            return candidates;
        }
    }
    let embedded_key_source = if is_response_set_cookie {
        secret.split(|&b| b == b';').next().unwrap_or(secret)
    } else {
        secret
    };
    extract_embedded_api_key_needles(embedded_key_source, &mut candidates);
    if candidates.budget_exceeded || candidates.incomplete_inspection {
        return candidates;
    }

    // 3. Add 16-byte slices for long candidates (>= 24 bytes).
    let expanded_count = candidates.items.len();
    for idx in 0..expanded_count {
        if candidates.budget_exceeded || candidates.incomplete_inspection {
            return candidates;
        }
        let cand_len = candidates.items[idx].len();
        if cand_len >= 24 {
            for off in [0, cand_len / 4, cand_len / 2, cand_len - 16] {
                if off + 16 <= cand_len {
                    let mut slice = Zeroizing::new([0u8; 16]);
                    slice.copy_from_slice(&candidates.items[idx][off..off + 16]);
                    if !candidates.push_slice_with_budget(slice.as_slice()) {
                        return candidates;
                    }
                }
            }
        }
    }

    // Always keep the full raw secret as a whole-string needle even for structured cookies,
    // without slicing across cookie attribute metadata.
    if is_structured_cookie {
        let _ = push_candidate(&mut candidates, secret);
    }

    candidates
}

fn percent_decode_lenient(hay: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    if !hay.contains(&b'%') {
        return None;
    }
    let mut out = Zeroizing::new(hay.to_vec());
    percent_decode_in_place(&mut out).then_some(out)
}

/// Leniently percent-decodes `buf` in place (`%XX` -> 1 byte, always shrinking `w <= r`),
/// zeroizing any trailing freed bytes before truncating. Returns `true` if any escape was decoded.
fn percent_decode_in_place(buf: &mut Vec<u8>) -> bool {
    if !buf.contains(&b'%') {
        return false;
    }
    let mut r = 0usize;
    let mut w = 0usize;
    let mut changed = false;
    while r < buf.len() {
        if buf[r] == b'%'
            && r + 2 < buf.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(buf[r + 1]), hex_nibble(buf[r + 2]))
        {
            buf[w] = (hi << 4) | lo;
            changed = true;
            r += 3;
            w += 1;
        } else {
            buf[w] = buf[r];
            r += 1;
            w += 1;
        }
    }
    if changed {
        buf[w..].zeroize();
        buf.truncate(w);
    }
    changed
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

fn json_unescape_haystack(hay: &[u8], out: &mut Vec<u8>) -> bool {
    debug_assert!(out.is_empty());
    if !hay.contains(&b'\\') {
        return false;
    }
    out.reserve(hay.len());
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
    changed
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

/// Scans `haystacks` (labeled byte buffers) for any leak of typed `secrets` (preserving header
/// name and `Authorization` scheme context across request `Cookie`, response `Set-Cookie`, RFC
/// 7617 Basic auth, and generic credential headers).
///
/// Never includes secret bytes in the returned diagnostic strings.
pub fn scan_for_typed_secret_leaks(
    haystacks: &[(&str, &[u8])],
    secrets: &[TypedSecretSlice<'_>],
) -> Vec<String> {
    if haystacks.iter().all(|(_, hay)| hay.is_empty()) {
        return Vec::new();
    }
    match TypedSecretLeakMatcher::new(secrets) {
        Ok(mut matcher) => matcher.scan(haystacks),
        Err(reason) => vec![reason],
    }
}

fn compile_secret_patterns(secrets: &[TypedSecretSlice<'_>]) -> Result<SecretAhoCorasick, String> {
    // Build ONE aggregate-budgeted multi-pattern Aho-Corasick automaton across ALL secrets
    // combined (failing closed immediately if aggregate raw-candidate or encoded-needle budgets
    // are exceeded) BEFORE allocating any decoded haystack scratch buffers.
    // Keep typed extraction independent. Identical slices share one automaton terminal
    // per encoding while every originating header retains its own diagnostic tag.
    let mut unique: Vec<(Zeroizing<Vec<u8>>, Vec<usize>)> = Vec::new();
    let dedup_key = fresh_secret_dedup_key();
    let mut unique_by_digest: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
    let mut raw_bytes = 0usize;
    let mut associations = 0usize;
    if secrets.len() > MAX_SCANNER_TAGS {
        return Err("secret scan source budget exceeded (fail-closed)".into());
    }
    for (secret_idx, typed) in secrets.iter().enumerate() {
        let hdr_ctx = (!typed.header_name.is_empty()).then_some(typed.header_name);
        let mut candidates = extract_typed_secret_candidates_with_budget(hdr_ctx, typed.value);
        if candidates.budget_exceeded || candidates.incomplete_inspection {
            let reason = if candidates.incomplete_inspection {
                "secret scan incomplete JWT claim inspection (fail-closed)"
            } else {
                "secret scan candidate budget exceeded (fail-closed)"
            };
            return Err(format!("secret #{secret_idx}: {reason}"));
        }
        while let Some(raw) = candidates.items.pop() {
            let raw = Zeroizing::new(raw);
            associations = associations.saturating_add(1);
            if associations > MAX_SCANNER_TAGS {
                return Err("secret scan association budget exceeded (fail-closed)".into());
            }
            let digest = keyed_secret_dedup_digest(&dedup_key, raw.as_slice());
            let indices = unique_by_digest.entry(digest).or_default();
            if let Some(&u_idx) = indices
                .iter()
                .find(|&&i| unique[i].0.as_slice() == raw.as_slice())
            {
                unique[u_idx].1.push(secret_idx);
            } else {
                raw_bytes = raw_bytes.saturating_add(raw.len());
                if unique.len() == MAX_UNIQUE_CANDIDATES || raw_bytes > MAX_TOTAL_RAW_BYTES {
                    return Err(format!(
                        "secret #{secret_idx}: secret scan candidate budget exceeded (fail-closed)"
                    ));
                }
                let u_idx = unique.len();
                unique.push((raw, vec![secret_idx]));
                indices.push(u_idx);
            }
        }
    }
    let mut ac_builder = SecretAhoCorasickBuilder::new();
    let mut source_cost = vec![0usize; secrets.len()];
    let mut total_cost = 0usize;
    let mut tags = 0usize;
    for (candidate, sources) in unique {
        let c = &*candidate;
        let mut encoded = EncodedNeedles::default();
        let mut encoded_bytes = 0;
        let mut exceeded = false;
        'encode: {
            if !push_encoded_needle(
                &mut encoded.raw,
                &mut encoded_bytes,
                &mut exceeded,
                c.clone(),
            ) {
                break 'encode;
            }
            let hl = hex::encode(c);
            if !push_encoded_needle(
                &mut encoded.hex_lower,
                &mut encoded_bytes,
                &mut exceeded,
                hl.into_bytes(),
            ) {
                break 'encode;
            }
            let hu = hex::encode_upper(c);
            if !push_encoded_needle(
                &mut encoded.hex_upper,
                &mut encoded_bytes,
                &mut exceeded,
                hu.into_bytes(),
            ) {
                break 'encode;
            }

            // Alignment-invariant base64 cores for all 3 possible byte offsets (0, 1, 2 mod 3).
            for shift in 0..3usize {
                let mut core = base64_invariant_core(c, shift);
                if core.len() >= 7 {
                    let mut url_core: Vec<u8> = core
                        .iter()
                        .map(|&b| match b {
                            b'+' => b'-',
                            b'/' => b'_',
                            other => other,
                        })
                        .collect();
                    if !push_encoded_needle(
                        &mut encoded.b64_std,
                        &mut encoded_bytes,
                        &mut exceeded,
                        core,
                    ) {
                        url_core.zeroize();
                        break;
                    }
                    if !push_encoded_needle(
                        &mut encoded.b64_url,
                        &mut encoded_bytes,
                        &mut exceeded,
                        url_core,
                    ) {
                        break;
                    }
                } else {
                    core.zeroize();
                }
            }
            if exceeded {
                break 'encode;
            }

            // URL-encoded variants (uppercase `%XX` and lowercase `%xx`), only when distinct from raw.
            let mut url_upper = url_encode_bytes(c, true);
            if url_upper.as_slice() != c.as_slice() {
                if !push_encoded_needle(
                    &mut encoded.url,
                    &mut encoded_bytes,
                    &mut exceeded,
                    url_upper,
                ) {
                    break 'encode;
                }
                let url_lower = url_encode_bytes(c, false);
                if !push_encoded_needle(
                    &mut encoded.url,
                    &mut encoded_bytes,
                    &mut exceeded,
                    url_lower,
                ) {
                    break 'encode;
                }
            } else {
                url_upper.zeroize();
            }

            // JSON-escaped variants (standard, HTML-safe `<>&`, and slash-escaped `\/`).
            for (esc_html, esc_slash) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let mut je = json_escape_bytes(c, esc_html, esc_slash);
                if je.as_slice() != c.as_slice() {
                    if !push_encoded_needle(
                        &mut encoded.json,
                        &mut encoded_bytes,
                        &mut exceeded,
                        je,
                    ) {
                        break;
                    }
                } else {
                    je.zeroize();
                }
            }
        }

        total_cost = total_cost.saturating_add(encoded_bytes);
        for &idx in &sources {
            source_cost[idx] = source_cost[idx].saturating_add(encoded_bytes);
            if exceeded
                || source_cost[idx] > MAX_ENCODED_CANDIDATE_BYTES
                || total_cost > MAX_TOTAL_ENCODED_BYTES
            {
                return Err(format!(
                    "secret #{idx}: secret scan encoded needle budget exceeded (fail-closed)"
                ));
            }
        }
        for (list, kind) in [
            (&encoded.raw, LEAK_KIND_RAW),
            (&encoded.hex_lower, LEAK_KIND_HEX_LOWER),
            (&encoded.hex_upper, LEAK_KIND_HEX_UPPER),
            (&encoded.b64_std, LEAK_KIND_B64_STD),
            (&encoded.b64_url, LEAK_KIND_B64_URL),
            (&encoded.url, LEAK_KIND_URL),
            (&encoded.json, LEAK_KIND_JSON),
        ] {
            for needle in list {
                tags = tags.saturating_add(sources.len());
                if tags > MAX_SCANNER_TAGS {
                    return Err("secret scan output tag budget exceeded (fail-closed)".into());
                }
                if !ac_builder.insert(needle, &sources, kind) {
                    return Err("secret scan automaton budget exceeded (fail-closed)".into());
                }
            }
        }
    }

    Ok(ac_builder.build())
}

/// One response owns one automaton. Each pass gets a fresh generation and hit masks.
/// The single decoded view is wiped before its capacity is reused, including on drop.
pub(crate) struct TypedSecretLeakMatcher {
    ac: SecretAhoCorasick,
    seen_gen: Vec<u32>,
    cur_gen: u32,
    hits: [Vec<u8>; 4],
    decoded: Zeroizing<Vec<u8>>,
}

impl TypedSecretLeakMatcher {
    pub(crate) fn new(secrets: &[TypedSecretSlice<'_>]) -> Result<Self, String> {
        let ac = compile_secret_patterns(secrets)?;
        let count = if ac.is_empty() { 0 } else { secrets.len() };
        Ok(Self {
            seen_gen: vec![0; ac.nodes.len()],
            cur_gen: 0,
            hits: std::array::from_fn(|_| vec![0; count]),
            decoded: Zeroizing::default(),
            ac,
        })
    }

    pub(crate) fn scan(&mut self, haystacks: &[(&str, &[u8])]) -> Vec<String> {
        let mut leaks = Vec::new();
        if self.ac.is_empty() {
            return leaks;
        }
        for &(label, raw) in haystacks {
            if raw.is_empty() {
                continue;
            }
            let mut scan = |bytes: &[u8], mask, hits: &mut [u8]| {
                hits.fill(0);
                self.ac
                    .scan_into(bytes, mask, hits, &mut self.seen_gen, &mut self.cur_gen);
            };
            let [raw_hits, pd_hits, ju_hits, jp_hits] = &mut self.hits;
            scan(raw, 0xff, raw_hits);

            let buf = &mut self.decoded;
            let mut has_pd = false;
            if raw.contains(&b'%') {
                buf.extend_from_slice(raw);
                has_pd = percent_decode_in_place(buf);
                if has_pd {
                    scan(buf, LEAK_KIND_DECODED_MASK, pd_hits);
                }
                buf.as_mut_slice().zeroize();
                buf.clear();
            }

            let has_ju = json_unescape_haystack(raw, buf);
            let mut has_jp = false;
            if has_ju {
                scan(buf, LEAK_KIND_DECODED_MASK, ju_hits);
                has_jp = percent_decode_in_place(buf);
                if has_jp {
                    scan(buf, LEAK_KIND_RAW, jp_hits);
                }
            }
            if !buf.is_empty() {
                buf.as_mut_slice().zeroize();
                buf.clear();
            }

            for secret_idx in 0..raw_hits.len() {
                let mask = raw_hits[secret_idx];
                let hit_raw = (mask & LEAK_KIND_RAW) != 0;
                if hit_raw {
                    leaks.push(format!("{label}: leaked secret #{secret_idx} (raw)"));
                }
                if (mask & LEAK_KIND_HEX_LOWER) != 0 {
                    leaks.push(format!("{label}: leaked secret #{secret_idx} (hex)"));
                } else if (mask & LEAK_KIND_HEX_UPPER) != 0 {
                    leaks.push(format!("{label}: leaked secret #{secret_idx} (hex-upper)"));
                }
                if (mask & LEAK_KIND_B64_STD) != 0 {
                    leaks.push(format!("{label}: leaked secret #{secret_idx} (base64)"));
                } else if (mask & LEAK_KIND_B64_URL) != 0 {
                    leaks.push(format!("{label}: leaked secret #{secret_idx} (base64-url)"));
                }
                if (mask & LEAK_KIND_URL) != 0 {
                    leaks.push(format!(
                        "{label}: leaked secret #{secret_idx} (url-encoded)"
                    ));
                }
                if (mask & LEAK_KIND_JSON) != 0 {
                    leaks.push(format!(
                        "{label}: leaked secret #{secret_idx} (json-escaped)"
                    ));
                }

                let mut hit_decoded = false;
                if !hit_raw && has_pd && (pd_hits[secret_idx] & !mask & LEAK_KIND_DECODED_MASK) != 0
                {
                    leaks.push(format!(
                        "{label}: leaked secret #{secret_idx} (percent-decoded)"
                    ));
                    hit_decoded = true;
                }
                if !hit_raw && has_ju && (ju_hits[secret_idx] & !mask & LEAK_KIND_DECODED_MASK) != 0
                {
                    leaks.push(format!(
                        "{label}: leaked secret #{secret_idx} (json-unescaped)"
                    ));
                    hit_decoded = true;
                }
                if !hit_raw && !hit_decoded && has_jp && (jp_hits[secret_idx] & LEAK_KIND_RAW) != 0
                {
                    leaks.push(format!(
                        "{label}: leaked secret #{secret_idx} (json-percent-decoded)"
                    ));
                }
            }
        }

        leaks
    }

}

/// Scans `haystacks` (labeled byte buffers) for any leak of untyped `secrets` (length >= 6 bytes)
/// in raw form, hex form (lowercase or uppercase), alignment-independent base64 substrings
/// (both standard and URL-safe alphabets), URL-encoded form, JSON-escaped form, percent-decoded
/// haystack copies, and JSON-unescaped haystack copies, including post-scheme tokens, Base64-decoded
/// Basic credentials, multi-cookie `;`/`=` values, JWT segments and payload identity claims
/// (`email`, `chatgpt_user_id`, `sub`, `name`), and 12-byte prefixes of high-entropy API key tokens.
///
/// Never includes secret bytes in the returned diagnostic strings.
pub fn scan_for_secret_leaks(haystacks: &[(&str, &[u8])], secrets: &[&[u8]]) -> Vec<String> {
    let typed: Vec<TypedSecretSlice<'_>> = secrets
        .iter()
        .map(|&value| TypedSecretSlice {
            header_name: "",
            value,
        })
        .collect();
    scan_for_typed_secret_leaks(haystacks, &typed)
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

/// Splits an SSE text stream on CRLF (`\r\n`), LF (`\n`), and standalone CR (`\r`) per WHATWG SSE.
pub(crate) fn split_sse_lines(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let Some(end) = text.find(['\r', '\n']) else {
            return Some(std::mem::take(&mut text));
        };
        let (line, rest) = text.split_at(end);
        text = rest.strip_prefix("\r\n").unwrap_or(&rest[1..]);
        Some(line)
    })
}

fn is_json_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\r' | '\n')
}

fn trim_json_whitespace(s: &str) -> &str {
    s.trim_matches(is_json_whitespace)
}

/// Strict NDJSON line splitter (`[R10-HTTP-M5]`): splits strictly on `\n` and strips a single
/// optional preceding `\r` ONLY when paired with `\n` (`\r\n`), NEVER treating a bare `\r` as
/// a record boundary.
fn split_ndjson_lines(s: &str) -> impl Iterator<Item = &str> {
    s.split_inclusive('\n').map(|segment| {
        if let Some(without_lf) = segment.strip_suffix('\n') {
            without_lf.strip_suffix('\r').unwrap_or(without_lf)
        } else {
            segment
        }
    })
}

/// Mirror the protocol's primary model candidate selection without building an unbounded string.
fn append_gemini_preview(value: &Value, text: &mut String, chars: &mut usize) -> bool {
    let Some(candidates) = value
        .get("candidates")
        .and_then(Value::as_array)
        .or_else(|| {
            value
                .pointer("/response/candidates")
                .and_then(Value::as_array)
        })
    else {
        return false;
    };
    let Some((_, candidate)) = candidates.iter().enumerate().find(|(pos, candidate)| {
        candidate
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(*pos as u64)
            == 0
    }) else {
        return false;
    };
    for role in [candidate.get("role"), candidate.pointer("/content/role")]
        .into_iter()
        .flatten()
    {
        if !role.is_null()
            && !role
                .as_str()
                .is_some_and(|s| s.trim().eq_ignore_ascii_case("model"))
        {
            return false;
        }
    }
    let Some(parts) = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
    else {
        return false;
    };
    let before = *chars;
    for part in parts {
        if *chars >= PREVIEW_MAX_CHARS {
            break;
        }
        if part.get("thought").and_then(Value::as_bool) != Some(true)
            && let Some(s) = part.get("text").and_then(Value::as_str)
        {
            append_preview_bounded(text, chars, s);
        }
    }
    *chars > before
}

/// Extracts bounded preview text (or error fallback) from one SSE / NDJSON JSON object event while
/// strictly honoring literal WHATWG SSE `event:` names (no silent trimming/lowercasing override
/// when the literal SSE event name and JSON `"type"` disagree, matching `policy.rs` `[R10-HTTP-H1]`).
fn apply_sse_summary_event(
    ev: &Value,
    sse_event_name: Option<&str>,
    text: &mut String,
    text_chars: &mut usize,
    err_msg: &mut Option<String>,
) {
    let explicit_sse_event = sse_event_name.filter(|&name| !name.is_empty() && name != "message");
    let json_type_field = ev.get("type").filter(|v| !v.is_null());
    let resolved_ev: Option<&str> = match (explicit_sse_event, json_type_field) {
        (Some(sse_ev), Some(json_ty_val)) => {
            let matches_literal = json_ty_val
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_some_and(|s| s == sse_ev);
            if !matches_literal {
                return;
            }
            Some(sse_ev)
        }
        (Some(sse_ev), None) => Some(sse_ev),
        (None, Some(json_ty_val)) => {
            let Some(s) = json_ty_val
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return;
            };
            Some(s)
        }
        (None, None) => None,
    };

    match resolved_ev {
        Some("content_block_delta") => {
            if let Some(s) = ev.pointer("/delta/text").and_then(Value::as_str) {
                append_preview_bounded(text, text_chars, s);
            }
        }
        Some("response.output_text.delta") => {
            if let Some(s) = ev.get("delta").and_then(Value::as_str) {
                append_preview_bounded(text, text_chars, s);
            }
        }
        Some("response.completed" | "response.done") => {
            if text.is_empty() {
                if let Some(s) = ev.pointer("/response/output_text").and_then(Value::as_str) {
                    append_preview_bounded(text, text_chars, s);
                } else if let Some(output) = ev.pointer("/response/output").and_then(Value::as_array)
                {
                    for item in output {
                        if let Some(parts) = item.get("content").and_then(Value::as_array) {
                            for part in parts {
                                if let Some(s) = part.get("text").and_then(Value::as_str) {
                                    append_preview_bounded(text, text_chars, s);
                                }
                            }
                        }
                    }
                }
            }
        }
        Some("message") => {
            if let Some(content) = ev.get("content").and_then(Value::as_array) {
                for blk in content {
                    if blk.get("type").and_then(Value::as_str) == Some("text")
                        && let Some(s) = blk.get("text").and_then(Value::as_str)
                    {
                        append_preview_bounded(text, text_chars, s);
                    }
                }
            }
        }
        Some("error") => {
            if err_msg.is_none()
                && let Some(e) = ev.pointer("/error/message").and_then(Value::as_str)
            {
                *err_msg = Some(truncate_chars(&format!("[error] {e}"), PREVIEW_MAX_CHARS));
            }
        }
        None => {
            if let Some(s) = ev
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
            {
                append_preview_bounded(text, text_chars, s);
            } else if let Some(s) = ev
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
            {
                append_preview_bounded(text, text_chars, s);
            } else if append_gemini_preview(ev, text, text_chars) {
                return;
            } else if let Some(s) = ev.get("output_text").and_then(Value::as_str) {
                append_preview_bounded(text, text_chars, s);
            } else if let Some(output) = ev.get("output").and_then(Value::as_array) {
                for item in output {
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for part in parts {
                            if let Some(s) = part.get("text").and_then(Value::as_str) {
                                append_preview_bounded(text, text_chars, s);
                            }
                        }
                    }
                }
            } else if err_msg.is_none()
                && let Some(e) = ev.pointer("/error/message").and_then(Value::as_str)
            {
                *err_msg = Some(truncate_chars(&format!("[error] {e}"), PREVIEW_MAX_CHARS));
            }
        }
        Some(_) => {}
    }
}

/// Extracts bounded preview text (or error fallback) from a parsed JSON object or JSON array.
fn extract_json_value_preview(
    v: &Value,
    text: &mut String,
    text_chars: &mut usize,
    err_msg: &mut Option<String>,
    visited_events: &mut usize,
) {
    if *text_chars >= PREVIEW_MAX_CHARS || *visited_events >= MAX_SUMMARY_EVENTS {
        return;
    }
    match v {
        Value::Array(items) => {
            for item in items {
                if *text_chars >= PREVIEW_MAX_CHARS || *visited_events >= MAX_SUMMARY_EVENTS {
                    break;
                }
                extract_json_value_preview(item, text, text_chars, err_msg, visited_events);
            }
        }
        Value::Object(_) => {
            *visited_events += 1;
            if let Some(e) = v.pointer("/error/message").and_then(Value::as_str) {
                if err_msg.is_none() {
                    *err_msg = Some(truncate_chars(&format!("[error] {e}"), PREVIEW_MAX_CHARS));
                }
            } else if matches!(
                v.get("type").and_then(Value::as_str),
                Some("content_block_delta" | "response.output_text.delta" | "response.completed" | "response.done")
            ) {
                apply_sse_summary_event(v, None, text, text_chars, err_msg);
            } else if let Some(content) = v.get("content").and_then(Value::as_array) {
                for blk in content {
                    if blk.get("type").and_then(Value::as_str) == Some("text")
                        && let Some(s) = blk.get("text").and_then(Value::as_str)
                    {
                        append_preview_bounded(text, text_chars, s);
                    }
                }
            } else if let Some(s) = v.get("output_text").and_then(Value::as_str) {
                append_preview_bounded(text, text_chars, s);
            } else if let Some(output) = v.get("output").and_then(Value::as_array) {
                for item in output {
                    if let Some(parts) = item.get("content").and_then(Value::as_array) {
                        for part in parts {
                            if let Some(s) = part.get("text").and_then(Value::as_str) {
                                append_preview_bounded(text, text_chars, s);
                            }
                        }
                    }
                }
            } else if let Some(s) = v
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
            {
                append_preview_bounded(text, text_chars, s);
            } else if let Some(s) = v
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
            {
                append_preview_bounded(text, text_chars, s);
            } else {
                append_gemini_preview(v, text, text_chars);
            }
        }
        _ => {}
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ResponseSummary {
    model: Option<String>,
    model_conflict: bool,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SummaryFraming {
    Sse,
    Ndjson,
    JsonSeq,
    Json,
    Auto,
}

/// Selects the response summary parser from the declared `Content-Type` media type (`[R9-HTTP-M7]`
/// / `[R10-HTTP-M6]`), giving RFC 7464 `application/json-seq` its own record-separator framing.
fn summary_framing_from_content_type(content_type: &str) -> SummaryFraming {
    let media = content_type.split(';').next().unwrap_or(content_type).trim();
    if media.eq_ignore_ascii_case("text/event-stream") {
        SummaryFraming::Sse
    } else if media.eq_ignore_ascii_case("application/json-seq") {
        SummaryFraming::JsonSeq
    } else if media.eq_ignore_ascii_case("application/x-ndjson")
        || media.eq_ignore_ascii_case("application/ndjson")
        || media.eq_ignore_ascii_case("application/jsonl")
    {
        SummaryFraming::Ndjson
    } else if media.eq_ignore_ascii_case("application/json")
        || media.to_ascii_lowercase().ends_with("+json")
    {
        SummaryFraming::Json
    } else {
        SummaryFraming::Auto
    }
}

/// Appends one SSE `data:` line to the preview event buffer using the exact same per-event line
/// and byte caps as `crate::policy` (`MAX_SSE_EVENT_DATA_LINES` and `MAX_SSE_EVENT_BYTES`,
/// `[R12-HTTP-M3]`). Returns `false` if either limit would be exceeded, clearing the buffered
/// event so a policy-rejected event is never joined, parsed, or displayed.
fn push_preview_sse_data_line<'a>(
    data_lines: &mut Vec<&'a str>,
    event_bytes: &mut usize,
    data_val: &'a str,
) -> bool {
    if data_lines.len() >= crate::policy::MAX_SSE_EVENT_DATA_LINES {
        data_lines.clear();
        *event_bytes = 0;
        return false;
    }
    let sep = usize::from(!data_lines.is_empty());
    let next_bytes = event_bytes
        .saturating_add(data_val.len())
        .saturating_add(sep);
    if next_bytes > crate::policy::MAX_SSE_EVENT_BYTES {
        data_lines.clear();
        *event_bytes = 0;
        return false;
    }
    *event_bytes = next_bytes;
    data_lines.push(data_val);
    true
}

/// Extracts bounded SSE preview text and reports whether event-cap or per-event policy line/byte
/// cap truncation occurred (`truncation_conflict`), while model attribution & model-conflict
/// detection come authoritatively from `crate::policy::extract_response_model_and_effort_with_options`.
fn parse_sse_preview(body_no_bom: &[u8]) -> (String, bool) {
    let mut text = String::new();
    let mut text_chars = 0usize;
    let mut err_msg: Option<String> = None;
    let raw_text = String::from_utf8_lossy(body_no_bom);
    let mut sse_event_name: Option<&str> = None;
    let mut data_lines: Vec<&str> = Vec::new();
    let mut event_bytes = 0usize;
    let mut truncation_conflict = false;
    let mut event_count = 0usize;

    let flush_event = |event_name: Option<&str>,
                       data_lines: &mut Vec<&str>,
                       event_bytes: &mut usize,
                       truncation_conflict: &mut bool,
                       event_count: &mut usize,
                       text: &mut String,
                       text_chars: &mut usize,
                       err_msg: &mut Option<String>|
     -> bool {
        if data_lines.is_empty() {
            *event_bytes = 0;
            return false;
        }
        if data_lines.len() > crate::policy::MAX_SSE_EVENT_DATA_LINES
            || *event_bytes > crate::policy::MAX_SSE_EVENT_BYTES
        {
            // [R12-HTTP-M3] Defense-in-depth guard: never join, parse, or display an event that
            // violates policy's per-event line or byte limits.
            *truncation_conflict = true;
            data_lines.clear();
            *event_bytes = 0;
            return true;
        }
        let is_ordinary_sse_message_event = matches!(event_name, None | Some("") | Some("message"));
        if *event_count >= MAX_SUMMARY_EVENTS {
            // Check without allocating whether a real dispatched event (non-empty and not `[DONE]`)
            // fell past `MAX_SUMMARY_EVENTS` and therefore remained unexamined.
            let has_unexamined_payload = if data_lines.len() == 1 {
                let p = trim_json_whitespace(data_lines[0]);
                !p.is_empty() && !(is_ordinary_sse_message_event && p == "[DONE]")
            } else {
                let mut non_ws_lines = 0usize;
                let mut is_done_only = false;
                for &l in data_lines.iter() {
                    let t = trim_json_whitespace(l);
                    if !t.is_empty() {
                        non_ws_lines += 1;
                        is_done_only =
                            is_ordinary_sse_message_event && non_ws_lines == 1 && t == "[DONE]";
                    }
                }
                non_ws_lines > 0 && !is_done_only
            };
            data_lines.clear();
            *event_bytes = 0;
            if has_unexamined_payload {
                // [R9-HTTP-M5] At least one dispatched SSE event fell past MAX_SUMMARY_EVENTS;
                // invalidate model attribution and stop scanning while keeping bounded preview.
                *truncation_conflict = true;
                return true;
            }
            return false;
        }
        let joined = if data_lines.len() == 1 {
            None
        } else {
            Some(data_lines.join("\n"))
        };
        let payload = match joined.as_deref() {
            Some(s) => trim_json_whitespace(s),
            None => trim_json_whitespace(data_lines[0]),
        };
        if !payload.is_empty() && !(is_ordinary_sse_message_event && payload == "[DONE]") {
            *event_count += 1;
            // [R9-HTTP-M4] Parse each dispatched SSE payload ONCE as JSON (no per-line fallback)
            // and require a JSON object matching `policy.rs`.
            if let Ok(ev) = crate::policy::parse_json_str_no_duplicate_keys(payload)
                && ev.is_object()
            {
                apply_sse_summary_event(&ev, event_name, text, text_chars, err_msg);
            }
        }
        data_lines.clear();
        *event_bytes = 0;
        false
    };

    for line in split_sse_lines(&raw_text) {
        if line.is_empty() {
            let dispatched_event = sse_event_name.take();
            if flush_event(
                dispatched_event,
                &mut data_lines,
                &mut event_bytes,
                &mut truncation_conflict,
                &mut event_count,
                &mut text,
                &mut text_chars,
                &mut err_msg,
            ) {
                break;
            }
        } else if let Some(rest) = line.strip_prefix("event:") {
            sse_event_name = Some(rest.strip_prefix(' ').unwrap_or(rest));
        } else if line == "event" {
            sse_event_name = None;
        } else if let Some(rest) = line.strip_prefix("data:") {
            let data_val = rest.strip_prefix(' ').unwrap_or(rest);
            if !push_preview_sse_data_line(&mut data_lines, &mut event_bytes, data_val) {
                // [R12-HTTP-M3] Match `policy.rs`: reject immediately once an event exceeds
                // `MAX_SSE_EVENT_DATA_LINES` or `MAX_SSE_EVENT_BYTES` before joining or parsing.
                truncation_conflict = true;
                break;
            }
        } else if line == "data" {
            if !push_preview_sse_data_line(&mut data_lines, &mut event_bytes, "") {
                truncation_conflict = true;
                break;
            }
        }
    }
    // [R8-Pol-H1] Per WHATWG SSE dispatch rules, NEVER flush a pending `data:` buffer at EOF
    // when no terminating blank line arrived.

    if text.is_empty()
        && let Some(err) = err_msg
    {
        text = err;
    }
    (text, truncation_conflict)
}

fn parse_json_preview(body_no_bom: &[u8]) -> Option<String> {
    let v = crate::policy::parse_json_value_no_duplicate_keys(body_no_bom).ok()?;
    let mut text = String::new();
    let mut text_chars = 0usize;
    let mut err_msg: Option<String> = None;
    let mut visited_events = 0usize;
    extract_json_value_preview(
        &v,
        &mut text,
        &mut text_chars,
        &mut err_msg,
        &mut visited_events,
    );
    if text.is_empty()
        && let Some(err) = err_msg
    {
        text = err;
    }
    Some(text)
}

/// Strictly inspects an NDJSON body using LF / CRLF line framing (`[R10-HTTP-M5]`), rejecting bare
/// CR (`\r`) and trimming ONLY RFC 8259 ASCII JSON whitespace. Returns
/// `(preview_text, truncation_conflict, all_valid)`.
fn parse_ndjson_preview(body_no_bom: &[u8]) -> (String, bool, bool) {
    let Ok(raw_text) = std::str::from_utf8(body_no_bom) else {
        return (String::new(), false, false);
    };
    let mut err_msg: Option<String> = None;
    let mut ndjson_text = String::new();
    let mut ndjson_chars = 0usize;
    let mut event_count = 0usize;
    let mut truncation_conflict = false;
    let mut all_valid = true;

    for raw_line in split_ndjson_lines(raw_text) {
        if raw_line.contains('\r') {
            all_valid = false;
            break;
        }
        let trimmed = trim_json_whitespace(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        if event_count >= MAX_SUMMARY_EVENTS {
            // [R9-HTTP-M5] At least one non-empty NDJSON record fell past MAX_SUMMARY_EVENTS
            // and remained unexamined; invalidate model attribution while keeping bounded preview.
            truncation_conflict = true;
            break;
        }
        event_count += 1;
        match crate::policy::parse_json_str_no_duplicate_keys(trimmed) {
            Ok(ev) if ev.is_object() => {
                apply_sse_summary_event(
                    &ev,
                    None,
                    &mut ndjson_text,
                    &mut ndjson_chars,
                    &mut err_msg,
                );
            }
            _ => {
                all_valid = false;
                break;
            }
        }
    }

    if all_valid && event_count > 0 {
        let text = if ndjson_text.is_empty() {
            err_msg.unwrap_or_default()
        } else {
            ndjson_text
        };
        (text, truncation_conflict, true)
    } else {
        (String::new(), truncation_conflict, false)
    }
}

/// Extracts bounded preview text and truncation status from an RFC 7464 §2
/// `application/json-seq` response body (`RS = 0x1E`, `LF = 0x0A`) under [`MAX_SUMMARY_EVENTS`].
/// Authoritative model attribution, conflict detection, and recursive nested-array inspection are
/// delegated directly to [`crate::policy::extract_response_model_and_effort_with_options`] with
/// [`crate::policy::ResponseBodyFraming::JsonSeq`] (`[R10-HTTP-M6 / R11-HTTP-M2 / R11-HTTP-M3]`).
fn parse_json_seq_preview(body_no_bom: &[u8]) -> (String, bool) {
    let Ok(raw_text) = std::str::from_utf8(body_no_bom) else {
        return (String::new(), false);
    };
    let Some(first_rs) = raw_text.find('\x1e') else {
        return (String::new(), false);
    };
    let mut text = String::new();
    let mut text_chars = 0usize;
    let mut err_msg: Option<String> = None;
    let mut event_count = 0usize;
    let mut truncation_conflict = false;

    for segment in raw_text[first_rs + 1..].split('\x1e') {
        // RFC 7464 §2 / §2.2: every complete JSON-seq record ends with ASCII LF (`\n`).
        // Truncated records lacking a terminating LF are ignored.
        let Some(without_lf) = segment.strip_suffix('\n') else {
            continue;
        };
        let trimmed = trim_json_whitespace(without_lf);
        if trimmed.is_empty() {
            continue;
        }
        if event_count >= MAX_SUMMARY_EVENTS {
            truncation_conflict = true;
            break;
        }
        event_count += 1;
        if let Ok(ev) = crate::policy::parse_json_str_no_duplicate_keys(trimmed) {
            let mut visited = 0usize;
            extract_json_value_preview(&ev, &mut text, &mut text_chars, &mut err_msg, &mut visited);
        }
    }

    if text.is_empty()
        && let Some(err) = err_msg
    {
        text = err;
    }
    (text, truncation_conflict)
}

fn summarize_response_body(content_type: &str, body: &[u8]) -> ResponseSummary {
    let body_no_bom = body.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(body);
    let framing = summary_framing_from_content_type(content_type);

    let (text, truncation_conflict, all_valid) = match framing {
        SummaryFraming::Sse => {
            let (text, trunc) = parse_sse_preview(body_no_bom);
            (text, trunc, true)
        }
        SummaryFraming::Ndjson => parse_ndjson_preview(body_no_bom),
        SummaryFraming::JsonSeq => {
            let (text, trunc) = parse_json_seq_preview(body_no_bom);
            (text, trunc, true)
        }
        SummaryFraming::Json => (parse_json_preview(body_no_bom).unwrap_or_default(), false, true),
        SummaryFraming::Auto => {
            let stream_cow = match std::str::from_utf8(body_no_bom) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => String::from_utf8_lossy(body_no_bom),
            };
            // [R10-HTTP-M4] Share the policy parser's SSE preamble detection (comments `:`, blank
            // lines, `id:`, `retry:`, `event:`, `data:`) so valid SSE streams with preambles still
            // populate previews and run the event-cap truncation check.
            if crate::policy::looks_like_sse_stream_text(stream_cow.as_ref()) {
                let (text, trunc) = parse_sse_preview(body_no_bom);
                (text, trunc, true)
            } else if let Some(text) = parse_json_preview(body_no_bom) {
                (text, false, true)
            } else if body_no_bom.starts_with(&[0x1e]) {
                let (text, trunc) = parse_json_seq_preview(body_no_bom);
                (text, trunc, true)
            } else if body_no_bom.contains(&b'\n') {
                parse_ndjson_preview(body_no_bom)
            } else {
                (String::new(), false, true)
            }
        }
    };

    // [R12-HTTP-M2] Once bounded preview extraction latches truncation/conflict (e.g. >16,384
    // SSE/NDJSON/JSON-seq records or an SSE event exceeding policy's line/byte limits), summary
    // model attribution is already disqualified; return immediately instead of re-parsing the
    // entire body through `policy::extract_response_model_and_effort_with_options`.
    if truncation_conflict {
        return ResponseSummary {
            model: None,
            model_conflict: true,
            text,
        };
    }

    // [R10-HTTP-H1 / M3 / R11-HTTP-M2 / M3] Derive `response_model` and `response_model_conflict`
    // strictly from the authoritative policy parser (including shared `ResponseBodyFraming::JsonSeq`
    // with recursive nested-array inspection) combined with the bounded summary truncation flag.
    let policy_framing = match framing {
        SummaryFraming::Sse => crate::policy::ResponseBodyFraming::Sse,
        SummaryFraming::Ndjson => crate::policy::ResponseBodyFraming::Ndjson,
        SummaryFraming::JsonSeq => crate::policy::ResponseBodyFraming::JsonSeq,
        SummaryFraming::Json => crate::policy::ResponseBodyFraming::Json,
        SummaryFraming::Auto => crate::policy::ResponseBodyFraming::Auto,
    };
    let policy_info =
        crate::policy::extract_response_model_and_effort_with_options(body, policy_framing, false);
    let model_conflict = policy_info.model_conflict.is_some();
    let model = if model_conflict || !all_valid {
        None
    } else {
        policy_info.raw_model
    };
    ResponseSummary {
        model,
        model_conflict,
        text,
    }
}

#[cfg(test)]
fn response_model_text(content_type: &str, body: &[u8]) -> (Option<String>, String) {
    let summary = summarize_response_body(content_type, body);
    (summary.model, summary.text)
}

// ============================================================================
// Content-Encoding decoding (zstd + pure-Rust RFC 1952 gzip / RFC 1951 DEFLATE)
// ============================================================================

pub(crate) fn content_encoding_tokens(
    value: &str,
) -> impl DoubleEndedIterator<Item = &str> + Clone {
    value
        .split(',')
        .map(trim_http_ows)
        .filter(|token| !token.is_empty())
}

fn decode_content_encoding<'a>(
    body: &'a [u8],
    content_encoding: Option<&str>,
) -> Result<Cow<'a, [u8]>> {
    let Some(enc) = content_encoding.filter(|_| !body.is_empty()) else {
        return Ok(Cow::Borrowed(body));
    };
    let tokens = content_encoding_tokens(enc).filter(|t| !t.eq_ignore_ascii_case("identity"));
    let non_identity = tokens.clone().count();
    if non_identity > MAX_CONTENT_ENCODING_LAYERS {
        bail!(
            "Content-Encoding exceeds maximum stacked layers ({non_identity} > {MAX_CONTENT_ENCODING_LAYERS})"
        );
    }

    // RFC 9110 §8.4 lists codings in the order applied. Decode outermost first.
    let mut current = Cow::Borrowed(body);
    for coding in tokens.rev() {
        let decoded = if coding.eq_ignore_ascii_case("zstd") {
            zstd_decode_bounded(&current, MAX_DECOMPRESSED_BYTES).context("zstd decode body")?
        } else if coding.eq_ignore_ascii_case("gzip") || coding.eq_ignore_ascii_case("x-gzip") {
            gunzip(&current).context("gzip decode body")?
        } else {
            let other = coding.to_ascii_lowercase();
            bail!(
                "unsupported Content-Encoding {other:?}; only identity, gzip/x-gzip, and zstd are supported"
            );
        };
        current = Cow::Owned(decoded);
    }
    Ok(current)
}

/// Pure-Rust RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor (handles stored, fixed,
/// dynamic Huffman blocks, multi-member streams with isolated member windows, FHCRC,
/// and IEEE CRC-32 + ISIZE verification).
pub(crate) fn gunzip(data: &[u8]) -> Result<Vec<u8>> {
    decode_gzip(data, MAX_DECOMPRESSED_BYTES, |_| Ok(()))
}

/// Enforce one output budget across members. The caller can inspect nonempty wrapper
/// fields in wire order and charge them against a separate, cross-layer metadata budget.
pub(crate) fn decode_gzip(
    data: &[u8],
    max_bytes: usize,
    mut on_metadata: impl FnMut(&[u8]) -> Result<()>,
) -> Result<Vec<u8>> {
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
            if xlen != 0 {
                on_metadata(&data[pos..pos + xlen])?;
            }
            pos += xlen;
        }
        for (flag, field) in [(0x08, "FNAME"), (0x10, "FCOMMENT")] {
            if flg & flag != 0 {
                let nul = data[pos..]
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| anyhow::anyhow!("unterminated gzip {field}"))?;
                if nul != 0 {
                    on_metadata(&data[pos..pos + nul])?;
                }
                pos += nul + 1;
            }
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
        let consumed = inflate_raw(&data[pos..], &mut all_out, max_bytes)?;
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

pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum HuffmanTableKind {
    /// RFC 1951 code-length alphabet (19 symbols). MUST be complete (`left == 0`, non-empty).
    CodeLength,
    /// RFC 1951 literal/length alphabet. MUST be complete except permitted single-symbol 1-bit table.
    LitLen,
    /// RFC 1951 distance alphabet. MUST be complete except permitted single-symbol 1-bit table
    /// or all-zero unused distance table (matching zlib `inftrees.c`).
    Distance,
}

struct HuffmanTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8], kind: HuffmanTableKind) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                bail!("DEFLATE Huffman code length > 15");
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let max_len = (1..=15).rev().find(|&l| counts[l] > 0).unwrap_or(0);
        let mut left: i32 = 1;
        for len in 1..=max_len {
            left = (left << 1) - (counts[len] as i32);
            if left < 0 {
                bail!("oversubscribed DEFLATE Huffman tree");
            }
        }
        // Validate code-space completeness by DEFLATE alphabet type (matching zlib `inftrees.c`).
        match kind {
            HuffmanTableKind::CodeLength => {
                if max_len == 0 || left != 0 {
                    bail!("incomplete DEFLATE code-length Huffman tree");
                }
            }
            HuffmanTableKind::LitLen => {
                if max_len == 0 || (left != 0 && !(max_len == 1 && counts[1] == 1)) {
                    bail!("incomplete DEFLATE literal/length Huffman tree");
                }
            }
            HuffmanTableKind::Distance => {
                if max_len > 0 && left != 0 && !(max_len == 1 && counts[1] == 1) {
                    bail!("incomplete DEFLATE distance Huffman tree");
                }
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
        if self.symbols.is_empty() {
            bail!("DEFLATE attempt to decode from empty Huffman table");
        }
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
            HuffmanTable::from_lengths(&ll, HuffmanTableKind::LitLen)
                .expect("valid RFC 1951 fixed litlen table"),
            HuffmanTable::from_lengths(&dl, HuffmanTableKind::Distance)
                .expect("valid RFC 1951 fixed dist table"),
        )
    })
}

fn inflate_raw(input: &[u8], out: &mut Vec<u8>, max_bytes: usize) -> Result<usize> {
    // Back-references must stay within this member even when appending to prior output.
    let member_start = out.len();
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
                    .is_none_or(|n| n > max_bytes)
                {
                    bail!("DEFLATE output exceeds limit ({max_bytes} B)");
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
                    let cl_table =
                        HuffmanTable::from_lengths(&cl_lengths, HuffmanTableKind::CodeLength)?;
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
                        HuffmanTable::from_lengths(&lengths[..hlit], HuffmanTableKind::LitLen)?,
                        HuffmanTable::from_lengths(&lengths[hlit..], HuffmanTableKind::Distance)?,
                    );
                    (&dynamic_tables.0, &dynamic_tables.1)
                };

                loop {
                    let sym = litlen_table.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len().checked_add(1).is_none_or(|n| n > max_bytes) {
                            bail!("DEFLATE output exceeds limit ({max_bytes} B)");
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
                        if out.len().checked_add(length).is_none_or(|n| n > max_bytes) {
                            bail!("DEFLATE output exceeds limit ({max_bytes} B)");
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
    fn identity_responses_borrow_the_input() {
        for encoding in [None, Some(""), Some("Identity, identity")] {
            assert!(matches!(
                decode_content_encoding(b"plain", encoding),
                Ok(Cow::Borrowed(_))
            ));
        }
    }

    #[test]
    fn typed_matcher_resets_hits_and_decoded_scratch_between_events() {
        let secrets = [TypedSecretSlice {
            header_name: "x-token",
            value: b"ripple791",
        }];
        let mut matcher = TypedSecretLeakMatcher::new(&secrets).unwrap();
        let probes: &[&[u8]] = &[
            b"ripple791",
            b"ripple%37%39%31",
            br"ripple\u0037\u0039\u0031",
            br"ripple\u002537%39%31",
        ];
        for &probe in probes {
            let hits = matcher.scan(&[("header", probe)]);
            assert!(!hits.is_empty());
            assert_eq!(
                hits,
                scan_for_typed_secret_leaks(&[("header", probe)], &secrets)
            );
            assert!(matcher.decoded.is_empty());
            assert!(matcher.scan(&[("event", br"clear%20\u0020")]).is_empty());
            assert_eq!(matcher.scan(&[("header", probe)]), hits);
        }
    }

    #[test]
    fn sandbox_huffman_alphabet_completeness() {
        // A6-M17: DEFLATE Huffman table completeness matching zlib `inftrees.c`.
        // - Code-length table: must be complete (even single 1-bit symbol is rejected).
        assert!(HuffmanTable::from_lengths(&[1, 0, 0], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[0, 0, 0], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 1, 0], HuffmanTableKind::CodeLength).is_ok());
        assert!(HuffmanTable::from_lengths(&[2, 2, 2, 0], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 2, 2, 2], HuffmanTableKind::CodeLength).is_ok());

        // - LitLen table: allows single 1-bit symbol (e.g. EOB only), rejects empty and incomplete max>1.
        assert!(HuffmanTable::from_lengths(&[1], HuffmanTableKind::LitLen).is_ok());
        assert!(HuffmanTable::from_lengths(&[0, 0], HuffmanTableKind::LitLen).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 2, 0], HuffmanTableKind::LitLen).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 2, 2], HuffmanTableKind::LitLen).is_ok());

        // - Dist table: allows unused all-zero table AND single 1-bit symbol, rejects incomplete max>1.
        let empty_dist = HuffmanTable::from_lengths(&[0, 0], HuffmanTableKind::Distance)
            .expect("unused empty distance table must be permitted");
        let mut br = BitReader::new(&[0u8; 4]);
        assert!(empty_dist.decode(&mut br).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 0], HuffmanTableKind::Distance).is_ok());
        assert!(HuffmanTable::from_lengths(&[2, 0], HuffmanTableKind::Distance).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 2, 2], HuffmanTableKind::Distance).is_err());
    }

    #[test]
    fn gemini_preview_uses_visible_parts_of_primary_model_candidate() {
        let response = r#"{"candidates":[{"content":{"parts":[{},{"text":"pine"},{"thought":true,"text":"skip"},{"text":"cone"}]}},{"content":{"parts":[{"text":"other"}]}}]}"#;
        let wrapped = format!(r#"{{"response":{response}}}"#);
        for json in [response, &wrapped] {
            assert_eq!(
                response_model_text("application/json", json.as_bytes()).1,
                "pinecone"
            );
            let sse = format!("data: {json}\n\n");
            assert_eq!(
                response_model_text("text/event-stream", sse.as_bytes()).1,
                "pinecone"
            );
        }
        let reordered = br#"{"candidates":[{"index":2,"content":{"parts":[{"text":"other"}]}},{"index":0,"content":{"role":"model","parts":[{"text":"fern"}]}}]}"#;
        assert_eq!(response_model_text("application/json", reordered).1, "fern");
        let user = br#"{"candidates":[{"content":{"role":"user","parts":[{"text":"skip"}]}}]}"#;
        assert!(response_model_text("application/json", user).1.is_empty());
    }

    #[test]
    fn v041_rotating_cookie_and_bearer_credentials_share_needles_but_keep_all_sources() {
        let mut headers = Vec::new();
        let mut tokens = Vec::new();
        for rotation in 0..36 {
            let token = format!("fired-{rotation:04}-{}", "1c9ac5a1".repeat(24));
            let sig = format!("signature{rotation:04}{}", "bead".repeat(40));
            let jwt = format!("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmaXh0dXJlIn0.{sig}");
            headers.push(("cookie", format!("__cf_bm={token}; session_token={jwt}")));
            headers.push((
                "set-cookie",
                format!("__cf_bm={token}; Secure; HttpOnly; Path=/"),
            ));
            headers.push(("authorization", format!("Bearer {jwt}")));
            tokens.push((token, jwt));
        }
        let secrets: Vec<_> = headers
            .iter()
            .map(|(h, v)| TypedSecretSlice {
                header_name: h,
                value: v.as_bytes(),
            })
            .collect();
        assert!(
            scan_for_typed_secret_leaks(&[("clean", b"published pottery instructions")], &secrets)
                .is_empty()
        );
        let labeled: Vec<_> = tokens
            .iter()
            .enumerate()
            .flat_map(|(i, (t, j))| {
                [
                    (format!("cookie-{i}"), t.as_bytes()),
                    (format!("jwt-{i}"), j.as_bytes()),
                ]
            })
            .collect();
        let probes: Vec<_> = labeled
            .iter()
            .map(|(label, value)| (label.as_str(), *value))
            .collect();
        let leaks = scan_for_typed_secret_leaks(&probes, &secrets);
        for i in 0..tokens.len() {
            for (label, index) in [
                ("cookie", 3 * i),
                ("cookie", 3 * i + 1),
                ("jwt", 3 * i),
                ("jwt", 3 * i + 2),
            ] {
                assert!(leaks.contains(&format!("{label}-{i}: leaked secret #{index} (raw)")));
            }
        }
        assert!(leaks.iter().all(|msg| !msg.contains("budget")));
    }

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
    fn owned_body_delta_moves_raw_and_checks_encoded_payloads() -> Result<()> {
        let raw = vec![0x7a; 4096];
        let ptr = raw.as_ptr();
        let moved = decode_body_delta_owned(None, BodyPayload::Raw(raw))?;
        assert_eq!(moved.as_ptr(), ptr);
        let compressed = BodyPayload::ZstdFull(zstd::encode_all(moved.as_slice(), 1)?);
        assert_eq!(*decode_body_delta_owned(None, compressed)?, *moved);
        let delta = BodyPayload::PrefixSuffixDelta {
            prev_body_sha256: Sha256::digest(moved.as_slice()).into(),
            prefix_len: 12,
            suffix_len: 4,
            middle_zstd: false,
            middle: vec![0x71; 3],
        };
        assert!(decode_body_delta_owned(None, delta.clone()).is_err());
        assert!(decode_body_delta_owned(Some(b"mismatch"), delta.clone()).is_err());
        let expected = decode_body_delta(Some(&moved), &delta)?;
        assert_eq!(*decode_body_delta_owned(Some(&moved), delta)?, expected);
        Ok(())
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
    fn response_summary_transfers_only_complete_validated_wire() -> Result<()> {
        let wire = b"HTTP/1.1 103 Early Hints\r\n\r\n\
                     HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
                     2;x=y\r\n{}\r\n0\r\nX-Result: ready\r\n\r\n";
        let mut tracker = HttpResponseStreamTracker::new();
        for (i, part) in wire.chunks(3).enumerate() {
            tracker.feed(part)?;
            assert_eq!(tracker.total_wire_bytes(), i * 3 + part.len());
        }
        assert_eq!(tracker.parsed_summary()?.body, b"{}");

        let allocation = tracker.raw_bytes().as_ptr();
        let ResponseFraming::Chunked(st) = &tracker.framing else {
            panic!("expected chunked response");
        };
        let body_allocation = st.decoded_body.as_ptr();
        let (_, immediate) = tracker.clone().into_summary_and_body(false)?;
        assert_eq!(&*immediate, b"{}");
        assert!(immediate.into_wire().is_empty());
        let (_, body) = tracker.into_summary_and_body(true)?;
        assert_eq!(body.as_ptr(), body_allocation);
        assert_eq!(&*body, b"{}");
        let retained = body.into_wire();
        assert_eq!(retained.as_ptr(), allocation);
        assert_eq!(retained.as_slice(), wire);

        let mut partial = HttpResponseStreamTracker::new();
        partial.feed(&wire[..wire.len() - 1])?;
        assert!(partial.clone().into_summary_and_body(true).is_err());
        assert!(partial.feed(b"\nextra").is_err());
        assert!(partial.into_summary_and_body(true).is_err());
        Ok(())
    }

    #[test]
    fn response_summary_borrows_fixed_and_eof_wire_bodies() -> Result<()> {
        for framing in ["Content-Length: 2", "Connection: close"] {
            let wire =
                format!("HTTP/1.1 103 Early Hints\r\n\r\nHTTP/1.1 200 OK\r\n{framing}\r\n\r\n{{}}");
            let mut tracker = HttpResponseStreamTracker::new();
            tracker.feed(wire.as_bytes())?;
            if !tracker.is_complete() {
                tracker.mark_eof();
            }
            let ptr = tracker.raw_bytes()[wire.len() - 2..].as_ptr();
            let (metadata, body) = tracker.into_summary_and_body(true)?;
            assert_eq!(metadata.status_code, 200);
            assert!(metadata.body.is_empty());
            assert_eq!(body.as_ptr(), ptr);
            assert_eq!(&*body, b"{}");
            assert_eq!(body.into_wire().as_slice(), wire.as_bytes());
        }
        Ok(())
    }

    #[test]
    fn response_summary_decodes_chunked_body_before_releasing_wire() -> Result<()> {
        let compressed = zstd::encode_all(&b"{}"[..], 1)?;
        let mut wire = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Encoding: zstd\r\n\r\n{:x}\r\n",
            compressed.len()
        )
        .into_bytes();
        let data_start = wire.len();
        wire.extend_from_slice(&compressed);
        wire.extend_from_slice(b"\r\n0\r\n\r\n");
        let mut tracker = HttpResponseStreamTracker::new();
        tracker.feed(&wire)?;
        let (_, immediate) = tracker.clone().into_summary_and_body(false)?;
        assert_eq!(&*immediate, b"{}");
        assert!(immediate.into_wire().is_empty());
        let (_, body) = tracker.into_summary_and_body(true)?;
        assert_eq!(&*body, b"{}");
        assert_eq!(body.into_wire().as_slice(), wire);

        wire[data_start] ^= 1;
        let mut malformed = HttpResponseStreamTracker::new();
        malformed.feed(&wire)?;
        assert!(malformed.parsed_summary().is_err());
        assert!(malformed.into_summary_and_body(true).is_err());
        Ok(())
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
    fn bounded_zstd_checks_all_frames_in_the_input_slice() -> Result<()> {
        let first = vec![0x1a; 16_385];
        let last = vec![0x3b; 16_383];
        let mut encoded = zstd::encode_all(first.as_slice(), 1)?;
        encoded.extend(zstd::encode_all(last.as_slice(), 1)?);
        let expected = [first, last].concat();
        assert_eq!(zstd_decode_bounded(&encoded, expected.len())?, expected);
        assert!(zstd_decode_bounded(&encoded, expected.len() - 1).is_err());
        encoded.pop();
        assert!(zstd_decode_bounded(&encoded, expected.len()).is_err());
        Ok(())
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
            decode_content_encoding(&zstd_wrapped, Some("gzip, zstd"))
                .unwrap()
                .as_ref(),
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

    #[test]
    fn test_r3_extract_secret_response_header_values_underscore_normalization() {
        let extracted = extract_secret_response_header_values(&[
            ("content_type".into(), "application/json".into()),
            ("cf_ray".into(), "8f1234-SFO".into()),
            ("x_custom_benign".into(), "public_val".into()),
            ("set_cookie".into(), "session=SecretUnderscoreCookie123; HttpOnly".into()),
            ("Anthropic_Organization_Id".into(), "org_under_1".into()),
            ("anthropic_workspace_id".into(), "ws_under_2".into()),
            ("OpenAI_Organization".into(), "org_oai_3".into()),
            ("openai_project".into(), "proj_oai_4".into()),
            ("x_codex_turn_state".into(), "turn_under_5".into()),
            ("X_Codex-Turn_State".into(), "turn_under_5".into()), // mixed sep duplicate
            ("Authorization".into(), "Bearer resp_under_6".into()),
            ("Sec_WebSocket_Protocol".into(), "realtime, openai-insecure-api-key.sk-ws-under-7".into()),
            ("openai_project".into(), "   ".into()), // empty after OWS trim
        ]);
        assert_eq!(extracted.len(), 8);
        assert!(extracted.contains(&b"session=SecretUnderscoreCookie123; HttpOnly".to_vec()));
        assert!(extracted.contains(&b"org_under_1".to_vec()));
        assert!(extracted.contains(&b"ws_under_2".to_vec()));
        assert!(extracted.contains(&b"org_oai_3".to_vec()));
        assert!(extracted.contains(&b"proj_oai_4".to_vec()));
        assert!(extracted.contains(&b"turn_under_5".to_vec()));
        assert!(extracted.contains(&b"Bearer resp_under_6".to_vec()));
        assert!(extracted.contains(&b"realtime, openai-insecure-api-key.sk-ws-under-7".to_vec()));
    }

    #[test]
    fn test_r4_extract_secret_response_header_values_auth_alignment() {
        let headers: Vec<(String, String)> = vec![
            ("Proxy-Authorization".into(), "Basic cHJveHk6c2VjcmV0".into()),
            ("proxy_authorization".into(), "Basic cHJveHk6c2VjcmV0".into()), // duplicate via underscore
            ("X-API-Key".into(), "sk-ant-resp-key-123".into()),
            ("x_api_key".into(), "  sk-ant-resp-key-456\t".into()),
            ("X-Goog-Api-Key".into(), "AIzaSyRespSecret789".into()),
            ("x_goog_api_key".into(), "   ".into()), // empty after OWS trim
            ("ChatGPT-Account-Id".into(), "acct_secret_abc".into()),
            ("chatgpt_account_id".into(), "acct_secret_def".into()),
            ("Cookie".into(), "session=cookie_secret_xyz".into()),
            ("Content-Type".into(), "application/json".into()),
            ("X-Custom-Header".into(), "public-value".into()),
        ];

        for (name, _) in &headers[..9] {
            assert!(
                is_secret_response_header(name),
                "header {name:?} must be classified as secret by is_secret_response_header"
            );
        }

        let extracted = extract_secret_response_header_values(&headers);
        assert_eq!(extracted.len(), 7);
        assert!(extracted.contains(&b"Basic cHJveHk6c2VjcmV0".to_vec()));
        assert!(extracted.contains(&b"sk-ant-resp-key-123".to_vec()));
        assert!(extracted.contains(&b"sk-ant-resp-key-456".to_vec()));
        assert!(extracted.contains(&b"AIzaSyRespSecret789".to_vec()));
        assert!(extracted.contains(&b"acct_secret_abc".to_vec()));
        assert!(extracted.contains(&b"acct_secret_def".to_vec()));
        assert!(extracted.contains(&b"session=cookie_secret_xyz".to_vec()));
    }

    #[test]
    fn test_a5_h1_secret_candidate_linear_and_fail_closed_budgets() {
        // 1. Adversarial 16 KiB repeated `sk-` token must NOT trigger quadratic copying or OOM.
        let repeated_sk = b"sk-".repeat(5400); // 16,200 bytes
        let cands = extract_secret_candidates(&repeated_sk);
        assert!(
            !cands.budget_exceeded,
            "single repeated sk- token should extract cleanly in O(N) without blowing budget"
        );
        assert!(cands.items.len() <= 16, "unexpected candidate blowup: {}", cands.items.len());
        assert!(cands.total_bytes <= MAX_SECRET_CANDIDATE_TOTAL_BYTES);
        assert!(
            scan_for_secret_leaks(&[("clean", b"nothing sensitive here")], &[&repeated_sk]).is_empty()
        );
        assert!(
            !scan_for_secret_leaks(&[("leak", b"prefix sk-sk-sk-sk- leaked")], &[&repeated_sk])
                .is_empty()
        );

        // 2. Exceeding MAX_SECRET_CANDIDATES (256) fails closed with a budget-overflow hit.
        let mut many_cookies = String::new();
        for i in 0..(MAX_SECRET_CANDIDATES + 20) {
            if i > 0 {
                many_cookies.push_str("; ");
            }
            many_cookies.push_str(&format!("k{i}=SecretVal_{i:06}"));
        }
        let overflow_cands = extract_secret_candidates(many_cookies.as_bytes());
        assert!(overflow_cands.budget_exceeded);
        assert!(overflow_cands.items.len() <= MAX_SECRET_CANDIDATES);
        let hits = scan_for_secret_leaks(&[("clean", b"innocent")], &[many_cookies.as_bytes()]);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("budget exceeded"), "unexpected hit: {hits:?}");
        assert!(!hits[0].contains("SecretVal_"));

        // 3. Exceeding MAX_SECRET_CANDIDATE_TOTAL_BYTES (64 KiB) fails closed.
        let huge_secret = vec![b'A'; MAX_SECRET_CANDIDATE_TOTAL_BYTES + 32];
        let huge_hits = scan_for_secret_leaks(&[("clean", b"innocent")], &[&huge_secret]);
        assert_eq!(huge_hits.len(), 1);
        assert!(huge_hits[0].contains("budget exceeded"));

        // 4. Raw candidates <= 64 KiB whose encoded needles exceed MAX_ENCODED_CANDIDATE_BYTES
        //    (1 MiB) fail closed cleanly without unbounded allocation.
        let big_enc_secret = vec![b'&'; 60 * 1024]; // 60 KiB raw -> >1 MiB after hex + b64 + url + json
        let enc_cands = extract_secret_candidates(&big_enc_secret);
        assert!(!enc_cands.budget_exceeded);
        let enc_hits = scan_for_secret_leaks(&[("clean", b"innocent")], &[&big_enc_secret]);
        assert_eq!(enc_hits.len(), 1);
        assert!(enc_hits[0].contains("encoded needle budget exceeded"));

        // 5. Realistic multi-JWT Codex session (staged id_token + staged access_token + duplicate
        //    live Authorization Bearer access_token + refresh_token) deduplicates across secrets
        //    without overflowing the encoded needle budget, while still catching leaks of every token.
        let b64url = |raw: &[u8]| {
            String::from_utf8(base64_encode_standard(raw))
                .unwrap()
                .replace('+', "-")
                .replace('/', "_")
                .trim_end_matches('=')
                .to_string()
        };
        let jwt_hdr = b64url(br#"{"alg":"RS256","typ":"JWT","kid":"kid-live-1"}"#);
        let id_payload = format!(
            r#"{{"sub":"user-live-999","email":"alice@example.org","aud":"codex-cli","pad":"{}"}}"#,
            "A".repeat(1200)
        );
        let access_payload = format!(
            r#"{{"sub":"user-live-999","email":"alice@example.org","scope":"openid profile","pad":"{}"}}"#,
            "B".repeat(1100)
        );
        let id_jwt = format!(
            "{}.{}.{}",
            jwt_hdr,
            b64url(id_payload.as_bytes()),
            "I".repeat(340)
        );
        let access_jwt = format!(
            "{}.{}.{}",
            jwt_hdr,
            b64url(access_payload.as_bytes()),
            "X".repeat(340)
        );
        let bearer_access = format!("Bearer {access_jwt}");
        let refresh_tok = "rt_live_refresh_token_0123456789abcdefghijklmnopqrstuvwxyz";
        let live_secrets = [
            TypedSecretSlice {
                header_name: "oauth-id-token",
                value: id_jwt.as_bytes(),
            },
            TypedSecretSlice {
                header_name: "oauth-access-token",
                value: access_jwt.as_bytes(),
            },
            TypedSecretSlice {
                header_name: "authorization",
                value: bearer_access.as_bytes(),
            },
            TypedSecretSlice {
                header_name: "oauth-refresh-token",
                value: refresh_tok.as_bytes(),
            },
        ];
        assert!(
            scan_for_typed_secret_leaks(&[("clean", b"hello world")], &live_secrets).is_empty(),
            "realistic staged + live Codex JWTs must fit cleanly inside encoded needle budget"
        );
        assert!(
            !scan_for_typed_secret_leaks(
                &[("leak", format!("echo {refresh_tok}").as_bytes())],
                &live_secrets
            )
            .is_empty(),
            "staged refresh token leak must still be detected"
        );
        assert!(
            !scan_for_typed_secret_leaks(
                &[("leak", format!("echo {}", &"I".repeat(340)).as_bytes())],
                &live_secrets
            )
            .is_empty(),
            "staged id_token signature leak must still be detected"
        );
    }

    #[test]
    fn test_a5_m2_unified_credential_response_header_predicate() {
        let cred_headers = [
            "Authorization",
            "Proxy-Authorization",
            "X-API-Key",
            "API-Key",
            "api_key",
            "ApiKey",
            "X-Goog-Api-Key",
            "X-Goog-User-Project",
            "x_goog_user_project",
            "Cookie",
            "Set-Cookie",
            "OpenAI-Organization",
            "OpenAI-Project",
            "Anthropic-Organization-Id",
            "Anthropic-Workspace-Id",
            "ChatGPT-Account-Id",
            "X-Codex-Turn-State",
            "Sec-WebSocket-Protocol",
        ];
        let pairs: Vec<(String, String)> = cred_headers
            .iter()
            .enumerate()
            .map(|(i, &h)| (h.to_string(), format!("cred_val_{i:04}")))
            .collect();
        for (name, _) in &pairs {
            assert!(
                is_secret_response_header(name),
                "A5-M2: is_secret_response_header must classify {name:?} as secret"
            );
        }
        let extracted = extract_secret_response_header_values(&pairs);
        assert_eq!(extracted.len(), cred_headers.len());
        for (_, val) in &pairs {
            assert!(extracted.contains(&val.as_bytes().to_vec()));
        }

        // Non-credential secret headers remain redacted by is_secret_response_header
        // without being extracted as credential scan needles.
        for non_cred in ["cf-ray", "x-request-id", "anthropic-ratelimit-tokens-limit"] {
            assert!(is_secret_response_header(non_cred));
            assert!(
                extract_secret_response_header_values(&[(non_cred.into(), "val_123456".into())])
                    .is_empty()
            );
        }
    }

    #[test]
    fn test_a5_m3_oauth_code_and_code_verifier_query_rejection() {
        for benign in [
            "/v1/messages?encode=true&codec=json&opcode=1",
            "/v1/messages?country_code=US",
        ] {
            assert!(
                check_no_sensitive_query_params(benign).is_ok(),
                "benign query {benign:?} should remain allowed"
            );
        }

        let sensitive_cases = [
            ("/oauth/callback?code=SUPER_SECRET_OAUTH_CODE_999", "SUPER_SECRET_OAUTH_CODE_999"),
            ("/oauth/callback?CODE=SUPER_SECRET_OAUTH_CODE_999", "SUPER_SECRET_OAUTH_CODE_999"),
            ("/oauth/callback?%63%6f%64%65=SUPER_SECRET_OAUTH_CODE_999", "SUPER_SECRET_OAUTH_CODE_999"),
            ("/oauth/token?code_verifier=SUPER_SECRET_PKCE_VERIFIER_888", "SUPER_SECRET_PKCE_VERIFIER_888"),
            ("/oauth/token?Code_Verifier=SUPER_SECRET_PKCE_VERIFIER_888", "SUPER_SECRET_PKCE_VERIFIER_888"),
            ("/oauth/token?%63ode_%76erifier=SUPER_SECRET_PKCE_VERIFIER_888", "SUPER_SECRET_PKCE_VERIFIER_888"),
            ("/oauth/token?code-verifier=SUPER_SECRET_PKCE_VERIFIER_888", "SUPER_SECRET_PKCE_VERIFIER_888"),
            ("/v1/messages?sk-proj-baresecret999888", "sk-proj-baresecret999888"),
        ];
        for (target, secret_val) in sensitive_cases {
            let err = check_no_sensitive_query_params(target)
                .expect_err(&format!("A5-M3: must reject {target:?}"));
            let msg = format!("{err:#}");
            assert!(
                !msg.contains(secret_val),
                "A5-M3: error message MUST NOT echo secret parameter value: {msg}"
            );
        }
    }

    #[test]
    fn test_a5_m7_l2_streaming_multiline_sse_summary_and_caps() {
        // 1. Multi-line SSE JSON with CRLF, LF, and standalone CR delimiters.
        let multiline_cr_sse = concat!(
            "event: message_start\r",
            "data: {\r",
            "data: \"type\": \"message_start\",\r",
            "data: \"message\": {\"model\": \"claude-opus-5-5\"}\r",
            "data: }\r",
            "\r",
            "event: content_block_delta\r\n",
            "data: {\r\n",
            "data: \"type\": \"content_block_delta\",\r\n",
            "data: \"delta\": {\"text\": \"Hello \"}\r\n",
            "data: }\r\n",
            "\r\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"world!\"}}\n",
            "\n",
        );
        let (model, text) = response_model_text("text/event-stream", multiline_cr_sse.as_bytes());
        assert_eq!(model.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(text, "Hello world!");

        // 2. Preview is incrementally bounded to PREVIEW_MAX_CHARS.
        let mut long_sse = String::from(
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        for _ in 0..100 {
            long_sse.push_str("data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"0123456789\"}}\n\n");
        }
        let (m2, preview2) = response_model_text("text/event-stream", long_sse.as_bytes());
        assert_eq!(m2.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(preview2.chars().count(), PREVIEW_MAX_CHARS);

        // 3. Aggregate event budget (MAX_SUMMARY_EVENTS) stops parsing beyond cap.
        let mut noisy_sse = String::with_capacity((MAX_SUMMARY_EVENTS + 10) * 16);
        for _ in 0..MAX_SUMMARY_EVENTS {
            noisy_sse.push_str("data: {}\n\n");
        }
        noisy_sse.push_str("data: {\"type\":\"message_start\",\"message\":{\"model\":\"late-model\"}}\n\n");
        let (late_model, _) = response_model_text("text/event-stream", noisy_sse.as_bytes());
        assert_eq!(
            late_model, None,
            "events past MAX_SUMMARY_EVENTS must not be processed"
        );

        // 4. Node-limited JSON parser rejects flat-array JSON bombs cleanly.
        let mut flat_bomb = String::from("[");
        for i in 0..250_010 {
            if i > 0 {
                flat_bomb.push(',');
            }
            flat_bomb.push('1');
        }
        flat_bomb.push(']');
        let (bomb_m, bomb_t) = response_model_text("application/json", flat_bomb.as_bytes());
        assert_eq!(bomb_m, None);
        assert!(bomb_t.is_empty());
    }

    #[tokio::test]
    async fn test_a5_m12_chunked_wire_bytes_and_chunk_count_limits() {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        struct RepeatingChunkReader {
            chunk: Vec<u8>,
            pos: usize,
            remaining: usize,
        }

        impl AsyncRead for RepeatingChunkReader {
            fn poll_read(
                mut self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                buf: &mut tokio::io::ReadBuf<'_>,
            ) -> Poll<io::Result<()>> {
                if self.remaining == 0 {
                    return Poll::Ready(Ok(()));
                }
                let avail = &self.chunk[self.pos..];
                let to_copy = avail.len().min(buf.remaining());
                buf.put_slice(&avail[..to_copy]);
                self.pos += to_copy;
                if self.pos == self.chunk.len() {
                    self.pos = 0;
                    self.remaining -= 1;
                }
                Poll::Ready(Ok(()))
            }
        }

        // 1. Exceeding MAX_HTTP_CHUNKS with tiny 1-byte chunks fails cleanly.
        let mut too_many_chunks = RepeatingChunkReader {
            chunk: b"1\r\na\r\n".to_vec(),
            pos: 0,
            remaining: MAX_HTTP_CHUNKS + 2,
        };
        let err = read_chunked_body_exact(&mut too_many_chunks)
            .await
            .expect_err("exceeding MAX_HTTP_CHUNKS must fail");
        assert!(
            format!("{err:#}").contains("maximum chunk count"),
            "unexpected chunk-count error: {err:#}"
        );

        // 2. Exceeding MAX_CHUNKED_WIRE_BYTES via huge chunk extensions with tiny decoded body fails.
        let mut ext_chunk = b"1;ext=".to_vec();
        ext_chunk.extend(std::iter::repeat_n(b'A', 8000));
        ext_chunk.extend_from_slice(b"\r\nx\r\n");
        let needed_chunks = (MAX_CHUNKED_WIRE_BYTES / ext_chunk.len()) + 5;
        let mut too_much_wire = RepeatingChunkReader {
            chunk: ext_chunk,
            pos: 0,
            remaining: needed_chunks,
        };
        let err_wire = read_chunked_body_exact(&mut too_much_wire)
            .await
            .expect_err("exceeding MAX_CHUNKED_WIRE_BYTES must fail");
        assert!(
            format!("{err_wire:#}").contains("chunked request wire bytes"),
            "unexpected wire-bytes error: {err_wire:#}"
        );
    }

    #[test]
    fn test_a5_l1_deflate_huffman_completeness_by_alphabet_type() {
        // 1. CodeLength table MUST be strictly complete (non-empty, left == 0).
        assert!(HuffmanTable::from_lengths(&[0; 19], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 0, 0], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 2, 2], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 1, 1], HuffmanTableKind::CodeLength).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 1, 0], HuffmanTableKind::CodeLength).is_ok());

        // 2. LitLen table MUST be complete EXCEPT single-symbol 1-bit table.
        assert!(HuffmanTable::from_lengths(&[0; 257], HuffmanTableKind::LitLen).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 0, 0], HuffmanTableKind::LitLen).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 2, 2], HuffmanTableKind::LitLen).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 0, 0], HuffmanTableKind::LitLen).is_ok());
        assert!(HuffmanTable::from_lengths(&[1, 1, 0], HuffmanTableKind::LitLen).is_ok());

        // 3. Distance table allows all-zero (unused) AND single-symbol 1-bit, rejects other incomplete.
        let empty_dist = HuffmanTable::from_lengths(&[0; 32], HuffmanTableKind::Distance)
            .expect("all-zero unused distance table is permitted");
        let mut br = BitReader::new(&[0u8; 4]);
        assert!(
            empty_dist.decode(&mut br).is_err(),
            "decoding from empty distance table must fail"
        );
        assert!(HuffmanTable::from_lengths(&[1, 0, 0], HuffmanTableKind::Distance).is_ok());
        assert!(HuffmanTable::from_lengths(&[2, 0, 0], HuffmanTableKind::Distance).is_err());
        assert!(HuffmanTable::from_lengths(&[2, 2, 2], HuffmanTableKind::Distance).is_err());
        assert!(HuffmanTable::from_lengths(&[1, 1, 0], HuffmanTableKind::Distance).is_ok());

        // 4. End-to-end dynamic DEFLATE block with single-symbol 1-bit LitLen (only EOB=256)
        //    and all-zero unused Distance table (HDIST=1, dist_len=0) MUST inflate cleanly to empty!
        struct BitWriter {
            bytes: Vec<u8>,
            cur: u64,
            bits: u32,
        }
        impl BitWriter {
            fn new() -> Self {
                Self { bytes: Vec::new(), cur: 0, bits: 0 }
            }
            fn push(&mut self, val: u32, n: u32) {
                self.cur |= (val as u64) << self.bits;
                self.bits += n;
                while self.bits >= 8 {
                    self.bytes.push((self.cur & 0xff) as u8);
                    self.cur >>= 8;
                    self.bits -= 8;
                }
            }
            fn finish(mut self) -> Vec<u8> {
                if self.bits > 0 {
                    self.bytes.push((self.cur & 0xff) as u8);
                }
                self.bytes
            }
        }
        // CL_ORDER: [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
        // Assign complete 2-symbol code-length tree: sym 18 (len 1 -> code 0) and sym 1 (len 1 -> code 1),
        // wait: sym 1 is at CL_ORDER[17], so use HCLEN=19 and put len=1 on slots 18 (idx 2) and 1 (idx 17)
        // or len=2 on 18, 0, 1, 17! Even simpler: sym 18 (idx 2) = len 1 -> bit 0, sym 1 (idx 17) = len 1 -> bit 1.
        // Note canonical order: sym 1 < sym 18, so sym 1 gets code 0 (1 bit), sym 18 gets code 1 (1 bit)!
        // For HLIT=257, HDIST=1 (total 258):
        // - 138 zeros: sym 18 (code 1), extra 7 bits = 127 (127+11=138)
        // - 118 zeros: sym 18 (code 1), extra 7 bits = 107 (107+11=118) -> total 256 zeros (syms 0..255)
        // - sym 256 = len 1: sym 1 (code 0)
        // - dist sym 0 = len 0: need sym 0 in cl_table! So use complete 3-symbol CL tree:
        //   sym 0 (len 1 -> code 0), sym 1 (len 2 -> code 10), sym 18 (len 2 -> code 11)!
        //   Huffman bits are written MSB-first in DEFLATE! So code `10` is bit 1 then bit 0; `11` is bit 1 then bit 1.
        let mut bw = BitWriter::new();
        bw.push(1, 1); // BFINAL = 1
        bw.push(2, 2); // BTYPE = 2 (dynamic)
        bw.push(0, 5); // HLIT = 257
        bw.push(0, 5); // HDIST = 1
        bw.push(15, 4); // HCLEN = 19
        // CL_ORDER[0..19]: 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
        let mut cl_by_order = [0u32; 19];
        cl_by_order[2] = 2; // sym 18 -> len 2 (code 11)
        cl_by_order[3] = 1; // sym 0  -> len 1 (code 0)
        cl_by_order[17] = 2; // sym 1  -> len 2 (code 10)
        for &v in &cl_by_order {
            bw.push(v, 3);
        }
        // Emit 138 zeros: sym 18 (MSB-first `11` -> push 1, push 1), extra 127 (7 bits)
        bw.push(1, 1);
        bw.push(1, 1);
        bw.push(127, 7);
        // Emit 118 zeros: sym 18 (`11`), extra 107 (7 bits) -> total 256 zeros
        bw.push(1, 1);
        bw.push(1, 1);
        bw.push(107, 7);
        // Emit sym 256 len=1: sym 1 (MSB-first `10` -> push 1, push 0)
        bw.push(1, 1);
        bw.push(0, 1);
        // Emit dist 0 len=0: sym 0 (`0`)
        bw.push(0, 1);
        // Now emit EOB sym 256 (single-symbol 1-bit table -> code 0)
        bw.push(0, 1);
        let raw_deflate = bw.finish();
        let mut out = Vec::new();
        inflate_raw(&raw_deflate, &mut out, MAX_DECOMPRESSED_BYTES).expect(
            "valid single-symbol EOB LitLen + all-zero Distance dynamic block must succeed",
        );
        assert!(out.is_empty());

        // 5. Same header but incomplete CodeLength table (drop sym 18 -> only sym 0 len 1 and sym 1 len 2) MUST FAIL!
        let mut bw_bad = BitWriter::new();
        bw_bad.push(1, 1);
        bw_bad.push(2, 2);
        bw_bad.push(0, 5);
        bw_bad.push(0, 5);
        bw_bad.push(15, 4);
        cl_by_order[2] = 0; // makes CL tree incomplete!
        for &v in &cl_by_order {
            bw_bad.push(v, 3);
        }
        let bad_deflate = bw_bad.finish();
        let mut bad_out = Vec::new();
        assert!(
            inflate_raw(&bad_deflate, &mut bad_out, MAX_DECOMPRESSED_BYTES).is_err(),
            "incomplete dynamic CodeLength Huffman tree MUST be rejected"
        );
    }

    #[test]
    fn test_a5_m11_linear_record0_validation_dense_secret_spans() {
        let mut raw = String::from("POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\n");
        let mut secret_hdrs = 0usize;
        while raw.len() < 15_500 {
            raw.push_str(&format!("X-Api-Key: sec{secret_hdrs:04}\r\n"));
            secret_hdrs += 1;
        }
        raw.push_str("Content-Length: 2\r\n\r\n");

        let split = parse_and_split_http_request(raw.as_bytes(), b"{}".to_vec(), "api.anthropic.com")
            .expect("dense secret-header Record 0 should split & validate in O(N)");
        assert_eq!(split.record0_layout.secret_spans.len(), secret_hdrs);
        let validated =
            verifier_validate_record0_layout(&split.record0_layout, "api.anthropic.com", 2)
                .expect("Verifier O(N) Record 0 validation should succeed");
        assert_eq!(validated.secret_header_names.len(), secret_hdrs);

        // Injecting a NUL outside secret spans must still fail immediately.
        let mut bad_nul = split.record0_layout.clone();
        bad_nul.masked_inner_plaintext[0] = 0;
        assert!(verifier_validate_record0_layout(&bad_nul, "api.anthropic.com", 2).is_err());

        // Overlapping a header name or `:` must still fail immediately.
        let mut bad_overlap = split.record0_layout.clone();
        bad_overlap.secret_spans[0].start -= 2;
        bad_overlap.masked_inner_plaintext
            [bad_overlap.secret_spans[0].start..bad_overlap.secret_spans[0].end]
            .fill(0);
        assert!(verifier_validate_record0_layout(&bad_overlap, "api.anthropic.com", 2).is_err());
    }

    #[test]
    fn test_r6_h2_sanitized_target_and_request_line_errors() {
        let secret_q = "SUPER_SECRET_QUERY_TOKEN_999";
        for bad_target in [
            format!("/v1//messages?token={secret_q}"),
            format!("/v1/../messages?token={secret_q}"),
            format!("/v1/%2e%2e/messages?token={secret_q}"),
            format!("/v1\\messages?token={secret_q}"),
            format!("/v1/messages;p=1?token={secret_q}"),
            format!("/v1/messages?token={secret_q}#frag"),
            format!("https://evil.example/v1/messages?token={secret_q}"),
        ] {
            let err = validate_request_target(&bad_target).expect_err("must reject bad target");
            let msg = format!("{err:#}");
            assert!(
                !msg.contains(secret_q),
                "R6-H-H2: validate_request_target error leaked raw query: {msg}"
            );
            let raw = format!("POST {bad_target} HTTP/1.1\r\nHost: api.openai.com\r\n\r\n");
            let head_err = parse_strict_http_request_head(raw.as_bytes())
                .err()
                .expect("must reject bad head");
            let head_msg = format!("{head_err:#}");
            assert!(
                !head_msg.contains(secret_q),
                "R6-H-H2: parse_strict_http_request_head error leaked raw query: {head_msg}"
            );
        }

        // Extra-space malformed request line must also never echo raw query bytes.
        let extra_sp = format!(
            "POST /v1/messages?secret={secret_q} EXTRA HTTP/1.1\r\nHost: api.openai.com\r\n\r\n"
        );
        let err = parse_strict_http_request_head(extra_sp.as_bytes())
            .err()
            .expect("must reject extra space request line");
        assert!(!format!("{err:#}").contains(secret_q));
    }

    #[test]
    fn test_r6_m1_credential_alignment_and_stainless_allowlist() {
        // 1. Credential-family response headers like X-Auth-Token MUST be both redacted AND extracted.
        for (hdr, val) in [
            ("X-Auth-Token", "auth_tok_secret_111"),
            ("X-Session-Token", "sess_tok_secret_222"),
            ("X-Access-Token", "acc_tok_secret_333"),
            ("X-Custom-Secret", "custom_sec_444"),
            ("X-CSRF-Token", "csrf_sec_555"),
        ] {
            assert!(is_secret_response_header(hdr), "{hdr} must be secret");
            let extracted = extract_secret_response_header_values(&[(hdr.into(), val.into())]);
            assert_eq!(
                extracted,
                vec![val.as_bytes().to_vec()],
                "R6-H-M1: {hdr} must be extracted by extract_secret_response_header_values"
            );
        }

        // Rate-limit / telemetry headers remain redacted without being extracted as credentials.
        for non_cred in [
            "anthropic-ratelimit-tokens-limit",
            "x-rate-limit-tokens-remaining",
            "cf-ray",
            "x-request-id",
        ] {
            assert!(is_secret_response_header(non_cred));
            assert!(
                extract_secret_response_header_values(&[(non_cred.into(), "1234567".into())])
                    .is_empty(),
                "R6-H-M1: telemetry header {non_cred} must not be extracted as credential"
            );
        }

        // 2. Explicit Stainless allowlist: telemetry headers excluded, credential headers included.
        for telemetry in [
            "x-stainless-lang",
            "x-stainless-package-version",
            "x-stainless-os",
            "x-stainless-arch",
            "x-stainless-runtime",
            "x-stainless-runtime-version",
            "x-stainless-retry-count",
            "x-stainless-timeout",
            "x-stainless-helper-method",
            "x-stainless-async",
            "x-stainless-read-timeout",
            "x-stainless-raw-response",
        ] {
            assert!(is_secret_request_header(telemetry));
            assert!(is_body_mirrored_or_low_entropy_masked_header(telemetry));
        }

        for cred_stainless in ["x-stainless-auth", "x-stainless-token", "x-stainless-secret"] {
            assert!(is_secret_request_header(cred_stainless));
            assert!(
                !is_body_mirrored_or_low_entropy_masked_header(cred_stainless),
                "R6-H-M1: {cred_stainless} MUST NOT be exempted from credential_secret_slices()"
            );
        }

        let req = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: api.anthropic.com\r\n",
            "x-stainless-os: MacOS\r\n",
            "x-stainless-auth: StainlessSecretAuth999\r\n",
            "x-stainless-token: StainlessSecretTok888\r\n",
            "Content-Length: 2\r\n",
            "\r\n",
        );
        let split =
            parse_and_split_http_request(req.as_bytes(), b"{}".to_vec(), "api.anthropic.com")
                .expect("split succeeds");
        let cred_slices = split.credential_secret_slices();
        assert!(cred_slices.contains(&b"StainlessSecretAuth999".as_slice()));
        assert!(cred_slices.contains(&b"StainlessSecretTok888".as_slice()));
        assert!(!cred_slices.contains(&b"MacOS".as_slice()));
    }

    #[test]
    fn test_r6_m2_m3_m4_l9_embedded_multi_key_aggregate_ac_jwt_and_basic_min_len() {
        // 1. [R6-H-M2] Multiple distinct API keys in a single token: later keys MUST be caught!
        let multi_key_token =
            b"first=sk-proj-AlphaKey1111111111&second=sk-ant-BetaKey2222222222&third=AIzaGammaKey33333333";
        for leaked in [
            b"leaked sk-proj-AlphaKey1111111111".as_slice(),
            b"leaked sk-ant-BetaKey2222222222".as_slice(),
            b"leaked AIzaGammaKey33333333".as_slice(),
            b"masked AIzaGammaKey****".as_slice(),
        ] {
            let hits = scan_for_secret_leaks(&[("receipt", leaked)], &[multi_key_token]);
            assert!(
                !hits.is_empty(),
                "R6-H-M2: must catch later embedded key leak: {:?}",
                String::from_utf8_lossy(leaked)
            );
        }

        // > MAX_SECRET_CANDIDATES distinct embedded keys in one token MUST fail closed.
        let mut many_keys = String::new();
        for i in 0..(MAX_SECRET_CANDIDATES + 10) {
            if i > 0 {
                many_keys.push('&');
            }
            many_keys.push_str(&format!("k{i}=sk-key{i:06}zzzz"));
        }
        let overflow_hits =
            scan_for_secret_leaks(&[("clean", b"benign")], &[many_keys.as_bytes()]);
        assert_eq!(overflow_hits.len(), 1);
        assert!(overflow_hits[0].contains("budget exceeded"));

        // 2. [R6-H-M3] Aggregate budget across MANY small secrets fails closed (not reset per secret).
        let owned_secrets: Vec<Vec<u8>> = (0..110)
            .map(|i| {
                // Each secret has 10 distinct cookie values -> 1100 unique candidates exceed the aggregate cap.
                (0..10)
                    .map(|j| format!("c{j}=Sec_{i:02}_{j:02}_ABCDEF"))
                    .collect::<Vec<_>>()
                    .join("; ")
                    .into_bytes()
            })
            .collect();
        let secret_refs: Vec<&[u8]> = owned_secrets.iter().map(Vec::as_slice).collect();
        let agg_hits = scan_for_secret_leaks(&[("clean", b"clean text")], &secret_refs);
        assert_eq!(agg_hits.len(), 1);
        assert!(agg_hits[0].contains("budget exceeded"));

        // Multi-secret single-pass Aho-Corasick detects distinct secrets across raw/hex/b64/url/json.
        let s0 = b"SecretAlpha_123456";
        let s1 = b"SecretBeta/987654";
        let combined_hay = format!(
            "ok {} and {} and {}",
            hex::encode(s0),
            String::from_utf8(url_encode_bytes(s1, true)).unwrap(),
            "clean"
        );
        let multi_hits =
            scan_for_secret_leaks(&[("doc", combined_hay.as_bytes())], &[s0.as_slice(), s1.as_slice()]);
        assert!(multi_hits.iter().any(|h| h.contains("secret #0 (hex)")));
        assert!(multi_hits.iter().any(|h| h.contains("secret #1 (url-encoded)")));

        // 3. [R6-H-M4] Linear O(N) contains_embedded_jwt edge cases + adversarial prefix repetition.
        assert!(contains_embedded_jwt("eyJhbGci.eyJzdWI.sig"));
        assert!(contains_embedded_jwt("prefix_eyJhbGci.eyJzdWI.sig"));
        assert!(contains_embedded_jwt("a.b.eyJ1.p.s"));
        assert!(!contains_embedded_jwt("eyJ.p.s")); // h.len() == 3 < 4
        assert!(!contains_embedded_jwt("eyJ1..s"));
        assert!(!contains_embedded_jwt("eyJ1.p."));
        let adversarial = "eyJ".repeat(4096);
        assert!(!contains_embedded_jwt(&adversarial));
        let adversarial_tail = format!("{adversarial}.p.s");
        assert!(contains_embedded_jwt(&adversarial_tail));

        // 4. [R6-H-L9] 6-byte and 7-byte Basic auth passwords are extracted and caught.
        let b64_6 = base64_encode_standard(b"u:Pw1234");
        let b64_7 = base64_encode_standard(b"u:Pass123");
        let hdr_6 = [b"Basic ".as_slice(), b64_6.as_slice()].concat();
        let hdr_7 = [b"Basic ".as_slice(), b64_7.as_slice()].concat();
        assert!(!scan_for_secret_leaks(&[("r", b"leaked Pw1234")], &[&hdr_6]).is_empty());
        assert!(!scan_for_secret_leaks(&[("r", b"leaked Pass123")], &[&hdr_7]).is_empty());
        assert!(!scan_for_secret_leaks(&[("r", b"leaked Pw1234")], &[&b64_6]).is_empty());
    }

    #[test]
    fn test_r6_m5_m7_l2_l3_l4_l7_l10_l11_response_tracker_chunk_ext_ipv6_and_debug() {
        // 1. [R6-H-M5] Chunked validated_wire_len holds back unvalidated size lines, data CRLF, and trailers.
        let mut t_chunk = HttpResponseStreamTracker::new();
        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        t_chunk.feed(head).unwrap();
        assert_eq!(t_chunk.validated_wire_len(), head.len());

        // Partial chunk size line -> NOT released!
        t_chunk.feed(b"5;ext").unwrap();
        assert_eq!(t_chunk.validated_wire_len(), head.len());
        // Finish size line + 5 bytes data + lone '\r' of data CRLF -> size line + data released, lone '\r' held!
        t_chunk.feed(b"=1\r\nhello\r").unwrap();
        assert_eq!(t_chunk.validated_wire_len(), head.len() + b"5;ext=1\r\nhello".len());
        // Finish data CRLF + terminal '0\r\n' + partial trailer -> held before partial trailer!
        t_chunk.feed(b"\n0\r\nX-Tr").unwrap();
        assert_eq!(
            t_chunk.validated_wire_len(),
            head.len() + b"5;ext=1\r\nhello\r\n0\r\n".len()
        );
        // Complete trailer + terminating CRLF -> all bytes validated & complete!
        t_chunk.feed(b": ok\r\n\r\n").unwrap();
        assert!(t_chunk.is_complete());
        assert_eq!(t_chunk.validated_wire_len(), t_chunk.raw_bytes().len());

        // 2. [R6-H-M7] Reject Transfer-Encoding on HTTP/1.0 (even with Connection: keep-alive).
        let mut t10 = HttpResponseStreamTracker::new();
        assert!(
            t10.feed(b"HTTP/1.0 200 OK\r\nConnection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
                .is_err()
        );
        assert!(!t10.is_keep_alive());
        assert!(!t10.is_complete());

        // 3. [R6-H-L2] Reject Content-Length / Transfer-Encoding on 204; allow huge CL on HEAD & 304.
        for bad_204 in [
            b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n".as_slice(),
            b"HTTP/1.1 204 No Content\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
        ] {
            let mut t204 = HttpResponseStreamTracker::new();
            assert!(t204.feed(bad_204).is_err());
        }
        let mut t_head_big = HttpResponseStreamTracker::for_method("HEAD");
        t_head_big
            .feed(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", MAX_BODY_BYTES + 9999).as_bytes())
            .unwrap();
        assert!(t_head_big.is_complete());
        let mut t_304_big = HttpResponseStreamTracker::new();
        t_304_big
            .feed(format!("HTTP/1.1 304 Not Modified\r\nContent-Length: {}\r\n\r\n", MAX_BODY_BYTES + 9999).as_bytes())
            .unwrap();
        assert!(t_304_big.is_complete());

        // 4. [R6-H-L3] Split CRLF at exact 8,192-byte chunk size line and exact MAX_TRAILER_BYTES.
        let mut t_l3_size = HttpResponseStreamTracker::new();
        t_l3_size
            .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            .unwrap();
        let mut exact_size_line = b"1;a=".to_vec();
        exact_size_line.resize(8192, b'x');
        exact_size_line.push(b'\r'); // lone trailing '\r' split from '\n'
        t_l3_size.feed(&exact_size_line).unwrap();
        t_l3_size.feed(b"\na\r\n0\r\n\r\n").unwrap();
        assert!(t_l3_size.is_complete());
        assert_eq!(t_l3_size.parsed_summary().unwrap().body, b"a");

        let mut t_l3_tr = HttpResponseStreamTracker::new();
        t_l3_tr
            .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n")
            .unwrap();
        // Build 4 trailer lines summing to exact MAX_TRAILER_BYTES (16,384 = 4 * 4096).
        let mut tr_line = b"X-T: ".to_vec();
        tr_line.resize(4094, b'v');
        tr_line.extend_from_slice(b"\r\n");
        for _ in 0..4 {
            t_l3_tr.feed(&tr_line).unwrap();
        }
        // Feed lone '\r' of the terminating blank line, then '\n'.
        t_l3_tr.feed(b"\r").unwrap();
        t_l3_tr.feed(b"\n").unwrap();
        assert!(t_l3_tr.is_complete());

        // 5. [R6-H-L4] Strict RFC 9112 §7.1.1 chunk extension syntax validation.
        for ok_line in [
            b"5;flag".as_slice(),
            b"5;ext=1".as_slice(),
            b"5 ; a = \"hello \\\"world\\\"\" ; b = tok".as_slice(),
        ] {
            assert_eq!(parse_chunk_size_line(ok_line).unwrap(), 5);
        }
        for bad_line in [
            b"5;".as_slice(),
            b"5;=val".as_slice(),
            b"5;ext=".as_slice(),
            b"5;ext=\"unterminated".as_slice(),
            b"5;ext=\"unterminated\\".as_slice(),
            b"5;ext=\"ok\"junk".as_slice(),
            b"5;ext=a b".as_slice(),
        ] {
            assert!(
                parse_chunk_size_line(bad_line).is_err(),
                "R6-H-L4: must reject malformed chunk extension {:?}",
                String::from_utf8_lossy(bad_line)
            );
        }

        // 6. [R6-H-L7] Redacted Debug on ParsedHttpResponse & HttpResponseStreamTracker.
        let mut t_dbg = HttpResponseStreamTracker::new();
        t_dbg
            .feed(
                b"HTTP/1.1 200 OK\r\nSet-Cookie: sid=COOKIE_SECRET_777\r\nContent-Length: 20\r\n\r\nPRIVATE_BODY_TEXT_99",
            )
            .unwrap();
        let tracker_dbg = format!("{t_dbg:?}");
        assert!(!tracker_dbg.contains("COOKIE_SECRET_777"));
        assert!(!tracker_dbg.contains("PRIVATE_BODY_TEXT_99"));
        let parsed_dbg = format!("{:?}", t_dbg.parsed_summary().unwrap());
        assert!(!parsed_dbg.contains("COOKIE_SECRET_777"));
        assert!(!parsed_dbg.contains("PRIVATE_BODY_TEXT_99"));

        // 7. [R6-H-L10] Bracketed IPv6 host validation via Ipv6Addr.
        assert_eq!(parse_host_port("[::1]").unwrap(), ("[::1]", None));
        assert_eq!(
            parse_host_port("[2001:db8::1]:443").unwrap(),
            ("[2001:db8::1]", Some("443"))
        );
        for bad_v6 in [
            "[::::]",
            "[1:2:3:4:5:6:7:8:9]",
            "[1.2.3.4]",
            "[::1::2]",
            "[]",
        ] {
            assert!(parse_host_port(bad_v6).is_err(), "must reject invalid IPv6 {bad_v6}");
        }

        // 8. [R6-H-L11] Separate wire vs body budgets allow Content-Length == max_body_bytes.
        let mut t_exact = HttpResponseStreamTracker::with_limits("POST", 16, 256);
        t_exact
            .feed(b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n0123456789abcdef")
            .unwrap();
        assert!(t_exact.is_complete());
        assert_eq!(t_exact.parsed_summary().unwrap().body, b"0123456789abcdef");

        let mut t_over = HttpResponseStreamTracker::with_limits("POST", 16, 256);
        assert!(
            t_over
                .feed(b"HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\n0123456789abcdefg")
                .is_err()
        );
        let mut t_eof_over = HttpResponseStreamTracker::with_limits("POST", 16, 256);
        assert!(
            t_eof_over
                .feed(b"HTTP/1.1 200 OK\r\n\r\n0123456789abcdefg")
                .is_err()
        );
    }

    #[tokio::test]
    async fn test_r6_m12_l5_expect_100_continue_417_and_per_read_idle_timeout() {
        // 1. [R6-H-M12] Client sends Expect: 100-continue and waits for 100 Continue BEFORE sending body!
        let (mut cli, mut srv) = tokio::io::duplex(4096);
        let client_task = tokio::spawn(async move {
            cli.write_all(
                b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nExpect: 100-continue\r\nContent-Length: 11\r\n\r\n",
            )
            .await
            .unwrap();
            cli.flush().await.unwrap();

            let mut interim = vec![0u8; 64];
            let n = tokio::time::timeout(Duration::from_secs(2), cli.read(&mut interim))
                .await
                .expect("must receive 100 Continue promptly")
                .unwrap();
            assert_eq!(&interim[..n], b"HTTP/1.1 100 Continue\r\n\r\n");

            cli.write_all(b"hello world").await.unwrap();
            cli.flush().await.unwrap();
        });

        let (head, body) = read_http_request_with_expect(
            &mut srv,
            Some(Duration::from_secs(2)),
            Some(Duration::from_secs(2)),
        )
        .await
        .expect("100-continue upload succeeds")
        .expect("request present");
        client_task.await.unwrap();
        assert!(head.ends_with(b"\r\n\r\n"));
        assert_eq!(body, b"hello world");

        // 2. [R6-H-M12] Unsupported Expect value immediately returns ExpectationFailed BEFORE reading body.
        let (mut cli_bad, mut srv_bad) = tokio::io::duplex(4096);
        cli_bad
            .write_all(
                b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nExpect: custom-ext\r\nContent-Length: 100\r\n\r\n",
            )
            .await
            .unwrap();
        cli_bad.flush().await.unwrap();
        let err = read_http_request_with_expect(
            &mut srv_bad,
            Some(Duration::from_secs(2)),
            Some(Duration::from_secs(2)),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HttpRequestReadError::ExpectationFailed));

        // 3. [R6-H-L5] Active slow upload exceeding total single timeout succeeds when each chunk
        //    arrives within the per-read idle timeout, whereas a stalled upload times out.
        let (mut cli_slow, mut srv_slow) = tokio::io::duplex(4096);
        let slow_writer = tokio::spawn(async move {
            cli_slow
                .write_all(b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 6\r\n\r\n")
                .await
                .unwrap();
            cli_slow.flush().await.unwrap();
            // 6 chunks spaced 35ms apart = 210ms total > 120ms per-read idle timeout!
            for b in b"abcdef" {
                tokio::time::sleep(Duration::from_millis(35)).await;
                cli_slow.write_all(&[*b]).await.unwrap();
                cli_slow.flush().await.unwrap();
            }
        });
        let (_h, slow_body) = read_http_request_with_expect(
            &mut srv_slow,
            Some(Duration::from_millis(120)),
            Some(Duration::from_secs(1)),
        )
        .await
        .expect("active upload with per-read progress must NOT time out")
        .expect("request present");
        slow_writer.await.unwrap();
        assert_eq!(slow_body, b"abcdef");

        let (mut cli_stall, mut srv_stall) = tokio::io::duplex(4096);
        cli_stall
            .write_all(b"POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nContent-Length: 10\r\n\r\nab")
            .await
            .unwrap();
        cli_stall.flush().await.unwrap();
        let stall_err = read_http_request_with_expect(
            &mut srv_stall,
            Some(Duration::from_millis(60)),
            Some(Duration::from_secs(1)),
        )
        .await
        .unwrap_err();
        assert!(matches!(stall_err, HttpRequestReadError::IdleTimeout));
        drop(cli_stall);
    }

    #[test]
    fn test_r7_h1_sliding_three_segment_jwt_window() {
        // 3-segment JWT at start or middle of a 4+ segment dotted run MUST be caught!
        for jwt_run in [
            "eyJhbGciOiJIUzI1NiJ9.payload123.sig456.extra",
            "eyJhbGciOiJIUzI1NiJ9.payload123.sig456.extra.more.tail",
            "prefix.eyJhbGciOiJIUzI1NiJ9.payload123.sig456.suffix",
            "eyJhbGciOiJIUzI1NiJ9.payload123.sig456.",
            "foo=eyJhbGci.p.s.bar",
            "a.b.eyJhbG.p.s",
        ] {
            assert!(
                contains_embedded_jwt(jwt_run),
                "R7-H-H1: sliding 3-segment window must detect embedded JWT in {jwt_run:?}"
            );
        }

        // Request target carrying an embedded JWT followed by `.extra` MUST be rejected before Record 0.
        let req = b"GET /v1/models?ref=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig999.v2 HTTP/1.1\r\nHost: api.openai.com\r\n\r\n";
        assert!(
            parse_and_split_http_request(req, Vec::new(), "api.openai.com").is_err(),
            "R7-H-H1: query string containing 4-segment dotted run with embedded JWT must be rejected"
        );

        // Benign multi-dot values without a complete `eyJ...` 3-segment window stay allowed.
        for benign in [
            "a.b.c.d.e",
            "v1.2.3.4",
            "eyJ.payload.sig.extra",        // header len == 3 (< 4)
            "prefix_eyJ.payload.sig.extra", // `eyJ` leaves < 4 bytes before first dot
            "eyJhbG..sig.extra",            // empty payload
            "eyJhbG.payload..extra",        // empty signature
            "eyJhbG.payload",               // only 2 segments
        ] {
            assert!(
                !contains_embedded_jwt(benign),
                "benign dotted string {benign:?} must not trigger embedded JWT false positive"
            );
        }
    }

    #[test]
    fn test_r7_h2_typed_credential_context_utf8_basic_cookie_vs_set_cookie() {
        // 1. RFC 7617 UTF-8 Basic auth password + empty-username Basic auth survive Record 0 split.
        let utf8_cred = "alice:pässwörd99";
        let utf8_b64 = String::from_utf8(base64_encode_standard(utf8_cred.as_bytes())).unwrap();
        let raw_req = format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: api.anthropic.com\r\n\
             Authorization: Basic {utf8_b64}\r\n\
             Cookie: theme=dark; Path=RequestCookiePathSecret123; Domain=RequestDomainSecret456; HttpOnly=FlagSecret789\r\n\
             Content-Length: 2\r\n\
             \r\n"
        );
        let split = parse_and_split_http_request(
            raw_req.as_bytes(),
            b"{}".to_vec(),
            "api.anthropic.com",
        )
        .expect("split succeeds");

        let typed = split.credential_typed_secret_slices();
        assert_eq!(typed.len(), 2);
        assert_eq!(typed[0].header_name, "authorization");
        assert!(
            typed[0].value.starts_with(b"Basic "),
            "typed Basic auth slice must preserve Basic scheme prefix"
        );
        assert_eq!(typed[1].header_name, "cookie");
        // Redacted Debug on TypedSecretSlice must never leak credential bytes.
        let dbg_str = format!("{:?}", typed[0]);
        assert!(!dbg_str.contains(&utf8_b64));
        assert!(dbg_str.contains("REDACTED"));

        // Plaintext UTF-8 password leak MUST be caught!
        let utf8_leak_hay = "leaked password pässwörd99 in body".as_bytes();
        assert!(
            !scan_for_typed_secret_leaks(&[("body", utf8_leak_hay)], &typed).is_empty(),
            "R7-H-H2: typed scanner must catch UTF-8 Basic auth plaintext password"
        );
        // Untyped fallback scanner must ALSO catch UTF-8 Basic auth plaintext password!
        let untyped = split.credential_secret_slices();
        assert!(
            !scan_for_secret_leaks(&[("body", utf8_leak_hay)], &untyped).is_empty(),
            "R7-H-H2: untyped fallback scanner must catch UTF-8 Basic auth plaintext password"
        );

        // Request Cookie named `Path`, `Domain`, `HttpOnly` MUST NOT be skipped as Set-Cookie attrs!
        for leaked_val in [
            b"RequestCookiePathSecret123".as_slice(),
            b"RequestDomainSecret456".as_slice(),
            b"FlagSecret789".as_slice(),
        ] {
            assert!(
                !scan_for_typed_secret_leaks(&[("receipt", leaked_val)], &typed).is_empty(),
                "R7-H-H2: request Cookie value named like Set-Cookie attribute must be caught"
            );
        }

        // 2. Known Basic auth with non-UTF-8 Latin-1 password + empty username (`:lat\xe4pw99`).
        let latin1_cred = b":lat\xe4pw99";
        let latin1_b64 = String::from_utf8(base64_encode_standard(latin1_cred)).unwrap();
        let latin1_val = format!("Basic {latin1_b64}");
        let latin1_typed = [TypedSecretSlice {
            header_name: "authorization",
            value: latin1_val.as_bytes(),
        }];
        assert!(
            !scan_for_typed_secret_leaks(&[("raw", b"x lat\xe4pw99 y")], &latin1_typed).is_empty(),
            "R7-H-H2: known Basic auth must decode RFC 7617 credential without ASCII-only heuristic"
        );

        // 3. Response Set-Cookie named `Path` extracts ONLY first pair and skips ALL attributes after `;`.
        let resp_hdrs = vec![
            (
                "Set-Cookie".to_string(),
                "Path=SetCookiePathSecret999; Path=/v1/messages; Domain=.anthropic.com; HttpOnly; CustomAttr=PublicMetadata123".to_string(),
            ),
            ("Authorization".to_string(), "Bearer RespTokenSecret777".to_string()),
        ];
        let extracted = response_credential_values(&resp_hdrs);
        let typed_resp: Vec<TypedSecretSlice<'_>> = extracted
            .iter()
            .map(|(k, v)| TypedSecretSlice {
                header_name: k.as_str(),
                value: v.as_slice(),
            })
            .collect();
        let clean_receipt =
            br#"{"path":"/v1/messages","domain":".anthropic.com","ext":"PublicMetadata123","flag":"HttpOnly"}"#;
        assert!(
            scan_for_typed_secret_leaks(&[("receipt", clean_receipt)], &typed_resp).is_empty(),
            "R7-H-H2: Set-Cookie attributes after first ';' must never false-positive"
        );
        assert!(
            !scan_for_typed_secret_leaks(
                &[("receipt", b"oops SetCookiePathSecret999 leaked")],
                &typed_resp,
            )
            .is_empty(),
            "R7-H-H2: Set-Cookie cookie-pair named Path (first component) must be caught"
        );
    }

    #[test]
    fn test_r7_m4_response_tracker_collects_1xx_and_trailer_credentials() {
        let raw_resp = concat!(
            "HTTP/1.1 103 Early Hints\r\n",
            "Link: </style.css>; rel=preload\r\n",
            "Set-Cookie: interim_sid=InterimSecretToken111; Path=/; HttpOnly\r\n",
            "X-Auth-Token: InterimAuthToken222\r\n",
            "\r\n",
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/plain\r\n",
            "Transfer-Encoding: chunked\r\n",
            "OpenAI-Organization: org_final_333\r\n",
            "\r\n",
            "5\r\nhello\r\n",
            "0\r\n",
            "X-Api-Key: TrailerApiKeySecret444\r\n",
            "Set-Cookie: tr_sid=TrailerCookieSecret555; Path=/; Secure\r\n",
            "X-Checksum: benign-sha256\r\n",
            "\r\n",
        );

        let mut tracker = HttpResponseStreamTracker::new();
        tracker.feed(raw_resp.as_bytes()).unwrap();
        assert!(tracker.is_complete());
        assert!(tracker.is_chunked());
        assert!(tracker.body_start().is_some());
        assert!(tracker.chunked_trailers_start().is_some());

        let parsed = tracker.parsed_summary().unwrap();
        let all_vals = parsed.all_secret_response_header_values();
        assert!(all_vals.contains(&b"org_final_333".to_vec()));
        assert!(all_vals.contains(&b"interim_sid=InterimSecretToken111; Path=/; HttpOnly".to_vec()));
        assert!(all_vals.contains(&b"InterimAuthToken222".to_vec()));
        assert!(all_vals.contains(&b"TrailerApiKeySecret444".to_vec()));
        assert!(all_vals.contains(&b"tr_sid=TrailerCookieSecret555; Path=/; Secure".to_vec()));
        assert!(!all_vals.contains(&b"benign-sha256".to_vec()));

        // Leak scan using all_secret_response_headers catches 1xx & trailer secrets leaked in body!
        let typed_all = parsed.all_secret_response_headers();
        let typed_refs: Vec<TypedSecretSlice<'_>> = typed_all
            .iter()
            .map(|(k, v)| TypedSecretSlice {
                header_name: k.as_str(),
                value: v.as_slice(),
            })
            .collect();
        assert!(
            !scan_for_typed_secret_leaks(&[("body", b"echo InterimSecretToken111")], &typed_refs)
                .is_empty()
        );
        assert!(
            !scan_for_typed_secret_leaks(&[("body", b"echo TrailerApiKeySecret444")], &typed_refs)
                .is_empty()
        );
        assert!(
            !scan_for_typed_secret_leaks(&[("body", b"echo TrailerCookieSecret555")], &typed_refs)
                .is_empty()
        );

        // Redacted Debug on ParsedHttpResponse and HttpResponseStreamTracker must never print secrets.
        let dbg_parsed = format!("{parsed:?}");
        let dbg_tracker = format!("{tracker:?}");
        for s in ["InterimSecretToken111", "TrailerApiKeySecret444", "TrailerCookieSecret555"] {
            assert!(!dbg_parsed.contains(s));
            assert!(!dbg_tracker.contains(s));
        }

        // [R8-HTTP-H1] Bounded accumulator accepts exactly MAX_ACCUMULATED_RESPONSE_SECRETS (64)
        // distinct entries and FAILS CLOSED on overflow instead of silently dropping credentials.
        let mut exact_64 = String::new();
        for batch in 0..4 {
            exact_64.push_str("HTTP/1.1 103 Early Hints\r\n");
            for j in 0..16 {
                let idx = batch * 16 + j;
                exact_64.push_str(&format!("X-Api-Key: secret_cap_{idx:04}\r\n"));
            }
            exact_64.push_str("\r\n");
        }
        exact_64.push_str("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        let mut cap_tracker = HttpResponseStreamTracker::new();
        cap_tracker.feed(exact_64.as_bytes()).unwrap();
        let cap_parsed = cap_tracker.parsed_summary().unwrap();
        assert_eq!(cap_parsed.extra_secret_headers.len(), MAX_ACCUMULATED_RESPONSE_SECRETS);

        let mut over_64 = String::new();
        for batch in 0..4 {
            over_64.push_str("HTTP/1.1 103 Early Hints\r\n");
            for j in 0..17 {
                let idx = batch * 17 + j;
                over_64.push_str(&format!("X-Api-Key: secret_over_{idx:04}\r\n"));
            }
            over_64.push_str("\r\n");
        }
        over_64.push_str("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        let mut over_tracker = HttpResponseStreamTracker::new();
        let err = over_tracker
            .feed(over_64.as_bytes())
            .expect_err("R8-HTTP-H1: exceeding 64 distinct 1xx credentials must fail closed");
        assert!(format!("{err:#}").contains("exceed maximum entry count"));
        assert!(over_tracker.parsed_summary().is_err());
    }

    #[test]
    fn test_r7_m8_and_l2_one_haystack_in_place_decode_and_redacted_auth_prefix_error() {
        // 1. [R7-H-M8] In-place percent decoding matches lenient percent decoding and catches
        //    combined JSON-escaped + percent-encoded leaks across multiple haystacks.
        let mut buf = b"hello%20world%2F%ZZ%2".to_vec();
        assert!(percent_decode_in_place(&mut buf));
        assert_eq!(buf, b"hello world/%ZZ%2");
        let mut unchanged = b"plain%ZZtext".to_vec();
        assert!(!percent_decode_in_place(&mut unchanged));
        assert_eq!(unchanged, b"plain%ZZtext");

        let secret = b"Secret#Slash/Val99";
        // JSON `\u002523` -> `%23` -> `#`, `\u00252F` -> `%2F` -> `/`.
        let hay_jp = br#"{"nested":"Secret\u002523Slash\u00252FVal99"}"#;
        let hits = scan_for_secret_leaks(&[("clean", b"benign"), ("h2", hay_jp)], &[secret]);
        assert!(
            hits.iter().any(|h| h.contains("h2:") && h.contains("json-percent-decoded")),
            "expected json-percent-decoded hit, got {hits:?}"
        );
        // Zero eligible secrets (< 6 bytes) returns empty immediately without decoding haystacks.
        assert!(scan_for_secret_leaks(&[("h1", hay_jp)], &[b"short"]).is_empty());

        // 2. [R7-H-L2] verifier_validate_record0_layout MUST NOT echo rejected Authorization prefix bytes.
        let leaked_prefix = "Token SECRET_PREFIX_LEAK_999 ";
        let mut masked = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: api.anthropic.com\r\nAuthorization: {leaked_prefix}"
        )
        .into_bytes();
        let span_start = masked.len();
        masked.extend_from_slice(&[0u8; 8]);
        let span_end = masked.len();
        masked.extend_from_slice(b"\r\n\r\n");
        let header_len = masked.len();
        masked.push(CONTENT_APPLICATION_DATA);
        let layout = Record0Layout {
            header_len,
            secret_spans: vec![SecretSpan {
                header_name: "authorization".into(),
                start: span_start,
                end: span_end,
            }],
            masked_inner_plaintext: masked,
        };
        let err = verifier_validate_record0_layout(&layout, "api.anthropic.com", 0)
            .expect_err("disallowed Authorization prefix must fail validation");
        let err_msg = format!("{err:#}");
        assert!(
            !err_msg.contains("SECRET_PREFIX_LEAK_999") && !err_msg.contains("Token "),
            "R7-H-L2: validation error must NEVER echo rejected Authorization prefix bytes: {err_msg}"
        );
        assert!(
            err_msg.contains("disallowed public prefix"),
            "unexpected error diagnostic: {err_msg}"
        );
    }

    #[test]
    fn test_r8_http_h1_response_secret_cap_fails_closed_1xx_and_trailers() {
        // 1. 65th distinct credential split across 1xx (32) + chunked trailers (33) MUST fail closed.
        let mut split_over = String::from("HTTP/1.1 103 Early Hints\r\n");
        for i in 0..32 {
            split_over.push_str(&format!("X-Api-Key: interim_secret_{i:04}\r\n"));
        }
        split_over.push_str(
            "\r\nHTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n",
        );
        for i in 0..33 {
            split_over.push_str(&format!("X-Auth-Token: trailer_secret_{i:04}\r\n"));
        }
        split_over.push_str("\r\n");
        let mut tr_over = HttpResponseStreamTracker::new();
        let err = tr_over
            .feed(split_over.as_bytes())
            .expect_err("R8-HTTP-H1: exceeding 64 credentials in chunked trailers must fail closed");
        let msg = format!("{err:#}");
        assert!(msg.contains("exceed maximum entry count"), "unexpected error: {msg}");
        assert!(!msg.contains("trailer_secret_"));
        assert!(tr_over.parsed_summary().is_err());

        // 2. Exceeding 64 KiB byte cap across 1xx headers fails closed.
        let big_val_14k = "A".repeat(14 * 1024);
        let mut over_bytes_1xx = String::new();
        for i in 0..5 {
            over_bytes_1xx.push_str(&format!(
                "HTTP/1.1 103 Early Hints\r\nX-Api-Key: k{i}_{big_val_14k}\r\n\r\n"
            ));
        }
        over_bytes_1xx.push_str("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        let mut byte_1xx_tracker = HttpResponseStreamTracker::new();
        let err = byte_1xx_tracker
            .feed(over_bytes_1xx.as_bytes())
            .expect_err("R8-HTTP-H1: exceeding 64 KiB across 1xx headers must fail closed");
        assert!(format!("{err:#}").contains("exceed limit"));
        assert!(!format!("{err:#}").contains(&big_val_14k));

        // 3. Exceeding 64 KiB byte cap across 1xx (60 KiB) + chunked trailer (6 KiB) fails closed.
        let val_15k = "B".repeat(15 * 1024);
        let val_6k = "C".repeat(6 * 1024);
        let mut over_bytes_trailer = String::new();
        for i in 0..4 {
            over_bytes_trailer.push_str(&format!(
                "HTTP/1.1 103 Early Hints\r\nX-Api-Key: h{i}_{val_15k}\r\n\r\n"
            ));
        }
        over_bytes_trailer.push_str(&format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\nX-Auth-Token: {val_6k}\r\n\r\n"
        ));
        let mut byte_tr_tracker = HttpResponseStreamTracker::new();
        let err = byte_tr_tracker
            .feed(over_bytes_trailer.as_bytes())
            .expect_err("R8-HTTP-H1: exceeding 64 KiB across 1xx + trailers must fail closed");
        assert!(format!("{err:#}").contains("exceed limit"));
        assert!(byte_tr_tracker.parsed_summary().is_err());

        // 4. Duplicate credentials do NOT consume additional cap slots (64 distinct + duplicates OK).
        let mut with_dups = String::from("HTTP/1.1 103 Early Hints\r\n");
        for i in 0..64 {
            with_dups.push_str(&format!("X-Api-Key: uniq_{i:04}\r\n"));
        }
        with_dups.push_str(
            "\r\nHTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n",
        );
        for i in 0..10 {
            with_dups.push_str(&format!("X-Api-Key: uniq_{i:04}\r\n"));
        }
        with_dups.push_str("\r\n");
        let mut dup_tracker = HttpResponseStreamTracker::new();
        dup_tracker.feed(with_dups.as_bytes()).unwrap();
        assert_eq!(
            dup_tracker.parsed_summary().unwrap().extra_secret_headers.len(),
            MAX_ACCUMULATED_RESPONSE_SECRETS
        );
    }

    #[test]
    fn test_r8_http_h2_contains_embedded_jwt_structural_jose_header() {
        let b64url = |raw: &[u8]| -> String {
            String::from_utf8(base64_encode_standard(raw))
                .unwrap()
                .replace('+', "-")
                .replace('/', "_")
                .trim_end_matches('=')
                .to_string()
        };

        // 1. Valid RFC 7515/7516 JOSE headers WITHOUT the literal `eyJ` prefix MUST be caught.
        let non_eyj_headers: &[&[u8]] = &[
            br#"{ "alg": "HS256" }"#,
            br#" {"alg":"RS256","typ":"JWT"}"#,
            b"{\n\"kid\":\"key-1\",\n\"alg\":\"ES256\"\n}",
            b"{\t\"enc\":\"A256GCM\",\"alg\":\"dir\"}",
            b"\r{\"alg\":\"PS256\"}",
            b"\xef\xbb\xbf{\"alg\":\"EdDSA\"}",
            br#"{ "typ": "JWT" }"#,
            br#"{ "jwk": {"kty":"EC"} }"#,
            br#"{ "jku": "https://issuer.example/jwks.json" }"#,
            br#"{ "x5u": "https://issuer.example/cert.pem" }"#,
            br#"{ "x5c": ["MII..."] }"#,
            br#"{ "cty": "JWT" }"#,
            br#"{ "crit": ["exp"] }"#,
        ];
        for hdr in non_eyj_headers {
            let enc = b64url(hdr);
            assert!(
                !enc.starts_with("eyJ"),
                "test vector should exercise non-eyJ JOSE path: {enc}"
            );
            let jwt = format!("{enc}.payload123.sig456");
            assert!(
                contains_embedded_jwt(&jwt),
                "R8-HTTP-H2: must detect non-eyJ RFC 7515 JWT: {jwt}"
            );

            // Also verify padded Base64URL and prefix-joined / multi-dot embeddings.
            let padded_std = String::from_utf8(base64_encode_standard(hdr))
                .unwrap()
                .replace('+', "-")
                .replace('/', "_");
            assert!(contains_embedded_jwt(&format!(
                "a.b.{padded_std}.payload123.sig456.tail"
            )));
            assert!(contains_embedded_jwt(&format!("tok_{enc}.payload123.sig456")));
            assert!(contains_embedded_jwt(&format!("id-{enc}.payload123.sig456")));

            // Request splitter MUST reject the non-eyJ JWT under an otherwise benign query key!
            let raw_req = format!(
                "GET /v1/models?ref={jwt} HTTP/1.1\r\nHost: api.openai.com\r\n\r\n"
            );
            assert!(
                parse_and_split_http_request(raw_req.as_bytes(), Vec::new(), "api.openai.com")
                    .is_err(),
                "R8-HTTP-H2: parse_and_split_http_request must reject non-eyJ JWT in query"
            );
        }

        // 2. Ordinary non-JWT dotted tokens and non-JOSE JSON MUST NOT trigger false positives.
        let non_jose_json = b64url(br#"{ "hello": "world", "version": 2 }"#);
        let benign_cases = [
            "v1.2.3".to_string(),
            "api.openai.com".to_string(),
            "claude-opus-5-5.2026.1".to_string(),
            "foo.bar.baz".to_string(),
            "2026-04-01.release.rc1".to_string(),
            format!("{non_jose_json}.payload.sig"),
            format!("{}.payload.sig", "_".repeat(4096)),
        ];
        for benign in &benign_cases {
            assert!(
                !contains_embedded_jwt(benign),
                "R8-HTTP-H2: unexpected false positive on benign token {benign:?}"
            );
        }

        // 3. [R10-HTTP-M7] Oversized (> 2 KiB decoded) Base64URL header with plausible JSON-object
        //    prefix fails closed (treated as embedded JWT rather than classified safe).
        let huge_hdr = format!(r#"{{ "alg": "HS256", "pad": "{}" }}"#, "x".repeat(3000));
        let huge_enc = b64url(huge_hdr.as_bytes());
        assert!(contains_embedded_jwt(&format!("{huge_enc}.payload.sig")));
    }

    #[test]
    fn test_r8_http_h3_and_pol_h1_authoritative_sse_model_conflict_and_no_eof_flush() {
        // 1. [R8-HTTP-H3 / R10-HTTP-H1] Unrelated custom SSE events NEVER credit response_model on
        //    their own, and conflicting models in custom events now propagate policy model_conflict.
        let custom_only = concat!(
            "event: custom_telemetry\n",
            "data: {\"type\":\"custom_telemetry\",\"model\":\"spoofed-model\"}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"ok\"}}\n\n",
        );
        let sum_custom_only = summarize_response_body("text/event-stream", custom_only.as_bytes());
        assert_eq!(sum_custom_only.model, None);
        assert!(!sum_custom_only.model_conflict);
        assert_eq!(sum_custom_only.text, "ok");

        let custom_then_anth = concat!(
            "event: custom_telemetry\n",
            "data: {\"type\":\"custom_telemetry\",\"model\":\"spoofed-model\"}\n\n",
            "event: custom_probe\n",
            "data: {\"choices\":[],\"model\":\"spoofed-choices\"}\n\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"ok\"}}\n\n",
        );
        let sum_conflict =
            summarize_response_body("text/event-stream", custom_then_anth.as_bytes());
        assert_eq!(sum_conflict.model, None);
        assert!(sum_conflict.model_conflict);
        assert_eq!(sum_conflict.text, "ok");

        let benign_custom_then_anth = concat!(
            "event: custom_telemetry\n",
            "data: {\"type\":\"custom_telemetry\",\"latency_ms\":12}\n\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"ok\"}}\n\n",
        );
        let (m, txt) = response_model_text("text/event-stream", benign_custom_then_anth.as_bytes());
        assert_eq!(m.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(txt, "ok");

        // 2. [R8-HTTP-H3] Authoritative providers (OpenAI Responses, Chat Completions, Gemini/AGY).
        let oai_resp = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n\n",
        );
        assert_eq!(
            response_model_text("text/event-stream", oai_resp.as_bytes()),
            (Some("gpt-6.2-astra".to_string()), "hi".to_string())
        );

        let chat_comp = concat!(
            "data: {\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-sol\",\"choices\":[{\"delta\":{\"content\":\"hey\"}}]}\n\n",
            "data: [DONE]\n\n",
        );
        assert_eq!(
            response_model_text("text/event-stream", chat_comp.as_bytes()),
            (Some("gpt-6.2-sol".to_string()), "hey".to_string())
        );

        let gemini_agy = "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"gem\"}]}}],\"modelVersion\":\"gemini-4-neon\"}}\n\n";
        assert_eq!(
            response_model_text("text/event-stream", gemini_agy.as_bytes()),
            (Some("gemini-4-neon".to_string()), "gem".to_string())
        );

        // 3. [R8-HTTP-H3] Conflicting authoritative models MUST invalidate response_model even
        //    after > PREVIEW_MAX_CHARS of preview text have already arrived!
        let mut conflicting_sse = String::from(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n\n",
        );
        for _ in 0..40 {
            conflicting_sse.push_str(
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"0123456789\"}\n\n",
            );
        }
        conflicting_sse.push_str(
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\"}}\n\n",
        );
        let (conflict_model, conflict_preview) =
            response_model_text("text/event-stream", conflicting_sse.as_bytes());
        assert_eq!(
            conflict_model, None,
            "R8-HTTP-H3: conflicting authoritative models must invalidate response_model"
        );
        assert_eq!(conflict_preview.chars().count(), PREVIEW_MAX_CHARS);

        // 4. [R8-Pol-H1] Undispatched SSE `data:` at EOF without terminating blank line MUST NOT
        //    be flushed or supply `response_model`.
        let eof_no_blank_lf =
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n";
        assert_eq!(
            response_model_text("text/event-stream", eof_no_blank_lf.as_bytes()),
            (None, String::new())
        );
        let eof_no_newline =
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}";
        assert_eq!(
            response_model_text("", eof_no_newline.as_bytes()),
            (None, String::new())
        );

        // Dispatched event followed by undispatched trailing EOF data with a conflicting model
        // propagates policy conflict (`[R10-HTTP-H1]`), whereas same-canonical undispatched EOF
        // preserves the dispatched spelling cleanly.
        let dispatched_plus_eof_conflict = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"discarded-conflict\"}}\n",
        );
        let sum_eof_conflict =
            summarize_response_body("text/event-stream", dispatched_plus_eof_conflict.as_bytes());
        assert_eq!(sum_eof_conflict.model, None);
        assert!(sum_eof_conflict.model_conflict);

        let dispatched_plus_eof_same = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5-20261101\"}}\n",
        );
        let sum_eof_same =
            summarize_response_body("text/event-stream", dispatched_plus_eof_same.as_bytes());
        assert_eq!(sum_eof_same.model.as_deref(), Some("claude-opus-5-5"));
        assert!(!sum_eof_same.model_conflict);

        // 5. Valid non-SSE JSON and NDJSON bodies still work cleanly.
        let ndjson = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
            "{\"type\":\"response.output_text.delta\",\"delta\":\"ndjson ok\"}\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
        );
        assert_eq!(
            response_model_text("application/x-ndjson", ndjson.as_bytes()),
            (Some("gpt-6.2-astra".to_string()), "ndjson ok".to_string())
        );

        let ndjson_conflict = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\"}}\n",
        );
        assert_eq!(
            response_model_text("application/x-ndjson", ndjson_conflict.as_bytes()).0,
            None
        );

        let ndjson_truncated = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
            "{\"type\":\"response.completed\"",
        );
        assert_eq!(
            response_model_text("application/x-ndjson", ndjson_truncated.as_bytes()),
            (None, String::new())
        );
    }

    #[test]
    fn test_r8_http_m1_m2_m3_l2_l3_raw_bytes_ws_protocol_zeroize_and_auth_schemes() {
        // 1. [R8-HTTP-M1 & M2] Preserve exact non-UTF-8 wire bytes (obs-text 0x80..=0xFF) in
        //    credential headers across 1xx, final headers, and chunked trailers, AND preserve
        //    header types so Set-Cookie attributes never become standalone secret candidates.
        let mut raw_resp: Vec<u8> = Vec::new();
        raw_resp.extend_from_slice(b"HTTP/1.1 103 Early Hints\r\nX-Auth-Token: inter\xff\xfeSecret1\r\n\r\n");
        raw_resp.extend_from_slice(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Api-Key: final\x80\xffSecret2\r\nSet-Cookie: sid=cookie\xfeSecret3; Path=/; ExtAttr=PublicExtension123\r\n\r\n",
        );
        raw_resp.extend_from_slice(b"2\r\nok\r\n0\r\nX-Session-Token: trail\x90\xffSecret4\r\n\r\n");

        let mut tracker = HttpResponseStreamTracker::new();
        tracker.feed(&raw_resp).unwrap();
        let parsed = tracker.parsed_summary().unwrap();

        let all_typed = parsed.all_secret_response_headers();
        assert!(all_typed.contains(&("x-auth-token".to_string(), b"inter\xff\xfeSecret1".to_vec())));
        assert!(all_typed.contains(&("x-api-key".to_string(), b"final\x80\xffSecret2".to_vec())));
        assert!(all_typed.contains(&(
            "set-cookie".to_string(),
            b"sid=cookie\xfeSecret3; Path=/; ExtAttr=PublicExtension123".to_vec(),
        )));
        assert!(all_typed.contains(&(
            "x-session-token".to_string(),
            b"trail\x90\xffSecret4".to_vec(),
        )));
        // None of the captured values should have U+FFFD replacement bytes.
        for (_, v) in &all_typed {
            assert!(!v.windows(3).any(|w| w == "\u{fffd}".as_bytes()));
        }

        let typed_slices: Vec<TypedSecretSlice<'_>> = all_typed
            .iter()
            .map(|(k, v)| TypedSecretSlice {
                header_name: k.as_str(),
                value: v.as_slice(),
            })
            .collect();
        // Raw wire bytes echoed in haystack are caught; Set-Cookie extension attribute is NOT!
        assert!(!scan_for_typed_secret_leaks(&[("h", b"leak final\x80\xffSecret2")], &typed_slices).is_empty());
        assert!(!scan_for_typed_secret_leaks(&[("h", b"leak inter\xff\xfeSecret1")], &typed_slices).is_empty());
        assert!(!scan_for_typed_secret_leaks(&[("h", b"leak cookie\xfeSecret3")], &typed_slices).is_empty());
        assert!(!scan_for_typed_secret_leaks(&[("h", b"leak trail\x90\xffSecret4")], &typed_slices).is_empty());
        assert!(
            scan_for_typed_secret_leaks(&[("h", b"PublicExtension123")], &typed_slices).is_empty(),
            "R8-HTTP-M1: Set-Cookie extension attribute must not become a standalone secret candidate"
        );

        // 2. [R8-HTTP-M3] Individual comma-separated Sec-WebSocket-Protocol tokens are extracted.
        let ws_proto_secret = [TypedSecretSlice {
            header_name: "sec-websocket-protocol",
            value: b"realtime, opaque-offer-secret-111, second-token-222",
        }];
        assert!(
            !scan_for_typed_secret_leaks(&[("h", b"echo opaque-offer-secret-111")], &ws_proto_secret)
                .is_empty(),
            "R8-HTTP-M3: individual Sec-WebSocket-Protocol token #2 must be detected"
        );
        assert!(
            !scan_for_typed_secret_leaks(&[("h", b"echo second-token-222")], &ws_proto_secret)
                .is_empty(),
            "R8-HTTP-M3: individual Sec-WebSocket-Protocol token #3 must be detected"
        );

        // 3. [R8-HTTP-L2] Zeroizing scratch helpers return None on unchanged marker inputs.
        assert!(percent_decode_lenient(b"plain%ZZtext").is_none());
        assert_eq!(
            percent_decode_lenient(b"a%20b").as_deref().map(Vec::as_slice),
            Some(b"a b".as_slice())
        );
        let mut buf = Vec::new();
        assert!(!json_unescape_haystack(b"plain\\qtext", &mut buf));
        buf.clear();
        assert!(json_unescape_haystack(b"a\\/b", &mut buf));
        assert_eq!(buf, b"a/b");

        // 4. [R8-HTTP-L3] Public HTTP auth scheme keywords in WWW-Authenticate / Proxy-Authenticate
        //    must NEVER trigger false alarms (e.g. against masked `Authorization: Bearer ...`).
        for hdr in ["www-authenticate", "proxy-authenticate"] {
            for scheme in [
                "Bearer",
                "Basic",
                "Digest",
                "HOBA",
                "Mutual",
                "Negotiate",
                "OAuth",
                "SCRAM-SHA-256",
                "vapid",
                "bearer, digest",
            ] {
                let s = [TypedSecretSlice {
                    header_name: hdr,
                    value: scheme.as_bytes(),
                }];
                let hay = format!("Authorization: {scheme} \0\0\0\0\0\0\0\0");
                assert!(
                    scan_for_typed_secret_leaks(&[("record0", hay.as_bytes())], &s).is_empty(),
                    "R8-HTTP-L3: scheme-only {hdr}: {scheme} must not trigger leak alarm"
                );
            }
        }
        // Challenge carrying an actual opaque credential still triggers leak detection.
        let real_challenge = [TypedSecretSlice {
            header_name: "www-authenticate",
            value: b"Negotiate RealOpaqueChallengeSecret999",
        }];
        assert!(
            !scan_for_typed_secret_leaks(
                &[("h", b"echo RealOpaqueChallengeSecret999")],
                &real_challenge
            )
            .is_empty()
        );
        assert!(
            scan_for_typed_secret_leaks(&[("h", b"Authorization: Negotiate ")], &real_challenge)
                .is_empty()
        );
    }

    #[test]
    fn test_r8_proxy_m9_framing_only_response_tracker() {
        let head = concat!(
            "HTTP/1.1 103 Early Hints\r\nLink: </a.css>; rel=preload\r\n\r\n",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
        );
        let chunk_payload = "Z".repeat(4096);
        let mut wire = head.as_bytes().to_vec();
        for _ in 0..8 {
            wire.extend_from_slice(format!("{:x}\r\n{}\r\n", chunk_payload.len(), chunk_payload).as_bytes());
        }
        wire.extend_from_slice(b"0\r\nX-Trailer: done\r\n\r\n");

        let mut tracker = HttpResponseStreamTracker::new_framing_only("POST");
        assert!(tracker.is_framing_only());
        let mut forwarded = Vec::with_capacity(wire.len());
        let mut forwarded_len = 0usize;
        let mut peak_retained = 0usize;

        for piece in wire.chunks(513) {
            tracker.feed(piece).unwrap();
            let valid = tracker.validated_wire_len();
            if valid > forwarded_len {
                let slice = tracker
                    .wire_slice(forwarded_len, valid)
                    .expect("unreleased validated slice available");
                forwarded.extend_from_slice(slice);
                forwarded_len = valid;
                tracker.release_forwarded_wire(forwarded_len);
            }
            peak_retained = peak_retained.max(tracker.raw_bytes().len());
        }

        assert!(tracker.is_complete());
        assert!(tracker.is_keep_alive());
        assert_eq!(forwarded, wire);
        assert_eq!(tracker.raw_bytes().len(), 0);
        assert_eq!(tracker.drained_wire_len(), wire.len());
        assert_eq!(tracker.total_wire_bytes(), wire.len());
        assert!(
            peak_retained < 1024,
            "framing-only tracker must release forwarded wire bytes incrementally (peak={peak_retained})"
        );
        assert!(tracker.parsed_summary().is_err());

        // Body limit is STILL enforced in framing-only mode after draining earlier chunks!
        let mut limited = HttpResponseStreamTracker::with_limits("POST", 10, 1024);
        limited.framing_only = true;
        limited
            .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n123456\r\n")
            .unwrap();
        let v = limited.validated_wire_len();
        limited.release_forwarded_wire(v);
        assert_eq!(limited.raw_bytes().len(), 0);
        assert!(
            limited.feed(b"5\r\n78901\r\n0\r\n\r\n").is_err(),
            "framing-only tracker must still enforce max_body_bytes across drained chunks"
        );
    }

    #[test]
    fn test_r9_http_h1_m1_m4_m5_m6_m7_m8_hardening() {
        let b64url = |raw: &[u8]| -> String {
            String::from_utf8(base64_encode_standard(raw))
                .unwrap()
                .replace('+', "-")
                .replace('/', "_")
                .trim_end_matches('=')
                .to_string()
        };

        // 1. [R9-HTTP-H1] 5-part compact JWE detection including direct-encryption JWE with
        //    empty encrypted-key segment (`hdr..iv.ciphertext.tag`, RFC 7516 §§5.1, 7.1).
        let jwe_dir_hdr = b64url(br#"{"alg":"dir","enc":"A256GCM"}"#);
        let jwe_dir_non_eyj = b64url(b"{ \"alg\": \"dir\", \"enc\": \"A256GCM\" }");
        assert!(!jwe_dir_non_eyj.starts_with("eyJ"));
        let jwe_dir_bom = b64url(b"\xef\xbb\xbf{\"enc\":\"A256GCM\",\"alg\":\"dir\"}");
        assert!(!jwe_dir_bom.starts_with("eyJ"));

        for hdr in [&jwe_dir_hdr, &jwe_dir_non_eyj, &jwe_dir_bom] {
            let direct_jwe = format!("{hdr}..ivSegment123456.cipherText7890.authTag123456");
            assert!(
                contains_embedded_jwt(&direct_jwe),
                "R9-HTTP-H1: must detect 5-part direct-encryption compact JWE: {direct_jwe}"
            );
            // Direct JWE with empty ciphertext (zero-length plaintext AEAD) and embedded in a
            // longer dotted run must also be detected.
            assert!(contains_embedded_jwt(&format!(
                "{hdr}..ivSegment123456..authTag123456"
            )));
            assert!(contains_embedded_jwt(&format!(
                "prefix.a.{hdr}..ivSegment123456.cipherText7890.authTag123456.suffix"
            )));
            assert!(contains_embedded_jwt(&format!(
                "tok_{hdr}..ivSegment123456.cipherText7890.authTag123456"
            )));
            // Wrapped-key JWE (non-empty enc_key) and empty-IV JWE must also be detected.
            assert!(contains_embedded_jwt(&format!(
                "{hdr}.wrappedKey999.ivSegment123.cipherText.authTag"
            )));
            assert!(contains_embedded_jwt(&format!(
                "{hdr}.wrappedKey999..cipherText.authTag"
            )));
            // Request splitter MUST reject direct-encryption JWE under a benign query key.
            let raw_req = format!(
                "GET /v1/models?ref={direct_jwe} HTTP/1.1\r\nHost: api.openai.com\r\n\r\n"
            );
            assert!(
                parse_and_split_http_request(raw_req.as_bytes(), Vec::new(), "api.openai.com")
                    .is_err(),
                "R9-HTTP-H1: parse_and_split_http_request must reject direct JWE in query param"
            );
        }
        // Negative cases: short header, missing tag, 3-part empty middle, and non-JOSE JSON.
        let non_jose = b64url(br#"{ "hello": "world" }"#);
        assert!(!contains_embedded_jwt("eyJ..iv.ct.tag"));
        assert!(!contains_embedded_jwt(&format!("{jwe_dir_hdr}..iv.ct.")));
        assert!(!contains_embedded_jwt(&format!("{jwe_dir_hdr}....")));
        assert!(!contains_embedded_jwt("eyJ1..s"));
        assert!(!contains_embedded_jwt(&format!("{non_jose}..iv.ct.tag")));

        // 2. [R9-HTTP-M1] RFC 9449 `DPoP` request header MUST be masked in Record 0.
        assert!(is_secret_request_header("DPoP"));
        assert!(is_secret_request_header("dpop"));
        let dpop_proof = "eyJ0eXAiOiJkcG9wK2p3dCIsImFsZyI6IkVTMjU2In0.eyJqdGkiOiJ1bmlxdWUtMTIzIn0.sigDPoP999";
        let dpop_req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nDPoP: {dpop_proof}\r\nContent-Length: 2\r\n\r\n"
        );
        let split_dpop =
            parse_and_split_http_request(dpop_req.as_bytes(), b"{}".to_vec(), "api.openai.com")
                .expect("valid HTTP request with DPoP");
        assert!(split_dpop.secret_header_names.contains(&"dpop".to_string()));
        assert!(
            !split_dpop
                .record0_layout
                .masked_inner_plaintext
                .windows(10)
                .any(|w| w == b"sigDPoP999"),
            "R9-HTTP-M1: DPoP proof JWT bytes must never appear in masked Record 0"
        );
        // Unmasked DPoP header MUST fail Verifier Record 0 validation.
        let mut unmasked_dpop = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nDPoP: {dpop_proof}\r\nContent-Length: 2\r\n\r\n"
        )
        .into_bytes();
        let hdr_len = unmasked_dpop.len();
        unmasked_dpop.push(CONTENT_APPLICATION_DATA);
        let bad_dpop_layout = Record0Layout {
            header_len: hdr_len,
            secret_spans: Vec::new(),
            masked_inner_plaintext: unmasked_dpop,
        };
        assert!(
            verifier_validate_record0_layout(&bad_dpop_layout, "api.openai.com", 2).is_err(),
            "R9-HTTP-M1: unmasked DPoP header must be rejected by verifier_validate_record0_layout"
        );

        // 3. [R9-HTTP-M4] Dispatched SSE payload with invalid joined JSON MUST NOT fall back to
        //    per-line JSON parsing.
        let stacked_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"spoofed-stacked\"}}\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"bad\"}}\n\n",
        );
        let stacked_sum = summarize_response_body("text/event-stream", stacked_sse.as_bytes());
        assert_eq!(stacked_sum.model, None);
        assert!(!stacked_sum.model_conflict);
        assert!(stacked_sum.text.is_empty());

        let partial_invalid_sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"spoofed-fragment\"}}\n",
            "data: NOT_VALID_JSON\n\n",
        );
        let frag_sum = summarize_response_body("text/event-stream", partial_invalid_sse.as_bytes());
        assert_eq!(frag_sum.model, None);
        assert!(!frag_sum.model_conflict);

        // 4. [R9-HTTP-M5 & M6 / R10-HTTP-H1] Authoritative model absence, single model, explicit
        //    conflict, and cap exhaustion (while keeping exact-cap clean and preview bounded).
        let sum_absent = summarize_response_body("text/event-stream", b"data: {}\n\n");
        assert_eq!(sum_absent.model, None);
        assert!(!sum_absent.model_conflict);
        let sum_single = summarize_response_body(
            "text/event-stream",
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        assert_eq!(sum_single.model.as_deref(), Some("claude-opus-5-5"));
        assert!(!sum_single.model_conflict);
        let sum_conflict = summarize_response_body(
            "text/event-stream",
            concat!(
                "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"model\":\"claude-opus-5-5\"}}\n\n",
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\"}}\n\n",
            )
            .as_bytes(),
        );
        assert_eq!(sum_conflict.model, None);
        assert!(sum_conflict.model_conflict);

        // Exact MAX_SUMMARY_EVENTS followed by [DONE] leaves zero unexamined events -> NO conflict.
        let mut exact_cap_sse = String::with_capacity(MAX_SUMMARY_EVENTS * 16 + 128);
        exact_cap_sse.push_str(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        exact_cap_sse.push_str(
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hello-preview\"}}\n\n",
        );
        for _ in 2..MAX_SUMMARY_EVENTS {
            exact_cap_sse.push_str("data: {}\n\n");
        }
        exact_cap_sse.push_str("data: [DONE]\n\n");
        let exact_sum = summarize_response_body("text/event-stream", exact_cap_sse.as_bytes());
        assert_eq!(exact_sum.model.as_deref(), Some("claude-opus-5-5"));
        assert!(!exact_sum.model_conflict);
        assert_eq!(exact_sum.text, "hello-preview");

        // One extra event past MAX_SUMMARY_EVENTS -> model=None, response_model_conflict=true,
        // bounded preview retained!
        let mut over_cap_sse = exact_cap_sse;
        over_cap_sse.push_str(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"hidden-conflict\"}}\n\n",
        );
        let over_sum = summarize_response_body("text/event-stream", over_cap_sse.as_bytes());
        assert_eq!(over_sum.model, None);
        assert!(
            over_sum.model_conflict,
            "R9-HTTP-M5: SSE stream exceeding MAX_SUMMARY_EVENTS must set response_model_conflict"
        );
        assert_eq!(over_sum.text, "hello-preview");

        // Dropped excess `data:` lines within one dispatched SSE event -> model_conflict=true!
        let mut excess_data_sse = String::with_capacity(MAX_SUMMARY_EVENTS * 8 + 256);
        excess_data_sse.push_str(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        for _ in 0..=MAX_SUMMARY_EVENTS {
            excess_data_sse.push_str("data: x\n");
        }
        excess_data_sse.push('\n');
        let excess_data_sum =
            summarize_response_body("text/event-stream", excess_data_sse.as_bytes());
        assert_eq!(excess_data_sum.model, None);
        assert!(
            excess_data_sum.model_conflict,
            "R9-HTTP-M5: dropped excess SSE data: lines must set response_model_conflict"
        );

        // NDJSON exceeding MAX_SUMMARY_EVENTS -> model=None, response_model_conflict=true!
        let mut over_cap_ndjson = String::with_capacity(MAX_SUMMARY_EVENTS * 8 + 256);
        over_cap_ndjson
            .push_str("{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n");
        over_cap_ndjson.push_str("{\"type\":\"response.output_text.delta\",\"delta\":\"nd-ok\"}\n");
        for _ in 2..MAX_SUMMARY_EVENTS {
            over_cap_ndjson.push_str("{}\n");
        }
        over_cap_ndjson.push_str(
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"hidden-nd-conflict\"}}\n",
        );
        let over_nd_sum =
            summarize_response_body("application/x-ndjson", over_cap_ndjson.as_bytes());
        assert_eq!(over_nd_sum.model, None);
        assert!(
            over_nd_sum.model_conflict,
            "R9-HTTP-M5: NDJSON exceeding MAX_SUMMARY_EVENTS must set response_model_conflict"
        );
        assert_eq!(over_nd_sum.text, "nd-ok");

        // Verify `ParsedHttpResponse::response_model_conflict` end-to-end through tracker.
        let conflict_sse_body = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\"}}\n\n",
        );
        let raw_conflict_http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
            conflict_sse_body.len(),
            conflict_sse_body
        );
        let mut tr_conflict = HttpResponseStreamTracker::new();
        tr_conflict.feed(raw_conflict_http.as_bytes()).unwrap();
        let parsed_conflict = tr_conflict.parsed_summary().unwrap();
        assert_eq!(parsed_conflict.response_model, None);
        assert!(parsed_conflict.response_model_conflict);

        let absent_body = b"data: {}\n\n";
        let raw_absent_http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
            absent_body.len()
        );
        let mut tr_absent = HttpResponseStreamTracker::new();
        tr_absent.feed(raw_absent_http.as_bytes()).unwrap();
        tr_absent.feed(absent_body).unwrap();
        let parsed_absent = tr_absent.parsed_summary().unwrap();
        assert_eq!(parsed_absent.response_model, None);
        assert!(!parsed_absent.response_model_conflict);

        // 5. [R9-HTTP-M7] Content-Type selects parser directly (single-record NDJSON uses
        //    authoritative event rules, never the whole-document JSON shortcut).
        let single_telemetry_ndjson = br#"{"type":"telemetry","model":"spoofed-single-ndjson"}"#;
        for ct in [
            "application/x-ndjson",
            "application/x-ndjson; charset=utf-8",
            "application/jsonl",
            "application/ndjson",
        ] {
            let sum = summarize_response_body(ct, single_telemetry_ndjson);
            assert_eq!(
                sum.model, None,
                "R9-HTTP-M7: single-record {ct} telemetry must NOT supply model via JSON shortcut"
            );
            assert!(!sum.model_conflict);

            let single_auth_ndjson =
                br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","output_text":"ok"}}"#;
            let auth_sum = summarize_response_body(ct, single_auth_ndjson);
            assert_eq!(
                auth_sum.model.as_deref(),
                Some("gpt-6.2-astra"),
                "R9-HTTP-M7: single-record authoritative {ct} event must still supply model"
            );
        }
        // Declared `application/json` must NOT parse SSE streams.
        let sse_as_json = summarize_response_body(
            "application/json",
            b"data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        assert_eq!(sse_as_json.model, None);
        assert!(!sse_as_json.model_conflict);

        // 6. [R9-HTTP-M8] Inline interim credential cap + O(1) hash-based deduplication.
        let mut interim_over = String::from("HTTP/1.1 103 Early Hints\r\n");
        for idx in 0..=MAX_ACCUMULATED_RESPONSE_SECRETS {
            interim_over.push_str(&format!("X-Auth-Token: interim-secret-{idx}\r\n"));
        }
        interim_over.push_str("\r\n");
        let mut tr_over = HttpResponseStreamTracker::new();
        assert!(
            tr_over.feed(interim_over.as_bytes()).is_err(),
            "R9-HTTP-M8: 65th distinct interim credential header must fail closed inline"
        );

        // Exactly 64 distinct + 200 duplicate interim credentials + final 200 with 1000 distinct
        // credentials must succeed cleanly in O(1) per header with exact deduplication.
        let mut many_creds = String::from("HTTP/1.1 103 Early Hints\r\n");
        for idx in 0..MAX_ACCUMULATED_RESPONSE_SECRETS {
            many_creds.push_str(&format!("X-Auth-Token: interim-{idx}\r\n"));
        }
        for _ in 0..200 {
            many_creds.push_str("X-Auth-Token: interim-0\r\n");
        }
        many_creds.push_str("\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n");
        for idx in 0..1000 {
            many_creds.push_str(&format!("X-Api-Key: fk-{idx}\r\n"));
        }
        many_creds.push_str("X-Api-Key: fk-0\r\n\r\n{}");
        let mut tr_many = HttpResponseStreamTracker::new();
        tr_many.feed(many_creds.as_bytes()).unwrap();
        let parsed_many = tr_many.parsed_summary().unwrap();
        assert_eq!(
            parsed_many.extra_secret_headers.len(),
            MAX_ACCUMULATED_RESPONSE_SECRETS
        );
        assert_eq!(parsed_many.raw_final_secret_headers.len(), 1000);
        assert_eq!(
            parsed_many.all_secret_response_headers().len(),
            1000 + MAX_ACCUMULATED_RESPONSE_SECRETS
        );
    }

    #[tokio::test]
    async fn test_r10_http_h1_h2_m3_m4_m5_m6_m7_m10_l2_l3_hardening() {
        let b64url = |raw: &[u8]| -> String {
            String::from_utf8(base64_encode_standard(raw))
                .unwrap()
                .replace('+', "-")
                .replace('/', "_")
                .trim_end_matches('=')
                .to_string()
        };

        // 1. [R10-HTTP-H1] Non-authoritative JSON envelopes MUST NOT supply `response_model`,
        //    and contradictory literal SSE `event:` vs JSON `"type"` MUST NOT credit model/preview.
        let decoy_json = br#"{"type":"telemetry","model":"gpt-6.2-astra","response":{"model":"gpt-6.2-astra"}}"#;
        let decoy_sum = summarize_response_body("application/json", decoy_json);
        assert_eq!(
            decoy_sum.model, None,
            "R10-HTTP-H1: non-authoritative JSON telemetry must not supply response_model"
        );
        assert!(!decoy_sum.model_conflict);

        let generic_root_model = br#"{"foo":"bar","model":"gpt-6.2-astra"}"#;
        let generic_sum = summarize_response_body("application/json", generic_root_model);
        assert_eq!(generic_sum.model, None);
        assert!(!generic_sum.model_conflict);

        let contradictory_sse = concat!(
            "event: ping\n",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: ping\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"spoofed\"}}\n\n",
            "event: MESSAGE_START\n",
            "data: {\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        let contra_sum = summarize_response_body("text/event-stream", contradictory_sse.as_bytes());
        assert_eq!(contra_sum.model, None);
        assert!(
            contra_sum.text.is_empty(),
            "R10-HTTP-H1: contradictory SSE event name vs JSON type must not supply preview"
        );

        // 2. [R10-HTTP-M3] JSON arrays with conflicting models MUST set `response_model_conflict`
        //    and clear `response_model` (while consistent Gemini arrays keep model + preview).
        let array_conflict = br#"[
            {"type":"response.created","response":{"model":"gpt-6.2-astra"}},
            {"type":"response.completed","response":{"model":"gpt-5-mini","output_text":"done"}}
        ]"#;
        let arr_conf_sum = summarize_response_body("application/json", array_conflict);
        assert_eq!(arr_conf_sum.model, None);
        assert!(
            arr_conf_sum.model_conflict,
            "R10-HTTP-M3: JSON array with conflicting models must set response_model_conflict"
        );

        let gemini_array_ok = br#"[
            {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}],"modelVersion":"gemini-4-neon"},
            {"candidates":[{"content":{"parts":[{"text":"world"}]}}],"modelVersion":"gemini-4-neon"}
        ]"#;
        let gem_arr_sum = summarize_response_body("application/json", gemini_array_ok);
        assert_eq!(gem_arr_sum.model.as_deref(), Some("gemini-4-neon"));
        assert!(!gem_arr_sum.model_conflict);
        assert_eq!(gem_arr_sum.text, "Hello world");

        // 3. [R10-HTTP-H2] All high-confidence API key/token families rejected in decoded query
        //    keys AND values (split literals with concat! for push protection).
        let secret_tokens = [
            format!("{}{}", concat!("sk-", "svcacct-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-", "admin-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-", "org-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-", "proj-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-ant-", "admin01-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-ant-", "api03-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-ant-", "oat01-"), "TestSecretValue123456"),
            format!("{}{}", concat!("sk-ant-", "ort01-"), "TestSecretValue123456"),
            format!("{}{}", concat!("ya", "29."), "a0AfH6SMExampleToken12345"),
            format!("{}{}", concat!("AI", "za"), "SyTestKeyValue1234567890ABCDEFGH"),
            format!("{}{}", concat!("gh", "p_"), "1234567890abcdefghij1234"),
            format!("{}{}", concat!("gh", "o_"), "1234567890abcdefghij1234"),
            format!("{}{}", concat!("gh", "u_"), "1234567890abcdefghij1234"),
            format!("{}{}", concat!("gh", "s_"), "1234567890abcdefghij1234"),
            format!("{}{}", concat!("gh", "r_"), "1234567890abcdefghij1234"),
            format!("{}{}", concat!("github_", "pat_"), "11ABCDEF1234567890abcdef"),
            format!("{}{}", concat!("xox", "b-"), "123456789012-123456789012"),
            format!("{}{}", concat!("xox", "p-"), "123456789012-123456789012"),
            format!("{}{}", concat!("xox", "a-"), "123456789012-123456789012"),
            format!("{}{}", concat!("xox", "r-"), "123456789012-123456789012"),
            format!("{}{}", concat!("xox", "s-"), "123456789012-123456789012"),
            format!("{}{}", concat!("AK", "IA"), "IOSFODNN7EXAMPLE"),
            format!("{}{}", concat!("AS", "IA"), "IOSFODNN7EXAMPLE"),
            format!("{}{}", concat!("sk_", "live_"), "1234567890abcdefghij"),
            format!("{}{}", concat!("rk_", "live_"), "1234567890abcdefghij"),
        ];
        for tok in &secret_tokens {
            let as_val = format!("/v1/messages?beta={tok}");
            let as_key = format!("/v1/messages?{tok}=1");
            assert!(
                check_no_sensitive_query_params(&as_val).is_err(),
                "R10-HTTP-H2: query value carrying secret family must be rejected"
            );
            assert!(
                check_no_sensitive_query_params(&as_key).is_err(),
                "R10-HTTP-H2: query key carrying secret family must be rejected"
            );
        }
        // Benign region query mentioning ASIA remains allowed.
        assert!(check_no_sensitive_query_params("/v1/messages?region=ASIA&tz=ASIA/Tokyo").is_ok());

        // 4. [R10-HTTP-M4] Auto framing recognizes SSE streams with comment / blank-line / id /
        //    retry preambles, preserving previews AND running the MAX_SUMMARY_EVENTS conflict cap.
        for preamble in [
            ": keepalive comment\n\n",
            "\n\n",
            "id: 42\n",
            "retry: 3000\n",
        ] {
            let body = format!(
                "{preamble}event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"model\":\"claude-opus-5-5\"}}}}\n\nevent: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"delta\":{{\"text\":\"preamble-ok\"}}}}\n\n"
            );
            let sum = summarize_response_body("", body.as_bytes());
            assert_eq!(sum.model.as_deref(), Some("claude-opus-5-5"));
            assert!(!sum.model_conflict);
            assert_eq!(sum.text, "preamble-ok");
        }
        let mut preamble_over_cap = String::from(": keepalive\n\n");
        preamble_over_cap.push_str(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        for _ in 1..=MAX_SUMMARY_EVENTS {
            preamble_over_cap.push_str("data: {}\n\n");
        }
        let over_preamble_sum = summarize_response_body("", preamble_over_cap.as_bytes());
        assert_eq!(over_preamble_sum.model, None);
        assert!(
            over_preamble_sum.model_conflict,
            "R10-HTTP-M4: Auto SSE stream with comment preamble must still enforce event-cap conflict"
        );

        // 5. [R10-HTTP-M5] Strict NDJSON splitting rejects bare `\r` and non-JSON Unicode whitespace,
        //    while accepting valid LF and CRLF record delimiters.
        let bare_cr_ndjson = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\r",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
        );
        let bare_cr_sum =
            summarize_response_body("application/x-ndjson", bare_cr_ndjson.as_bytes());
        assert_eq!(bare_cr_sum.model, None);
        assert!(bare_cr_sum.text.is_empty());

        let nbsp_ndjson =
            "\u{00A0}{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"output_text\":\"ok\"}}\n";
        let nbsp_sum = summarize_response_body("application/x-ndjson", nbsp_ndjson.as_bytes());
        assert_eq!(nbsp_sum.model, None);
        assert!(nbsp_sum.text.is_empty());

        let crlf_ndjson = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\r\n",
            "{\"type\":\"response.output_text.delta\",\"delta\":\"crlf-ok\"}\r\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\r\n",
        );
        let crlf_sum = summarize_response_body("application/x-ndjson", crlf_ndjson.as_bytes());
        assert_eq!(crlf_sum.model.as_deref(), Some("gpt-6.2-astra"));
        assert!(!crlf_sum.model_conflict);
        assert_eq!(crlf_sum.text, "crlf-ok");

        // 6. [R10-HTTP-M6] Dedicated RFC 7464 `application/json-seq` (`\x1e ... \n`) framing.
        assert_eq!(
            summary_framing_from_content_type("application/json-seq; charset=utf-8"),
            SummaryFraming::JsonSeq
        );
        let json_seq_ok = concat!(
            "\x1e{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
            "\x1e{\"type\":\"response.output_text.delta\",\"delta\":\"seq-ok\"}\n",
            "\x1e{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
        );
        let seq_sum = summarize_response_body("application/json-seq", json_seq_ok.as_bytes());
        assert_eq!(seq_sum.model.as_deref(), Some("gpt-6.2-astra"));
        assert!(!seq_sum.model_conflict);
        assert_eq!(seq_sum.text, "seq-ok");

        let json_seq_conflict = concat!(
            "\x1e{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
            "\x1e{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\"}}\n",
        );
        let seq_conf_sum =
            summarize_response_body("application/json-seq", json_seq_conflict.as_bytes());
        assert_eq!(seq_conf_sum.model, None);
        assert!(seq_conf_sum.model_conflict);

        // Truncated record (missing trailing LF) is ignored per RFC 7464 §2.2; non-RS plain JSON
        // under `application/json-seq` is not parsed.
        let json_seq_trunc = "\x1e{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"output_text\":\"ok\"}}";
        assert_eq!(
            summarize_response_body("application/json-seq", json_seq_trunc.as_bytes()).model,
            None
        );
        let plain_as_seq =
            b"{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"output_text\":\"ok\"}}";
        assert_eq!(
            summarize_response_body("application/json-seq", plain_as_seq).model,
            None
        );

        let mut over_cap_seq = String::with_capacity(MAX_SUMMARY_EVENTS * 8 + 256);
        over_cap_seq.push_str(
            "\x1e{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n",
        );
        for _ in 1..=MAX_SUMMARY_EVENTS {
            over_cap_seq.push_str("\x1e{}\n");
        }
        let over_seq_sum =
            summarize_response_body("application/json-seq", over_cap_seq.as_bytes());
        assert_eq!(over_seq_sum.model, None);
        assert!(over_seq_sum.model_conflict);

        // 7. [R10-HTTP-M7] Fail-closed JOSE budget overflow (direct & prefixed) AND RFC 7519 §6
        //    unsecured JWT (`hdr.payload.` with empty 3rd segment).
        let huge_hdr = format!(r#"{{ "alg": "HS256", "pad": "{}" }}"#, "x".repeat(3000));
        let huge_enc = b64url(huge_hdr.as_bytes());
        assert!(contains_embedded_jwt(&format!("{huge_enc}.payload.sig")));
        assert!(contains_embedded_jwt(&format!("tok_{huge_enc}.payload.sig")));

        let unsec_hdr_std = b64url(br#"{"alg":"none","typ":"JWT"}"#);
        let unsec_hdr_ws = b64url(br#"{ "alg": "none" }"#);
        let unsec_payload = b64url(br#"{"sub":"user_123"}"#);
        assert!(contains_embedded_jwt(&format!(
            "{unsec_hdr_std}.{unsec_payload}."
        )));
        assert!(contains_embedded_jwt(&format!(
            "{unsec_hdr_ws}.{unsec_payload}."
        )));
        assert!(contains_embedded_jwt(&format!(
            "tok_{unsec_hdr_ws}.{unsec_payload}."
        )));
        assert!(contains_embedded_jwt(&format!(
            "{huge_enc}.{unsec_payload}."
        )));
        let unsec_req = format!(
            "GET /v1/models?ref={unsec_hdr_std}.{unsec_payload}. HTTP/1.1\r\nHost: api.openai.com\r\n\r\n"
        );
        assert!(
            parse_and_split_http_request(unsec_req.as_bytes(), Vec::new(), "api.openai.com")
                .is_err(),
            "R10-HTTP-M7: unsecured RFC 7519 §6 JWT in query param must be rejected"
        );
        // Non-JOSE JSON object with trailing dot stays benign.
        let non_jose = b64url(br#"{"hello":"world"}"#);
        assert!(!contains_embedded_jwt(&format!("{non_jose}.{unsec_payload}.")));

        // 8. [R10-HTTP-M10] Multi-tiny-chunk upload reuses single scratch buffer cleanly.
        let mut tiny_chunks = Vec::new();
        for i in 0..512usize {
            let b = (b'a' + (i % 26) as u8) as char;
            tiny_chunks.extend_from_slice(format!("1\r\n{b}\r\n").as_bytes());
        }
        tiny_chunks.extend_from_slice(b"0\r\n\r\n");
        let mut cursor = std::io::Cursor::new(tiny_chunks);
        let dechunked = read_chunked_body_exact(&mut cursor)
            .await
            .expect("512 tiny chunks must dechunk cleanly with reused scratch buffer");
        assert_eq!(dechunked.len(), 512);
        assert_eq!(dechunked[0], b'a');
        assert_eq!(dechunked[511], b'a' + (511 % 26) as u8);

        // 9. [R10-HTTP-L2] O(1) HashSet deduplication in `extract_secret_response_header_values`
        //    preserves exact first-seen order across many headers.
        let mut hdrs = Vec::with_capacity(2005);
        for i in 0..1000 {
            hdrs.push(("X-Api-Key".to_string(), format!("val-{i}")));
        }
        for i in 0..1000 {
            hdrs.push(("X-Auth-Token".to_string(), format!("val-{i}")));
        }
        let deduped = extract_secret_response_header_values(&hdrs);
        assert_eq!(deduped.len(), 1000);
        assert_eq!(deduped[0], b"val-0");
        assert_eq!(deduped[999], b"val-999");

        // 10. [R10-HTTP-L3] `parse_and_split_http_request` pre-reserves `secret_bytes` capacity
        //     to at least `raw_head.len()` so credential accumulation never reallocates.
        let mut multi_sec_head = String::from("POST /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\nContent-Length: 2\r\n");
        for i in 0..20 {
            multi_sec_head.push_str(&format!("X-Custom-Secret-{i}: secret-val-{i:04}-payload\r\n"));
        }
        multi_sec_head.push_str("\r\n");
        let split = parse_and_split_http_request(
            multi_sec_head.as_bytes(),
            b"{}".to_vec(),
            "api.openai.com",
        )
        .expect("multi-secret HTTP request splits cleanly");
        assert!(
            split.secret_bytes.capacity() >= multi_sec_head.len(),
            "R10-HTTP-L3: secret_bytes must be pre-reserved to >= raw_head.len() to avoid reallocation"
        );
    }

    #[tokio::test]
    async fn test_r11_http_m2_m3_m4_m5_l9_json_seq_jose_recursion_unsecured_jwt_and_head_reserve() {
        let b64url = |raw: &[u8]| -> String {
            const TBL: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
            let mut out = String::new();
            let mut i = 0usize;
            while i + 3 <= raw.len() {
                let n = ((raw[i] as u32) << 16) | ((raw[i + 1] as u32) << 8) | (raw[i + 2] as u32);
                out.push(TBL[((n >> 18) & 63) as usize] as char);
                out.push(TBL[((n >> 12) & 63) as usize] as char);
                out.push(TBL[((n >> 6) & 63) as usize] as char);
                out.push(TBL[(n & 63) as usize] as char);
                i += 3;
            }
            match raw.len() - i {
                1 => {
                    let n = (raw[i] as u32) << 16;
                    out.push(TBL[((n >> 18) & 63) as usize] as char);
                    out.push(TBL[((n >> 12) & 63) as usize] as char);
                }
                2 => {
                    let n = ((raw[i] as u32) << 16) | ((raw[i + 1] as u32) << 8);
                    out.push(TBL[((n >> 18) & 63) as usize] as char);
                    out.push(TBL[((n >> 12) & 63) as usize] as char);
                    out.push(TBL[((n >> 6) & 63) as usize] as char);
                }
                _ => {}
            }
            out
        };

        // 1. [R11-HTTP-M2 + M3] Unified RFC 7464 `JsonSeq` policy framing & recursive nested-array
        //    inspection (summary matches `policy::ResponseBodyFraming::JsonSeq` 100%).
        let nested_ok = concat!(
            "\x1e[[{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"output_text\":\"nested-seq-ok\"}}]]\n",
        );
        let nested_ok_sum = summarize_response_body("application/json-seq", nested_ok.as_bytes());
        let nested_ok_pol = crate::policy::extract_response_model_and_effort_with_options(
            nested_ok.as_bytes(),
            crate::policy::ResponseBodyFraming::JsonSeq,
            false,
        );
        assert_eq!(nested_ok_sum.model, nested_ok_pol.raw_model);
        assert_eq!(nested_ok_sum.model.as_deref(), Some("gpt-6.2-astra"));
        assert!(!nested_ok_sum.model_conflict);
        assert_eq!(nested_ok_sum.text, "nested-seq-ok");

        // Nested array hiding a conflicting model alongside preview text MUST latch conflict.
        let nested_conflict = concat!(
            "\x1e[{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}},[{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\",\"output_text\":\"nested-swap\"}}]]\n",
        );
        let nested_conf_sum =
            summarize_response_body("application/json-seq", nested_conflict.as_bytes());
        assert_eq!(nested_conf_sum.text, "nested-swap");
        assert_eq!(nested_conf_sum.model, None);
        assert!(
            nested_conf_sum.model_conflict,
            "R11-HTTP-M3: nested array conflict in application/json-seq must latch model_conflict"
        );

        // Auto framing with leading 0x1e also aligns preview & policy JsonSeq extraction.
        let auto_seq_sum = summarize_response_body("application/octet-stream", nested_ok.as_bytes());
        assert_eq!(auto_seq_sum.model.as_deref(), Some("gpt-6.2-astra"));
        assert_eq!(auto_seq_sum.text, "nested-seq-ok");
        assert!(!auto_seq_sum.model_conflict);

        // 2. [R11-HTTP-M4] Fail closed when a decoded JSON object exhausts `serde_json` recursion
        //    depth within `MAX_JWT_HEADER_DECODED_BYTES`.
        let open_brackets = "[".repeat(140);
        let close_brackets = "]".repeat(140);
        let deep_jose_first = format!("{{\"alg\":\"none\",\"x\":{open_brackets}{close_brackets}}}");
        let deep_jose_last = format!("{{\"x\":{open_brackets}{close_brackets},\"alg\":\"none\"}}");
        let deep_obj_only = format!("{{\"x\":{open_brackets}{close_brackets}}}");
        assert!(deep_jose_first.len() < MAX_JWT_HEADER_DECODED_BYTES);
        assert!(deep_jose_last.len() < MAX_JWT_HEADER_DECODED_BYTES);
        let deep_jose_first_b64 = b64url(deep_jose_first.as_bytes());
        let deep_jose_last_b64 = b64url(deep_jose_last.as_bytes());
        let deep_obj_only_b64 = b64url(deep_obj_only.as_bytes());

        assert!(
            is_jose_protected_header_b64url(deep_jose_first_b64.as_bytes()),
            "R11-HTTP-M4: deeply nested JOSE object must fail closed as sensitive"
        );
        assert!(
            is_jose_protected_header_b64url(deep_jose_last_b64.as_bytes()),
            "R11-HTTP-M4: deeply nested object with trailing alg must fail closed as sensitive"
        );
        assert!(
            is_jose_protected_header_b64url(deep_obj_only_b64.as_bytes()),
            "R11-HTTP-M4: recursion-limit-exhausting JSON object must fail closed"
        );

        let payload_b64 = b64url(br#"{"sub":"user_deep_99","email":"deep@example.com"}"#);
        let deep_unsec_jwt = format!("{deep_jose_first_b64}.{payload_b64}.");
        assert!(contains_embedded_jwt(&deep_unsec_jwt));
        let deep_req = format!(
            "GET /v1/models?state={deep_unsec_jwt} HTTP/1.1\r\nHost: api.openai.com\r\n\r\n"
        );
        assert!(
            parse_and_split_http_request(deep_req.as_bytes(), Vec::new(), "api.openai.com")
                .is_err(),
            "R11-HTTP-M4: unsecured JWT with deeply nested JOSE header in query must be rejected"
        );

        // Deeply nested JSON ARRAY (not an object), truncated non-object prefixes, and valid
        // non-JOSE JSON objects still return `false`, while object-shaped `{...}` JSON parse
        // errors fail closed (`[R14-HTTP-M5]`).
        let deep_arr_ws = format!("  {open_brackets}{close_brackets}");
        assert!(!is_jose_protected_header_b64url(
            b64url(deep_arr_ws.as_bytes()).as_bytes()
        ));
        assert!(!is_jose_protected_header_b64url(
            b64url(b"{not valid json at all").as_bytes()
        ));
        assert!(is_jose_protected_header_b64url(
            b64url(br#"{"alg":}"#).as_bytes()
        ));
        assert!(!is_jose_protected_header_b64url(
            b64url(br#"{"foo":"bar"}"#).as_bytes()
        ));

        // 3. [R11-HTTP-M5] Header leak scanning recognizes unsecured RFC 7519 §6 JWTs (`alg:none`,
        //    empty 3rd segment) and extracts payload identity claims (`email`, `sub`,
        //    `preferred_username`, `name`, nested `chatgpt_user_id`).
        let unsec_hdr = b64url(br#"{"alg":"none","typ":"JWT"}"#);
        let unsec_payload = b64url(
            br#"{"sub":"auth0|unsec-subj-42","email":"unsec.alice@example.com","preferred_username":"alice_pref_user","name":"Alice Unsecured","https://api.openai.com/auth":{"chatgpt_user_id":"user-UnsecId888"}}"#,
        );
        let unsec_jwt = format!("{unsec_hdr}.{unsec_payload}.");
        assert!(
            parse_three_segment_jwt(unsec_jwt.as_bytes()).is_some(),
            "R11-HTTP-M5: parse_three_segment_jwt must recognize unsecured JWT"
        );
        // Non-JOSE trailing-dot token must NOT match.
        assert!(parse_three_segment_jwt(b"not_a_jose_hdr.some_payload.").is_none());
        let non_jose_hdr = b64url(br#"{"hello":"world"}"#);
        assert!(
            parse_three_segment_jwt(format!("{non_jose_hdr}.{unsec_payload}.").as_bytes())
                .is_none()
        );

        let auth_val = format!("Bearer {unsec_jwt}");
        let typed_secrets = vec![TypedSecretSlice {
            header_name: "Authorization",
            value: auth_val.as_bytes(),
        }];
        for leaked_claim in [
            "unsec.alice@example.com",
            "auth0|unsec-subj-42",
            "alice_pref_user",
            "Alice Unsecured",
            "user-UnsecId888",
        ] {
            let public_body = format!("echoed claim: {leaked_claim}");
            assert!(
                !scan_for_typed_secret_leaks(&[("body", public_body.as_bytes())], &typed_secrets)
                    .is_empty(),
                "R11-HTTP-M5: unsecured JWT claim {leaked_claim:?} must be caught by leak scan"
            );
        }

        // Cookie header carrying an unsecured JWT with recursion-exhausted header ALSO extracts claims.
        let cookie_val = format!("session={deep_unsec_jwt}; theme=dark");
        let cookie_secrets = vec![TypedSecretSlice {
            header_name: "Cookie",
            value: cookie_val.as_bytes(),
        }];
        assert!(
            !scan_for_typed_secret_leaks(&[("body", b"leaked deep@example.com")], &cookie_secrets)
                .is_empty(),
            "R11-HTTP-M4+M5: cookie unsecured JWT with deeply nested header must still scan payload claims"
        );

        // 4. [R11-HTTP-L9] `read_http_head_with_timeout` pre-reserves `MAX_HEADER_BYTES` upfront
        //    so credential-bearing headers > 2 KiB never reallocate.
        let small_head = b"GET /v1/models HTTP/1.1\r\nHost: api.openai.com\r\n\r\n";
        let mut cur_small = std::io::Cursor::new(small_head.as_slice());
        let read_small = read_http_head_with_timeout(&mut cur_small, None)
            .await
            .expect("small head read ok")
            .expect("Some head");
        assert!(
            read_small.capacity() >= MAX_HEADER_BYTES,
            "R11-HTTP-L9: raw_head must pre-reserve MAX_HEADER_BYTES ({MAX_HEADER_BYTES}), got {}",
            read_small.capacity()
        );

        let big_secret_hdr = format!(
            "GET /v1/models HTTP/1.1\r\nHost: api.openai.com\r\nAuthorization: Bearer {}\r\n\r\n",
            "A".repeat(4096)
        );
        let mut cur_big = std::io::Cursor::new(big_secret_hdr.as_bytes());
        let read_big = read_http_head_with_timeout(&mut cur_big, None)
            .await
            .expect("large head read ok")
            .expect("Some head");
        assert_eq!(read_big.as_slice(), big_secret_hdr.as_bytes());
        assert_eq!(
            read_big.capacity(),
            MAX_HEADER_BYTES,
            "R11-HTTP-L9: >2 KiB header must fit in initial MAX_HEADER_BYTES allocation without reallocating"
        );
    }

    #[tokio::test]
    async fn test_r12_http_m1_m2_m3_l5_jwt_incomplete_sse_limits_ndjson_short_circuit_and_head_cap()
    {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        let b64url = |raw: &[u8]| -> String {
            let std_b64 = base64_encode_standard(raw);
            std_b64
                .into_iter()
                .filter(|&b| b != b'=')
                .map(|b| match b {
                    b'+' => b'-',
                    b'/' => b'_',
                    other => other,
                })
                .map(char::from)
                .collect()
        };

        // 1. [R12-HTTP-M1] JWT payload hitting serde_json recursion limit OR traversal depth limit
        //    MUST set `incomplete_inspection` and propagate to the scanner's fail-closed path.
        let hdr_b64 = b64url(br#"{"alg":"RS256","typ":"JWT"}"#);
        let sig_b64 = b64url(b"signature-bytes-0123456789");

        // 1a. Recursion exhaustion inside payload hides top-level `email` from serde_json -> fail closed!
        let mut deep_arr_payload = String::from(r#"{"email":"top.secret@example.com","pad":"#);
        for _ in 0..140 {
            deep_arr_payload.push('[');
        }
        deep_arr_payload.push('0');
        for _ in 0..140 {
            deep_arr_payload.push(']');
        }
        deep_arr_payload.push('}');
        let rec_jwt = format!("Bearer {hdr_b64}.{}.{sig_b64}", b64url(deep_arr_payload.as_bytes()));
        let rec_cands = extract_secret_candidates(rec_jwt.as_bytes());
        assert!(
            rec_cands.incomplete_inspection,
            "R12-HTTP-M1: recursion-exhausted JWT payload must set incomplete_inspection"
        );
        let rec_leaks = scan_for_typed_secret_leaks(
            &[("body", b"clean public output")],
            &[TypedSecretSlice {
                header_name: "Authorization",
                value: rec_jwt.as_bytes(),
            }],
        );
        assert!(
            rec_leaks
                .iter()
                .any(|m| m.contains("incomplete JWT claim inspection (fail-closed)")),
            "R12-HTTP-M1: recursion-exhausted JWT must fail closed in scanner, got {rec_leaks:?}"
        );

        // 1b. Unsecured 3-segment JWT (`hdr.payload.`) with deeply nested payload objects -> fail closed!
        let unsec_hdr = b64url(br#"{"alg":"none","typ":"JWT"}"#);
        let deep_depth5_payload =
            br#"{"a":{"b":{"c":{"d":{"e":{"email":"depth5.hidden@example.com"}}}}}}"#;
        let depth5_unsec_jwt = format!("{unsec_hdr}.{}.", b64url(deep_depth5_payload));
        let depth5_cands = extract_secret_candidates(depth5_unsec_jwt.as_bytes());
        assert!(
            depth5_cands.incomplete_inspection,
            "R12-HTTP-M1: JWT payload exceeding depth cap must set incomplete_inspection"
        );
        let depth5_leaks = scan_for_typed_secret_leaks(
            &[("body", b"clean public output")],
            &[TypedSecretSlice {
                header_name: "Authorization",
                value: depth5_unsec_jwt.as_bytes(),
            }],
        );
        assert!(
            depth5_leaks
                .iter()
                .any(|m| m.contains("incomplete JWT claim inspection (fail-closed)")),
            "R12-HTTP-M1: depth-exceeded JWT must fail closed in scanner, got {depth5_leaks:?}"
        );

        // 1c. Claim at depth 4 (within traversal limit) + empty depth-5 object + opaque dotted token
        //     must NOT false-positive as incomplete_inspection, while still catching actual leaks.
        let depth4_ok_payload =
            br#"{"a":{"b":{"c":{"d":{"email":"depth4.caught@example.com","empty":{}}}}}}"#;
        let depth4_jwt = format!("Bearer {hdr_b64}.{}.{sig_b64}", b64url(depth4_ok_payload));
        let depth4_cands = extract_secret_candidates(depth4_jwt.as_bytes());
        assert!(
            !depth4_cands.incomplete_inspection && !depth4_cands.budget_exceeded,
            "R12-HTTP-M1: fully inspected depth-4 JWT must not false-positive"
        );
        assert!(
            scan_for_typed_secret_leaks(
                &[("body", b"clean public output")],
                &[TypedSecretSlice {
                    header_name: "Authorization",
                    value: depth4_jwt.as_bytes(),
                }],
            )
            .is_empty()
        );
        assert!(
            !scan_for_typed_secret_leaks(
                &[("body", b"leaked depth4.caught@example.com")],
                &[TypedSecretSlice {
                    header_name: "Authorization",
                    value: depth4_jwt.as_bytes(),
                }],
            )
            .is_empty()
        );
        let opaque_dotted = b"Bearer tokpart1.notvalidjsonpayload.tokpart3";
        let opaque_cands = extract_secret_candidates(opaque_dotted);
        assert!(!opaque_cands.incomplete_inspection);

        // 2. [R12-HTTP-M2] `summarize_response_body` short-circuits immediately when NDJSON /
        //    JsonSeq / SSE preview truncation is latched (returns model=None, model_conflict=true,
        //    bounded preview without re-parsing trailing records through policy).
        let mut huge_ndjson = String::with_capacity((MAX_SUMMARY_EVENTS + 4_000) * 4);
        huge_ndjson
            .push_str("{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\"}}\n");
        huge_ndjson.push_str("{\"type\":\"response.output_text.delta\",\"delta\":\"first-ok\"}\n");
        for _ in 2..MAX_SUMMARY_EVENTS {
            huge_ndjson.push_str("{}\n");
        }
        // Record 16,385 triggers truncation_conflict; thousands of trailing records follow.
        for _ in 0..4_000 {
            huge_ndjson.push_str("{\"type\":\"response.output_text.delta\",\"delta\":\"tail\"}\n");
        }
        let nd_sum = summarize_response_body("application/x-ndjson", huge_ndjson.as_bytes());
        assert_eq!(nd_sum.model, None);
        assert!(
            nd_sum.model_conflict,
            "R12-HTTP-M2: truncated NDJSON must short-circuit with model_conflict=true"
        );
        assert_eq!(nd_sum.text, "first-ok");

        // 3. [R12-HTTP-M3] `parse_sse_preview` enforces `policy::MAX_SSE_EVENT_DATA_LINES` (4,096)
        //    and `policy::MAX_SSE_EVENT_BYTES` (16 MiB) BEFORE joining/parsing/displaying.
        // 3a. Exactly MAX_SSE_EVENT_DATA_LINES (4,096) data lines -> accepted & displayed.
        let mut exact_lines_sse =
            String::with_capacity(crate::policy::MAX_SSE_EVENT_DATA_LINES * 8 + 128);
        exact_lines_sse.push_str("data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"at-line-limit\"}}\n");
        for _ in 1..crate::policy::MAX_SSE_EVENT_DATA_LINES {
            exact_lines_sse.push_str("data:\n");
        }
        exact_lines_sse.push('\n');
        let (exact_preview, exact_trunc) = parse_sse_preview(exact_lines_sse.as_bytes());
        assert!(!exact_trunc, "R12-HTTP-M3: exactly 4,096 data lines must be accepted");
        assert_eq!(exact_preview, "at-line-limit");

        // 3b. MAX_SSE_EVENT_DATA_LINES + 1 (4,097) data lines -> rejected before join/parse/display.
        let mut over_lines_sse =
            String::with_capacity(crate::policy::MAX_SSE_EVENT_DATA_LINES * 8 + 256);
        over_lines_sse.push_str(
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"prior-ok\"}}\n\n",
        );
        over_lines_sse.push_str("data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"must-not-appear\"}}\n");
        for _ in 1..=crate::policy::MAX_SSE_EVENT_DATA_LINES {
            over_lines_sse.push_str("data:\n");
        }
        over_lines_sse.push('\n');
        let over_lines_sum =
            summarize_response_body("text/event-stream", over_lines_sse.as_bytes());
        assert_eq!(over_lines_sum.model, None);
        assert!(over_lines_sum.model_conflict);
        assert_eq!(
            over_lines_sum.text, "prior-ok",
            "R12-HTTP-M3: >4,096-line SSE event must never be joined/parsed/displayed"
        );

        // 3c. Single SSE event exceeding MAX_SSE_EVENT_BYTES (16 MiB) -> rejected before parse/display.
        let prefix_evt =
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"before-big\"}}\n\n";
        let big_head =
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"oversized-hidden\"},\"pad\":\"";
        let big_tail = "\"}\n\n";
        let pad_len = crate::policy::MAX_SSE_EVENT_BYTES + 64;
        let mut over_bytes_sse =
            Vec::with_capacity(prefix_evt.len() + big_head.len() + pad_len + big_tail.len());
        over_bytes_sse.extend_from_slice(prefix_evt.as_bytes());
        over_bytes_sse.extend_from_slice(big_head.as_bytes());
        over_bytes_sse.resize(over_bytes_sse.len() + pad_len, b'a');
        over_bytes_sse.extend_from_slice(big_tail.as_bytes());
        let over_bytes_sum = summarize_response_body("text/event-stream", &over_bytes_sse);
        assert_eq!(over_bytes_sum.model, None);
        assert!(over_bytes_sum.model_conflict);
        assert_eq!(
            over_bytes_sum.text, "before-big",
            "R12-HTTP-M3: >16 MiB SSE event must never be joined/parsed/displayed"
        );

        // 4. [R12-HTTP-L5] `read_http_head_with_timeout` rejects an unterminated head immediately
        //    at `MAX_HEADER_BYTES` without waiting for idle timeout or reading an extra byte.
        struct StallAtLimitReader {
            data: Vec<u8>,
            pos: usize,
            stall_after_data: bool,
        }
        impl AsyncRead for StallAtLimitReader {
            fn poll_read(
                mut self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                buf: &mut tokio::io::ReadBuf<'_>,
            ) -> Poll<io::Result<()>> {
                if self.pos < self.data.len() {
                    let take = (self.data.len() - self.pos).min(buf.remaining());
                    buf.put_slice(&self.data[self.pos..self.pos + take]);
                    self.pos += take;
                    Poll::Ready(Ok(()))
                } else if self.stall_after_data {
                    Poll::Pending
                } else {
                    Poll::Ready(Ok(()))
                }
            }
        }

        // 4a. Unterminated exact MAX_HEADER_BYTES followed by stall -> immediate Malformed (NOT IdleTimeout).
        let mut stalled = StallAtLimitReader {
            data: vec![b'A'; MAX_HEADER_BYTES],
            pos: 0,
            stall_after_data: true,
        };
        let err = read_http_head_with_timeout(&mut stalled, Some(Duration::from_secs(5)))
            .await
            .expect_err("unterminated exact MAX_HEADER_BYTES head must reject immediately");
        assert!(
            matches!(err, HttpRequestReadError::Malformed(_)),
            "R12-HTTP-L5: expected immediate Malformed, got {err:?}"
        );
        assert_eq!(
            stalled.pos, MAX_HEADER_BYTES,
            "R12-HTTP-L5: reader must stop at exact MAX_HEADER_BYTES"
        );

        // 4b. Unterminated > MAX_HEADER_BYTES -> rejects at exact MAX_HEADER_BYTES without reading byte 16,385.
        let mut extra = StallAtLimitReader {
            data: vec![b'B'; MAX_HEADER_BYTES + 32],
            pos: 0,
            stall_after_data: false,
        };
        let err2 = read_http_head_with_timeout(&mut extra, None)
            .await
            .expect_err("unterminated >MAX_HEADER_BYTES head must fail");
        assert!(matches!(err2, HttpRequestReadError::Malformed(_)));
        assert_eq!(
            extra.pos, MAX_HEADER_BYTES,
            "R12-HTTP-L5: must not consume byte MAX_HEADER_BYTES + 1"
        );

        // 4c. Valid head of EXACTLY MAX_HEADER_BYTES ending with `\r\n\r\n` -> accepted!
        let prefix = b"GET / HTTP/1.1\r\nHost: api.openai.com\r\nX-Pad: ";
        let suffix = b"\r\n\r\n";
        let mut exact_valid = Vec::with_capacity(MAX_HEADER_BYTES);
        exact_valid.extend_from_slice(prefix);
        exact_valid.resize(MAX_HEADER_BYTES - suffix.len(), b'x');
        exact_valid.extend_from_slice(suffix);
        assert_eq!(exact_valid.len(), MAX_HEADER_BYTES);
        let mut exact_reader = StallAtLimitReader {
            data: exact_valid.clone(),
            pos: 0,
            stall_after_data: true,
        };
        let ok_head = read_http_head_with_timeout(&mut exact_reader, Some(Duration::from_secs(5)))
            .await
            .expect("exact MAX_HEADER_BYTES terminated head must succeed")
            .expect("Some head");
        assert_eq!(ok_head.as_slice(), exact_valid.as_slice());
        assert_eq!(exact_reader.pos, MAX_HEADER_BYTES);
    }

    #[tokio::test]
    async fn test_r13_http_head_hook_trailers_oauth_query_jwt_and_cap() {
        // 1. [R13-HTTP-H1] `read_http_request_with_expect_and_head_hook` invokes `on_head`
        //    IMMEDIATELY upon `\r\n\r\n` arrival — BEFORE Expect rejection or body timeout/EOF.
        {
            let (mut cli, mut srv) = tokio::io::duplex(4096);
            cli.write_all(
                b"POST /v1internal:countTokens HTTP/1.1\r\n\
                  Host: daily-cloudcode-pa.googleapis.com\r\n\
                  Authorization: Bearer r13-expect-head-token\r\n\
                  Expect: custom-unsupported\r\n\
                  Content-Length: 4\r\n\r\n",
            )
            .await
            .unwrap();
            let mut captured = Vec::new();
            let err = read_http_request_with_expect_and_head_hook(
                &mut srv,
                Some(Duration::from_secs(2)),
                Some(Duration::from_secs(2)),
                |raw_head| {
                    captured.extend_from_slice(raw_head);
                    Ok(())
                },
            )
            .await
            .expect_err("unsupported Expect must return ExpectationFailed");
            assert!(matches!(err, HttpRequestReadError::ExpectationFailed));
            assert!(
                String::from_utf8_lossy(&captured).contains("r13-expect-head-token"),
                "R13-H1: head hook must fire BEFORE Expect validation"
            );
        }
        {
            // Partial unterminated head + EOF leaves partial bytes in caller-owned buffer.
            let (mut cli, mut srv) = tokio::io::duplex(4096);
            cli.write_all(b"POST / HTTP/1.1\r\nAuthorization: Bearer partial-head-tok")
                .await
                .unwrap();
            drop(cli);
            let mut partial = Zeroizing::new(Vec::with_capacity(MAX_HEADER_BYTES));
            let err = read_http_head_into_with_timeout(&mut srv, &mut partial, None)
                .await
                .expect_err("EOF mid-head must fail");
            assert!(matches!(err, HttpRequestReadError::Malformed(_)));
            assert!(
                !partial.is_empty(),
                "R13-H1: partial head bytes must remain observable on premature EOF"
            );
        }

        // 2. [R13-HTTP-H2] Framing-only `HttpResponseStreamTracker` captures chunked response
        //    trailers AND secret trailer headers before returning chunked completion.
        {
            let mut tracker = HttpResponseStreamTracker::new_framing_only("POST");
            tracker
                .feed(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
                      2\r\nok\r\n0\r\nSet-Cookie: tr_sess=opaque-trailer-777; HttpOnly\r\n",
                )
                .unwrap();
            assert!(!tracker.is_complete());
            assert!(
                tracker.completed_chunked_trailer_head().is_none(),
                "R13-H2: trailer head must not be exposed before final CRLF"
            );
            tracker.feed(b"X-Trace: done\r\n\r\n").unwrap();
            assert!(tracker.is_complete());
            assert!(
                tracker.accumulated_secret_headers().iter().any(|(k, v)| {
                    k == "set-cookie" && v == b"tr_sess=opaque-trailer-777; HttpOnly"
                }),
                "R13-H2: framing-only tracker must retain secret chunked trailer headers"
            );
            let trailer_head = tracker
                .take_completed_trailer_head()
                .expect("completed chunked trailer head must be present");
            assert_eq!(
                trailer_head.as_slice(),
                b"HTTP/1.1 200 OK\r\nSet-Cookie: tr_sess=opaque-trailer-777; HttpOnly\r\nX-Trace: done\r\n\r\n"
            );
            assert!(
                tracker.take_completed_trailer_head().is_none(),
                "take_completed_trailer_head must clear buffer after taking"
            );

            // Trailer-less chunked response exposes None.
            let mut empty_tr = HttpResponseStreamTracker::new_framing_only("GET");
            empty_tr
                .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
                .unwrap();
            assert!(empty_tr.is_complete());
            assert!(empty_tr.completed_chunked_trailer_head().is_none());
        }

        // 3. [R13-HTTP-M3] `extract_oauth_query_credential_values_from_target` extracts repeated
        //    and percent-decoded OAuth/API query credentials across all recognized names.
        {
            let target = "/oauth2/v1/tokeninfo?alt=json&access_token=ya29%2Efirst_tok&access%5Ftoken=ya29.second_tok;ID_TOKEN=id%2Ftok%2B3&refresh_token=rt4&token=t5&key=k6&api-key=ak7&code=c8&client_secret=cs9&code%2Dverifier=cv10#frag";
            let vals: Vec<String> = extract_oauth_query_credential_values_from_target(target)
                .into_iter()
                .map(|z| z.to_string())
                .collect();
            assert_eq!(
                vals,
                vec![
                    "ya29.first_tok",
                    "ya29.second_tok;ID_TOKEN=id/tok+3",
                    "ya29.second_tok",
                    "id/tok+3",
                    "rt4",
                    "t5",
                    "k6",
                    "ak7",
                    "c8",
                    "cs9",
                    "cv10",
                ]
            );
            assert!(extract_oauth_query_credential_values_from_target("/oauth2/v2/userinfo?alt=json").is_empty());
        }

        // 4. [R13-HTTP-M4 + M5] JWT claim traversal descends through arrays under depth caps AND
        //    fails closed on ANY object-shaped JWT payload parse error (including numeric range).
        {
            let b64url = |raw: &[u8]| -> String {
                String::from_utf8(base64_encode_standard(raw))
                    .unwrap()
                    .replace('+', "-")
                    .replace('/', "_")
                    .trim_end_matches('=')
                    .to_string()
            };
            let make_jwt = |payload_json: &[u8]| -> Vec<u8> {
                let h = b64url(br#"{"alg":"RS256","typ":"JWT"}"#);
                let p = b64url(payload_json);
                format!("{h}.{p}.sig_segment_value_123456").into_bytes()
            };

            // M4a: Object inside array carries identity claim -> detected!
            let jwt_arr_obj = make_jwt(
                br#"{"identities":[{"provider":"google","email":"alice-arr-m4@corp.example"}]}"#,
            );
            let leaks = scan_for_typed_secret_leaks(
                &[("body", b"leaked alice-arr-m4@corp.example here")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &jwt_arr_obj,
                }],
            );
            assert!(
                !leaks.is_empty(),
                "R13-HTTP-M4: identity claim inside object-in-array must be detected"
            );

            // M4b: String directly inside array under identity key -> detected!
            let jwt_id_arr = make_jwt(br#"{"email":["bob-direct-arr@corp.example"]}"#);
            let leaks_id_arr = scan_for_typed_secret_leaks(
                &[("body", b"leaked bob-direct-arr@corp.example here")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &jwt_id_arr,
                }],
            );
            assert!(
                !leaks_id_arr.is_empty(),
                "R13-HTTP-M4: string inside array under identity key must be detected"
            );

            // M4c: Nonempty array past depth cap (depth == 4) -> fail closed!
            let jwt_deep_arr =
                make_jwt(br#"{"a":{"b":{"c":{"d":[{"email":"deep-m4@corp.example"}]}}}}"#);
            let leaks_deep = scan_for_typed_secret_leaks(
                &[("body", b"clean benign prompt")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &jwt_deep_arr,
                }],
            );
            assert!(
                leaks_deep
                    .iter()
                    .any(|l| l.contains("incomplete JWT claim inspection")),
                "R13-HTTP-M4: nonempty array past depth cap must fail closed, got: {leaks_deep:?}"
            );

            // M4d: Empty array at depth cap -> does NOT falsely fail closed!
            let jwt_empty_deep_arr = make_jwt(br#"{"a":{"b":{"c":{"d":{"e":[]}}}}}"#);
            let leaks_empty = scan_for_typed_secret_leaks(
                &[("body", b"clean benign prompt")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &jwt_empty_deep_arr,
                }],
            );
            assert!(
                leaks_empty.is_empty(),
                "R13-HTTP-M4: empty array at depth cap must not fail closed, got: {leaks_empty:?}"
            );

            // M5: Syntactically valid JSON number outside f64 range in object-shaped JWT payload ->
            //     serde_json fails -> MUST latch incomplete_inspection (fail closed)!
            let jwt_big_num =
                make_jwt(br#"{"big":1e99999,"email":"hidden-by-num-m5@corp.example"}"#);
            let leaks_num = scan_for_typed_secret_leaks(
                &[("body", b"clean benign prompt")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &jwt_big_num,
                }],
            );
            assert!(
                leaks_num
                    .iter()
                    .any(|l| l.contains("incomplete JWT claim inspection")),
                "R13-HTTP-M5: numeric parse error on object-shaped JWT must fail closed, got: {leaks_num:?}"
            );
        }

        // 5. [R13-HTTP-L2] `HttpResponseStreamTracker` rejects an unterminated response head at
        //    EXACTLY `MAX_RESPONSE_HEADER_BYTES` immediately, while accepting an exact-cap
        //    terminated head.
        {
            let mut t_unterm = HttpResponseStreamTracker::new();
            let mut exact_unterm = Vec::with_capacity(MAX_RESPONSE_HEADER_BYTES);
            exact_unterm.extend_from_slice(b"HTTP/1.1 200 OK\r\nX-Pad: ");
            exact_unterm.resize(MAX_RESPONSE_HEADER_BYTES, b'A');
            assert_eq!(exact_unterm.len(), MAX_RESPONSE_HEADER_BYTES);
            assert!(
                t_unterm.feed(&exact_unterm).is_err(),
                "R13-HTTP-L2: unterminated response head at exact MAX_RESPONSE_HEADER_BYTES must reject immediately"
            );

            let mut t_term = HttpResponseStreamTracker::new();
            let prefix = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nX-Pad: ";
            let suffix = b"\r\n\r\n";
            let mut exact_term = Vec::with_capacity(MAX_RESPONSE_HEADER_BYTES);
            exact_term.extend_from_slice(prefix);
            exact_term.resize(MAX_RESPONSE_HEADER_BYTES - suffix.len(), b'B');
            exact_term.extend_from_slice(suffix);
            assert_eq!(exact_term.len(), MAX_RESPONSE_HEADER_BYTES);
            t_term
                .feed(&exact_term)
                .expect("exact MAX_RESPONSE_HEADER_BYTES terminated head must succeed");
            assert!(t_term.is_complete());
        }
    }

    #[tokio::test]
    async fn test_r14_http_h1_h2_m4_m5_m6_trailers_location_jwt_and_exact_query_bytes() {
        let b64url = |raw: &[u8]| -> String {
            String::from_utf8(base64_encode_standard(raw))
                .unwrap()
                .replace('+', "-")
                .replace('/', "_")
                .trim_end_matches('=')
                .to_string()
        };

        // 1. [R14-HTTP-H1] Chunked HTTP request trailer capture invokes `on_trailer` as each
        //    validated trailer is parsed, aborts immediately on hook error, and notifies `&[]` on
        //    truncated/malformed trailers.
        {
            let (mut cli, mut srv) = tokio::io::duplex(4096);
            let wire = concat!(
                "POST /v1/messages HTTP/1.1\r\n",
                "Host: api.example.com\r\n",
                "Transfer-Encoding: chunked\r\n\r\n",
                "4\r\nbody\r\n",
                "0\r\n",
                "Authorization: Bearer trailer-secret-111\r\n",
                "X-Api-Key: trailer-key-222\r\n",
                "\r\n"
            );
            cli.write_all(wire.as_bytes()).await.unwrap();
            cli.shutdown().await.unwrap();

            let mut head_buf = Zeroizing::new(Vec::new());
            assert!(
                read_http_head_into_with_timeout(&mut srv, &mut head_buf, None)
                    .await
                    .unwrap()
            );
            let mut captured_trailers: Vec<Vec<u8>> = Vec::new();
            let (_head, body) = read_http_request_body_after_head_with_trailer_hook(
                &mut srv,
                head_buf,
                None,
                None,
                |trailer_head| {
                    captured_trailers.push(trailer_head.to_vec());
                    Ok(())
                },
            )
            .await
            .unwrap();
            assert_eq!(body, b"body");
            assert_eq!(captured_trailers.len(), 2);
            assert_eq!(
                captured_trailers[0],
                b"POST / HTTP/1.1\r\nAuthorization: Bearer trailer-secret-111\r\n\r\n"
            );
            assert_eq!(
                captured_trailers[1],
                b"POST / HTTP/1.1\r\nX-Api-Key: trailer-key-222\r\n\r\n"
            );
        }

        // H1b: Recording failure on first trailer aborts immediately before reading later trailers.
        {
            let (mut cli, mut srv) = tokio::io::duplex(4096);
            let wire = concat!(
                "POST /v1/messages HTTP/1.1\r\n",
                "Host: api.example.com\r\n",
                "Transfer-Encoding: chunked\r\n\r\n",
                "0\r\n",
                "Authorization: Bearer trailer-abort-1\r\n",
                "X-Api-Key: trailer-never-seen-2\r\n",
                "\r\n"
            );
            cli.write_all(wire.as_bytes()).await.unwrap();
            cli.shutdown().await.unwrap();

            let mut seen = Vec::new();
            let err = read_http_request_with_expect_and_hooks(
                &mut srv,
                None,
                None,
                |_| Ok(()),
                |t| {
                    seen.push(t.to_vec());
                    anyhow::bail!("simulated credential tracker overflow on trailer")
                },
            )
            .await
            .expect_err("trailer hook error must abort chunked request read");
            assert!(matches!(err, HttpRequestReadError::Malformed(_)));
            assert_eq!(seen.len(), 1);
            assert!(seen[0].windows(15).any(|w| w == b"trailer-abort-1"));
        }

        // H1c: Truncated trailer notifies `on_trailer(&[])` after recording any earlier complete trailer.
        {
            let (mut cli, mut srv) = tokio::io::duplex(4096);
            let wire = concat!(
                "POST /v1/messages HTTP/1.1\r\n",
                "Host: api.example.com\r\n",
                "Transfer-Encoding: chunked\r\n\r\n",
                "0\r\n",
                "Authorization: Bearer trailer-before-eof\r\n",
                "X-Api-Key: truncated-without-crlf"
            );
            cli.write_all(wire.as_bytes()).await.unwrap();
            cli.shutdown().await.unwrap();

            let mut events: Vec<Vec<u8>> = Vec::new();
            let err = read_http_request_with_expect_and_hooks(
                &mut srv,
                None,
                None,
                |_| Ok(()),
                |t| {
                    events.push(t.to_vec());
                    Ok(())
                },
            )
            .await
            .expect_err("truncated trailer must fail");
            assert!(matches!(err, HttpRequestReadError::Malformed(_)));
            assert_eq!(events.len(), 2);
            assert!(events[0].windows(18).any(|w| w == b"trailer-before-eof"));
            assert!(
                events[1].is_empty(),
                "R14-HTTP-H1: truncated trailer must notify incomplete capture via empty slice"
            );
        }

        // 2. [R14-HTTP-H2] Extract recognized credential parameters from `Location` redirect
        //    query strings AND fragments (including SPA `#/callback?code=...`) in
        //    `extract_secret_response_headers_raw`, `extract_secret_response_header_values`, AND
        //    `HttpResponseStreamTracker`, while keeping benign redirects empty.
        {
            let loc_query = b"http://127.0.0.1:8080/callback?code=oauth_code_998877&state=ok";
            let loc_frag = b"http://127.0.0.1:8080/cb#access_token=tok_frag_112233&id_token=id_frag_445566&token_type=Bearer";
            let loc_spa = b"https://app.example/#/callback?code=spa_code_778899&api-key=spa_key_123456";
            let loc_non_utf8 = b"http://127.0.0.1:8080/cb?code=%ff%feraw_code_1234";
            let extracted = extract_secret_response_headers_raw([
                ("Location", loc_query.as_slice()),
                ("Location", loc_frag.as_slice()),
                ("Location", loc_spa.as_slice()),
                ("Location", loc_non_utf8.as_slice()),
                ("Location", b"https://example.com/benign?page=2&lang=en".as_slice()),
            ]);
            let expected_pairs: &[(&str, &[u8])] = &[
                ("oauth-code", b"oauth_code_998877"),
                ("oauth-access-token", b"tok_frag_112233"),
                ("oauth-id-token", b"id_frag_445566"),
                ("oauth-code", b"spa_code_778899"),
                ("oauth-api-key", b"spa_key_123456"),
                ("oauth-code", b"\xff\xferaw_code_1234"),
            ];
            assert_eq!(extracted.len(), expected_pairs.len());
            for &(want_label, want_val) in expected_pairs {
                assert!(
                    extracted
                        .iter()
                        .any(|(label, v)| label == want_label && v.as_slice() == want_val),
                    "R14-HTTP-H2 / R15-HTTP-M3: missing typed Location redirect credential ({want_label}, {want_val:?}) in {extracted:?}"
                );
            }

            // Benign Location without credential params extracts nothing.
            assert!(
                extract_secret_response_header_values(&[(
                    "Location".into(),
                    "https://example.com/docs?page=1#section-2".into(),
                )])
                .is_empty()
            );

            // HttpResponseStreamTracker captures Location redirect credentials in final headers
            // AND chunked trailers.
            let mut tracker = HttpResponseStreamTracker::new();
            let raw_resp = concat!(
                "HTTP/1.1 302 Found\r\n",
                "Location: http://127.0.0.1/cb?code=stream_redirect_code_1\r\n",
                "Content-Length: 0\r\n\r\n"
            );
            tracker.feed(raw_resp.as_bytes()).unwrap();
            assert!(tracker.is_complete());
            assert!(
                tracker
                    .accumulated_secret_header_values()
                    .contains(&b"stream_redirect_code_1".to_vec()),
                "R14-HTTP-H2: HttpResponseStreamTracker must capture Location redirect code"
            );
        }

        // 3. [R14-HTTP-M4] Duplicate-key-rejecting JSON parsing in `extract_jwt_claim_needles`
        //    so duplicate keys in JWT payloads can NEVER silently overwrite an earlier identity
        //    claim (latches `incomplete_inspection` fail-closed).
        {
            let hdr = b64url(br#"{"alg":"RS256","typ":"JWT"}"#);
            let dup_payload = b64url(
                br#"{"email":"hidden-earlier@corp.example","email":"benign@example.com","sub":"user_dup_1"}"#,
            );
            let dup_jwt = format!("Bearer {hdr}.{dup_payload}.sig_r14_m4").into_bytes();
            let leaks = scan_for_typed_secret_leaks(
                &[("body", b"clean benign prompt")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &dup_jwt,
                }],
            );
            assert!(
                leaks
                    .iter()
                    .any(|l| l.contains("incomplete JWT claim inspection")),
                "R14-HTTP-M4: duplicate keys in JWT payload must fail closed, got: {leaks:?}"
            );

            // Nested duplicate keys must also fail closed.
            let nested_dup_payload = b64url(
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-SecretFirst","chatgpt_user_id":"user-Second"}}"#,
            );
            let nested_dup_jwt =
                format!("Bearer {hdr}.{nested_dup_payload}.sig_r14_m4n").into_bytes();
            let nested_leaks = scan_for_typed_secret_leaks(
                &[("body", b"clean benign prompt")],
                &[TypedSecretSlice {
                    header_name: "authorization",
                    value: &nested_dup_jwt,
                }],
            );
            assert!(
                nested_leaks
                    .iter()
                    .any(|l| l.contains("incomplete JWT claim inspection")),
                "R14-HTTP-M4: nested duplicate keys in JWT payload must fail closed, got: {nested_leaks:?}"
            );
        }

        // 4. [R14-HTTP-M5] `is_jose_protected_header_b64url` fails closed on EVERY object-shaped
        //    parse error (out-of-range JSON numbers, duplicate keys, syntax errors), NOT just
        //    recursion limits.
        {
            let big_num_hdr = b64url(br#"{"big":1e99999,"alg":"HS256"}"#);
            let big_num_non_eyj = b64url(br#"{ "big": 1e99999, "alg": "none" }"#);
            let dup_key_hdr = b64url(br#"{ "alg": "none", "alg": "HS256" }"#);
            assert!(
                !big_num_non_eyj.starts_with("eyJ"),
                "test vector must exercise structural JOSE parser (non-eyJ)"
            );
            assert!(is_jose_protected_header_b64url(big_num_hdr.as_bytes()));
            assert!(is_jose_protected_header_b64url(big_num_non_eyj.as_bytes()));
            assert!(is_jose_protected_header_b64url(dup_key_hdr.as_bytes()));

            let payload_b64 = b64url(br#"{"sub":"user_m5"}"#);
            assert!(contains_embedded_jwt(&format!(
                "{big_num_non_eyj}.{payload_b64}."
            )));
            assert!(contains_embedded_jwt(&format!(
                "{dup_key_hdr}.{payload_b64}.sig"
            )));
            // Valid non-JOSE JSON object remains non-sensitive.
            assert!(!is_jose_protected_header_b64url(
                b64url(br#"{"big":123,"hello":"world"}"#).as_bytes()
            ));
        }

        // 5. [R14-HTTP-M6] `extract_typed_oauth_query_credentials_from_target` preserves BOTH
        //    distinct `param_kind` labels AND exact lossless non-UTF-8 decoded octets.
        {
            let target = "/oauth2/v1/tokeninfo?access_token=acc_tok_1&id-token=id_tok_2&refresh_token=ref_tok_3&api_key=api_k_4&key=k_5&client_secret=csec_6&code=code_7&code_verifier=ver_8&token=gen_9&access_token=%ff%fe_raw_bytes_10&alt=json";
            let creds = extract_typed_oauth_query_credentials_from_target(target);
            let expected: &[(&str, &[u8], bool)] = &[
                ("oauth-access-token", b"acc_tok_1", false),
                ("oauth-id-token", b"id_tok_2", false),
                ("oauth-refresh-token", b"ref_tok_3", false),
                ("oauth-api-key", b"api_k_4", false),
                ("oauth-api-key", b"k_5", false),
                ("oauth-client-secret", b"csec_6", false),
                ("oauth-code", b"code_7", false),
                ("oauth-code-verifier", b"ver_8", false),
                ("oauth-generic-token", b"gen_9", false),
                ("oauth-access-token", b"\xff\xfe_raw_bytes_10", true),
            ];
            assert_eq!(creds.len(), expected.len());
            for (got, &(kind, want_bytes, want_invalid)) in creds.iter().zip(expected.iter()) {
                assert_eq!(got.param_kind, kind);
                assert_eq!(got.bytes.as_slice(), want_bytes);
                assert_eq!(got.raw_utf8_invalid, want_invalid);
            }
            // Verify lossless raw non-UTF-8 octets catch exact-byte echoes in leak scanning!
            let raw_cred = &creds[9];
            let leaks = scan_for_typed_secret_leaks(
                &[("echo", b"prefix \xff\xfe_raw_bytes_10 suffix")],
                &[TypedSecretSlice {
                    header_name: raw_cred.param_kind,
                    value: raw_cred.bytes.as_slice(),
                }],
            );
            assert!(
                !leaks.is_empty(),
                "R14-HTTP-M6: exact lossless non-UTF-8 bytes must match exact-byte echoes"
            );
            // Verify redacted Debug never prints raw credential bytes.
            let dbg = format!("{:?}", creds[0]);
            assert!(!dbg.contains("acc_tok_1"));
            assert!(dbg.contains("<REDACTED"));
        }
    }

    #[tokio::test]
    async fn test_r15_http_m3_m4_l7_redirect_types_form_decoding_and_trailer_capacity() {
        // 1. [R15-HTTP-M3] Redirect `Location` credentials preserve exact `cred.param_kind`
        //    (e.g. `oauth-access-token`, `oauth-id-token`, `oauth-code`) AND retain `param_kind`
        //    in the deduplication key so identical token bytes under distinct parameter types are
        //    both preserved without collapsing to `"location-oauth-param"`.
        {
            let loc = b"https://127.0.0.1:8080/cb#access_token=shared_tok_val&id_token=shared_tok_val&code=code_only_val";
            let extracted = extract_secret_response_headers_raw([("Location", loc.as_slice())]);
            assert!(
                extracted
                    .iter()
                    .any(|(k, v)| k == "oauth-access-token" && v == b"shared_tok_val"),
                "R15-HTTP-M3: access_token redirect param must keep oauth-access-token label: {extracted:?}"
            );
            assert!(
                extracted
                    .iter()
                    .any(|(k, v)| k == "oauth-id-token" && v == b"shared_tok_val"),
                "R15-HTTP-M3: id_token with identical bytes must NOT collide in dedup key: {extracted:?}"
            );
            assert!(
                extracted
                    .iter()
                    .any(|(k, v)| k == "oauth-code" && v == b"code_only_val"),
                "R15-HTTP-M3: code redirect param must keep oauth-code label: {extracted:?}"
            );
            assert!(
                !extracted.iter().any(|(k, _)| k == "location-oauth-param"),
                "R15-HTTP-M3: must not collapse redirect credentials to location-oauth-param"
            );

            // HttpResponseStreamTracker also preserves exact `param_kind` across final headers
            // and chunked trailers.
            let mut tracker = HttpResponseStreamTracker::new();
            let raw = concat!(
                "HTTP/1.1 302 Found\r\n",
                "Location: http://127.0.0.1/cb#access_token=same_stream_tok&id_token=same_stream_tok\r\n",
                "Content-Length: 0\r\n\r\n"
            );
            tracker.feed(raw.as_bytes()).unwrap();
            assert!(tracker.is_complete());
            let hdrs = tracker.accumulated_secret_headers();
            assert!(hdrs.contains(&("oauth-access-token".to_string(), b"same_stream_tok".to_vec())));
            assert!(hdrs.contains(&("oauth-id-token".to_string(), b"same_stream_tok".to_vec())));
        }

        // 2. [R15-HTTP-M4] Standard WHATWG `application/x-www-form-urlencoded` decoding decodes
        //    raw `+` as space (`0x20`), `%2B` as literal `+`, and keeps raw `;` intact as value
        //    data — while defensively capturing literal-`+` and legacy `;`-split interpretations
        //    additionally without losing the standard form value!
        {
            let target = "/cb?code=part+one%2Btwo;tail+three&access_token=tok+with+space%2Bplus";
            let creds = extract_typed_oauth_query_credentials_from_target(target);
            let has = |kind: &str, bytes: &[u8]| {
                creds
                    .iter()
                    .any(|c| c.param_kind == kind && c.bytes.as_slice() == bytes)
            };
            // Standard WHATWG form value for `code`: `+` -> space, `%2B` -> `+`, `;` kept in value!
            assert!(
                has("oauth-code", b"part one+two;tail three"),
                "R15-HTTP-M4: missing WHATWG form-decoded value with raw ';' and '+': {creds:?}"
            );
            // Defensive literal-`+` interpretation of full value:
            assert!(
                has("oauth-code", b"part+one+two;tail+three"),
                "R15-HTTP-M4: missing defensive literal-'+' interpretation: {creds:?}"
            );
            // Defensive legacy `;`-split interpretation:
            assert!(
                has("oauth-code", b"part one+two"),
                "R15-HTTP-M4: missing legacy ';'-split WHATWG interpretation: {creds:?}"
            );
            assert!(
                has("oauth-code", b"part+one+two"),
                "R15-HTTP-M4: missing legacy ';'-split literal-'+' interpretation: {creds:?}"
            );
            // Standard WHATWG form value for `access_token`:
            assert!(
                has("oauth-access-token", b"tok with space+plus"),
                "R15-HTTP-M4: missing WHATWG form-decoded access_token: {creds:?}"
            );
            assert!(
                has("oauth-access-token", b"tok+with+space+plus"),
                "R15-HTTP-M4: missing literal-'+' access_token: {creds:?}"
            );

            // Also verify redirect `Location` extraction captures standard WHATWG value with `;` and `+`!
            let loc = b"http://127.0.0.1/cb?access_token=abc+def;ghi=1&state=ok#id_token=id+one;two";
            let loc_extracted = extract_secret_response_headers_raw([("Location", loc.as_slice())]);
            assert!(
                loc_extracted
                    .iter()
                    .any(|(k, v)| k == "oauth-access-token" && v == b"abc def;ghi=1"),
                "R15-HTTP-M4: Location query must capture WHATWG form value: {loc_extracted:?}"
            );
            assert!(
                loc_extracted
                    .iter()
                    .any(|(k, v)| k == "oauth-id-token" && v == b"id one;two"),
                "R15-HTTP-M4: Location fragment must capture WHATWG form value: {loc_extracted:?}"
            );

            // Value with `%2B` ONLY (no literal `+`) produces a single exact value with `+`.
            let pct_only = extract_typed_oauth_query_credentials_from_target("/cb?code=a%2Bb");
            assert_eq!(pct_only.len(), 1);
            assert_eq!(pct_only[0].param_kind, "oauth-code");
            assert_eq!(pct_only[0].bytes.as_slice(), b"a+b");
        }

        // 3. [R15-HTTP-L7] Pre-reserved trailer buffer (`MAX_TRAILER_BYTES + 1`) never reallocates
        //    when reading long (> 256 B up to exact `MAX_TRAILER_BYTES - 2`) trailer lines, and
        //    `read_chunked_body_exact_with_timeout_and_trailer_hook` captures long credential
        //    trailers cleanly.
        {
            let max_line = MAX_TRAILER_BYTES - 2;
            let mut buf = Zeroizing::new(Vec::with_capacity(MAX_TRAILER_BYTES + 1));
            let ptr_before = buf.as_ptr();
            let cap_before = buf.capacity();
            let mut wire = b"Authorization: Bearer ".to_vec();
            wire.resize(max_line, b'X');
            wire.extend_from_slice(b"\r\n");
            let mut cursor = std::io::Cursor::new(&wire);
            read_crlf_line_into_with_timeout(&mut cursor, &mut buf, MAX_TRAILER_BYTES, None)
                .await
                .expect("exact bounded trailer line must read cleanly");
            assert_eq!(buf.len(), max_line);
            assert_eq!(
                buf.as_ptr(),
                ptr_before,
                "R15-HTTP-L7: pre-reserved trailer buffer MUST NOT reallocate"
            );
            assert_eq!(buf.capacity(), cap_before);

            // End-to-end chunked request with > 4 KiB credential trailer line succeeds and fires
            // the trailer hook with the complete credential trailer.
            let long_secret = "S".repeat(4096);
            let chunked = format!("0\r\nAuthorization: Bearer {long_secret}\r\n\r\n");
            let mut seen_trailers: Vec<Vec<u8>> = Vec::new();
            let mut cursor2 = std::io::Cursor::new(chunked.as_bytes());
            let body = read_chunked_body_exact_with_timeout_and_trailer_hook(
                &mut cursor2,
                None,
                |t| {
                    seen_trailers.push(t.to_vec());
                    Ok(())
                },
            )
            .await
            .expect("long credential trailer must succeed");
            assert!(body.is_empty());
            assert_eq!(seen_trailers.len(), 1);
            assert!(
                String::from_utf8_lossy(&seen_trailers[0])
                    .contains(&format!("Authorization: Bearer {long_secret}"))
            );
        }

        // 4. [R15-Proxy-M2 support] `HttpResponseStreamTracker` preserves completed head ranges
        //    and validated trailers even when poisoned by a subsequent framing error or EOF.
        {
            let mut tr_head_err = HttpResponseStreamTracker::new_framing_only("POST");
            let wire = b"HTTP/1.1 200 OK\r\nSet-Cookie: sid=s_err_1\r\nTransfer-Encoding: chunked\r\n\r\nNOTHEX\r\n";
            assert!(tr_head_err.feed(wire).is_err());
            assert_eq!(tr_head_err.completed_head_ranges().len(), 1);
            let (s, e) = tr_head_err.completed_head_ranges()[0];
            let head = tr_head_err.wire_slice(s, e).expect("completed head still in raw");
            assert!(String::from_utf8_lossy(head).contains("Set-Cookie: sid=s_err_1"));

            let mut tr_trailer_eof = HttpResponseStreamTracker::new_framing_only("POST");
            tr_trailer_eof
                .feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nSet-Cookie: tr=s_eof_2\r\n")
                .unwrap();
            tr_trailer_eof.mark_eof();
            assert!(!tr_trailer_eof.is_complete());
            let taken = tr_trailer_eof
                .take_validated_trailer_head()
                .expect("validated trailer must remain extractable after EOF");
            assert!(String::from_utf8_lossy(&taken).contains("Set-Cookie: tr=s_eof_2"));
            assert!(tr_trailer_eof.take_validated_trailer_head().is_none());
        }
    }
}
