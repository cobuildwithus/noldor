//! Sybil-proof, zero-leak per-task account nullifiers across all attested LLM providers.
//!
//! # Architecture
//!
//! 1. **OpenAI / Codex (`chatgpt.com`, HTTP/1.1 & WebSockets) — In-ZK QS-2 JWT Extraction:**
//!    Because `chatgpt.com` does not enforce the `chatgpt-account-id` request header against the
//!    bearer token, an adversarial prover could spoof `chatgpt-account-id` to Sybil a task.
//!    Instead, we bind directly to the **exact same private `secret_ref` wires** already committed
//!    in QS-2 and authenticated into `MascotAuthOleGhash` -> `chatgpt.com` (`Authorization: Bearer <JWT>`):
//!    - [`jwt_segment2_dot_check_circuit`]: proves the entire `Authorization: Bearer <JWT>`
//!      secret span (`span_len` bytes) is strictly `<b64url>.<b64url>.<b64url>` with `.` ONLY at
//!      `dot1_rel` and `dot2_rel` and every other byte in segment #1 (header), segment #2
//!      (payload), and segment #3 (signature) strictly in RFC 4648 §5 Base64URL (`[A-Za-z0-9_-]`),
//!      cryptographically pinning `jwt[(dot1_rel + 1)..dot2_rel]` as segment #2 (`payload_b64`)
//!      and blocking header-value smuggling (`, Bearer ...`, whitespace, semicolons, extra `.`).
//!      Exact AND-gate count: **`25 * span_len - 35`**.
//!    - [`jwt_b64url_claim_extract_circuit`]: strictly decodes the ENTIRE bounded JWT payload
//!      (`payload_b64`, up to [`MAX_JWT_PAYLOAD_B64_LEN`] chars, including canonical 2- and 3-char
//!      unpadded RFC 4648 §5 final tails with RFC 4648 §3.5 unused-zero-bit verification), runs a
//!      single-pass deterministic JSON structural FSM over every decoded byte to enforce exact
//!      canonical claim-path pinning (`root["https://api.openai.com/auth"]["chatgpt_user_id"]` for
//!      [`JwtClaimKey::ChatgptUserId`] or `root["sub"]` for [`JwtClaimKey::Sub`]) and uniqueness
//!      (rejecting duplicate auth objects, duplicate claim keys, key escapes, and out-of-path
//!      decoys), enforces printable non-quote non-backslash UID bytes `0x21..=0x7E`, and outputs
//!      `valid_byte` (`0xFF` iff valid) plus private `uid[0..val_len]`.
//!    - [`queue_qs2_jwt_nullifier`]: feeds private `uid` (NEVER decoded!) into `MpcSha256`
//!      (**22,573 AND gates** per 64-byte compression: 1 compression for `val_len <= 21`,
//!      2 compressions for `22 <= val_len <= 64`) to decode ONLY
//!      `qs2_hash = SHA-256(nullifier_salt || (val_len as u16).to_be_bytes() || uid)`.
//!    - Verifier finalizes the 96-char lowercase hex `account_nullifier_sha384` via
//!      [`finalize_qs2_nullifier_sha384`].
//!
//! 2. **Anthropic (`api.anthropic.com`), OpenAI API (`api.openai.com`), Antigravity
//!    (`daily-cloudcode-pa.googleapis.com`) — Verifier-RAM Keyed Nullifiers:**
//!    Computes `HMAC-SHA384(k_epoch, ...)` over server-enforced org/project IDs
//!    (`anthropic-organization-id`, `openai-organization`, `cloudaicompanionProject`) via
//!    [`compute_ram_nullifier_sha384`].
//!
//! 3. **Verifier Sybil Registry ([`TaskNullifierRegistry`]):**
//!    Thread-safe, atomically persisted (`0o600`) uniqueness registry enforcing that no
//!    `(task_id, account_nullifier_sha384)` pair can be attested more than once.

use std::{
    array::from_fn,
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[cfg(unix)]
use std::{collections::VecDeque, ffi::CString};

#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(all(test, unix))]
use std::os::unix::fs::PermissionsExt as _;

use anyhow::{Context as AnyhowContext, Result, anyhow, bail};
use hmac::{Hmac, Mac as HmacMac};
use mpz_circuits::{Circuit, CircuitBuilder, Feed, Node};
use mpz_core::bitvec::BitVec;
use mpz_hash::sha256::Sha256 as MpcSha256;
use mpz_memory_core::{
    Array, DecodeFutureTyped, FromRaw, MemoryExt, ToRaw, Vector, ViewExt,
    binary::{Binary, U8},
};
use mpz_vm_core::{Call, CallableExt, Vm};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256, Sha384};
use zeroize::Zeroizing;

use crate::types::{Record0Layout, SecretSpan};

type HmacSha384 = Hmac<Sha384>;
type Wire = Node<Feed>;
type Byte = [Wire; 8];

/// Maximum permitted total byte length of the `Authorization` secret span
/// (covers ~1,790 B OpenAI RS256 JWTs with >2.5× headroom while bounding QS-2 gate count).
const MAX_JWT_SPAN_LEN: usize = 4608;
/// Maximum permitted `dot2_rel` byte offset inside the `Authorization` secret span.
const MAX_JWT_DOT2_REL: usize = 4096;
/// Maximum permitted Base64URL length of JWT segment #2 (`payload_b64`) decoded inside QS-2.
const MAX_JWT_PAYLOAD_B64_LEN: usize = MAX_JWT_DOT2_REL;
/// Minimum Base64URL slice / payload length (11 decoded bytes `{"sub":"a"}` -> 15 Base64URL chars).
const MIN_SLICE_B64_LEN: usize = 15;
/// Maximum Base64URL slice length (full quads or canonical 2/3-char final tail at `dot2_rel`).
const MAX_SLICE_B64_LEN: usize = 128;
/// Maximum extracted user ID length in bytes.
const MAX_UID_VAL_LEN: usize = 64;
/// Maximum JSON object / array nesting depth supported by the in-ZK structural FSM (5-bit counter).
const MAX_JWT_JSON_DEPTH: u8 = 31;
/// Exact quoted JSON key length for a canonical 96-char hex SHA-384 nullifier (`"<96 hex>"`).
const SHA384_HEX_JSON_LEN: usize = 98;

/// Maximum permitted serialized on-disk size for a [`TaskNullifierRegistry`] JSON file (32 MiB).
const MAX_NULLIFIER_DB_FILE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum permitted distinct `task_id` keys in a [`TaskNullifierRegistry`] (anti-DoS cap).
const MAX_NULLIFIER_TASKS: usize = 50_000;
/// Maximum permitted total `(task_id, account_nullifier_sha384)` entries in a
/// [`TaskNullifierRegistry`] (anti-DoS cap aligned with compact JSON & `MAX_NULLIFIER_DB_FILE_BYTES`).
const MAX_NULLIFIER_TOTAL_ENTRIES: usize = 250_000;
/// Maximum permitted distinct tasks recorded under any single `account_nullifier_sha384`
/// (prevents a single Sybil account from exhausting global registry capacity for all other users).
const MAX_NULLIFIER_TASKS_PER_ACCOUNT: usize = 2_048;

const EPOCH_KEY_DOMAIN: &[u8] = b"noldor/nullifier-epoch-key/v1\0";
const SALT_DOMAIN: &[u8] = b"noldor/nullifier-salt/v1";
const RAM_NULLIFIER_DOMAIN: &[u8] = b"noldor/nullifier/v1\0";
const RAM_ACCOUNT_QUOTA_DOMAIN: &[u8] = b"noldor/account-quota/v1\0";
const QS2_NULLIFIER_DOMAIN: &[u8] = b"noldor/nullifier-qs2/v1\0";

#[cfg(test)]
static REGISTRY_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// 1. Public Types
// ============================================================================

/// Immutable server-signed JWT payload claim key extracted inside QS-2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JwtClaimKey {
    /// `"\"chatgpt_user_id\":\""` (19 bytes — primary immutable OpenAI user ID)
    ChatgptUserId,
    /// `"\"sub\":\""` (7 bytes — fallback immutable OIDC subject)
    Sub,
}

impl JwtClaimKey {
    /// Exact literal JSON key + colon + opening quote bytes matched in decoded `payload_b64`.
    pub fn key_bytes(self) -> &'static [u8] {
        match self {
            Self::ChatgptUserId => br#""chatgpt_user_id":""#,
            Self::Sub => br#""sub":""#,
        }
    }

    /// Human-readable claim name for metadata / diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::ChatgptUserId => "chatgpt_user_id",
            Self::Sub => "sub",
        }
    }
}

/// Public structural pointer describing where an immutable user ID claim sits inside segment #2
/// (`payload_b64`) of the secret `Authorization` JWT span. Contains ZERO secret bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JwtNullifierSpec {
    /// Index into `layout.secret_spans` for the `"authorization"` header span.
    pub auth_span_index: usize,
    /// Byte offset of the 1st `.` inside that span (between `header_b64` and `payload_b64`).
    pub dot1_rel: usize,
    /// Byte offset of the 2nd `.` inside that span (between `payload_b64` and `sig_b64`).
    pub dot2_rel: usize,
    /// 4-char-aligned byte offset relative to `dot1_rel + 1` (start of `payload_b64`) where our
    /// decoded slice begins.
    pub claim_b64_rel: usize,
    /// Length of the Base64URL slice (multiple of 4, `16..=128`).
    pub slice_b64_len: usize,
    /// Offset (`0`, `1`, or `2`) into the decoded bytes where the preceding JSON delimiter
    /// (`{` or `,`) sits.
    pub prefix_skip: u8,
    /// Exact byte length of the extracted user ID value (`1..=64`).
    pub val_len: usize,
    /// Which immutable claim key is matched (`ChatgptUserId` or `Sub`).
    pub claim_key: JwtClaimKey,
}

// ============================================================================
// 2. Native Base64URL Helpers, Client Locator & Verifier Spec Validator
// ============================================================================

/// Strictly decodes a single RFC 4648 §5 Base64URL byte (`A-Z`, `a-z`, `0-9`, `-`, `_`).
/// Rejects standard Base64 `+`, `/`, padding `=`, and all other bytes.
#[inline]
fn decode_b64url_char(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

/// Decoded byte length of an unpadded RFC 4648 §5 Base64URL string of length `b64_len`.
/// Returns `None` for invalid remainder `b64_len % 4 == 1`.
#[inline]
fn b64url_decoded_len(b64_len: usize) -> Option<usize> {
    let rem = b64_len % 4;
    if rem == 1 {
        return None;
    }
    let extra = match rem {
        0 => 0,
        2 => 1,
        3 => 2,
        _ => unreachable!(),
    };
    (b64_len / 4).checked_mul(3)?.checked_add(extra)
}

/// Minimum unpadded RFC 4648 §5 Base64URL length needed to encode `dec_len` bytes.
#[inline]
fn b64url_min_encoded_len(dec_len: usize) -> usize {
    let full = dec_len / 3;
    let extra = match dec_len % 3 {
        0 => 0,
        1 => 2,
        2 => 3,
        _ => unreachable!(),
    };
    full * 4 + extra
}

/// Check length and unused bits without allocating. The caller checks the full alphabet.
fn canonical_b64url_len(input: &[u8]) -> Option<usize> {
    let len = b64url_decoded_len(input.len())?;
    let mask = match input.len() % 4 {
        2 => 0x0f,
        3 => 0x03,
        _ => return Some(len),
    };
    (decode_b64url_char(*input.last()?)? & mask == 0).then_some(len)
}

/// Strictly decodes an unpadded RFC 4648 §5 Base64URL byte slice (as used in RFC 7515 JWTs).
fn decode_b64url_no_pad(input: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(canonical_b64url_len(input)?);
    let full_groups = input.len() / 4;

    for chunk in input.chunks_exact(4) {
        let s0 = decode_b64url_char(chunk[0])?;
        let s1 = decode_b64url_char(chunk[1])?;
        let s2 = decode_b64url_char(chunk[2])?;
        let s3 = decode_b64url_char(chunk[3])?;
        out.push((s0 << 2) | (s1 >> 4));
        out.push(((s1 & 0x0f) << 4) | (s2 >> 2));
        out.push(((s2 & 0x03) << 6) | s3);
    }

    let tail = &input[full_groups * 4..];
    match tail.len() {
        0 => {}
        2 => {
            let s0 = decode_b64url_char(tail[0])?;
            let s1 = decode_b64url_char(tail[1])?;
            out.push((s0 << 2) | (s1 >> 4));
        }
        3 => {
            let s0 = decode_b64url_char(tail[0])?;
            let s1 = decode_b64url_char(tail[1])?;
            let s2 = decode_b64url_char(tail[2])?;
            out.push((s0 << 2) | (s1 >> 4));
            out.push(((s1 & 0x0f) << 4) | (s2 >> 2));
        }
        _ => unreachable!(),
    }

    Some(out)
}

#[inline]
fn is_valid_uid_byte_native(b: u8) -> bool {
    (0x21..=0x7e).contains(&b) && b != b'"' && b != b'\\'
}

/// RFC 9110 §5.6.2 `tchar` token byte predicate for HTTP header field names.
#[inline]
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

/// Splits an HTTP header section strictly on `b"\r\n"`, rejecting any bare `b'\r'` or bare `b'\n'`.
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
                bail!("JwtNullifierSpec: HTTP header block contains bare CR at offset {i}");
            }
        } else if bytes[i] == b'\n' {
            bail!("JwtNullifierSpec: HTTP header block contains bare LF at offset {i}");
        } else {
            i += 1;
        }
    }
    lines.push((start, bytes.len()));
    Ok(lines)
}

/// Verifies that `layout.secret_spans` contains **exactly one** `"authorization"` span,
/// that `layout.masked_inner_plaintext` contains a strictly CRLF-framed HTTP header block with
/// **exactly one** `Authorization:` header line (no bare CR/LF, no obs-fold, strict RFC 9110
/// `tchar` header names, no `SecretSpan` overlapping line 0 or any header name / `:`), and that
/// the span sits immediately after an **exact case-sensitive** `"Bearer "` prefix (preceded only
/// by optional HTTP OWS after `:`) with only optional HTTP OWS after the span before `\r\n`.
fn validate_unique_authorization_bearer_span(layout: &Record0Layout) -> Result<(usize, &SecretSpan)> {
    let mut found: Option<(usize, &SecretSpan)> = None;
    let mut auth_count = 0usize;
    for (idx, span) in layout.secret_spans.iter().enumerate() {
        if span.header_name.eq_ignore_ascii_case("authorization") {
            auth_count += 1;
            if found.is_none() {
                found = Some((idx, span));
            }
        }
    }
    if auth_count != 1 {
        bail!(
            "JwtNullifierSpec: expected exactly 1 \"authorization\" secret span, found {auth_count}"
        );
    }
    let (auth_idx, span) = found.expect("auth_count == 1 guarantees Some");

    let head = &layout.masked_inner_plaintext[..layout.header_len];
    if !head.ends_with(b"\r\n\r\n") {
        bail!("JwtNullifierSpec: HTTP header block must terminate with \\r\\n\\r\\n");
    }
    let header_block_end = head.len() - 4;
    let head_body = &head[..header_block_end];
    if head_body.windows(4).any(|w| w == b"\r\n\r\n") {
        bail!("JwtNullifierSpec: HTTP header block contains premature \\r\\n\\r\\n");
    }
    if layout.secret_spans.iter().any(|s| s.end > header_block_end) {
        bail!("JwtNullifierSpec: secret span lies past HTTP header terminator");
    }

    let lines = split_strict_crlf_lines(head_body)?;
    let (line0_start, line0_end) = lines[0];
    if line0_start == line0_end {
        bail!("JwtNullifierSpec: HTTP header block has empty request line");
    }
    // Reject ANY SecretSpan overlapping line 0 (`0..line0_end + 2`), and skip line 0 for header matching.
    let line0_excl = line0_end + 2;
    if layout.secret_spans.iter().any(|s| s.start < line0_excl) {
        bail!("JwtNullifierSpec: SecretSpan may not overlap HTTP request line (line 0)");
    }

    let mut auth_header_lines = 0usize;
    let mut auth_line: Option<(usize, usize, usize)> = None;
    // Record0Layout::validate guarantees ordered, non-overlapping spans.
    let mut spans = layout.secret_spans.iter().peekable();
    for &(line_start, line_end) in &lines[1..] {
        if line_start == line_end {
            bail!("JwtNullifierSpec: unexpected empty line inside HTTP header block");
        }
        let line = &head[line_start..line_end];
        if line[0] == b' ' || line[0] == b'\t' {
            bail!("JwtNullifierSpec: obs-fold continuation line is forbidden");
        }
        let Some(colon_rel) = line.iter().position(|&b| b == b':') else {
            bail!("JwtNullifierSpec: malformed HTTP header line missing ':'");
        };
        let colon_abs = line_start + colon_rel;
        while spans.next_if(|s| s.end <= line_start).is_some() {}
        if spans.peek().is_some_and(|s| s.start <= colon_abs) {
            bail!("JwtNullifierSpec: SecretSpan may not overlap HTTP header name or ':'");
        }
        let header_name = &head[line_start..colon_abs];
        if header_name.is_empty() || !header_name.iter().all(|&b| is_http_tchar(b)) {
            bail!(
                "JwtNullifierSpec: invalid HTTP header name (must be non-empty RFC 9110 tchar): {:?}",
                String::from_utf8_lossy(header_name)
            );
        }
        if header_name.eq_ignore_ascii_case(b"authorization") {
            auth_header_lines += 1;
            auth_line = Some((line_start, colon_abs, line_end));
        }
    }

    if auth_header_lines != 1 {
        bail!(
            "JwtNullifierSpec: expected exactly 1 Authorization header line, found {auth_header_lines}"
        );
    }
    let (auth_line_start, colon_pos, line_end) =
        auth_line.expect("auth_header_lines == 1 guarantees Some");

    if span.start <= colon_pos || span.end > line_end {
        bail!(
            "JwtNullifierSpec: authorization secret span {:?} does not lie inside unique Authorization header value",
            span
        );
    }
    if layout
        .secret_spans
        .iter()
        .enumerate()
        .any(|(idx, s)| idx != auth_idx && s.start < line_end && s.end > auth_line_start)
    {
        bail!("JwtNullifierSpec: unexpected extra SecretSpan on Authorization header line");
    }

    // Require exact case-sensitive `"Bearer "` (7 bytes) immediately before `span.start`,
    // with ONLY HTTP OWS (' ' / '\t') permitted between ':' and `"Bearer "`.
    const BEARER_PREFIX: &[u8] = b"Bearer ";
    let val_start = colon_pos + 1;
    let prefix_start = span.start.checked_sub(BEARER_PREFIX.len()).ok_or_else(|| {
        anyhow!("JwtNullifierSpec: authorization span lacks required \"Bearer \" prefix")
    })?;
    if prefix_start < val_start {
        bail!(
            "JwtNullifierSpec: authorization span lacks required \"Bearer \" prefix (found {:?})",
            String::from_utf8_lossy(&head[val_start..span.start])
        );
    }
    if !head[val_start..prefix_start]
        .iter()
        .all(|&b| b == b' ' || b == b'\t')
    {
        bail!(
            "JwtNullifierSpec: unexpected non-OWS bytes before \"Bearer \" prefix on Authorization header"
        );
    }
    if &head[prefix_start..span.start] != BEARER_PREFIX {
        bail!(
            "JwtNullifierSpec: Authorization header must have exact case-sensitive \"Bearer \" prefix immediately before secret span (found {:?})",
            String::from_utf8_lossy(&head[prefix_start..span.start])
        );
    }

    // Defense in depth: reject any non-OWS public suffix after `span.end` on the same header line
    // (blocks cleartext suffix smuggling like `Authorization: Bearer <fake>, Bearer <real>`).
    if !head[span.end..line_end]
        .iter()
        .all(|&b| b == b' ' || b == b'\t')
    {
        bail!(
            "JwtNullifierSpec: unexpected non-OWS trailing bytes after Authorization secret span"
        );
    }

    Ok((auth_idx, span))
}

/// Verifier-side strict structural validator for a [`JwtNullifierSpec`] against `layout`.
///
/// Uses checked arithmetic throughout so malformed or adversarial specs can never overflow
/// or escape the unique `Authorization: Bearer <JWT>` secret span.
pub fn validate_jwt_nullifier_spec(layout: &Record0Layout, spec: &JwtNullifierSpec) -> Result<()> {
    layout.validate()?;

    let (auth_idx, span) = validate_unique_authorization_bearer_span(layout)?;
    if spec.auth_span_index != auth_idx {
        bail!(
            "JwtNullifierSpec: auth_span_index {} does not match unique \"authorization\" span index {auth_idx}",
            spec.auth_span_index
        );
    }

    let span_len = span
        .end
        .checked_sub(span.start)
        .ok_or_else(|| anyhow!("JwtNullifierSpec: invalid authorization span bounds"))?;
    if span_len > MAX_JWT_SPAN_LEN {
        bail!(
            "JwtNullifierSpec: authorization span length ({span_len}) exceeds maximum ({MAX_JWT_SPAN_LEN})"
        );
    }

    if spec.dot1_rel < 4 {
        bail!("JwtNullifierSpec: dot1_rel ({}) must be >= 4", spec.dot1_rel);
    }
    if spec.dot2_rel > MAX_JWT_DOT2_REL {
        bail!(
            "JwtNullifierSpec: dot2_rel ({}) exceeds maximum ({MAX_JWT_DOT2_REL})",
            spec.dot2_rel
        );
    }
    if spec
        .dot1_rel
        .checked_add(4)
        .is_none_or(|min_dot2| min_dot2 >= spec.dot2_rel)
    {
        bail!(
            "JwtNullifierSpec: requires dot1_rel + 4 < dot2_rel (dot1_rel={}, dot2_rel={})",
            spec.dot1_rel,
            spec.dot2_rel
        );
    }
    if spec
        .dot2_rel
        .checked_add(1)
        .is_none_or(|min_sig_end| min_sig_end >= span_len)
        || spec
            .dot2_rel
            .checked_add(4)
            .is_none_or(|min_span| min_span >= span_len)
    {
        bail!(
            "JwtNullifierSpec: requires dot2_rel + 4 < span_len (dot2_rel={}, span_len={span_len})",
            spec.dot2_rel
        );
    }

    if b64url_decoded_len(spec.dot1_rel).is_none()
        || b64url_decoded_len(span_len - spec.dot2_rel - 1).is_none()
    {
        bail!("JwtNullifierSpec: invalid unpadded Base64URL header or signature length");
    }

    let payload_b64_start = spec
        .dot1_rel
        .checked_add(1)
        .ok_or_else(|| anyhow!("JwtNullifierSpec: dot1_rel overflow"))?;
    let payload_b64_len = spec
        .dot2_rel
        .checked_sub(payload_b64_start)
        .ok_or_else(|| anyhow!("JwtNullifierSpec: dot2_rel <= dot1_rel"))?;
    if payload_b64_len < MIN_SLICE_B64_LEN
        || payload_b64_len > MAX_JWT_PAYLOAD_B64_LEN
        || payload_b64_len % 4 == 1
    {
        bail!(
            "JwtNullifierSpec: payload_b64_len ({payload_b64_len}) must be a valid unpadded Base64URL length in {MIN_SLICE_B64_LEN}..={MAX_JWT_PAYLOAD_B64_LEN}"
        );
    }

    if spec.claim_b64_rel % 4 != 0 {
        bail!(
            "JwtNullifierSpec: claim_b64_rel ({}) must be a multiple of 4",
            spec.claim_b64_rel
        );
    }
    if spec.slice_b64_len < MIN_SLICE_B64_LEN
        || spec.slice_b64_len % 4 == 1
        || spec.slice_b64_len > MAX_SLICE_B64_LEN
    {
        bail!(
            "JwtNullifierSpec: slice_b64_len ({}) must be a valid Base64URL length (% 4 != 1) in {MIN_SLICE_B64_LEN}..={MAX_SLICE_B64_LEN}",
            spec.slice_b64_len
        );
    }
    if spec.prefix_skip > 2 {
        bail!(
            "JwtNullifierSpec: prefix_skip ({}) must be <= 2",
            spec.prefix_skip
        );
    }
    if !(1..=MAX_UID_VAL_LEN).contains(&spec.val_len) {
        bail!(
            "JwtNullifierSpec: val_len ({}) must be in 1..={MAX_UID_VAL_LEN}",
            spec.val_len
        );
    }

    let b64_slice_end = payload_b64_start
        .checked_add(spec.claim_b64_rel)
        .and_then(|v| v.checked_add(spec.slice_b64_len))
        .ok_or_else(|| anyhow!("JwtNullifierSpec: Base64URL slice offset overflow"))?;
    if b64_slice_end > spec.dot2_rel {
        bail!(
            "JwtNullifierSpec: Base64URL slice end ({b64_slice_end}) exceeds dot2_rel ({})",
            spec.dot2_rel
        );
    }
    if spec.slice_b64_len % 4 != 0 && b64_slice_end != spec.dot2_rel {
        bail!(
            "JwtNullifierSpec: partial 2/3-char Base64URL tail (slice_b64_len={}) is only valid at the payload boundary (slice_end={b64_slice_end} != dot2_rel={})",
            spec.slice_b64_len,
            spec.dot2_rel
        );
    }

    let decoded_cap = b64url_decoded_len(spec.slice_b64_len)
        .ok_or_else(|| anyhow!("JwtNullifierSpec: invalid Base64URL slice_b64_len"))?;
    let needed = (spec.prefix_skip as usize) + 1 + spec.claim_key.key_bytes().len() + spec.val_len + 2;
    if decoded_cap < needed {
        bail!(
            "JwtNullifierSpec: decoded capacity ({decoded_cap} B) < required claim bytes ({needed} B)"
        );
    }

    let payload_dec_len = b64url_decoded_len(payload_b64_len)
        .ok_or_else(|| anyhow!("JwtNullifierSpec: invalid Base64URL payload_b64_len"))?;
    let claim_dec_delim_pos = (spec.claim_b64_rel / 4)
        .checked_mul(3)
        .and_then(|v| v.checked_add(spec.prefix_skip as usize))
        .ok_or_else(|| anyhow!("JwtNullifierSpec: decoded claim offset overflow"))?;
    let claim_dec_end = claim_dec_delim_pos
        .checked_add(1 + spec.claim_key.key_bytes().len() + spec.val_len + 2)
        .ok_or_else(|| anyhow!("JwtNullifierSpec: decoded claim end overflow"))?;
    if claim_dec_end > payload_dec_len {
        bail!(
            "JwtNullifierSpec: decoded claim end ({claim_dec_end}) exceeds decoded payload length ({payload_dec_len})"
        );
    }

    Ok(())
}

/// Canonical JSON structural scan result matching the exact single-pass FSM proven inside
/// [`jwt_b64url_claim_extract_circuit`].
struct ScannedJwtPaths {
    openai_auth_key_count: usize,
    had_d2_auth_key_escape: bool,
    chatgpt_user_id_key_starts: Vec<usize>,
    sub_key_starts: Vec<usize>,
}

const OPENAI_AUTH_KEY_INNER: &[u8; 28] = br#"https://api.openai.com/auth""#;
const CHATGPT_USER_ID_KEY_INNER: &[u8; 16] = br#"chatgpt_user_id""#;
const SUB_KEY_INNER: &[u8; 4] = br#"sub""#;

/// Single-pass deterministic JSON structural FSM over decoded JWT payload bytes, mirroring
/// [`jwt_b64url_claim_extract_circuit`] bit-for-bit:
/// - Verifies root `{...}` framing (never closing early, balanced braces/brackets <= 31, closed strings).
/// - Rejects trailing commas (`,}` / `,]`) and consecutive commas (`,,`) outside strings at all depths.
/// - Rejects backslash escapes inside depth-1 keys (and records them for depth-2 auth keys).
/// - Tracks exact canonical paths `root["https://api.openai.com/auth"]["chatgpt_user_id"]` and
///   `root["sub"]` so decoys and duplicates can never be selected.
///
/// # Valid-JSON Prerequisite (`[R7-N-L1]`)
///
/// This FSM verifies structural framing, canonical claim-path uniqueness, and trailing/empty-element
/// comma hygiene, but intentionally does **not** implement a full RFC 8259 member/value grammar
/// parser over non-target fields. Full RFC 8259 JWT payload well-formedness is a prerequisite
/// enforced by upstream provider authentication (the provider verifies its own cryptographic JWT
/// signature before accepting the request, and Noldor gates nullifier emission on authenticated
/// upstream success).
fn scan_jwt_payload_json_paths(decoded: &[u8]) -> Option<ScannedJwtPaths> {
    if decoded.len() < 11 || decoded[0] != b'{' || decoded[decoded.len() - 1] != b'}' {
        return None;
    }

    let mut in_string = false;
    let mut escaped = false;
    let mut brace_depth: u8 = 0;
    let mut bracket_depth: u8 = 0;
    let mut expect_key_d1 = false;
    let mut expect_key_d2 = false;
    let mut after_comma = false;
    let mut auth_wait_colon = false;
    let mut auth_wait_lbrace = false;
    let mut in_openai_auth_obj = false;
    let mut auth_key_closes_at = vec![false; decoded.len()];

    let mut openai_auth_key_count = 0usize;
    let mut had_d2_auth_key_escape = false;
    let mut chatgpt_user_id_key_starts = Vec::new();
    let mut sub_key_starts = Vec::new();

    for (i, &b) in decoded.iter().enumerate() {
        let outside = !in_string;
        let is_ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r');
        let d1_at_0 = brace_depth == 1 && bracket_depth == 0;
        let d1_outside = outside && d1_at_0;
        let d2_in_auth = brace_depth == 2 && bracket_depth == 0 && in_openai_auth_obj;
        let d2_outside = outside && d2_in_auth;
        let closing_quote = in_string && !escaped && b == b'"';

        // [R7-N-L1] Reject trailing commas (`,}` / `,]`) and consecutive commas (`,,`) outside strings.
        if outside && after_comma && matches!(b, b'}' | b']' | b',') {
            return None;
        }
        let next_after_comma = (outside && b == b',') || (outside && after_comma && is_ws);

        if in_string && expect_key_d1 && b == b'\\' {
            return None;
        }
        if in_string && expect_key_d2 && b == b'\\' {
            had_d2_auth_key_escape = true;
        }

        if d1_outside && expect_key_d1 && b == b'"' {
            if decoded[i + 1..].starts_with(OPENAI_AUTH_KEY_INNER) {
                openai_auth_key_count += 1;
                auth_key_closes_at[i + OPENAI_AUTH_KEY_INNER.len()] = true;
            }
            if decoded[i + 1..].starts_with(SUB_KEY_INNER) {
                sub_key_starts.push(i);
            }
        }
        if d2_outside && expect_key_d2 && b == b'"'
            && decoded[i + 1..].starts_with(CHATGPT_USER_ID_KEY_INNER)
        {
            chatgpt_user_id_key_starts.push(i);
        }

        let next_in_string = in_string ^ (b == b'"' && !escaped);
        let next_escaped = in_string && !escaped && b == b'\\';

        let next_brace_depth = if outside && b == b'{' {
            if brace_depth >= MAX_JWT_JSON_DEPTH {
                return None;
            }
            brace_depth + 1
        } else if outside && b == b'}' {
            if brace_depth == 0 {
                return None;
            }
            brace_depth - 1
        } else {
            brace_depth
        };

        let next_bracket_depth = if outside && b == b'[' {
            if bracket_depth >= MAX_JWT_JSON_DEPTH {
                return None;
            }
            bracket_depth + 1
        } else if outside && b == b']' {
            if bracket_depth == 0 {
                return None;
            }
            bracket_depth - 1
        } else {
            bracket_depth
        };

        if i + 1 < decoded.len() {
            if next_brace_depth == 0 {
                return None;
            }
        } else if next_brace_depth != 0 || next_bracket_depth != 0 || next_in_string || next_escaped
        {
            return None;
        }

        let root_open = outside && brace_depth == 0 && bracket_depth == 0 && b == b'{';
        let d1_set = root_open || (d1_outside && b == b',');
        let d1_clear = closing_quote && d1_at_0;
        let next_expect_key_d1 = d1_set || (expect_key_d1 && !d1_clear);

        let auth_closes_now = auth_key_closes_at[i];
        let next_auth_wait_colon = auth_closes_now || (auth_wait_colon && is_ws);
        let auth_got_colon = auth_wait_colon && b == b':';
        let next_auth_wait_lbrace = auth_got_colon || (auth_wait_lbrace && is_ws);
        let auth_enter = auth_wait_lbrace && b == b'{';
        let auth_exit = d2_outside && b == b'}';
        let next_in_openai_auth_obj = auth_enter || (in_openai_auth_obj && !auth_exit);

        let d2_set = auth_enter || (d2_outside && b == b',');
        let d2_clear = (closing_quote && d2_in_auth) || auth_exit;
        let next_expect_key_d2 = d2_set || (expect_key_d2 && !d2_clear);

        in_string = next_in_string;
        escaped = next_escaped;
        brace_depth = next_brace_depth;
        bracket_depth = next_bracket_depth;
        expect_key_d1 = next_expect_key_d1;
        expect_key_d2 = next_expect_key_d2;
        after_comma = next_after_comma;
        auth_wait_colon = next_auth_wait_colon;
        auth_wait_lbrace = next_auth_wait_lbrace;
        in_openai_auth_obj = next_in_openai_auth_obj;
    }

    Some(ScannedJwtPaths {
        openai_auth_key_count,
        had_d2_auth_key_escape,
        chatgpt_user_id_key_starts,
        sub_key_starts,
    })
}

fn locate_jwt_nullifier_spec_for_keys(
    layout: &Record0Layout,
    secret_bytes: &[u8],
    allowed_keys: &[JwtClaimKey],
) -> Result<Option<JwtNullifierSpec>> {
    layout.validate()?;
    let expected_secret = layout.total_secret_bytes();
    if secret_bytes.len() != expected_secret {
        bail!(
            "locate_jwt_nullifier_spec: secret_bytes len {} != expected {expected_secret}",
            secret_bytes.len()
        );
    }

    let auth_count = layout
        .secret_spans
        .iter()
        .filter(|s| s.header_name.eq_ignore_ascii_case("authorization"))
        .count();
    if auth_count == 0 {
        return Ok(None);
    }

    // Enforce unique `"authorization"` span and strict `"Bearer "` prefix
    // (matching `validate_jwt_nullifier_spec`).
    let (auth_span_index, auth_span) = validate_unique_authorization_bearer_span(layout)?;
    let span_len = auth_span.end - auth_span.start;
    if span_len > MAX_JWT_SPAN_LEN {
        return Ok(None);
    }

    let auth_off: usize = layout.secret_spans[..auth_span_index]
        .iter()
        .map(|s| s.end - s.start)
        .sum();
    let jwt = &secret_bytes[auth_off..auth_off + span_len];

    // Must be a strict 3-segment Base64URL JWT (`<b64url>.<b64url>.<b64url>`) with
    // exactly two '.' delimiters and ONLY RFC 4648 §5 Base64URL bytes elsewhere.
    let mut dots = [0usize; 2];
    let mut dot_count = 0usize;
    for (i, &b) in jwt.iter().enumerate() {
        if b == b'.' {
            if dot_count < 2 {
                dots[dot_count] = i;
            }
            dot_count += 1;
            if dot_count > 2 {
                return Ok(None);
            }
        } else if decode_b64url_char(b).is_none() {
            return Ok(None);
        }
    }
    if dot_count != 2 {
        return Ok(None);
    }

    let dot1_rel = dots[0];
    let dot2_rel = dots[1];
    if dot1_rel < 4
        || dot1_rel + 4 >= dot2_rel
        || dot2_rel + 4 >= jwt.len()
        || dot2_rel > MAX_JWT_DOT2_REL
        || canonical_b64url_len(&jwt[..dot1_rel]).is_none()
        || canonical_b64url_len(&jwt[dot2_rel + 1..]).is_none()
    {
        return Ok(None);
    }

    let payload_b64 = &jwt[dot1_rel + 1..dot2_rel];
    if payload_b64.len() < MIN_SLICE_B64_LEN || payload_b64.len() > MAX_JWT_PAYLOAD_B64_LEN {
        return Ok(None);
    }
    let Some(decoded_raw) = decode_b64url_no_pad(payload_b64) else {
        return Ok(None);
    };
    let decoded = Zeroizing::new(decoded_raw);
    let Some(scanned) = scan_jwt_payload_json_paths(decoded.as_slice()) else {
        return Ok(None);
    };

    for &claim_key in allowed_keys {
        // [R6-N-M2] Enforce strict canonical JSON path & uniqueness (no duplicates/decoys).
        let raw_pos = match claim_key {
            JwtClaimKey::ChatgptUserId => {
                if scanned.had_d2_auth_key_escape
                    || scanned.openai_auth_key_count != 1
                    || scanned.chatgpt_user_id_key_starts.len() != 1
                {
                    continue;
                }
                scanned.chatgpt_user_id_key_starts[0]
            }
            JwtClaimKey::Sub => {
                if scanned.sub_key_starts.len() != 1 {
                    continue;
                }
                scanned.sub_key_starts[0]
            }
        };

        let key = claim_key.key_bytes();
        if raw_pos < 1 || !decoded[raw_pos..].starts_with(key) {
            continue;
        }
        let prev = decoded[raw_pos - 1];
        if prev != b'{' && prev != b',' {
            continue;
        }

        let val_start = raw_pos + key.len();
        let Some(val_len) = decoded[val_start..].iter().position(|&b| b == b'"') else {
            continue;
        };
        if !(1..=MAX_UID_VAL_LEN).contains(&val_len) {
            continue;
        }
        if !decoded[val_start..val_start + val_len]
            .iter()
            .all(|&b| is_valid_uid_byte_native(b))
        {
            continue;
        }

        let after_quote = val_start + val_len + 1;
        if after_quote >= decoded.len() {
            continue;
        }
        let next = decoded[after_quote];
        if next != b',' && next != b'}' {
            continue;
        }

        // [R6-N-L1] Support both full Base64URL quads and canonical 2- or 3-char unpadded final tails
        // when the closing delimiter sits inside the payload's final partial quantum.
        let delim_pos = raw_pos - 1;
        let dec_start = (delim_pos / 3) * 3;
        let prefix_skip = (delim_pos - dec_start) as u8;
        let claim_b64_rel = (dec_start / 3) * 4;
        let needed_dec = (prefix_skip as usize) + 1 + key.len() + val_len + 2;
        let remaining_b64 = payload_b64.len().saturating_sub(claim_b64_rel);
        let min_slice_b64 = b64url_min_encoded_len(needed_dec);
        let full_quad_slice_b64 = needed_dec.div_ceil(3) * 4;
        let slice_b64_len = if full_quad_slice_b64 <= remaining_b64 {
            full_quad_slice_b64
        } else if remaining_b64 >= min_slice_b64 && remaining_b64 % 4 != 1 {
            remaining_b64
        } else {
            continue;
        };

        if slice_b64_len < MIN_SLICE_B64_LEN || slice_b64_len > MAX_SLICE_B64_LEN {
            continue;
        }

        let spec = JwtNullifierSpec {
            auth_span_index,
            dot1_rel,
            dot2_rel,
            claim_b64_rel,
            slice_b64_len,
            prefix_skip,
            val_len,
            claim_key,
        };
        validate_jwt_nullifier_spec(layout, &spec)?;
        return Ok(Some(spec));
    }

    Ok(None)
}

/// Client-side locator that inspects the unique `"authorization"` (`Bearer `) secret span in
/// `secret_bytes` and constructs a validated [`JwtNullifierSpec`] targeting `"chatgpt_user_id"`
/// (preferred) or `"sub"` (fallback) inside segment #2 (`payload_b64`).
///
/// Returns `Ok(None)` if no `"authorization"` span exists, if the token is not a valid 3-segment
/// Base64URL JWT within [`MAX_JWT_SPAN_LEN`], or if neither supported claim is present inside a
/// 4-char-aligned Base64URL window of `payload_b64`. Fails with an error if the layout contains
/// duplicate `"authorization"` headers/spans or lacks a strict `"Bearer "` prefix.
pub fn locate_jwt_nullifier_spec(
    layout: &Record0Layout,
    secret_bytes: &[u8],
) -> Result<Option<JwtNullifierSpec>> {
    locate_jwt_nullifier_spec_for_keys(
        layout,
        secret_bytes,
        &[JwtClaimKey::ChatgptUserId, JwtClaimKey::Sub],
    )
}

/// Client-side locator that pins extraction strictly to `required_key` inside the unique
/// `Authorization: Bearer <JWT>` secret span (e.g., pinning [`JwtClaimKey::ChatgptUserId`]
/// exclusively on `chatgpt.com` without falling back to `sub`).
///
/// Fails closed with an error if the `"authorization"` span is absent, duplicated, lacks a
/// strict `"Bearer "` prefix, is not a valid 3-segment Base64URL JWT, or does not contain
/// `required_key`.
pub fn locate_jwt_nullifier_spec_with_key(
    layout: &Record0Layout,
    secret_bytes: &[u8],
    required_key: JwtClaimKey,
) -> Result<JwtNullifierSpec> {
    locate_jwt_nullifier_spec_for_keys(layout, secret_bytes, &[required_key])?.ok_or_else(|| {
        anyhow!(
            "locate_jwt_nullifier_spec_with_key: required JWT claim {:?} not found in Authorization Bearer token",
            required_key.name()
        )
    })
}

// ============================================================================
// 3. Exact Boolean Circuits (CircuitBuilder, LSB0 per U8)
// ============================================================================

#[inline]
fn read_input_byte(builder: &mut CircuitBuilder) -> Byte {
    from_fn(|_| builder.add_input())
}

#[inline]
fn emit_output_byte(builder: &mut CircuitBuilder, byte: &Byte) {
    for &bit in byte {
        let out = builder.add_id_gate(bit);
        debug_assert!(out.id() >= 2, "circuit output wire must not be a constant");
        builder.add_output(out);
    }
}

#[inline]
fn emit_valid_byte(builder: &mut CircuitBuilder, valid_bit: Wire) {
    for _ in 0..8 {
        let out = builder.add_id_gate(valid_bit);
        debug_assert!(out.id() >= 2, "circuit output wire must not be a constant");
        builder.add_output(out);
    }
}

/// Boolean OR via De Morgan: `x | y = !((!x) & (!y))` (1 AND gate).
#[inline]
fn or_gate(builder: &mut CircuitBuilder, x: Wire, y: Wire) -> Wire {
    let nx = builder.add_inv_gate(x);
    let ny = builder.add_inv_gate(y);
    let nand = builder.add_and_gate(nx, ny);
    builder.add_inv_gate(nand)
}

/// Balanced binary AND tree over `wires` (`wires.len() - 1` AND gates).
fn and_tree(builder: &mut CircuitBuilder, mut wires: impl AsMut<[Wire]>) -> Wire {
    let wires = wires.as_mut();
    let mut len = wires.len();
    assert!(len > 0, "and_tree requires at least one wire");
    while len > 1 {
        for i in 0..len / 2 {
            wires[i] = builder.add_and_gate(wires[2 * i], wires[2 * i + 1]);
        }
        if len % 2 != 0 {
            wires[len / 2] = wires[len - 1];
        }
        len = len.div_ceil(2);
    }
    wires[0]
}

/// Equality check against an 8-bit constant `constant` (7 AND gates).
fn eq_const_byte(builder: &mut CircuitBuilder, byte: &Byte, constant: u8) -> Wire {
    let bits: [Wire; 8] = std::array::from_fn(|bit| {
        if ((constant >> bit) & 1) != 0 {
            byte[bit]
        } else {
            builder.add_inv_gate(byte[bit])
        }
    });
    and_tree(builder, bits)
}

/// Checks whether a single 8-bit LSB0 ASCII byte is strictly in the RFC 4648 §5 unpadded
/// Base64URL alphabet (`A-Z`, `a-z`, `0-9`, `-`, `_`).
///
/// Rejects `.`, whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`), `,`, `;`, `+`, `/`, `=`, quotes,
/// control characters, and all non-ASCII bytes (`0x80..=0xFF`).
///
/// Exact AND-gate count: **24 AND gates per byte**.
fn is_b64url_char_circuit(builder: &mut CircuitBuilder, c: &Byte) -> Wire {
    let not_c7 = builder.add_inv_gate(c[7]);
    let not_c4 = builder.add_inv_gate(c[4]);
    let not_c1 = builder.add_inv_gate(c[1]);

    // 1. Top 3-bit partitions (3 AND gates):
    let p_01x = builder.add_and_gate(not_c7, c[6]);
    let p_00x = builder.add_xor_gate(not_c7, p_01x);
    let p_001 = builder.add_and_gate(p_00x, c[5]);
    let p_011 = builder.add_and_gate(p_01x, c[5]);
    let p_010 = builder.add_xor_gate(p_01x, p_011);

    // 2. Low 5-bit predicates `lo5 in 1..=26` and `lo5 == 31` (10 AND gates):
    let a01 = builder.add_and_gate(c[0], c[1]);
    let a34 = builder.add_and_gate(c[3], c[4]);
    let c2_or_a01 = or_gate(builder, c[2], a01);
    let ge_27 = builder.add_and_gate(a34, c2_or_a01);

    let not_c0 = builder.add_inv_gate(c[0]);
    let not_c2 = builder.add_inv_gate(c[2]);
    let not_c3 = builder.add_inv_gate(c[3]);
    let z01 = builder.add_and_gate(not_c0, not_c1);
    let z23 = builder.add_and_gate(not_c2, not_c3);
    let z0123 = builder.add_and_gate(z01, z23);
    let lo5_zero = builder.add_and_gate(z0123, not_c4);
    let lo5_out_of_range = builder.add_xor_gate(lo5_zero, ge_27);
    let lo5_in_1_to_26 = builder.add_inv_gate(lo5_out_of_range);

    let a012 = builder.add_and_gate(a01, c[2]);
    let lo5_eq_31 = builder.add_and_gate(a012, a34);

    // 3. Digit `lo4 <= 9` and hyphen `lo5 == 13 (01101)` (6 AND gates):
    let c2_or_c1 = or_gate(builder, c[2], c[1]);
    let lo4_ge_10 = builder.add_and_gate(c[3], c2_or_c1);
    let lo4_le_9 = builder.add_inv_gate(lo4_ge_10);

    let h_lo = builder.add_and_gate(c[0], not_c1);
    let h_mid = builder.add_and_gate(c[2], h_lo);
    let h_hi = builder.add_and_gate(not_c4, c[3]);
    let lo5_eq_13 = builder.add_and_gate(h_hi, h_mid);

    // 4. Mutually exclusive character-class flags (5 AND gates):
    let is_alpha = builder.add_and_gate(p_01x, lo5_in_1_to_26); // 'A'..='Z' | 'a'..='z'
    let is_under = builder.add_and_gate(p_010, lo5_eq_31);      // '_' (95)
    let p_0011 = builder.add_and_gate(p_001, c[4]);             // [48..=63]
    let is_digit = builder.add_and_gate(p_0011, lo4_le_9);      // '0'..='9'
    let is_hyphen = builder.add_and_gate(p_001, lo5_eq_13);     // '-' (45)

    // 5. Mutual exclusivity -> OR is XOR (0 AND gates):
    let au = builder.add_xor_gate(is_alpha, is_under);
    let dh = builder.add_xor_gate(is_digit, is_hyphen);
    builder.add_xor_gate(au, dh)
}

/// Builds the full-span JWT structural check boolean circuit over the entire `Authorization`
/// secret span (`span_len` bytes).
///
/// - **Input:** `jwt_full: Vector<U8>` of length `span_len` bytes (`jwt[0..span_len]`).
/// - **Checks:**
///   - `jwt[dot1_rel] == b'.'` (`0x2E`)
///   - `jwt[dot2_rel] == b'.'` (`0x2E`)
///   - For every other byte `i in 0..span_len` (`i != dot1_rel && i != dot2_rel`, covering
///     segment #1 header, segment #2 payload, AND segment #3 signature):
///     `jwt[i]` is strictly a valid unpadded RFC 4648 §5 Base64URL byte (`[A-Za-z0-9_-]`),
///     forbidding extra `.`, whitespace, `,`, `;`, `=`, `+`, `/`, and all smuggling characters.
/// - **Output:** `U8` (`0xFF` iff ALL checks pass, else `0x00`).
/// - **Exact AND-gate count:** `25 * span_len - 35`.
pub fn jwt_segment2_dot_check_circuit(
    span_len: usize,
    dot1_rel: usize,
    dot2_rel: usize,
) -> Arc<Circuit> {
    assert!(
        dot1_rel > 0
            && dot1_rel.checked_add(1).is_some_and(|v| dot2_rel > v)
            && dot2_rel.checked_add(1).is_some_and(|v| v < span_len),
        "jwt_segment2_dot_check_circuit requires 0 < dot1_rel ({dot1_rel}), dot1_rel + 1 < dot2_rel ({dot2_rel}), and dot2_rel + 1 < span_len ({span_len})"
    );
    let mut builder = CircuitBuilder::new();
    let mut checks = Vec::with_capacity(span_len);

    for i in 0..span_len {
        let byte = read_input_byte(&mut builder);
        let ok = if i == dot1_rel || i == dot2_rel {
            eq_const_byte(&mut builder, &byte, b'.')
        } else {
            is_b64url_char_circuit(&mut builder, &byte)
        };
        checks.push(ok);
    }

    let all_ok = and_tree(&mut builder, checks);
    emit_valid_byte(&mut builder, all_ok);
    Arc::new(
        builder
            .build()
            .expect("valid jwt_segment2_dot_check_circuit"),
    )
}

/// Decodes a single 8-bit LSB0 ASCII character strictly per RFC 4648 §5 Base64URL:
/// - `'A'..='Z'` (`65..=90`) -> `c - 65` (`0..=25`, offset `+63 mod 64`)
/// - `'a'..='z'` (`97..=122`) -> `c - 71` (`26..=51`, offset `+57 mod 64`)
/// - `'0'..='9'` (`48..=57`) -> `c + 4` (`52..=61`, offset `+4 mod 64`)
/// - `'-'` (`45`) -> `62` (offset `+17 mod 64`)
/// - `'_'` (`95`) -> `63` (offset `+32 mod 64`)
/// - Any other byte -> `valid_bit = 0`.
///
/// Exact AND-gate count: **30 AND gates per character**.
fn decode_b64url_char_circuit(builder: &mut CircuitBuilder, c: &Byte) -> (Wire, [Wire; 6]) {
    let not_c7 = builder.add_inv_gate(c[7]);
    let not_c4 = builder.add_inv_gate(c[4]);
    let not_c1 = builder.add_inv_gate(c[1]);

    // 1. Top 3-bit partitions (3 AND gates total):
    //    p_01x = (c[7]==0 && c[6]==1)        [64..=127]
    //    p_00x = (c[7]==0 && c[6]==0)        [0..=63]  = not_c7 ^ p_01x (0 ANDs)
    //    p_001 = (c[7..5] == 001)            [32..=63]
    //    p_011 = (c[7..5] == 011)            [96..=127]
    //    p_010 = (c[7..5] == 010)            [64..=95] = p_01x ^ p_011 (0 ANDs)
    let p_01x = builder.add_and_gate(not_c7, c[6]);
    let p_00x = builder.add_xor_gate(not_c7, p_01x);
    let p_001 = builder.add_and_gate(p_00x, c[5]);
    let p_011 = builder.add_and_gate(p_01x, c[5]);
    let p_010 = builder.add_xor_gate(p_01x, p_011);

    // 2. Low 5-bit predicates `lo5 in 1..=26` and `lo5 == 31` (10 AND gates total):
    let a01 = builder.add_and_gate(c[0], c[1]);
    let a34 = builder.add_and_gate(c[3], c[4]);
    let c2_or_a01 = or_gate(builder, c[2], a01);
    let ge_27 = builder.add_and_gate(a34, c2_or_a01);

    let not_c0 = builder.add_inv_gate(c[0]);
    let not_c2 = builder.add_inv_gate(c[2]);
    let not_c3 = builder.add_inv_gate(c[3]);
    let z01 = builder.add_and_gate(not_c0, not_c1);
    let z23 = builder.add_and_gate(not_c2, not_c3);
    let z0123 = builder.add_and_gate(z01, z23);
    let lo5_zero = builder.add_and_gate(z0123, not_c4);
    // `lo5_zero` and `ge_27` are disjoint -> `!(lo5_zero ^ ge_27)` (0 ANDs).
    let lo5_out_of_range = builder.add_xor_gate(lo5_zero, ge_27);
    let lo5_in_1_to_26 = builder.add_inv_gate(lo5_out_of_range);

    let a012 = builder.add_and_gate(a01, c[2]);
    let lo5_eq_31 = builder.add_and_gate(a012, a34);

    // 3. Digit `lo4 <= 9` and hyphen `lo5 == 13 (01101)` (6 AND gates total):
    let c2_or_c1 = or_gate(builder, c[2], c[1]);
    let lo4_ge_10 = builder.add_and_gate(c[3], c2_or_c1);
    let lo4_le_9 = builder.add_inv_gate(lo4_ge_10);

    let h_lo = builder.add_and_gate(c[0], not_c1);
    let h_mid = builder.add_and_gate(c[2], h_lo);
    let h_hi = builder.add_and_gate(not_c4, c[3]);
    let lo5_eq_13 = builder.add_and_gate(h_hi, h_mid);

    // 4. Mutually exclusive character-class flags (6 AND gates total):
    let is_upper = builder.add_and_gate(p_010, lo5_in_1_to_26); // 'A'..='Z'
    let is_lower = builder.add_and_gate(p_011, lo5_in_1_to_26); // 'a'..='z'
    let is_under = builder.add_and_gate(p_010, lo5_eq_31);      // '_' (95)
    let p_0011 = builder.add_and_gate(p_001, c[4]);             // [48..=63]
    let is_digit = builder.add_and_gate(p_0011, lo4_le_9);      // '0'..='9'
    let is_hyphen = builder.add_and_gate(p_001, lo5_eq_13);     // '-' (45)

    // 5. Mutual exclusivity -> OR is XOR (0 AND gates):
    //    valid = u ^ l ^ d ^ h ^ s
    //    6-bit wrapping offsets mod 64:
    //      upper:  63 = 0b111111
    //      lower:  57 = 0b111001
    //      digit:   4 = 0b000100
    //      hyphen: 17 = 0b010001
    //      under:  32 = 0b100000
    let ul = builder.add_xor_gate(is_upper, is_lower);
    let ulh = builder.add_xor_gate(ul, is_hyphen);
    let ulhd = builder.add_xor_gate(ulh, is_digit);
    let valid_bit = builder.add_xor_gate(ulhd, is_under);

    let offset: [Wire; 6] = [
        ulh,                                       // bit 0: u ^ l ^ h
        is_upper,                                  // bit 1: u
        builder.add_xor_gate(is_upper, is_digit),  // bit 2: u ^ d
        ul,                                        // bit 3: u ^ l
        ulh,                                       // bit 4: u ^ l ^ h
        builder.add_xor_gate(ul, is_under),        // bit 5: u ^ l ^ s
    ];

    // 6. 6-bit wrapping ripple-carry adder: val6 = (c[0..6] + offset[0..6]) mod 64 (5 AND gates):
    let mut val6 = [valid_bit; 6];
    val6[0] = builder.add_xor_gate(c[0], offset[0]);
    let mut carry = builder.add_and_gate(c[0], offset[0]);
    for i in 1..5 {
        let ab = builder.add_xor_gate(c[i], offset[i]);
        val6[i] = builder.add_xor_gate(ab, carry);
        let ac = builder.add_xor_gate(c[i], carry);
        let bc = builder.add_xor_gate(offset[i], carry);
        let and = builder.add_and_gate(ac, bc);
        carry = builder.add_xor_gate(and, carry);
    }
    let ab5 = builder.add_xor_gate(c[5], offset[5]);
    val6[5] = builder.add_xor_gate(ab5, carry);

    (valid_bit, val6)
}

/// Packs 4 6-bit Base64URL values `(s0, s1, s2, s3)` (each LSB0) into 3 decoded LSB0 bytes
/// `(d0, d1, d2)` with **0 AND gates** (pure wire routing).
#[inline]
fn pack_b64_quad(s0: [Wire; 6], s1: [Wire; 6], s2: [Wire; 6], s3: [Wire; 6]) -> [Byte; 3] {
    let d0: Byte = [s1[4], s1[5], s0[0], s0[1], s0[2], s0[3], s0[4], s0[5]];
    let d1: Byte = [s2[2], s2[3], s2[4], s2[5], s1[0], s1[1], s1[2], s1[3]];
    let d2: Byte = [s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s2[0], s2[1]];
    [d0, d1, d2]
}

/// Checks that a decoded user-ID byte `u` satisfies:
/// `0x21 <= u <= 0x7E` AND `u != b'"'` (`0x22`) AND `u != b'\\'` (`0x5C`).
///
/// Exact AND-gate count: **22 AND gates per UID byte**.
fn is_valid_uid_byte_circuit(builder: &mut CircuitBuilder, u: &Byte) -> Wire {
    let lt_80 = builder.add_inv_gate(u[7]);

    // ge_20 (when u[7]==0): !( !u[5] & !u[6] ) (1 AND)
    let not_u5 = builder.add_inv_gate(u[5]);
    let not_u6 = builder.add_inv_gate(u[6]);
    let lt_20 = builder.add_and_gate(not_u5, not_u6);
    let ge_20 = builder.add_inv_gate(lt_20);

    // Exclude 0x20 (' ') and 0x22 ('"') together: under u[7]==0,
    // both have (u[6],u[5],u[4],u[3],u[2],u[0]) == (0,1,0,0,0,0) (5 ANDs).
    let not_u4 = builder.add_inv_gate(u[4]);
    let not_u3 = builder.add_inv_gate(u[3]);
    let not_u2 = builder.add_inv_gate(u[2]);
    let not_u1 = builder.add_inv_gate(u[1]);
    let not_u0 = builder.add_inv_gate(u[0]);
    let is_20_or_22 = and_tree(builder, [not_u6, u[5], not_u4, not_u3, not_u2, not_u0]);
    let ne_20_22 = builder.add_inv_gate(is_20_or_22);

    // Exclude 0x5C ('\\' = 0b0101_1100) under u[7]==0 (6 ANDs).
    let is_5c = and_tree(builder, [u[6], not_u5, u[4], u[3], u[2], not_u1, not_u0]);
    let ne_5c = builder.add_inv_gate(is_5c);

    // Exclude 0x7F (DEL = 0b0111_1111) under u[7]==0 (6 ANDs).
    let is_7f = and_tree(builder, [u[6], u[5], u[4], u[3], u[2], u[1], u[0]]);
    let ne_7f = builder.add_inv_gate(is_7f);

    // Combine 5 conditions (4 ANDs). Total = 1 + 5 + 6 + 6 + 4 = 22 ANDs.
    and_tree(builder, [lt_80, ge_20, ne_20_22, ne_5c, ne_7f])
}

/// Materializes a possibly constant-folded wire (`id < 2`) into a non-constant gate feed (`id >= 2`)
/// using `anchor` (an input wire guaranteed to have `id >= 2`) at **0 AND gates** so `CircuitBuilder::build`
/// never encounters a constant output wire.
#[inline]
fn materialize_nonconst_wire(builder: &mut CircuitBuilder, wire: Wire, anchor: Wire) -> Wire {
    if wire.id() == 0 {
        builder.add_xor_gate(anchor, anchor)
    } else if wire.id() == 1 {
        let z = builder.add_xor_gate(anchor, anchor);
        builder.add_inv_gate(z)
    } else {
        wire
    }
}

/// Decodes 2 bits `(b0=LSB, b1=MSB)` into all 4 one-hot minterms using **1 AND gate total**.
#[inline]
fn decode_2bits(builder: &mut CircuitBuilder, b0: Wire, b1: Wire) -> [Wire; 4] {
    let nb0 = builder.add_inv_gate(b0);
    let nb1 = builder.add_inv_gate(b1);
    let m00 = builder.add_and_gate(nb0, nb1); // b1=0, b0=0
    let m01 = builder.add_xor_gate(nb1, m00); // b1=0, b0=1
    let m10 = builder.add_xor_gate(nb0, m00); // b1=1, b0=0
    let m11 = builder.add_xor_gate(b1, m10); // b1=1, b0=1
    [m00, m01, m10, m11]
}

/// Shared nibble-decoded ASCII byte matcher reducing each constant byte equality test after
/// one-time nibble setup to **1 single AND gate** (and caching repeated lookups per byte).
struct ByteNibbleMatcher {
    lo_lo2: [Wire; 4],
    lo_hi2: [Wire; 4],
    lo4: [Option<Wire>; 16],
    hi_lo2: [Wire; 4],
    hi_hi2: [Wire; 4],
    hi4: [Option<Wire>; 16],
    ascii_eq: [Option<Wire>; 128],
    json_ws: Option<Wire>,
}

impl ByteNibbleMatcher {
    fn new(builder: &mut CircuitBuilder, byte: &Byte) -> Self {
        Self {
            lo_lo2: decode_2bits(builder, byte[0], byte[1]),
            lo_hi2: decode_2bits(builder, byte[2], byte[3]),
            lo4: [None; 16],
            hi_lo2: decode_2bits(builder, byte[4], byte[5]),
            hi_hi2: decode_2bits(builder, byte[6], byte[7]),
            hi4: [None; 16],
            ascii_eq: [None; 128],
            json_ws: None,
        }
    }

    #[inline]
    fn get_lo4(&mut self, builder: &mut CircuitBuilder, nib: usize) -> Wire {
        if let Some(w) = self.lo4[nib] {
            return w;
        }
        let w = builder.add_and_gate(self.lo_hi2[nib >> 2], self.lo_lo2[nib & 3]);
        self.lo4[nib] = Some(w);
        w
    }

    #[inline]
    fn get_hi4(&mut self, builder: &mut CircuitBuilder, nib: usize) -> Wire {
        if let Some(w) = self.hi4[nib] {
            return w;
        }
        let w = builder.add_and_gate(self.hi_hi2[nib >> 2], self.hi_lo2[nib & 3]);
        self.hi4[nib] = Some(w);
        w
    }

    #[inline]
    fn eq_ascii(&mut self, builder: &mut CircuitBuilder, ch: u8) -> Wire {
        debug_assert!(ch < 128, "ByteNibbleMatcher::eq_ascii expects 7-bit ASCII");
        let idx = ch as usize;
        if let Some(w) = self.ascii_eq[idx] {
            return w;
        }
        let hi = self.get_hi4(builder, idx >> 4);
        let lo = self.get_lo4(builder, idx & 0x0f);
        let w = builder.add_and_gate(hi, lo);
        self.ascii_eq[idx] = Some(w);
        w
    }

    /// RFC 8259 JSON whitespace predicate (`' '`, `'\t'`, `'\n'`, `'\r'`).
    #[inline]
    fn is_json_ws(&mut self, builder: &mut CircuitBuilder) -> Wire {
        if let Some(w) = self.json_ws {
            return w;
        }
        let lo9 = self.get_lo4(builder, 0x9);
        let loa = self.get_lo4(builder, 0xa);
        let lod = self.get_lo4(builder, 0xd);
        let lo_9a = builder.add_xor_gate(lo9, loa);
        let lo_ctrl_ws = builder.add_xor_gate(lo_9a, lod);
        let hi0 = self.get_hi4(builder, 0x0);
        let is_ctrl_ws = builder.add_and_gate(hi0, lo_ctrl_ws);
        let is_space = self.eq_ascii(builder, b' ');
        let w = builder.add_xor_gate(is_ctrl_ws, is_space);
        self.json_ws = Some(w);
        w
    }
}

fn eq_ascii_slice<const N: usize>(
    builder: &mut CircuitBuilder,
    matchers: &mut [ByteNibbleMatcher],
    bytes: &[u8; N],
) -> Wire {
    debug_assert_eq!(matchers.len(), N);
    let wires: [Wire; N] = std::array::from_fn(|i| matchers[i].eq_ascii(builder, bytes[i]));
    and_tree(builder, wires)
}

/// 5-bit checked up/down nesting depth counter (`0..=31`).
///
/// Precondition: `inc` and `dec` are mutually exclusive.
/// Returns `(next_d, overflow_or_underflow_err)` in **5 AND gates total**.
fn step_depth_5bit(
    builder: &mut CircuitBuilder,
    d: [Wire; 5],
    inc: Wire,
    dec: Wire,
) -> ([Wire; 5], Wire) {
    let step = builder.add_xor_gate(inc, dec);
    let mut next = [d[0]; 5];
    let mut carry = step;
    for i in 0..5 {
        next[i] = builder.add_xor_gate(d[i], carry);
        let eff = builder.add_xor_gate(d[i], dec);
        carry = builder.add_and_gate(carry, eff);
    }
    (next, carry)
}

/// Simultaneously computes `(d == 0, d == 1, d == 2)` for a 5-bit depth counter in **7 AND gates**.
fn depth_5bit_eq_0_1_2(builder: &mut CircuitBuilder, d: [Wire; 5]) -> (Wire, Wire, Wire) {
    let nd0 = builder.add_inv_gate(d[0]);
    let nd1 = builder.add_inv_gate(d[1]);
    let nd2 = builder.add_inv_gate(d[2]);
    let nd3 = builder.add_inv_gate(d[3]);
    let nd4 = builder.add_inv_gate(d[4]);
    let n23 = builder.add_and_gate(nd2, nd3);
    let hi_zero = builder.add_and_gate(n23, nd4);
    let hi_n1 = builder.add_and_gate(hi_zero, nd1);
    let eq0 = builder.add_and_gate(hi_n1, nd0);
    let eq1 = builder.add_and_gate(hi_n1, d[0]);
    let hi_y1 = builder.add_and_gate(hi_zero, d[1]);
    let eq2 = builder.add_and_gate(hi_y1, nd0);
    (eq0, eq1, eq2)
}

/// Computes `d == 0` for a 5-bit depth counter in **4 AND gates**.
fn depth_5bit_eq_0(builder: &mut CircuitBuilder, d: [Wire; 5]) -> Wire {
    let inv = [
        builder.add_inv_gate(d[0]),
        builder.add_inv_gate(d[1]),
        builder.add_inv_gate(d[2]),
        builder.add_inv_gate(d[3]),
        builder.add_inv_gate(d[4]),
    ];
    and_tree(builder, inv)
}

/// Builds the full-payload Base64URL-decode + canonical JSON path-pinning + anti-Sybil claim
/// extraction boolean circuit.
///
/// - **Input:** `payload_b64: Vector<U8>` of length `payload_b64_len` (`15..=4096`, `% 4 != 1`).
/// - **Steps:**
///   - A. Strictly decodes EVERY Base64URL character via RFC 4648 §5 (`30` ANDs/char), including
///     canonical 2- and 3-char unpadded final tails with RFC 4648 §3.5 unused-zero-bit checks.
///   - B. Packs full 4-char quads and any 2/3-char final tail into `dec[0..dec_len]` (`0` ANDs).
///   - C. Runs a single-pass deterministic JSON structural FSM over ALL `dec[0..dec_len]` bytes:
///     - Verifies `dec[0] == b'{'` and `dec[dec_len - 1] == b'}'`, root never closes early,
///       balanced braces & brackets (`<= 31`), closed strings, no trailing/consecutive commas
///       (`,}` / `,]` / `,,`) outside strings, and no `\` in tracked keys.
///     - For [`JwtClaimKey::ChatgptUserId`]: pins extraction strictly to
///       `root["https://api.openai.com/auth"]["chatgpt_user_id"]` and rejects duplicate
///       `"https://api.openai.com/auth"` objects or duplicate `"chatgpt_user_id"` members.
///     - For [`JwtClaimKey::Sub`]: pins extraction strictly to top-level `root["sub"]` and
///       rejects duplicate `"sub"` members.
///   - D. Verifies at `claim_dec_delim_pos`:
///     - `dec[claim_dec_delim_pos]` is `b'{'` or `b','`
///     - canonical path-pinned key matched at `claim_dec_delim_pos + 1`, followed immediately by `:"`
///     - every byte of `uid = dec[val_start .. val_start + val_len]` satisfies
///       `0x21 <= b <= 0x7E`, `b != b'"'`, `b != b'\\'`
///     - `dec[val_start + val_len] == b'"'`
///     - `dec[val_start + val_len + 1]` is `b','` or `b'}'`
/// - **Output:** `U8` (`valid_byte`: `0xFF` iff all checks pass, else `0x00`) followed by
///   `val_len` `U8` bytes (`uid[0..val_len]`), all routed through `add_id_gate`.
///
/// # Valid-JSON Prerequisite (`[R7-N-L1]`)
///
/// `valid_byte == 0xFF` establishes RFC 4648 §5/§3.5 canonical Base64URL decoding, root `{...}`
/// framing, balanced braces/brackets (`<= 31`), closed strings, no trailing/consecutive commas,
/// exact canonical claim-path uniqueness, and strict UID byte hygiene. It does **not** verify
/// full RFC 8259 member/value grammar for arbitrary non-target JSON values; RFC 8259 well-formedness
/// of the JWT payload is a prerequisite enforced by upstream provider authentication (the provider
/// validates its signed JWT before returning a 2xx response, and nullifiers are only emitted after
/// authenticated upstream success).
pub fn jwt_b64url_claim_extract_circuit(
    payload_b64_len: usize,
    claim_dec_delim_pos: usize,
    claim_key: JwtClaimKey,
    val_len: usize,
) -> Arc<Circuit> {
    assert!(
        payload_b64_len >= MIN_SLICE_B64_LEN
            && payload_b64_len <= MAX_JWT_PAYLOAD_B64_LEN
            && payload_b64_len % 4 != 1,
        "payload_b64_len ({payload_b64_len}) must be a valid unpadded Base64URL length in {MIN_SLICE_B64_LEN}..={MAX_JWT_PAYLOAD_B64_LEN}"
    );
    assert!(
        (1..=MAX_UID_VAL_LEN).contains(&val_len),
        "val_len ({val_len}) must be in 1..={MAX_UID_VAL_LEN}"
    );

    let key = claim_key.key_bytes();
    let p = claim_dec_delim_pos;
    let spec_key_start = p + 1;
    let val_start = spec_key_start + key.len();
    let dec_len = b64url_decoded_len(payload_b64_len)
        .expect("payload_b64_len % 4 != 1 guarantees valid decoded length");
    assert!(
        dec_len >= val_start + val_len + 2,
        "decoded payload length ({dec_len}) < required claim end ({})",
        val_start + val_len + 2
    );

    let mut builder = CircuitBuilder::new();
    let mut checks = Vec::with_capacity(payload_b64_len + dec_len * 5 + val_len + 16);
    let mut dec: Vec<Byte> = Vec::with_capacity(dec_len);
    let mut anchor_wire: Option<Wire> = None;

    // Step A & B: Decode all Base64URL quads + optional canonical 2/3-char unpadded tail.
    let full_quads = payload_b64_len / 4;
    let rem = payload_b64_len % 4;
    for _ in 0..full_quads {
        let mut s = [[builder.get_const_zero(); 6]; 4];
        for slot in &mut s {
            let ch = read_input_byte(&mut builder);
            if anchor_wire.is_none() {
                anchor_wire = Some(ch[0]);
            }
            let (valid, val6) = decode_b64url_char_circuit(&mut builder, &ch);
            checks.push(valid);
            *slot = val6;
        }
        let [d0, d1, d2] = pack_b64_quad(s[0], s[1], s[2], s[3]);
        dec.push(d0);
        dec.push(d1);
        dec.push(d2);
    }

    match rem {
        0 => {}
        2 => {
            let c0 = read_input_byte(&mut builder);
            let c1 = read_input_byte(&mut builder);
            let (v0, s0) = decode_b64url_char_circuit(&mut builder, &c0);
            let (v1, s1) = decode_b64url_char_circuit(&mut builder, &c1);
            checks.push(v0);
            checks.push(v1);
            // RFC 4648 §3.5: unused 4 trailing bits s1[0..4] MUST be strictly zero.
            let tail_inv = [
                builder.add_inv_gate(s1[0]),
                builder.add_inv_gate(s1[1]),
                builder.add_inv_gate(s1[2]),
                builder.add_inv_gate(s1[3]),
            ];
            let tail_zero = and_tree(&mut builder, tail_inv);
            checks.push(tail_zero);
            let d0: Byte = [s1[4], s1[5], s0[0], s0[1], s0[2], s0[3], s0[4], s0[5]];
            dec.push(d0);
        }
        3 => {
            let c0 = read_input_byte(&mut builder);
            let c1 = read_input_byte(&mut builder);
            let c2 = read_input_byte(&mut builder);
            let (v0, s0) = decode_b64url_char_circuit(&mut builder, &c0);
            let (v1, s1) = decode_b64url_char_circuit(&mut builder, &c1);
            let (v2, s2) = decode_b64url_char_circuit(&mut builder, &c2);
            checks.push(v0);
            checks.push(v1);
            checks.push(v2);
            // RFC 4648 §3.5: unused 2 trailing bits s2[0..2] MUST be strictly zero.
            let n0 = builder.add_inv_gate(s2[0]);
            let n1 = builder.add_inv_gate(s2[1]);
            checks.push(builder.add_and_gate(n0, n1));
            let d0: Byte = [s1[4], s1[5], s0[0], s0[1], s0[2], s0[3], s0[4], s0[5]];
            let d1: Byte = [s2[2], s2[3], s2[4], s2[5], s1[0], s1[1], s1[2], s1[3]];
            dec.push(d0);
            dec.push(d1);
        }
        _ => unreachable!(),
    }
    debug_assert_eq!(dec.len(), dec_len);
    let anchor = anchor_wire.expect("payload_b64_len >= 15 always reads at least one input byte");

    // Step C: Build per-byte shared nibble matchers & run single-pass JSON structural FSM.
    let mut matchers: Vec<ByteNibbleMatcher> = dec
        .iter()
        .map(|b| ByteNibbleMatcher::new(&mut builder, b))
        .collect();

    // Enforce root JSON object framing: dec[0] == '{' and dec[dec_len - 1] == '}'.
    checks.push(matchers[0].eq_ascii(&mut builder, b'{'));
    checks.push(matchers[dec_len - 1].eq_ascii(&mut builder, b'}'));

    let const_zero = builder.get_const_zero();
    let mut in_string = const_zero;
    let mut escaped = const_zero;
    let mut brace_depth = [const_zero; 5];
    let mut bracket_depth = [const_zero; 5];
    let mut expect_key_d1 = const_zero;
    let mut expect_key_d2 = const_zero;
    let mut after_comma = const_zero;
    let mut auth_wait_colon = const_zero;
    let mut auth_wait_lbrace = const_zero;
    let mut in_openai_auth_obj = const_zero;
    let mut openai_auth_key_seen = const_zero;
    let mut claim_key_seen = const_zero;
    let mut auth_key_closes_at: Vec<Option<Wire>> = vec![None; dec_len];
    let mut claim_target_matched_at_spec: Option<Wire> = None;

    for i in 0..dec_len {
        let is_quote = matchers[i].eq_ascii(&mut builder, b'"');
        let is_backslash = matchers[i].eq_ascii(&mut builder, b'\\');
        let is_lbrace = matchers[i].eq_ascii(&mut builder, b'{');
        let is_rbrace = matchers[i].eq_ascii(&mut builder, b'}');
        let is_lbrack = matchers[i].eq_ascii(&mut builder, b'[');
        let is_rbrack = matchers[i].eq_ascii(&mut builder, b']');
        let is_comma = matchers[i].eq_ascii(&mut builder, b',');
        let is_ws = matchers[i].is_json_ws(&mut builder);

        let outside = builder.add_inv_gate(in_string);
        let not_escaped = builder.add_inv_gate(escaped);
        let (brace_eq_0, brace_eq_1, brace_eq_2) = depth_5bit_eq_0_1_2(&mut builder, brace_depth);
        let brk_eq_0 = depth_5bit_eq_0(&mut builder, bracket_depth);
        let d1_at_0 = builder.add_and_gate(brace_eq_1, brk_eq_0);
        let d1_outside = builder.add_and_gate(outside, d1_at_0);
        let in_str_not_esc = builder.add_and_gate(in_string, not_escaped);
        let closing_quote = builder.add_and_gate(in_str_not_esc, is_quote);

        // [R7-N-L1] Reject trailing commas (`,}` / `,]`) and consecutive commas (`,,`) outside
        // strings at all depths (disjoint byte predicates -> XOR = OR at 0 ANDs).
        let out_comma = builder.add_and_gate(outside, is_comma);
        let close_or_comma_1 = builder.add_xor_gate(is_rbrace, is_rbrack);
        let close_or_comma = builder.add_xor_gate(close_or_comma_1, is_comma);
        let after_comma_out = builder.add_and_gate(after_comma, outside);
        let bad_trailing_comma = builder.add_and_gate(after_comma_out, close_or_comma);
        checks.push(builder.add_inv_gate(bad_trailing_comma));
        let keep_after_comma = builder.add_and_gate(after_comma_out, is_ws);
        // `out_comma` (`b == ','`) and `keep_after_comma` (`is_ws`) are disjoint -> XOR = OR.
        let next_after_comma = builder.add_xor_gate(out_comma, keep_after_comma);

        // Reject backslash escapes inside depth-1 object keys (blocks `\uXXXX` / `\/` aliasing).
        let in_d1_key = builder.add_and_gate(in_string, expect_key_d1);
        let bad_d1_esc = builder.add_and_gate(in_d1_key, is_backslash);
        checks.push(builder.add_inv_gate(bad_d1_esc));

        let d1_expect = builder.add_and_gate(d1_outside, expect_key_d1);
        let d1_key_open = builder.add_and_gate(d1_expect, is_quote);

        match claim_key {
            JwtClaimKey::Sub => {
                if i + 1 + SUB_KEY_INNER.len() <= dec_len {
                    let sub_bytes_ok = eq_ascii_slice(
                        &mut builder,
                        &mut matchers[i + 1..i + 1 + SUB_KEY_INNER.len()],
                        SUB_KEY_INNER,
                    );
                    let hit = builder.add_and_gate(d1_key_open, sub_bytes_ok);
                    let dup = builder.add_and_gate(claim_key_seen, hit);
                    checks.push(builder.add_inv_gate(dup));
                    claim_key_seen = or_gate(&mut builder, claim_key_seen, hit);
                    if i == spec_key_start {
                        claim_target_matched_at_spec = Some(hit);
                    }
                }
            }
            JwtClaimKey::ChatgptUserId => {
                if i + 1 + OPENAI_AUTH_KEY_INNER.len() <= dec_len {
                    let auth_bytes_ok = eq_ascii_slice(
                        &mut builder,
                        &mut matchers[i + 1..i + 1 + OPENAI_AUTH_KEY_INNER.len()],
                        OPENAI_AUTH_KEY_INNER,
                    );
                    let auth_hit = builder.add_and_gate(d1_key_open, auth_bytes_ok);
                    let dup_auth = builder.add_and_gate(openai_auth_key_seen, auth_hit);
                    checks.push(builder.add_inv_gate(dup_auth));
                    openai_auth_key_seen = or_gate(&mut builder, openai_auth_key_seen, auth_hit);
                    auth_key_closes_at[i + OPENAI_AUTH_KEY_INNER.len()] = Some(auth_hit);
                }

                let d2_at_0 = builder.add_and_gate(brace_eq_2, brk_eq_0);
                let d2_in_auth = builder.add_and_gate(d2_at_0, in_openai_auth_obj);
                let d2_outside = builder.add_and_gate(outside, d2_in_auth);

                // Reject backslash escapes inside direct keys of `"https://api.openai.com/auth"`.
                let in_d2_key = builder.add_and_gate(in_string, expect_key_d2);
                let bad_d2_esc = builder.add_and_gate(in_d2_key, is_backslash);
                checks.push(builder.add_inv_gate(bad_d2_esc));

                let d2_expect = builder.add_and_gate(d2_outside, expect_key_d2);
                let d2_key_open = builder.add_and_gate(d2_expect, is_quote);
                if i + 1 + CHATGPT_USER_ID_KEY_INNER.len() <= dec_len {
                    let uid_key_bytes_ok = eq_ascii_slice(
                        &mut builder,
                        &mut matchers[i + 1..i + 1 + CHATGPT_USER_ID_KEY_INNER.len()],
                        CHATGPT_USER_ID_KEY_INNER,
                    );
                    let hit = builder.add_and_gate(d2_key_open, uid_key_bytes_ok);
                    let dup = builder.add_and_gate(claim_key_seen, hit);
                    checks.push(builder.add_inv_gate(dup));
                    claim_key_seen = or_gate(&mut builder, claim_key_seen, hit);
                    if i == spec_key_start {
                        claim_target_matched_at_spec = Some(hit);
                    }
                }

                // Update `"https://api.openai.com/auth": { ... }` tracking state.
                let is_colon = matchers[i].eq_ascii(&mut builder, b':');
                let auth_closes_now = auth_key_closes_at[i].unwrap_or(const_zero);
                let auth_colon_keep = builder.add_and_gate(auth_wait_colon, is_ws);
                let next_auth_wait_colon = builder.add_xor_gate(auth_closes_now, auth_colon_keep);

                let auth_got_colon = builder.add_and_gate(auth_wait_colon, is_colon);
                let auth_lbrace_keep = builder.add_and_gate(auth_wait_lbrace, is_ws);
                let next_auth_wait_lbrace = builder.add_xor_gate(auth_got_colon, auth_lbrace_keep);

                let auth_enter = builder.add_and_gate(auth_wait_lbrace, is_lbrace);
                let auth_exit = builder.add_and_gate(d2_outside, is_rbrace);
                let not_auth_exit = builder.add_inv_gate(auth_exit);
                let auth_stay = builder.add_and_gate(in_openai_auth_obj, not_auth_exit);
                let next_in_openai_auth_obj = builder.add_xor_gate(auth_enter, auth_stay);

                let d2_comma = builder.add_and_gate(d2_outside, is_comma);
                let d2_set = builder.add_xor_gate(auth_enter, d2_comma);
                let d2_key_close = builder.add_and_gate(closing_quote, d2_in_auth);
                // `d2_key_close` (`in_string == 1`) and `auth_exit` (`outside == 1`) are disjoint.
                let d2_clear = builder.add_xor_gate(d2_key_close, auth_exit);
                let not_d2_clear = builder.add_inv_gate(d2_clear);
                let d2_keep = builder.add_and_gate(expect_key_d2, not_d2_clear);
                let next_expect_key_d2 = or_gate(&mut builder, d2_set, d2_keep);

                auth_wait_colon = next_auth_wait_colon;
                auth_wait_lbrace = next_auth_wait_lbrace;
                in_openai_auth_obj = next_in_openai_auth_obj;
                expect_key_d2 = next_expect_key_d2;
            }
        }

        // Core string/escape and brace/bracket nesting transitions.
        let unescaped_quote = builder.add_and_gate(is_quote, not_escaped);
        let next_in_string = builder.add_xor_gate(in_string, unescaped_quote);
        let next_escaped = builder.add_and_gate(in_str_not_esc, is_backslash);

        let inc_brace = builder.add_and_gate(outside, is_lbrace);
        let dec_brace = builder.add_and_gate(outside, is_rbrace);
        let (next_brace_depth, brace_err) =
            step_depth_5bit(&mut builder, brace_depth, inc_brace, dec_brace);
        checks.push(builder.add_inv_gate(brace_err));

        let inc_brk = builder.add_and_gate(outside, is_lbrack);
        let dec_brk = builder.add_and_gate(outside, is_rbrack);
        let (next_bracket_depth, brk_err) =
            step_depth_5bit(&mut builder, bracket_depth, inc_brk, dec_brk);
        checks.push(builder.add_inv_gate(brk_err));

        // Root object must remain open for all bytes < dec_len - 1 and close cleanly at dec_len - 1.
        let next_brace_eq_0 = depth_5bit_eq_0(&mut builder, next_brace_depth);
        if i + 1 < dec_len {
            checks.push(builder.add_inv_gate(next_brace_eq_0));
        } else {
            let next_brk_eq_0 = depth_5bit_eq_0(&mut builder, next_bracket_depth);
            checks.push(next_brace_eq_0);
            checks.push(next_brk_eq_0);
            checks.push(builder.add_inv_gate(next_in_string));
            checks.push(builder.add_inv_gate(next_escaped));
        }

        let out_b0 = builder.add_and_gate(outside, brace_eq_0);
        let brk0_lb = builder.add_and_gate(brk_eq_0, is_lbrace);
        let root_open = builder.add_and_gate(out_b0, brk0_lb);
        let d1_comma = builder.add_and_gate(d1_outside, is_comma);
        let d1_set = builder.add_xor_gate(root_open, d1_comma);
        let d1_clear = builder.add_and_gate(closing_quote, d1_at_0);
        let not_d1_clear = builder.add_inv_gate(d1_clear);
        let d1_keep = builder.add_and_gate(expect_key_d1, not_d1_clear);
        let next_expect_key_d1 = or_gate(&mut builder, d1_set, d1_keep);

        in_string = next_in_string;
        escaped = next_escaped;
        brace_depth = next_brace_depth;
        bracket_depth = next_bracket_depth;
        expect_key_d1 = next_expect_key_d1;
        after_comma = next_after_comma;
    }

    // Step D.1: Preceding JSON delimiter dec[p] is '{' or ',' (disjoint -> XOR).
    let eq_lbrace = matchers[p].eq_ascii(&mut builder, b'{');
    let eq_comma_pre = matchers[p].eq_ascii(&mut builder, b',');
    checks.push(builder.add_xor_gate(eq_lbrace, eq_comma_pre));

    // Step D.2: Claim key MUST have matched at exact canonical JSON path at `spec_key_start`
    // (uniqueness across the entire payload is already enforced above by `dup` / `dup_auth`).
    let target_hit = claim_target_matched_at_spec.unwrap_or(const_zero);
    checks.push(target_hit);

    // Step D.3: Exact `:"` immediately after the closing quote of the claim key.
    checks.push(matchers[val_start - 2].eq_ascii(&mut builder, b':'));
    checks.push(matchers[val_start - 1].eq_ascii(&mut builder, b'"'));

    // Step D.4: Every UID byte is strict printable non-quote non-backslash ASCII.
    for k in 0..val_len {
        checks.push(is_valid_uid_byte_circuit(&mut builder, &dec[val_start + k]));
    }

    // Step D.5: Closing quote '"' at dec[val_start + val_len].
    checks.push(matchers[val_start + val_len].eq_ascii(&mut builder, b'"'));

    // Step D.6: Trailing JSON delimiter dec[val_start + val_len + 1] is ',' or '}'.
    let eq_comma_post = matchers[val_start + val_len + 1].eq_ascii(&mut builder, b',');
    let eq_rbrace = matchers[val_start + val_len + 1].eq_ascii(&mut builder, b'}');
    checks.push(builder.add_xor_gate(eq_comma_post, eq_rbrace));

    // Emit valid_byte (U8) followed by uid[0..val_len] (val_len U8 bytes).
    let all_ok_raw = and_tree(&mut builder, checks);
    let all_ok = materialize_nonconst_wire(&mut builder, all_ok_raw, anchor);
    emit_valid_byte(&mut builder, all_ok);
    for k in 0..val_len {
        let uid_byte: Byte = from_fn(|bit| {
            materialize_nonconst_wire(&mut builder, dec[val_start + k][bit], anchor)
        });
        emit_output_byte(&mut builder, &uid_byte);
    }

    Arc::new(
        builder
            .build()
            .expect("valid jwt_b64url_claim_extract_circuit"),
    )
}

// ============================================================================
// 4. QS-2 VM Circuit Wiring Helper
// ============================================================================

/// Decode handles queued on a QS-2 `Vm<Binary>` (`ZkProver` or `ZkVerifier`) by
/// [`queue_qs2_jwt_nullifier`].
#[derive(Debug)]
pub struct Qs2JwtNullifierHandles {
    /// Decoded `0xFF` iff `jwt_segment2_dot_check_circuit` passed.
    pub dot_ok: DecodeFutureTyped<BitVec, u8>,
    /// Decoded `0xFF` iff `jwt_b64url_claim_extract_circuit` passed.
    pub claim_ok: DecodeFutureTyped<BitVec, u8>,
    /// Decoded 32-byte `SHA-256(nullifier_salt || (val_len as u16).to_be_bytes() || uid)`.
    pub qs2_hash: DecodeFutureTyped<BitVec, [u8; 32]>,
}

impl Qs2JwtNullifierHandles {
    /// Resolves the decoded QS-2 JWT nullifier outputs after `vm.execute_all(ctx)` completes.
    ///
    /// Fails closed if `dot_ok != 0xFF` or `claim_ok != 0xFF` or if any handle was not decoded.
    pub fn resolve(mut self) -> Result<[u8; 32]> {
        let dot = self
            .dot_ok
            .try_recv()?
            .ok_or_else(|| anyhow!("QS-2 JWT nullifier: dot_ok was not decoded"))?;
        if dot != 0xff {
            bail!(
                "QS-2 JWT nullifier rejected: full-span JWT dot-delimiter/Base64URL check failed (got 0x{dot:02x})"
            );
        }

        let claim = self
            .claim_ok
            .try_recv()?
            .ok_or_else(|| anyhow!("QS-2 JWT nullifier: claim_ok was not decoded"))?;
        if claim != 0xff {
            bail!(
                "QS-2 JWT nullifier rejected: Base64URL/JSON claim extraction check failed (got 0x{claim:02x})"
            );
        }

        let hash = self
            .qs2_hash
            .try_recv()?
            .ok_or_else(|| anyhow!("QS-2 JWT nullifier: qs2_hash was not decoded"))?;
        Ok(hash)
    }
}

/// Queues the complete in-ZK JWT user-ID nullifier circuit onto an existing QS-2 `Vm<Binary>`,
/// binding directly to the **exact same committed `secret_ref` wires** used for `MascotAuthOleGhash`.
///
/// The extracted user ID bytes remain strictly private inside the VM; only `dot_ok`, `claim_ok`,
/// and the salted digest `SHA-256(nullifier_salt || (val_len as u16).to_be_bytes() || uid)`
/// are decoded.
pub fn queue_qs2_jwt_nullifier(
    vm: &mut dyn Vm<Binary>,
    layout: &Record0Layout,
    secret_ref: Vector<U8>,
    spec: &JwtNullifierSpec,
    nullifier_salt: [u8; 32],
) -> Result<Qs2JwtNullifierHandles> {
    validate_jwt_nullifier_spec(layout, spec)?;

    let expected_secret = layout.total_secret_bytes();
    if secret_ref.len() != expected_secret {
        bail!(
            "queue_qs2_jwt_nullifier: secret_ref len {} != layout.total_secret_bytes() ({expected_secret})",
            secret_ref.len()
        );
    }

    let auth_span = &layout.secret_spans[spec.auth_span_index];
    let span_len = auth_span.end - auth_span.start;
    let auth_off: usize = layout.secret_spans[..spec.auth_span_index]
        .iter()
        .map(|s| s.end - s.start)
        .sum();

    let jwt_full: Vector<U8> = secret_ref
        .get(auth_off..auth_off + span_len)
        .ok_or_else(|| anyhow!("queue_qs2_jwt_nullifier: jwt_full slice out of bounds"))?;

    let payload_b64_start = auth_off + spec.dot1_rel + 1;
    let payload_b64_end = auth_off + spec.dot2_rel;
    let payload_b64_len = payload_b64_end - payload_b64_start;
    let payload_b64: Vector<U8> = secret_ref
        .get(payload_b64_start..payload_b64_end)
        .ok_or_else(|| anyhow!("queue_qs2_jwt_nullifier: payload_b64 slice out of bounds"))?;
    let claim_dec_delim_pos = (spec.claim_b64_rel / 4) * 3 + (spec.prefix_skip as usize);

    // 1. Full-span JWT structural proof on jwt[0..span_len]:
    //    strictly `<b64url>.<b64url>.<b64url>` with `.` ONLY at `dot1_rel` and `dot2_rel`.
    let dot_circ = jwt_segment2_dot_check_circuit(span_len, spec.dot1_rel, spec.dot2_rel);
    let dot_ok_ref: U8 = vm.call(Call::builder(dot_circ).arg(jwt_full).build()?)?;
    let dot_ok = vm.decode(dot_ok_ref)?;

    // 2. Full-payload Base64URL decode (incl. 2/3-char unpadded tail) + canonical JSON path-pinning
    //    & duplicate-key rejection FSM + private UID extraction.
    let extract_circ = jwt_b64url_claim_extract_circuit(
        payload_b64_len,
        claim_dec_delim_pos,
        spec.claim_key,
        spec.val_len,
    );
    let extract_out: Vector<U8> =
        vm.call(Call::builder(extract_circ).arg(payload_b64).build()?)?;
    let (claim_ok_slice, uid_slice) = extract_out.to_raw().split_at(8);
    let claim_ok_ref = <U8 as FromRaw<Binary>>::from_raw(claim_ok_slice);
    let uid_ref = <Vector<U8> as FromRaw<Binary>>::from_raw(uid_slice);
    let claim_ok = vm.decode(claim_ok_ref)?;

    // 3. Salted SHA-256(nullifier_salt || (val_len as u16).to_be_bytes() || uid) inside QS-2.
    let mut salt_and_len = Vec::with_capacity(34);
    salt_and_len.extend_from_slice(&nullifier_salt);
    salt_and_len.extend_from_slice(&(spec.val_len as u16).to_be_bytes());
    let salt_len_ref: Vector<U8> = vm.alloc_vec(salt_and_len.len())?;
    vm.mark_public(salt_len_ref)?;
    vm.assign(salt_len_ref, salt_and_len)?;
    vm.commit(salt_len_ref)?;

    let mut sha = MpcSha256::new_with_init(vm)?;
    sha.update(&salt_len_ref);
    sha.update(&uid_ref);
    let hash_ref: Array<U8, 32> = sha.finalize(vm)?;
    let qs2_hash = vm.decode(hash_ref)?;

    Ok(Qs2JwtNullifierHandles {
        dot_ok,
        claim_ok,
        qs2_hash,
    })
}

// ============================================================================
// 5. Verifier Keyed Nullifier Helpers & TaskNullifierRegistry
// ============================================================================

fn is_canonical_sha384_hex(value: &str) -> bool {
    value.len() == 96 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_canonical_sha384_hex(value: &str, field: &str) -> Result<()> {
    if !is_canonical_sha384_hex(value) {
        bail!(
            "TaskNullifierRegistry: {field} must be a canonical 96-character lowercase hex SHA-384 digest"
        );
    }
    Ok(())
}

#[cfg(unix)]
fn normalize_legacy_sha384_hex(value: &str, field: &str, path: &Path) -> Result<(String, bool)> {
    if value.len() != 96 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!(
            "TaskNullifierRegistry at {} contains non-SHA-384 hex {field} entry {:?}",
            path.display(),
            value
        );
    }
    if value.bytes().all(|b| !b.is_ascii_uppercase()) {
        Ok((value.to_owned(), false))
    } else {
        Ok((value.to_ascii_lowercase(), true))
    }
}

/// Derives a 32-byte per-epoch verifier nullifier key via `HMAC-SHA384` truncated to 32 bytes.
pub fn derive_nullifier_epoch_key(verifier_secret_seed: &[u8], epoch: &str) -> [u8; 32] {
    let mut mac =
        HmacSha384::new_from_slice(verifier_secret_seed).expect("HMAC-SHA384 accepts any key");
    mac.update(EPOCH_KEY_DOMAIN);
    mac.update(epoch.as_bytes());
    let full = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&full[..32]);
    out
}

pub const NULLIFIER_DOMAIN_ID_HMAC_TAG: &[u8] = b"noldor/nullifier-domain-id/v1\0";

/// Public identifier for verifiers sharing the same epoch key.
pub fn compute_nullifier_domain_id_sha384_hex(k_epoch: &[u8; 32], epoch: &str) -> String {
    let mut mac = HmacSha384::new_from_slice(k_epoch).expect("valid HMAC key");
    mac.update(NULLIFIER_DOMAIN_ID_HMAC_TAG);
    mac.update(&(epoch.len() as u64).to_be_bytes());
    mac.update(epoch.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreBinding {
    LegacySigningKey {
        signing_key_fingerprint_sha384: String,
        epoch: String,
    },
    ClusterDomain {
        domain_id_sha384: String,
        epoch: String,
    },
}

impl StoreBinding {
    pub fn file_binding(&self) -> (String, &str) {
        match self {
            Self::LegacySigningKey {
                signing_key_fingerprint_sha384,
                epoch,
            } => (signing_key_fingerprint_sha384.clone(), epoch),
            Self::ClusterDomain {
                domain_id_sha384,
                epoch,
            } => (format!("domain:{domain_id_sha384}"), epoch),
        }
    }
}

/// Derives the 32-byte per-task QS-2 nullifier salt:
/// `BLAKE3("noldor/nullifier-salt/v1" || k_epoch || host.to_ascii_lowercase() || "\0" || task_id)`.
pub fn derive_nullifier_salt(k_epoch: &[u8; 32], host: &str, task_id: &str) -> [u8; 32] {
    let host_lower = host.to_ascii_lowercase();
    let mut hasher = blake3::Hasher::new();
    hasher.update(SALT_DOMAIN);
    hasher.update(k_epoch);
    hasher.update(host_lower.as_bytes());
    hasher.update(&[0u8]);
    hasher.update(task_id.as_bytes());
    *hasher.finalize().as_bytes()
}

/// Computes the 96-char lowercase hex Verifier-RAM account nullifier for server-enforced
/// org/project IDs (`anthropic-organization-id`, `openai-organization`, `cloudaicompanionProject`):
/// `HMAC-SHA384(k_epoch, "noldor/nullifier/v1\0" || host.to_ascii_lowercase() || "\0" || task_id || "\0" || account_id)`.
pub fn compute_ram_nullifier_sha384(
    k_epoch: &[u8; 32],
    host: &str,
    task_id: &str,
    account_id: &str,
) -> String {
    let host_lower = host.to_ascii_lowercase();
    let mut mac = HmacSha384::new_from_slice(k_epoch).expect("HMAC-SHA384 accepts any key");
    mac.update(RAM_NULLIFIER_DOMAIN);
    mac.update(host_lower.as_bytes());
    mac.update(&[0u8]);
    mac.update(task_id.as_bytes());
    mac.update(&[0u8]);
    mac.update(account_id.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

/// Computes the 96-char lowercase hex Verifier-internal per-account quota key for server-enforced
/// org/project IDs (`anthropic-organization-id`, `openai-organization`, `cloudaicompanionProject`):
/// `HMAC-SHA384(k_epoch, "noldor/account-quota/v1\0" || host.to_ascii_lowercase() || "\0" || account_id)`.
///
/// Strictly internal to Verifier quota accounting in [`TaskNullifierRegistry`] — NEVER emitted in
/// receipts, preserving 100% cross-task receipt unlinkability.
pub fn compute_ram_account_quota_key_sha384(
    k_epoch: &[u8; 32],
    host: &str,
    account_id: &str,
) -> String {
    let host_lower = host.to_ascii_lowercase();
    let mut mac = HmacSha384::new_from_slice(k_epoch).expect("HMAC-SHA384 accepts any key");
    mac.update(RAM_ACCOUNT_QUOTA_DOMAIN);
    mac.update(host_lower.as_bytes());
    mac.update(&[0u8]);
    mac.update(account_id.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

/// Finalizes the 96-char lowercase hex Verifier account nullifier from the QS-2 `qs2_hash`:
/// `HMAC-SHA384(k_epoch, "noldor/nullifier-qs2/v1\0" || host.to_ascii_lowercase() || "\0" || task_id || "\0" || qs2_hash)`.
pub fn finalize_qs2_nullifier_sha384(
    k_epoch: &[u8; 32],
    host: &str,
    task_id: &str,
    qs2_hash: &[u8; 32],
) -> String {
    let host_lower = host.to_ascii_lowercase();
    let mut mac = HmacSha384::new_from_slice(k_epoch).expect("HMAC-SHA384 accepts any key");
    mac.update(QS2_NULLIFIER_DOMAIN);
    mac.update(host_lower.as_bytes());
    mac.update(&[0u8]);
    mac.update(task_id.as_bytes());
    mac.update(&[0u8]);
    mac.update(qs2_hash);
    hex::encode(mac.finalize().into_bytes())
}

/// Computes the native reference digest matching the QS-2 `MpcSha256` circuit bit-for-bit:
/// `SHA-256(nullifier_salt || (uid.len() as u16).to_be_bytes() || uid)`.
pub fn compute_native_qs2_nullifier_hash(nullifier_salt: &[u8; 32], uid: &[u8]) -> [u8; 32] {
    assert!(
        uid.len() <= u16::MAX as usize,
        "uid length {} exceeds u16::MAX",
        uid.len()
    );
    let mut hasher = Sha256::new();
    hasher.update(nullifier_salt);
    hasher.update(&(uid.len() as u16).to_be_bytes());
    hasher.update(uid);
    hasher.finalize().into()
}

/// Cloud-agnostic persistence interface for per-task anti-Sybil account nullifiers.
///
/// Implementations store ONLY `(task_id, account_nullifier_sha384)` hashes (plus optional
/// Verifier-internal cross-task quota counters keyed by `account_quota_key`)—never prompts,
/// credentials, or user PII—allowing drop-in local JSON, SQLite, Postgres, or Redis backends.
pub trait NullifierStore: Send + Sync {
    /// Atomically checks whether `(task_id, account_nullifier_sha384)` has already been attested
    /// and records it if unseen. Returns `Ok(true)` if newly inserted, `Ok(false)` if duplicate.
    ///
    /// When `account_quota_key` is `Some(key)`, enforces the per-account task cap keyed by `key`
    /// (a Verifier-internal HMAC key never emitted in receipts). When `None`, skips per-account
    /// quota map accounting to avoid wasting RAM on task-scoped unlinkable nullifiers (e.g. QS-2).
    fn check_and_record(
        &self,
        task_id: &str,
        account_nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<bool>;

    /// Checks whether `(task_id, account_nullifier_sha384)` is already present without inserting.
    fn contains(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool>;

    /// Read-only membership-independent capacity check verifying whether inserting a new entry
    /// for `(task_id, account_nullifier_sha384)` fits within capacity limits without mutating state
    /// or probing whether `(task_id, account_nullifier_sha384)` is already present.
    fn check_capacity_for_new_entry(
        &self,
        _task_id: &str,
        _account_nullifier_sha384: &str,
        _account_quota_key: Option<&str>,
    ) -> Result<()> {
        Ok(())
    }

    /// Strictly membership- and account-independent pre-authentication capacity check verifying
    /// only global task-count, total-entry, and serialized byte-size headroom for `task_id`
    /// without inspecting candidate nullifiers or per-account quota keys.
    fn check_capacity_pre_auth(&self, _task_id: &str) -> Result<()> {
        Ok(())
    }

    /// Validates that any persisted/declared `(signing_key_fingerprint_sha384, epoch)` identity
    /// binding on this store matches the verifier's active signing key fingerprint and epoch.
    fn verify_binding(
        &self,
        _signing_key_fingerprint_sha384: &str,
        _epoch: &str,
    ) -> Result<()> {
        Ok(())
    }
}

#[async_trait::async_trait]
pub trait AsyncNullifierStore: Send + Sync {
    async fn check_and_record(
        &self,
        task_id: &str,
        account_nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<bool>;
    async fn contains(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool>;
    async fn check_capacity_for_new_entry(
        &self,
        _task_id: &str,
        _account_nullifier_sha384: &str,
        _account_quota_key: Option<&str>,
    ) -> Result<()> {
        Ok(())
    }
    async fn check_capacity_pre_auth(&self, _task_id: &str) -> Result<()> {
        Ok(())
    }
    async fn verify_binding(&self, _binding: &StoreBinding) -> Result<()> {
        Ok(())
    }
    async fn health_check(&self) -> Result<()> {
        Ok(())
    }
}

pub struct SyncNullifierStoreAdapter(pub Arc<dyn NullifierStore>);

#[async_trait::async_trait]
impl AsyncNullifierStore for SyncNullifierStoreAdapter {
    async fn check_and_record(
        &self,
        task_id: &str,
        nullifier: &str,
        quota: Option<&str>,
    ) -> Result<bool> {
        let inner = Arc::clone(&self.0);
        let (task, nullifier, quota) = (
            task_id.to_owned(),
            nullifier.to_owned(),
            quota.map(str::to_owned),
        );
        tokio::task::spawn_blocking(move || {
            inner.check_and_record(&task, &nullifier, quota.as_deref())
        })
        .await?
    }

    async fn contains(&self, task_id: &str, nullifier: &str) -> Result<bool> {
        let inner = Arc::clone(&self.0);
        let (task, nullifier) = (task_id.to_owned(), nullifier.to_owned());
        tokio::task::spawn_blocking(move || inner.contains(&task, &nullifier)).await?
    }

    async fn check_capacity_for_new_entry(
        &self,
        task_id: &str,
        nullifier: &str,
        quota: Option<&str>,
    ) -> Result<()> {
        let inner = Arc::clone(&self.0);
        let (task, nullifier, quota) = (
            task_id.to_owned(),
            nullifier.to_owned(),
            quota.map(str::to_owned),
        );
        tokio::task::spawn_blocking(move || {
            inner.check_capacity_for_new_entry(&task, &nullifier, quota.as_deref())
        })
        .await?
    }

    async fn check_capacity_pre_auth(&self, task_id: &str) -> Result<()> {
        let inner = Arc::clone(&self.0);
        let task = task_id.to_owned();
        tokio::task::spawn_blocking(move || inner.check_capacity_pre_auth(&task)).await?
    }

    async fn verify_binding(&self, binding: &StoreBinding) -> Result<()> {
        let inner = Arc::clone(&self.0);
        let binding = binding.clone();
        tokio::task::spawn_blocking(move || {
            let (id, epoch) = binding.file_binding();
            inner.verify_binding(&id, epoch)
        })
        .await?
    }
}

#[derive(Debug)]
struct RegistryState {
    entries: BTreeMap<String, BTreeSet<String>>,
    total_entries: usize,
    account_quota_counts: BTreeMap<String, usize>,
    serialized_bytes: usize,
}

impl Default for RegistryState {
    fn default() -> Self {
        let entries = BTreeMap::new();
        let account_quota_counts = BTreeMap::new();
        let serialized_bytes =
            compute_serialized_registry_bytes(&entries, &account_quota_counts, None, None);
        Self {
            entries,
            total_entries: 0,
            account_quota_counts,
            serialized_bytes,
        }
    }
}

/// Persisted on-disk schema for [`TaskNullifierRegistry`] supporting optional Verifier-internal
/// per-account quota counts and optional Verifier key/epoch identity binding while remaining
/// backward-compatible with legacy flat JSON maps and earlier V2 files.
#[derive(Debug, Serialize)]
#[cfg_attr(not(unix), allow(dead_code))]
struct TaskNullifierDbFile {
    entries: BTreeMap<String, BTreeSet<String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    account_quota_counts: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signing_key_fingerprint_sha384: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    epoch: Option<String>,
}

#[derive(Serialize)]
struct TaskNullifierDbFileRef<'a> {
    entries: &'a BTreeMap<String, BTreeSet<String>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    account_quota_counts: &'a BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    signing_key_fingerprint_sha384: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    epoch: Option<&'a str>,
}

#[derive(Debug)]
#[cfg_attr(not(unix), allow(dead_code))]
enum TaskNullifierDbOnDisk {
    V2(TaskNullifierDbFile),
    Legacy(BTreeMap<String, BTreeSet<String>>),
}

/// [R14-M4 + R15-L1] Deserializes a JSON array into a `BTreeSet<String>` while enforcing an upper
/// bound on newly inserted unique elements BEFORE inserting past `remaining`.
#[cfg_attr(not(unix), allow(dead_code))]
fn deserialize_bounded_string_set_seq<'de, A>(
    mut seq: A,
    remaining: usize,
) -> std::result::Result<BTreeSet<String>, A::Error>
where
    A: serde::de::SeqAccess<'de>,
{
    let mut set = BTreeSet::new();
    while let Some(item) = seq.next_element::<String>()? {
        if !set.contains(&item) {
            if set.len() >= remaining {
                return Err(serde::de::Error::custom(format!(
                    "TaskNullifierRegistry exceeds maximum total entries (>{MAX_NULLIFIER_TOTAL_ENTRIES})"
                )));
            }
            set.insert(item);
        }
    }
    Ok(set)
}

#[cfg_attr(not(unix), allow(dead_code))]
struct BoundedStringSetSeed {
    remaining: usize,
}

impl<'de> serde::de::DeserializeSeed<'de> for BoundedStringSetSeed {
    type Value = BTreeSet<String>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V(usize);
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = BTreeSet<String>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON array of nullifier digest strings")
            }

            fn visit_seq<A>(self, seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                deserialize_bounded_string_set_seq(seq, self.0)
            }
        }
        deserializer.deserialize_seq(V(self.remaining))
    }
}

/// [R14-M4 + R15-L1] Deserializes a V2 `entries` JSON object into `BTreeMap<String, BTreeSet<String>>`,
/// rejecting duplicate JSON keys AND enforcing `MAX_NULLIFIER_TASKS` / `MAX_NULLIFIER_TOTAL_ENTRIES`
/// inside the Serde visitor BEFORE deserializing values or inserting past the limit.
#[cfg_attr(not(unix), allow(dead_code))]
struct BoundedTaskEntriesMapVisitor;

impl<'de> serde::de::Visitor<'de> for BoundedTaskEntriesMapVisitor {
    type Value = BTreeMap<String, BTreeSet<String>>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object mapping unique task IDs to nullifier arrays")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut out = BTreeMap::new();
        let mut total_entries: usize = 0;
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key {:?}",
                    key
                )));
            }
            if out.len() >= MAX_NULLIFIER_TASKS {
                return Err(serde::de::Error::custom(format!(
                    "TaskNullifierRegistry exceeds maximum task count (>{MAX_NULLIFIER_TASKS})"
                )));
            }
            let remaining = MAX_NULLIFIER_TOTAL_ENTRIES.saturating_sub(total_entries);
            let value = map.next_value_seed(BoundedStringSetSeed { remaining })?;
            total_entries = total_entries.saturating_add(value.len());
            out.insert(key, value);
        }
        Ok(out)
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
struct BoundedTaskEntriesMap(BTreeMap<String, BTreeSet<String>>);

impl<'de> serde::Deserialize<'de> for BoundedTaskEntriesMap {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer
            .deserialize_map(BoundedTaskEntriesMapVisitor)
            .map(BoundedTaskEntriesMap)
    }
}

/// [R14-M4 + R15-L1] Deserializes a V2 `account_quota_counts` JSON object into
/// `BTreeMap<String, usize>`, rejecting duplicate keys AND enforcing `MAX_NULLIFIER_TOTAL_ENTRIES`
/// BEFORE inserting another key.
#[cfg_attr(not(unix), allow(dead_code))]
struct BoundedQuotaCountsMapVisitor;

impl<'de> serde::de::Visitor<'de> for BoundedQuotaCountsMapVisitor {
    type Value = BTreeMap<String, usize>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object with unique account quota keys")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut out = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key {:?}",
                    key
                )));
            }
            if out.len() >= MAX_NULLIFIER_TOTAL_ENTRIES {
                return Err(serde::de::Error::custom(format!(
                    "TaskNullifierRegistry exceeds maximum account quota key count (>{MAX_NULLIFIER_TOTAL_ENTRIES})"
                )));
            }
            let value = map.next_value::<usize>()?;
            out.insert(key, value);
        }
        Ok(out)
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
struct BoundedQuotaCountsMap(BTreeMap<String, usize>);

impl<'de> serde::Deserialize<'de> for BoundedQuotaCountsMap {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer
            .deserialize_map(BoundedQuotaCountsMapVisitor)
            .map(BoundedQuotaCountsMap)
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
enum EntriesFieldOrLegacy {
    V2(BTreeMap<String, BTreeSet<String>>),
    Legacy(BTreeSet<String>),
}

impl<'de> serde::Deserialize<'de> for EntriesFieldOrLegacy {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = EntriesFieldOrLegacy;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a V2 entries object or a legacy nullifier array")
            }

            fn visit_map<A>(self, map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                BoundedTaskEntriesMapVisitor
                    .visit_map(map)
                    .map(EntriesFieldOrLegacy::V2)
            }

            fn visit_seq<A>(self, seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                deserialize_bounded_string_set_seq(seq, MAX_NULLIFIER_TOTAL_ENTRIES)
                    .map(EntriesFieldOrLegacy::Legacy)
            }
        }
        deserializer.deserialize_any(V)
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
enum QuotasFieldOrLegacy {
    V2(BTreeMap<String, usize>),
    Legacy(BTreeSet<String>),
}

impl<'de> serde::Deserialize<'de> for QuotasFieldOrLegacy {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = QuotasFieldOrLegacy;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a V2 account_quota_counts object or a legacy nullifier array")
            }

            fn visit_map<A>(self, map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                BoundedQuotaCountsMapVisitor
                    .visit_map(map)
                    .map(QuotasFieldOrLegacy::V2)
            }

            fn visit_seq<A>(self, seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                deserialize_bounded_string_set_seq(seq, MAX_NULLIFIER_TOTAL_ENTRIES)
                    .map(QuotasFieldOrLegacy::Legacy)
            }
        }
        deserializer.deserialize_any(V)
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
enum OptStringFieldOrLegacy {
    V2(Option<String>),
    Legacy(BTreeSet<String>),
}

impl<'de> serde::Deserialize<'de> for OptStringFieldOrLegacy {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = OptStringFieldOrLegacy;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string, null, or a legacy nullifier array")
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(OptStringFieldOrLegacy::V2(None))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(OptStringFieldOrLegacy::V2(None))
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(OptStringFieldOrLegacy::V2(Some(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(OptStringFieldOrLegacy::V2(Some(v)))
            }

            fn visit_seq<A>(self, seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                deserialize_bounded_string_set_seq(seq, MAX_NULLIFIER_TOTAL_ENTRIES)
                    .map(OptStringFieldOrLegacy::Legacy)
            }
        }
        deserializer.deserialize_any(V)
    }
}

/// [R14-M4 + R15-L1] Single-pass streaming deserializer for both V2 and legacy flat registry JSON
/// formats that rejects duplicate JSON object keys at EVERY nesting level AND enforces
/// `MAX_NULLIFIER_TASKS` / `MAX_NULLIFIER_TOTAL_ENTRIES` inside the Serde visitors BEFORE
/// allocating or inserting another key (and without duplicating legacy top-level keys).
impl<'de> serde::Deserialize<'de> for TaskNullifierDbOnDisk {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum FormatMode {
            V2,
            Legacy,
        }

        const V2_FIELDS: &[&str] = &[
            "entries",
            "account_quota_counts",
            "signing_key_fingerprint_sha384",
            "epoch",
        ];

        struct DbVisitor;
        impl<'de> serde::de::Visitor<'de> for DbVisitor {
            type Value = TaskNullifierDbOnDisk;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a TaskNullifierRegistry JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut mode: Option<FormatMode> = None;
                let mut seen_v2_entries = false;
                let mut seen_v2_quotas = false;
                let mut seen_v2_fp = false;
                let mut seen_v2_epoch = false;
                let mut v2_entries: Option<BTreeMap<String, BTreeSet<String>>> = None;
                let mut v2_quotas: BTreeMap<String, usize> = BTreeMap::new();
                let mut v2_fp: Option<String> = None;
                let mut v2_epoch: Option<String> = None;
                let mut legacy_entries: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                let mut legacy_total_entries: usize = 0;

                while let Some(key) = map.next_key::<String>()? {
                    match mode {
                        Some(FormatMode::Legacy) => {
                            if legacy_entries.contains_key(&key) {
                                return Err(serde::de::Error::custom(format!(
                                    "duplicate JSON key {:?}",
                                    key
                                )));
                            }
                            if legacy_entries.len() >= MAX_NULLIFIER_TASKS {
                                return Err(serde::de::Error::custom(format!(
                                    "TaskNullifierRegistry exceeds maximum task count (>{MAX_NULLIFIER_TASKS})"
                                )));
                            }
                            let remaining =
                                MAX_NULLIFIER_TOTAL_ENTRIES.saturating_sub(legacy_total_entries);
                            let set = map.next_value_seed(BoundedStringSetSeed { remaining })?;
                            legacy_total_entries = legacy_total_entries.saturating_add(set.len());
                            legacy_entries.insert(key, set);
                        }
                        Some(FormatMode::V2) => match key.as_str() {
                            "entries" => {
                                if seen_v2_entries {
                                    return Err(serde::de::Error::custom(format!(
                                        "duplicate JSON key {:?}",
                                        key
                                    )));
                                }
                                seen_v2_entries = true;
                                v2_entries = Some(map.next_value::<BoundedTaskEntriesMap>()?.0);
                            }
                            "account_quota_counts" => {
                                if seen_v2_quotas {
                                    return Err(serde::de::Error::custom(format!(
                                        "duplicate JSON key {:?}",
                                        key
                                    )));
                                }
                                seen_v2_quotas = true;
                                v2_quotas = map.next_value::<BoundedQuotaCountsMap>()?.0;
                            }
                            "signing_key_fingerprint_sha384" => {
                                if seen_v2_fp {
                                    return Err(serde::de::Error::custom(format!(
                                        "duplicate JSON key {:?}",
                                        key
                                    )));
                                }
                                seen_v2_fp = true;
                                v2_fp = map.next_value::<Option<String>>()?;
                            }
                            "epoch" => {
                                if seen_v2_epoch {
                                    return Err(serde::de::Error::custom(format!(
                                        "duplicate JSON key {:?}",
                                        key
                                    )));
                                }
                                seen_v2_epoch = true;
                                v2_epoch = map.next_value::<Option<String>>()?;
                            }
                            _ => {
                                return Err(serde::de::Error::unknown_field(&key, V2_FIELDS));
                            }
                        },
                        None => match key.as_str() {
                            "entries" => match map.next_value::<EntriesFieldOrLegacy>()? {
                                EntriesFieldOrLegacy::V2(m) => {
                                    mode = Some(FormatMode::V2);
                                    seen_v2_entries = true;
                                    v2_entries = Some(m);
                                }
                                EntriesFieldOrLegacy::Legacy(s) => {
                                    mode = Some(FormatMode::Legacy);
                                    legacy_total_entries =
                                        legacy_total_entries.saturating_add(s.len());
                                    legacy_entries.insert(key, s);
                                }
                            },
                            "account_quota_counts" => match map.next_value::<QuotasFieldOrLegacy>()? {
                                QuotasFieldOrLegacy::V2(m) => {
                                    mode = Some(FormatMode::V2);
                                    seen_v2_quotas = true;
                                    v2_quotas = m;
                                }
                                QuotasFieldOrLegacy::Legacy(s) => {
                                    mode = Some(FormatMode::Legacy);
                                    legacy_total_entries =
                                        legacy_total_entries.saturating_add(s.len());
                                    legacy_entries.insert(key, s);
                                }
                            },
                            "signing_key_fingerprint_sha384" => {
                                match map.next_value::<OptStringFieldOrLegacy>()? {
                                    OptStringFieldOrLegacy::V2(v) => {
                                        mode = Some(FormatMode::V2);
                                        seen_v2_fp = true;
                                        v2_fp = v;
                                    }
                                    OptStringFieldOrLegacy::Legacy(s) => {
                                        mode = Some(FormatMode::Legacy);
                                        legacy_total_entries =
                                            legacy_total_entries.saturating_add(s.len());
                                        legacy_entries.insert(key, s);
                                    }
                                }
                            }
                            "epoch" => match map.next_value::<OptStringFieldOrLegacy>()? {
                                OptStringFieldOrLegacy::V2(v) => {
                                    mode = Some(FormatMode::V2);
                                    seen_v2_epoch = true;
                                    v2_epoch = v;
                                }
                                OptStringFieldOrLegacy::Legacy(s) => {
                                    mode = Some(FormatMode::Legacy);
                                    legacy_total_entries =
                                        legacy_total_entries.saturating_add(s.len());
                                    legacy_entries.insert(key, s);
                                }
                            },
                            _ => {
                                mode = Some(FormatMode::Legacy);
                                let set = map.next_value_seed(BoundedStringSetSeed {
                                    remaining: MAX_NULLIFIER_TOTAL_ENTRIES,
                                })?;
                                legacy_total_entries =
                                    legacy_total_entries.saturating_add(set.len());
                                legacy_entries.insert(key, set);
                            }
                        },
                    }
                }

                match mode {
                    Some(FormatMode::V2) => {
                        let Some(entries) = v2_entries else {
                            return Err(serde::de::Error::missing_field("entries"));
                        };
                        Ok(TaskNullifierDbOnDisk::V2(TaskNullifierDbFile {
                            entries,
                            account_quota_counts: v2_quotas,
                            signing_key_fingerprint_sha384: v2_fp,
                            epoch: v2_epoch,
                        }))
                    }
                    None | Some(FormatMode::Legacy) => {
                        Ok(TaskNullifierDbOnDisk::Legacy(legacy_entries))
                    }
                }
            }
        }

        deserializer.deserialize_map(DbVisitor)
    }
}

/// Outcome of an atomic registry persistence attempt, distinguishing pre-rename failures (where
/// in-memory state can safely roll back) from post-rename directory-fsync failures (where the new
/// entry is already visible on disk and MUST NOT be rolled back in memory).
#[cfg_attr(not(unix), allow(dead_code))]
enum PersistOutcome {
    Persisted,
    PreRenameFailure(anyhow::Error),
    IndeterminatePostRename(anyhow::Error),
}

/// [R11-NS-H1/H2/M4] Fails closed with [`std::io::ErrorKind::Unsupported`] on non-Unix platforms
/// where owner-only ACLs, hard-link checks, non-delete-sharing locks, and durable atomic directory
/// replacement are not implemented (in-memory [`TaskNullifierRegistry::new_in_memory`] remains
/// portable across all platforms).
#[cfg_attr(unix, allow(dead_code))]
fn unsupported_non_unix_registry_err(path: &Path, op: &str) -> anyhow::Error {
    std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "refusing to {op} persistent TaskNullifierRegistry at {} on non-Unix platform \
             without Unix owner-only ACLs, hard-link checks, non-delete-sharing locks, and durable atomic commit",
            path.display()
        ),
    )
    .into()
}

fn serialize_registry_payload(
    entries: &BTreeMap<String, BTreeSet<String>>,
    account_quota_counts: &BTreeMap<String, usize>,
    signing_key_fingerprint_sha384: Option<&str>,
    epoch: Option<&str>,
) -> Result<Vec<u8>> {
    let payload = TaskNullifierDbFileRef {
        entries,
        account_quota_counts,
        signing_key_fingerprint_sha384,
        epoch,
    };
    let mut bytes = serde_json::to_vec(&payload).context("serialize TaskNullifierRegistry JSON")?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg_attr(not(unix), allow(dead_code))]
fn compute_serialized_registry_bytes(
    entries: &BTreeMap<String, BTreeSet<String>>,
    account_quota_counts: &BTreeMap<String, usize>,
    signing_key_fingerprint_sha384: Option<&str>,
    epoch: Option<&str>,
) -> usize {
    serialize_registry_payload(
        entries,
        account_quota_counts,
        signing_key_fingerprint_sha384,
        epoch,
    )
    .map(|b| b.len())
    .unwrap_or(usize::MAX)
}

#[inline]
fn json_encoded_str_len(s: &str) -> usize {
    serde_json::to_string(s)
        .expect("string JSON serialization")
        .len()
}

#[inline]
fn decimal_usize_len(mut n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    let mut digits = 0usize;
    while n > 0 {
        n /= 10;
        digits += 1;
    }
    digits
}

/// Computes the exact compact JSON serialized byte delta of inserting an unseen
/// `(task_id, nullifier_sha384, account_quota_key)` into `state`.
fn exact_candidate_serialized_byte_delta(
    state: &RegistryState,
    task_id: &str,
    nullifier_sha384: &str,
    account_quota_key: Option<&str>,
) -> usize {
    let mut delta = 0usize;
    let nul_json_len = json_encoded_str_len(nullifier_sha384);
    if let Some(existing) = state.entries.get(task_id) {
        if existing.is_empty() {
            // Defensive: an empty task array has no preceding element, so no comma is emitted.
            delta = delta.saturating_add(nul_json_len);
        } else {
            // Existing non-empty task_id array: adds `,` + `"nullifier"`
            delta = delta.saturating_add(1).saturating_add(nul_json_len);
        }
    } else {
        // New task_id key: optional `,` (if map non-empty) + `"task_id":[` + `"nullifier"` + `]`
        if !state.entries.is_empty() {
            delta = delta.saturating_add(1);
        }
        delta = delta
            .saturating_add(json_encoded_str_len(task_id))
            .saturating_add(nul_json_len)
            .saturating_add(3);
    }

    if let Some(qkey) = account_quota_key {
        let qkey_json_len = json_encoded_str_len(qkey);
        if state.account_quota_counts.is_empty() {
            // Previously omitted by skip_serializing_if; adds `,"account_quota_counts":{` (25 B) + `"qkey":1` + `}`
            delta = delta.saturating_add(28).saturating_add(qkey_json_len);
        } else if let Some(&old_cnt) = state.account_quota_counts.get(qkey) {
            let new_cnt = old_cnt.saturating_add(1);
            delta = delta.saturating_add(
                decimal_usize_len(new_cnt).saturating_sub(decimal_usize_len(old_cnt)),
            );
        } else {
            // New quota key in non-empty map: `,` + `"qkey":1`
            delta = delta.saturating_add(3).saturating_add(qkey_json_len);
        }
    }

    delta
}

/// [R12-NS-M2] Validates that `db_path` names a regular file path (rejecting empty paths, NUL
/// bytes, trailing path separators, `.`, `..`, and any directory-form path such as `dir/db/`) and
/// returns its final filename segment.
fn validate_registry_db_path(db_path: &Path) -> Result<&std::ffi::OsStr> {
    if db_path.as_os_str().is_empty() {
        bail!("TaskNullifierRegistry: refusing to open empty database path");
    }

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        let raw = db_path.as_os_str().as_bytes();
        if raw.contains(&0) {
            bail!(
                "TaskNullifierRegistry: database path contains NUL byte: {}",
                db_path.display()
            );
        }
        if raw.ends_with(b"/")
            || raw == b"."
            || raw == b".."
            || raw.ends_with(b"/.")
            || raw.ends_with(b"/..")
        {
            bail!(
                "TaskNullifierRegistry: refusing directory-form database path: {}",
                db_path.display()
            );
        }
    }

    #[cfg(not(unix))]
    {
        let s = db_path.to_string_lossy();
        if s.contains('\0') {
            bail!(
                "TaskNullifierRegistry: database path contains NUL byte: {}",
                db_path.display()
            );
        }
        if s.ends_with('/')
            || s.ends_with('\\')
            || s == "."
            || s == ".."
            || s.ends_with("/.")
            || s.ends_with("\\.")
            || s.ends_with("/..")
            || s.ends_with("\\..")
        {
            bail!(
                "TaskNullifierRegistry: refusing directory-form database path: {}",
                db_path.display()
            );
        }
    }

    let Some(file_name) = db_path.file_name() else {
        bail!(
            "TaskNullifierRegistry: refusing to open path without a regular file name: {}",
            db_path.display()
        );
    };
    if file_name.is_empty() || file_name == "." || file_name == ".." {
        bail!(
            "TaskNullifierRegistry: refusing directory-form database path: {}",
            db_path.display()
        );
    }
    Ok(file_name)
}

/// [R12-NS-M2] Computes the canonical sidecar lock file path (`<parent>/<db_file_name>.lock`)
/// paired with a persistent [`TaskNullifierRegistry`] database file, rejecting directory-form
/// paths (e.g. trailing `/`, `.`, or `..`) so the CLI and registry ALWAYS agree on the exact
/// sidecar path.
pub fn registry_sidecar_lock_path(db_path: &Path) -> Result<PathBuf> {
    let file_name = validate_registry_db_path(db_path)?;
    let mut lock_name = file_name.to_os_string();
    lock_name.push(".lock");
    Ok(db_path.with_file_name(lock_name))
}

/// Computes the sidecar lock file path (`<db>.lock`) paired with a persistent registry file.
#[cfg(test)]
fn sidecar_lock_path(db_path: &Path) -> PathBuf {
    registry_sidecar_lock_path(db_path).expect("valid test TaskNullifierRegistry db_path")
}

/// [R12-NS-H1] On macOS, inspects `ACL_TYPE_EXTENDED` (`0x100`) on an open file/directory
/// descriptor via `acl_get_fd_np`.
/// - When `allow_deny_only` is `false` (used for the final registry parent directory, DB file,
///   and lock file), returns `Ok(true)` if ANY extended ACL entry is present.
/// - When `allow_deny_only` is `true` (used for strict ancestor directories such as macOS
///   `/Users/<user>`, which carry a system `group:everyone deny delete` entry), returns `Ok(true)`
///   if ANY non-DENY (`ACL_EXTENDED_ALLOW` or unrecognized tag) entry is present.
#[cfg(target_os = "macos")]
fn fd_has_unsafe_extended_acl(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    allow_deny_only: bool,
) -> Result<bool> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    const ACL_FIRST_ENTRY: libc::c_int = 0;
    const ACL_NEXT_ENTRY: libc::c_int = -1;
    const ACL_EXTENDED_DENY: libc::c_uint = 2;

    type AclT = *mut libc::c_void;
    type AclEntryT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_get_fd_np(fd: libc::c_int, acl_type: libc::c_int) -> AclT;
        fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
        fn acl_get_entry(
            acl: AclT,
            entry_id: libc::c_int,
            entry_p: *mut AclEntryT,
        ) -> libc::c_int;
        fn acl_get_tag_type(entry_d: AclEntryT, tag_type_p: *mut libc::c_uint) -> libc::c_int;
    }

    // SAFETY: `fd` is a valid open file descriptor.
    let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
    if acl.is_null() {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENOENT | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(false);
        }
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to inspect extended ACL on {label} at {}",
                display_path.display()
            )
        });
    }

    let mut entry: AclEntryT = std::ptr::null_mut();
    let mut entry_id = ACL_FIRST_ENTRY;
    let mut unsafe_found = false;
    loop {
        // SAFETY: `acl` is a valid non-null `acl_t` returned by `acl_get_fd_np`; freed below.
        let rc = unsafe { acl_get_entry(acl, entry_id, &mut entry) };
        if rc != 0 {
            break;
        }
        if !allow_deny_only {
            unsafe_found = true;
            break;
        }
        let mut tag: libc::c_uint = 0;
        // SAFETY: `entry` was returned by `acl_get_entry` and `tag` is valid writable memory.
        if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 || tag != ACL_EXTENDED_DENY {
            unsafe_found = true;
            break;
        }
        entry_id = ACL_NEXT_ENTRY;
    }
    // SAFETY: `acl` was returned by `acl_get_fd_np`.
    unsafe {
        acl_free(acl);
    }
    Ok(unsafe_found)
}

/// [R14 + R15-H2] Validates macOS `statfs` mount flags and filesystem type: requires `MNT_LOCAL`
/// (`0x1000`), forbids `MNT_IGNORE_OWNERSHIP` (`0x0020_0000` / `noowners`), and allows only local
/// POSIX-enforcing macOS filesystems (`apfs`, `hfs`, `ufs`, `zfs`; plus `tmpfs` ONLY for strict
/// ancestor directories when `allow_volatile == true`). Strictly rejects volatile memory-backed
/// `tmpfs` on the final persistent registry directory/files so a reboot cannot wipe recorded
/// nullifiers and allow replay.
#[cfg(any(target_os = "macos", test))]
fn macos_mount_enforces_posix_permissions(
    f_flags: u32,
    fstype: &str,
    allow_volatile: bool,
) -> std::result::Result<(), &'static str> {
    const MACOS_MNT_LOCAL: u32 = 0x0000_1000;
    const MACOS_MNT_IGNORE_OWNERSHIP: u32 = 0x0020_0000;
    if (f_flags & MACOS_MNT_LOCAL) == 0 {
        return Err("non-local mount (MNT_LOCAL not set)");
    }
    if (f_flags & MACOS_MNT_IGNORE_OWNERSHIP) != 0 {
        return Err("mount ignores ownership/permissions (MNT_IGNORE_OWNERSHIP set)");
    }
    let lower = fstype.to_ascii_lowercase();
    match lower.as_str() {
        "apfs" | "hfs" | "ufs" | "zfs" => Ok(()),
        "tmpfs" if allow_volatile => Ok(()),
        "tmpfs" => Err(
            "volatile memory-backed macOS filesystem (tmpfs) cannot durably persist nullifiers across reboot",
        ),
        _ => Err("non-POSIX or unsupported macOS filesystem type"),
    }
}

#[cfg(target_os = "macos")]
fn verify_macos_mount_enforces_posix_permissions_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    allow_volatile: bool,
) -> Result<()> {
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open file descriptor and `sfs` is writable memory.
    if unsafe { libc::fstatfs(fd, &mut sfs) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to fstatfs {label} at {}",
                display_path.display()
            )
        });
    }
    let fstype_bytes: Vec<u8> = sfs
        .f_fstypename
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    let fstype = std::str::from_utf8(&fstype_bytes).unwrap_or("");
    if let Err(reason) = macos_mount_enforces_posix_permissions(sfs.f_flags, fstype, allow_volatile)
    {
        bail!(
            "TaskNullifierRegistry: refusing {label} at {} on untrusted macOS mount ({reason}; fstype={fstype:?}, f_flags=0x{:x})",
            display_path.display(),
            sfs.f_flags
        );
    }
    Ok(())
}

/// [R12-NS-H1 + R14 + R15-H2] Rejects untrusted (and, for non-ancestors, volatile `tmpfs`) macOS
/// mounts and any unsafe extended ACL on an open macOS descriptor.
#[cfg(target_os = "macos")]
fn verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
    allow_deny_only: bool,
) -> Result<()> {
    verify_macos_mount_enforces_posix_permissions_on_fd(fd, display_path, label, allow_deny_only)?;
    if fd_has_unsafe_extended_acl(fd, display_path, label, allow_deny_only)? {
        bail!(
            "TaskNullifierRegistry: {label} at {} has an unsafe extended ACL (refusing extended ACLs)",
            display_path.display()
        );
    }
    Ok(())
}

/// [R12-NS-H1 + R14 + R15-H2] Verifies persistent mount trust and clears any inherited extended ACL
/// (`ACL_TYPE_EXTENDED`) on a newly created macOS file/directory descriptor, verifying none remain.
#[cfg(target_os = "macos")]
fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> Result<()> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    type AclT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_set_fd_np(fd: libc::c_int, acl: AclT, acl_type: libc::c_int) -> libc::c_int;
        fn acl_init(count: libc::c_int) -> AclT;
        fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
    }

    verify_macos_mount_enforces_posix_permissions_on_fd(fd, display_path, label, false)?;
    if !fd_has_unsafe_extended_acl(fd, display_path, label, false)? {
        return Ok(());
    }

    // SAFETY: `acl_init(0)` allocates an empty ACL freed unconditionally below.
    let empty_acl = unsafe { acl_init(0) };
    if empty_acl.is_null() {
        let err = std::io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to allocate empty extended ACL for {label} at {}",
                display_path.display()
            )
        });
    }
    // SAFETY: `fd` is a valid open fd and `empty_acl` is a valid `acl_t`.
    let set_rc = unsafe { acl_set_fd_np(fd, empty_acl, ACL_TYPE_EXTENDED) };
    let set_err = if set_rc != 0 {
        Some(std::io::Error::last_os_error())
    } else {
        None
    };
    // SAFETY: `empty_acl` was returned by `acl_init(0)`.
    unsafe {
        acl_free(empty_acl);
    }
    if let Some(err) = set_err {
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to clear extended ACL on {label} at {}",
                display_path.display()
            )
        });
    }
    if fd_has_unsafe_extended_acl(fd, display_path, label, false)? {
        bail!(
            "TaskNullifierRegistry: refusing to use {label} at {}: extended ACL could not be cleared",
            display_path.display()
        );
    }
    Ok(())
}

/// [R12-NS-H1] On Linux, inspects POSIX ACL extended attributes (`system.posix_acl_access` and, on
/// directories, `system.posix_acl_default`) via `fgetxattr`.
#[cfg(target_os = "linux")]
fn linux_read_posix_acl_xattr(
    fd: std::os::fd::RawFd,
    xattr_name: &std::ffi::CStr,
    display_path: &Path,
    label: &str,
) -> Result<Option<Vec<u8>>> {
    // SAFETY: `fd` is a valid open fd, `xattr_name` is NUL-terminated, NULL/0 queries size.
    let size = unsafe { libc::fgetxattr(fd, xattr_name.as_ptr(), std::ptr::null_mut(), 0) };
    if size < 0 {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
        ) {
            return Ok(None);
        }
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to inspect POSIX ACL xattr {:?} on {label} at {}",
                xattr_name,
                display_path.display()
            )
        });
    }
    let size = size as usize;
    if size == 0 {
        return Ok(Some(Vec::new()));
    }
    if size > 65_536 {
        bail!(
            "TaskNullifierRegistry: POSIX ACL xattr on {label} at {} exceeds 64 KiB",
            display_path.display()
        );
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` has `size` writable bytes and `fd`/`xattr_name` are valid.
    let n = unsafe {
        libc::fgetxattr(
            fd,
            xattr_name.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            buf.len(),
        )
    };
    if n < 0 {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
        ) {
            return Ok(None);
        }
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to read POSIX ACL xattr {:?} on {label} at {}",
                xattr_name,
                display_path.display()
            )
        });
    }
    buf.truncate(n as usize);
    Ok(Some(buf))
}

#[cfg(any(target_os = "linux", test))]
fn normalize_linux_fs_magic(f_type: i64) -> u64 {
    // Normalize 32-bit sign-extended `statfs::f_type` values without masking arbitrary nonzero
    // upper 32-bit patterns.
    let raw = f_type as u64;
    if (raw >> 32) == 0xFFFF_FFFF {
        raw & 0xFFFF_FFFF
    } else {
        raw
    }
}

/// [R15-H2] Identifies known volatile memory-backed Linux filesystems (`tmpfs`, `ramfs`) whose
/// contents disappear on reboot and therefore MUST NOT host the final persistent nullifier
/// registry directory or files (strict ancestor directories may still reside on `tmpfs` when a
/// persistent disk is mounted beneath them).
#[cfg(any(target_os = "linux", test))]
fn linux_fs_type_is_volatile_memory(f_type: i64) -> bool {
    const TMPFS_MAGIC: u64 = 0x0102_1994;
    const RAMFS_MAGIC: u64 = 0x8584_58F6;
    matches!(normalize_linux_fs_magic(f_type), TMPFS_MAGIC | RAMFS_MAGIC)
}

/// [R14] Strict Linux `statfs::f_type` allowlist of local POSIX-enforcing filesystems whose
/// ownership, mode bits, and POSIX ACL xattrs are reliably enforced by the kernel (used for strict
/// ancestor directories; final persistent registry storage additionally rejects volatile memory
/// filesystems via [`linux_fs_type_is_trusted_persistent_local_posix`]). Rejects FUSE/SSHFS, NFS,
/// CIFS/SMB, VFAT, exFAT, NTFS, 9p, and all unknown filesystems (fail-closed).
#[cfg(any(target_os = "linux", test))]
fn linux_fs_type_is_trusted_local_posix(f_type: i64) -> bool {
    const EXT2_3_4_SUPER_MAGIC: u64 = 0x0000_EF53;
    const TMPFS_MAGIC: u64 = 0x0102_1994;
    const XFS_SUPER_MAGIC: u64 = 0x5846_5342;
    const BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
    const OVERLAYFS_SUPER_MAGIC: u64 = 0x794C_7630;
    const ZFS_SUPER_MAGIC: u64 = 0x2FC1_2FC1;
    const F2FS_SUPER_MAGIC: u64 = 0xF2F5_2010;
    const RAMFS_MAGIC: u64 = 0x8584_58F6;
    const BCACHEFS_SUPER_MAGIC: u64 = 0xCA45_1A4E;
    const ECRYPTFS_SUPER_MAGIC: u64 = 0x0000_F15F;
    const JFS_SUPER_MAGIC: u64 = 0x3153_464A;
    const REISERFS_SUPER_MAGIC: u64 = 0x5265_4973;

    matches!(
        normalize_linux_fs_magic(f_type),
        EXT2_3_4_SUPER_MAGIC
            | TMPFS_MAGIC
            | XFS_SUPER_MAGIC
            | BTRFS_SUPER_MAGIC
            | OVERLAYFS_SUPER_MAGIC
            | ZFS_SUPER_MAGIC
            | F2FS_SUPER_MAGIC
            | RAMFS_MAGIC
            | BCACHEFS_SUPER_MAGIC
            | ECRYPTFS_SUPER_MAGIC
            | JFS_SUPER_MAGIC
            | REISERFS_SUPER_MAGIC
    )
}

/// [R15-H2] Strict Linux allowlist for persistent nullifier registry storage: requires a trusted
/// local POSIX-enforcing filesystem AND rejects volatile memory-backed filesystems (`tmpfs`,
/// `ramfs`) so a reboot cannot wipe recorded task nullifiers and permit replay.
#[cfg(any(target_os = "linux", test))]
fn linux_fs_type_is_trusted_persistent_local_posix(f_type: i64) -> bool {
    linux_fs_type_is_trusted_local_posix(f_type) && !linux_fs_type_is_volatile_memory(f_type)
}

#[cfg(test)]
fn linux_fs_type_uses_uninspected_remote_acls(f_type: i64) -> bool {
    !linux_fs_type_is_trusted_local_posix(f_type)
}

#[cfg(any(target_os = "linux", test))]
fn linux_posix_acl_grants_non_owner_write(raw: &[u8]) -> bool {
    // Linux `posix_acl_xattr_header { __le32 a_version }` (version 2) followed by
    // `posix_acl_xattr_entry { __le16 e_tag, __le16 e_perm, __le32 e_id }` (little-endian).
    const POSIX_ACL_XATTR_VERSION: u32 = 0x0002;
    const ACL_USER_OBJ: u16 = 0x01;
    const ACL_USER: u16 = 0x02;
    const ACL_GROUP_OBJ: u16 = 0x04;
    const ACL_GROUP: u16 = 0x08;
    const ACL_MASK: u16 = 0x10;
    const ACL_OTHER: u16 = 0x20;
    const ACL_WRITE: u16 = 0x02;

    if raw.len() < 4 || !(raw.len() - 4).is_multiple_of(8) {
        return true; // fail closed on unexpected/malformed xattr
    }
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if version != POSIX_ACL_XATTR_VERSION {
        return true;
    }
    let mut mask: Option<u16> = None;
    let mut entries = Vec::new();
    for chunk in raw[4..].chunks_exact(8) {
        let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
        let perm = u16::from_le_bytes([chunk[2], chunk[3]]);
        if tag == ACL_MASK {
            mask = Some(perm);
        }
        entries.push((tag, perm));
    }
    for (tag, perm) in entries {
        match tag {
            ACL_USER_OBJ | ACL_MASK => {}
            ACL_OTHER => {
                if (perm & ACL_WRITE) != 0 {
                    return true;
                }
            }
            ACL_USER | ACL_GROUP_OBJ | ACL_GROUP => {
                let effective = match mask {
                    Some(m) => perm & m,
                    None => perm,
                };
                if (effective & ACL_WRITE) != 0 {
                    return true;
                }
            }
            _ => return true, // fail closed on unknown ACL tag
        }
    }
    false
}

/// [R12-NS-H1 + R13-M3] Rejects unsafe POSIX/NFSv4 ACLs and uninspected remote ACL filesystems
/// (NFS/SMB/CIFS) on Linux (`system.posix_acl_access`, `system.posix_acl_default`, `system.nfs4_acl`).
#[cfg(target_os = "linux")]
fn verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
    allow_ancestor_read_only: bool,
) -> Result<()> {
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open fd and `sfs` is writable memory.
    if unsafe { libc::fstatfs(fd, &mut sfs) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "TaskNullifierRegistry: failed to fstatfs {label} at {}",
                display_path.display()
            )
        });
    }
    let f_type = sfs.f_type as i64;
    if !linux_fs_type_is_trusted_local_posix(f_type) {
        bail!(
            "TaskNullifierRegistry: refusing {label} at {} on non-local or non-POSIX-allowlisted Linux filesystem (f_type=0x{:x})",
            display_path.display(),
            sfs.f_type as u64
        );
    }
    if !allow_ancestor_read_only && !linux_fs_type_is_trusted_persistent_local_posix(f_type) {
        bail!(
            "TaskNullifierRegistry: refusing {label} at {} on volatile memory-backed Linux filesystem (tmpfs/ramfs, f_type=0x{:x}); persistent nullifier storage must survive reboot",
            display_path.display(),
            sfs.f_type as u64
        );
    }
    if linux_read_posix_acl_xattr(fd, c"system.nfs4_acl", display_path, label)?.is_some() {
        bail!(
            "TaskNullifierRegistry: {label} at {} has an unsafe NFSv4 ACL (`system.nfs4_acl`)",
            display_path.display()
        );
    }
    if let Some(raw) =
        linux_read_posix_acl_xattr(fd, c"system.posix_acl_access", display_path, label)?
    {
        if !allow_ancestor_read_only || linux_posix_acl_grants_non_owner_write(&raw) {
            bail!(
                "TaskNullifierRegistry: {label} at {} has an unsafe POSIX access ACL (refusing extended ACLs)",
                display_path.display()
            );
        }
    }
    if is_dir
        && !allow_ancestor_read_only
        && linux_read_posix_acl_xattr(fd, c"system.posix_acl_default", display_path, label)?
            .is_some()
    {
        bail!(
            "TaskNullifierRegistry: {label} at {} has an unsafe POSIX default ACL (refusing extended ACLs)",
            display_path.display()
        );
    }
    Ok(())
}

/// [R12-NS-H1] Removes any inherited POSIX ACL xattrs on a newly created Linux descriptor and
/// verifies none remain.
#[cfg(target_os = "linux")]
fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> Result<()> {
    let mut xattrs: Vec<&std::ffi::CStr> = vec![c"system.posix_acl_access"];
    if is_dir {
        xattrs.push(c"system.posix_acl_default");
    }
    for xattr in xattrs {
        // SAFETY: `fd` is a valid open fd and `xattr` is NUL-terminated.
        let rc = unsafe { libc::fremovexattr(fd, xattr.as_ptr()) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if !matches!(
                err.raw_os_error(),
                Some(e) if e == libc::ENODATA || e == libc::ENOTSUP || e == libc::EOPNOTSUPP
            ) {
                return Err(err).with_context(|| {
                    format!(
                        "TaskNullifierRegistry: failed to clear POSIX ACL xattr {:?} on {label} at {}",
                        xattr,
                        display_path.display()
                    )
                });
            }
        }
    }
    verify_no_unsafe_acl_on_fd(fd, display_path, label, is_dir, false)
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn verify_no_unsafe_acl_on_fd(
    _fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
    _allow_ancestor_read_only: bool,
) -> Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "TaskNullifierRegistry: descriptor ACL inspection is not implemented on this Unix platform for {label} at {}",
            display_path.display()
        ),
    )
    .into())
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn clear_and_verify_no_unsafe_acl_on_fd(
    _fd: std::os::fd::RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "TaskNullifierRegistry: descriptor ACL clearing and inspection is not implemented on this Unix platform for {label} at {}",
            display_path.display()
        ),
    )
    .into())
}

#[cfg(unix)]
fn os_str_to_cstring(s: &std::ffi::OsStr, label: &str) -> Result<CString> {
    use std::os::unix::ffi::OsStrExt as _;
    CString::new(s.as_bytes()).map_err(|_| anyhow!("TaskNullifierRegistry: {label} contains NUL byte"))
}

#[cfg(all(test, unix))]
static REGISTRY_DIR_CREATE_PARENT_FSYNCS: AtomicU64 = AtomicU64::new(0);

#[cfg(all(test, unix))]
#[derive(Default)]
struct TestDirFsyncHook {
    fail_on_path: Option<PathBuf>,
    synced_paths: Vec<PathBuf>,
}

#[cfg(all(test, unix))]
thread_local! {
    static TEST_DIR_FSYNC_HOOK: std::cell::RefCell<TestDirFsyncHook> =
        std::cell::RefCell::new(TestDirFsyncHook::default());
}

#[cfg(unix)]
const MAX_ANCESTOR_SYMLINKS: usize = 40;

#[cfg(unix)]
fn verify_dir_fd_metadata(
    dir_file: &fs::File,
    display_path: &Path,
    euid: libc::uid_t,
    is_final: bool,
) -> Result<()> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::MetadataExt as _;

    let meta = dir_file.metadata().with_context(|| {
        format!(
            "fstat {} {} for TaskNullifierRegistry",
            if is_final {
                "parent directory"
            } else {
                "ancestor directory"
            },
            display_path.display()
        )
    })?;
    if !meta.file_type().is_dir() {
        bail!(
            "TaskNullifierRegistry: {} path {} is not a directory",
            if is_final { "parent" } else { "ancestor" },
            display_path.display()
        );
    }
    if meta.uid() != euid && meta.uid() != 0 {
        bail!(
            "TaskNullifierRegistry: {} directory {} is owned by uid {} (expected euid {euid} or root)",
            if is_final { "parent" } else { "ancestor" },
            display_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o7777;
    if is_final {
        // [R6-N-H2 + R12-NS-M1] Immediate parent directory of the DB MUST strictly be owner-only
        // (`mode & 0o077 == 0`, e.g. `0o700`) so no other local user can pre-create `<db>.lock`,
        // inspect temporary files, or open the parent directory to hold a conflicting `flock`.
        if (mode & 0o022) != 0 {
            bail!(
                "TaskNullifierRegistry: parent directory {} has group/world-writable mode {:04o} \
                 (must satisfy mode & 0o077 == 0 to protect the exclusive flock sidecar and parent lock; use a private 0o700 directory)",
                display_path.display(),
                mode
            );
        }
        if (mode & 0o077) != 0 {
            bail!(
                "TaskNullifierRegistry: parent directory {} has group/world-accessible mode {:04o} \
                 (must satisfy mode & 0o077 == 0 so other users cannot hold a conflicting flock or access staging files; use a private 0o700 directory)",
                display_path.display(),
                mode
            );
        }
        // [R12-NS-H1] Reject ANY extended/POSIX ACL on the registry parent directory fd BEFORE
        // creating any lock or replacement DB file.
        verify_no_unsafe_acl_on_fd(
            dir_file.as_raw_fd(),
            display_path,
            "parent directory",
            true,
            false,
        )?;
    } else {
        if (mode & 0o022) != 0 && (mode & 0o1000) == 0 {
            // [R7-N-M3] Any strict ancestor above `parent` that is group/world-writable WITHOUT the
            // sticky bit (`0o1000`) allows another user to rename/replace `parent` and split the lock.
            bail!(
                "TaskNullifierRegistry: ancestor directory {} has group/world-writable non-sticky mode {:04o} \
                 (must satisfy mode & 0o022 == 0 or have sticky bit 0o1000 set to prevent parent directory replacement)",
                display_path.display(),
                mode
            );
        }
        // [R12-NS-H1] Reject unsafe extended ALLOW / non-owner-writable POSIX ACLs on strict
        // ancestor directories while tolerating standard non-granting macOS DENY entries (e.g.
        // `/Users/<user>`'s `group:everyone deny delete`).
        verify_no_unsafe_acl_on_fd(
            dir_file.as_raw_fd(),
            display_path,
            "ancestor directory",
            true,
            true,
        )?;
    }
    Ok(())
}

#[cfg(unix)]
fn fsync_dir_fd(dir_fd: std::os::fd::RawFd, display_path: &Path, purpose: &str) -> Result<()> {
    #[cfg(test)]
    {
        let should_fail = TEST_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.synced_paths.push(display_path.to_path_buf());
            h.fail_on_path
                .as_deref()
                .is_some_and(|p| p == display_path)
        });
        if should_fail {
            bail!(
                "injected fsync failure for {purpose} {} in TaskNullifierRegistry",
                display_path.display()
            );
        }
    }
    // SAFETY: `dir_fd` is a valid open directory file descriptor.
    let rc = unsafe { libc::fsync(dir_fd) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "fsync {purpose} {} for TaskNullifierRegistry",
                display_path.display()
            )
        });
    }
    Ok(())
}

#[cfg(unix)]
fn readlinkat_os_string(
    dir_fd: std::os::fd::RawFd,
    name: &CString,
    display_path: &Path,
) -> Result<std::ffi::OsString> {
    use std::os::unix::ffi::OsStringExt as _;

    let mut cap: usize = 256;
    loop {
        let mut buf = vec![0u8; cap];
        // SAFETY: `dir_fd` is a valid open directory fd, `name` is NUL-terminated, and `buf` has
        // `cap` writable bytes.
        let n = unsafe {
            libc::readlinkat(
                dir_fd,
                name.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "readlinkat ancestor symlink {} for TaskNullifierRegistry",
                    display_path.display()
                )
            });
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return Ok(std::ffi::OsString::from_vec(buf));
        }
        if cap >= 65_536 {
            bail!(
                "TaskNullifierRegistry: ancestor symlink target at {} exceeds 64 KiB",
                display_path.display()
            );
        }
        cap *= 2;
    }
}

#[cfg(unix)]
enum UnixWalkComp {
    Parent,
    Normal(std::ffi::OsString),
}

#[cfg(unix)]
fn push_path_comps_back(path: &Path, queue: &mut VecDeque<UnixWalkComp>) {
    for comp in path.components() {
        match comp {
            std::path::Component::RootDir | std::path::Component::CurDir => {}
            std::path::Component::ParentDir => queue.push_back(UnixWalkComp::Parent),
            std::path::Component::Normal(seg) => {
                queue.push_back(UnixWalkComp::Normal(seg.to_os_string()));
            }
            std::path::Component::Prefix(_) => {}
        }
    }
}

#[cfg(unix)]
fn push_path_comps_front(path: &Path, queue: &mut VecDeque<UnixWalkComp>) {
    let mut comps = Vec::new();
    for comp in path.components() {
        match comp {
            std::path::Component::RootDir | std::path::Component::CurDir => {}
            std::path::Component::ParentDir => comps.push(UnixWalkComp::Parent),
            std::path::Component::Normal(seg) => {
                comps.push(UnixWalkComp::Normal(seg.to_os_string()));
            }
            std::path::Component::Prefix(_) => {}
        }
    }
    for comp in comps.into_iter().rev() {
        queue.push_front(comp);
    }
}

#[cfg(unix)]
fn open_root_verified_dir_fd(euid: libc::uid_t, is_final: bool) -> Result<fs::File> {
    use std::os::fd::FromRawFd as _;

    let c_root = CString::new("/").expect("static '/' has no NUL");
    // SAFETY: `c_root` is a valid NUL-terminated path (`"/"`).
    let fd = unsafe {
        libc::open(
            c_root.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(err).context("open root directory '/' for TaskNullifierRegistry");
    }
    // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
    let root_file = unsafe { fs::File::from_raw_fd(fd) };
    verify_dir_fd_metadata(&root_file, Path::new("/"), euid, is_final)?;
    Ok(root_file)
}

/// [R7-N-M3 + R7-N-M4] Walks from `/` down to `parent` component-by-component via
/// `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`:
/// - Verifies EVERY strict ancestor above `parent` is owned by `euid` or `root` AND is either
///   non-group/world-writable (`mode & 0o022 == 0`) or sticky (`mode & 0o1000 != 0`), preventing
///   another local user from renaming/replacing `parent` and splitting the sidecar `flock`.
/// - Follows intermediate symlinks (such as macOS `/var -> private/var` and `/tmp -> private/tmp`)
///   ONLY when owned by `euid` or `root` inside an already-verified trusted directory, and verifies
///   every ancestor of the resolved target; ALWAYS rejects a symlink as the final `parent` dir.
/// - When `create_missing` is `true`, creates each missing directory component step-by-step with
///   `mkdirat(..., 0o700)` and immediately `fsync`s the containing parent directory (plus the new
///   directory itself after `fchmod(0o700)`) so every newly created directory entry is durable on
///   disk before returning.
/// - Verifies the final `parent` directory strictly satisfies `uid == euid || uid == 0` AND
///   `(mode & 0o022) == 0`.
#[cfg(unix)]
fn open_or_create_verified_dir_fd(parent: &Path, create_missing: bool) -> Result<fs::File> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };

    let abs_parent = if parent.is_absolute() {
        parent.to_path_buf()
    } else {
        std::env::current_dir()
            .context("determine current working directory for TaskNullifierRegistry")?
            .join(parent)
    };

    let mut queue = VecDeque::new();
    push_path_comps_back(&abs_parent, &mut queue);

    let mut cur_file = open_root_verified_dir_fd(euid, queue.is_empty())?;
    let mut cur_path = PathBuf::from("/");
    let mut symlinks_followed: usize = 0;

    while let Some(comp) = queue.pop_front() {
        let is_final = queue.is_empty();
        match comp {
            UnixWalkComp::Parent => {
                let c_dotdot = CString::new("..").expect("static '..' has no NUL");
                let next_path = cur_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("/"));
                // SAFETY: `cur_file` is an open directory fd and `c_dotdot` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c_dotdot.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    let err = std::io::Error::last_os_error();
                    return Err(err).with_context(|| {
                        format!(
                            "openat '..' from {} for TaskNullifierRegistry",
                            cur_path.display()
                        )
                    });
                }
                // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                let next_file = unsafe { fs::File::from_raw_fd(fd) };
                verify_dir_fd_metadata(&next_file, &next_path, euid, is_final)?;
                cur_file = next_file;
                cur_path = next_path;
            }
            UnixWalkComp::Normal(seg) => {
                let c_name = os_str_to_cstring(&seg, "directory path component")?;
                let next_path = cur_path.join(&seg);
                // SAFETY: `cur_file` is a verified open directory fd and `c_name` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c_name.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if fd >= 0 {
                    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                    let next_file = unsafe { fs::File::from_raw_fd(fd) };
                    verify_dir_fd_metadata(&next_file, &next_path, euid, is_final)?;
                    // [R8-NS-M6] Sync the containing parent directory EVEN on the existing-directory
                    // branch so a retry after an interrupted or failed parent `fsync` cannot skip
                    // the durability barrier for components left visible by an earlier attempt.
                    fsync_dir_fd(
                        cur_file.as_raw_fd(),
                        &cur_path,
                        "containing parent directory for existing component",
                    )?;
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                let open_err = std::io::Error::last_os_error();
                let errno = open_err.raw_os_error();

                if errno == Some(libc::ENOENT) {
                    if !create_missing {
                        return Err(open_err).with_context(|| {
                            format!(
                                "open verified parent directory {} with O_DIRECTORY|O_NOFOLLOW for TaskNullifierRegistry",
                                next_path.display()
                            )
                        });
                    }
                    // [R15-H2] Before creating any missing directory component, ensure the
                    // containing directory is NOT on volatile memory-backed storage (`tmpfs`/
                    // `ramfs`), since newly created descendants inherit that volatile filesystem.
                    #[cfg(target_os = "macos")]
                    verify_macos_mount_enforces_posix_permissions_on_fd(
                        cur_file.as_raw_fd(),
                        &cur_path,
                        "containing directory before creating persistent registry directory",
                        false,
                    )?;
                    #[cfg(target_os = "linux")]
                    {
                        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
                        if unsafe { libc::fstatfs(cur_file.as_raw_fd(), &mut sfs) } != 0 {
                            return Err(std::io::Error::last_os_error()).with_context(|| {
                                format!(
                                    "TaskNullifierRegistry: failed to fstatfs containing directory {} before mkdirat",
                                    cur_path.display()
                                )
                            });
                        }
                        if !linux_fs_type_is_trusted_persistent_local_posix(sfs.f_type as i64) {
                            bail!(
                                "TaskNullifierRegistry: refusing to create persistent registry directory under {} on volatile or non-persistent Linux filesystem (f_type=0x{:x})",
                                cur_path.display(),
                                sfs.f_type as u64
                            );
                        }
                    }
                    // Step-by-step durable `0o700` directory creation (`[R7-N-M4]`):
                    // SAFETY: `cur_file` is a verified open directory fd and `c_name` is NUL-terminated.
                    let mk_rc = unsafe { libc::mkdirat(cur_file.as_raw_fd(), c_name.as_ptr(), 0o700) };
                    let created_by_us = if mk_rc == 0 {
                        true
                    } else {
                        let mk_err = std::io::Error::last_os_error();
                        if mk_err.raw_os_error() == Some(libc::EEXIST) {
                            false
                        } else {
                            return Err(mk_err).with_context(|| {
                                format!(
                                    "create private 0o700 directory {} for TaskNullifierRegistry",
                                    next_path.display()
                                )
                            });
                        }
                    };

                    // [R7-N-M4 + R8-NS-M6] Durability barrier: persist the directory entry in its
                    // containing parent directory IMMEDIATELY before descending further — even on
                    // `EEXIST` races where an earlier attempt left the directory visible before
                    // completing its parent `fsync`.
                    fsync_dir_fd(
                        cur_file.as_raw_fd(),
                        &cur_path,
                        "containing parent directory after mkdirat",
                    )?;
                    #[cfg(test)]
                    if created_by_us {
                        REGISTRY_DIR_CREATE_PARENT_FSYNCS.fetch_add(1, Ordering::Relaxed);
                    }

                    let next_file = crate::pq::open_dir_after_mkdirat(
                        cur_file.as_raw_fd(),
                        &c_name,
                        &next_path,
                        euid,
                        created_by_us,
                    )?;
                    if created_by_us {
                        let meta = next_file.metadata().with_context(|| {
                            format!(
                                "fstat newly created directory {} for TaskNullifierRegistry",
                                next_path.display()
                            )
                        })?;
                        if !meta.file_type().is_dir() || meta.uid() != euid {
                            bail!(
                                "TaskNullifierRegistry: newly created directory {} has unexpected type/owner (uid {}, expected euid {euid})",
                                next_path.display(),
                                meta.uid()
                            );
                        }
                        // Enforce strict `0o700` on the open fd (clears any inherited setgid bit)
                        // and strip/verify no inherited extended ACLs (`[R12-NS-H1]`).
                        next_file
                            .set_permissions(fs::Permissions::from_mode(0o700))
                            .with_context(|| {
                                format!(
                                    "fchmod 0700 newly created directory {} for TaskNullifierRegistry",
                                    next_path.display()
                                )
                            })?;
                        clear_and_verify_no_unsafe_acl_on_fd(
                            next_file.as_raw_fd(),
                            &next_path,
                            "newly created directory",
                            true,
                        )?;
                        fsync_dir_fd(
                            next_file.as_raw_fd(),
                            &next_path,
                            "newly created directory",
                        )?;
                    }
                    verify_dir_fd_metadata(&next_file, &next_path, euid, is_final)?;
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                // Check whether `openat(..., O_DIRECTORY | O_NOFOLLOW)` failed because this
                // component is a symlink.
                if let Some(st) = fstatat_nofollow(cur_file.as_raw_fd(), &c_name)
                    .with_context(|| {
                        format!(
                            "fstatat directory component {} for TaskNullifierRegistry",
                            next_path.display()
                        )
                    })?
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFLNK
                {
                    if is_final {
                        bail!(
                            "TaskNullifierRegistry: refusing to open symlinked parent directory {}",
                            next_path.display()
                        );
                    }
                    if st.st_uid != euid && st.st_uid != 0 {
                        bail!(
                            "TaskNullifierRegistry: ancestor symlink {} is owned by uid {} (expected euid {euid} or root)",
                            next_path.display(),
                            st.st_uid
                        );
                    }
                    symlinks_followed += 1;
                    if symlinks_followed > MAX_ANCESTOR_SYMLINKS {
                        bail!(
                            "TaskNullifierRegistry: too many ancestor symlinks while resolving {}",
                            parent.display()
                        );
                    }
                    let link_target =
                        readlinkat_os_string(cur_file.as_raw_fd(), &c_name, &next_path)?;
                    let target_bytes = link_target.as_bytes();
                    if target_bytes.is_empty() {
                        bail!(
                            "TaskNullifierRegistry: ancestor symlink {} has empty target",
                            next_path.display()
                        );
                    }
                    let target_path = Path::new(&link_target);
                    push_path_comps_front(target_path, &mut queue);
                    if target_bytes[0] == b'/' {
                        cur_file = open_root_verified_dir_fd(euid, queue.is_empty())?;
                        cur_path = PathBuf::from("/");
                    }
                    continue;
                }

                return Err(open_err).with_context(|| {
                    format!(
                        "open verified {} directory {} with O_DIRECTORY|O_NOFOLLOW for TaskNullifierRegistry",
                        if is_final { "parent" } else { "ancestor" },
                        next_path.display()
                    )
                });
            }
        }
    }

    // Belt-and-suspenders final parent verification and durability barrier (handles `"/"`,
    // pre-existing final parent directories, and paths ending in `".."`).
    verify_dir_fd_metadata(&cur_file, &cur_path, euid, true)?;
    fsync_dir_fd(
        cur_file.as_raw_fd(),
        &cur_path,
        "final parent directory during initialization",
    )?;
    Ok(cur_file)
}

#[cfg(unix)]
fn fstatat_nofollow(
    dir_fd: std::os::fd::RawFd,
    name: &CString,
) -> std::io::Result<Option<libc::stat>> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is an open directory fd, `name` is NUL-terminated, `st` is valid writable memory.
    let rc = unsafe { libc::fstatat(dir_fd, name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) };
    if rc == 0 {
        Ok(Some(st))
    } else {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            Ok(None)
        } else {
            Err(err)
        }
    }
}

#[cfg(unix)]
fn validate_existing_file_stat(st: &libc::stat, label: &str, display_path: &Path) -> Result<()> {
    let ftype = st.st_mode & libc::S_IFMT;
    if ftype == libc::S_IFLNK {
        bail!(
            "TaskNullifierRegistry: refusing to open {label} symlink at {}",
            display_path.display()
        );
    }
    if ftype != libc::S_IFREG {
        bail!(
            "TaskNullifierRegistry: {label} path is not a regular file: {}",
            display_path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if st.st_uid != euid {
        bail!(
            "TaskNullifierRegistry: {label} at {} is owned by uid {} (expected euid {euid})",
            display_path.display(),
            st.st_uid
        );
    }
    let mode = st.st_mode & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "TaskNullifierRegistry: {label} at {} has group/world-writable mode {:04o} (must satisfy mode & 0o022 == 0)",
            display_path.display(),
            mode
        );
    }
    // [R9-NS-M1] Require a single hard link (`st_nlink == 1`) so two hard-linked paths to the
    // same registry or lock inode can never acquire separate filename-derived locks and split
    // the database on atomic rename.
    if st.st_nlink != 1 {
        bail!(
            "TaskNullifierRegistry: {label} at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
            display_path.display(),
            st.st_nlink
        );
    }
    Ok(())
}

/// [R10-NS-M1] Retained exclusive Unix sidecar `flock` guard along with its verified `(dev, ino)`
/// identity and directory-relative lock file name so pre-commit verification can detect if the
/// live `<db>.lock` pathname was unlinked, hard-linked, or replaced while the registry is open.
#[cfg(unix)]
#[derive(Debug)]
struct HeldRegistryFlock {
    file: fs::File,
    lock_name: CString,
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
impl Drop for HeldRegistryFlock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd as _;
        // Explicitly unlock the shared open file description before closing `self.file` so a
        // concurrent thread mid-`fork()` (before `execve()` closes `O_CLOEXEC` descriptors) cannot
        // momentarily keep the `flock` held across an immediate reopen.
        loop {
            // SAFETY: `self.file.as_raw_fd()` is a valid open file descriptor owned by `self`.
            let rc = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
            if rc == 0 {
                break;
            }
            if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                break;
            }
        }
    }
}

/// [R10-NS-M1] Verifies that the held lock file descriptor is still a single-link (`nlink == 1`),
/// euid-owned, non-group/world-writable regular file AND matches the live `fstatat(dir_fd,
/// lock_name, AT_SYMLINK_NOFOLLOW)` entry's `(dev, ino)` (and optional expected `(dev, ino)`).
#[cfg(unix)]
fn verify_held_registry_flock_at_dirfd(
    dir_fd: std::os::fd::RawFd,
    lock_file: &fs::File,
    lock_name: &CString,
    expected_dev_ino: Option<(u64, u64)>,
    db_path: &Path,
) -> Result<(u64, u64)> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::MetadataExt as _;

    let lock_path = registry_sidecar_lock_path(db_path)?;
    let fd_meta = lock_file.metadata().with_context(|| {
        format!(
            "fstat held TaskNullifierRegistry lock file at {}",
            lock_path.display()
        )
    })?;
    if !fd_meta.file_type().is_file() {
        bail!(
            "TaskNullifierRegistry: held lock file is not a regular file: {}",
            lock_path.display()
        );
    }
    if fd_meta.nlink() != 1 {
        bail!(
            "TaskNullifierRegistry: held lock file at {} has hard-link count {} (expected 1; lock inode was unlinked or hard-linked)",
            lock_path.display(),
            fd_meta.nlink()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if fd_meta.uid() != euid {
        bail!(
            "TaskNullifierRegistry: held lock file at {} is owned by uid {} (expected euid {euid})",
            lock_path.display(),
            fd_meta.uid()
        );
    }
    let fd_mode = fd_meta.mode() & 0o777;
    if (fd_mode & 0o022) != 0 {
        bail!(
            "TaskNullifierRegistry: held lock file at {} has group/world-writable mode {:04o}",
            lock_path.display(),
            fd_mode
        );
    }
    // [R12-NS-H1] Verify the held lock descriptor carries no extended/POSIX ACL.
    verify_no_unsafe_acl_on_fd(
        lock_file.as_raw_fd(),
        &lock_path,
        "held lock file",
        false,
        false,
    )?;

    let fd_dev = fd_meta.dev();
    let fd_ino = fd_meta.ino();
    if let Some((exp_dev, exp_ino)) = expected_dev_ino
        && (fd_dev != exp_dev || fd_ino != exp_ino)
    {
        bail!(
            "TaskNullifierRegistry: held lock file at {} changed inode identity (expected ({exp_dev}, {exp_ino}), got ({fd_dev}, {fd_ino}))",
            lock_path.display()
        );
    }

    let Some(path_st) = fstatat_nofollow(dir_fd, lock_name).with_context(|| {
        format!(
            "fstatat TaskNullifierRegistry lock file at {}",
            lock_path.display()
        )
    })?
    else {
        bail!(
            "TaskNullifierRegistry: lock file {} was unlinked while lock was held",
            lock_path.display()
        );
    };
    validate_existing_file_stat(&path_st, "lock file", &lock_path)?;

    let path_dev = path_st.st_dev as u64;
    let path_ino = path_st.st_ino as u64;
    if path_dev != fd_dev || path_ino != fd_ino {
        bail!(
            "TaskNullifierRegistry: lock file {} was replaced while lock was held \
             (held inode ({fd_dev}, {fd_ino}) != live sidecar inode ({path_dev}, {path_ino}))",
            lock_path.display()
        );
    }

    Ok((fd_dev, fd_ino))
}

/// Acquires an exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` on `<db>.lock` anchored to
/// `dir_fd` (`openat` with `O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC`, `0o600`), failing closed
/// if another process holds the lock, if the lock file is a symlink / foreign-owned / writable /
/// hard-linked, or if the lock pathname changed inode before `flock` completed.
#[cfg(unix)]
fn acquire_registry_flock_at_dirfd(
    dir_fd: std::os::fd::RawFd,
    lock_name: &CString,
    db_path: &Path,
) -> Result<HeldRegistryFlock> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

    let lock_path = registry_sidecar_lock_path(db_path)?;

    if let Some(st) = fstatat_nofollow(dir_fd, lock_name).with_context(|| {
        format!(
            "fstatat TaskNullifierRegistry lock file at {}",
            lock_path.display()
        )
    })? {
        validate_existing_file_stat(&st, "lock file", &lock_path)?;
    }

    // SAFETY: `dir_fd` is a verified open directory fd, `lock_name` is NUL-terminated,
    // and variadic `mode` is promoted to `libc::c_uint`.
    let fd = unsafe {
        libc::openat(
            dir_fd,
            lock_name.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "openat TaskNullifierRegistry lock file at {}",
                lock_path.display()
            )
        });
    }
    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
    let lock_file = unsafe { fs::File::from_raw_fd(fd) };

    let meta = lock_file.metadata().with_context(|| {
        format!(
            "fstat TaskNullifierRegistry lock file at {}",
            lock_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "TaskNullifierRegistry: lock file is not a regular file: {}",
            lock_path.display()
        );
    }
    if meta.nlink() != 1 {
        bail!(
            "TaskNullifierRegistry: lock file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
            lock_path.display(),
            meta.nlink()
        );
    }
    // SAFETY: `geteuid()` has no preconditions.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "TaskNullifierRegistry: lock file at {} is owned by uid {} (expected euid {euid})",
            lock_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "TaskNullifierRegistry: lock file at {} has group/world-writable mode {:04o}",
            lock_path.display(),
            mode
        );
    }
    // [R12-NS-H1] Reject any extended/POSIX ACL on existing or newly opened sidecar lock files.
    verify_no_unsafe_acl_on_fd(
        lock_file.as_raw_fd(),
        &lock_path,
        "lock file",
        false,
        false,
    )?;
    lock_file
        .set_permissions(fs::Permissions::from_mode(0o600))
        .with_context(|| {
            format!(
                "fchmod 0600 TaskNullifierRegistry lock file at {}",
                lock_path.display()
            )
        })?;

    loop {
        // SAFETY: `lock_file.as_raw_fd()` is a valid open file descriptor held in `TaskNullifierRegistry`.
        let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            break;
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if err.raw_os_error() == Some(libc::EWOULDBLOCK)
            || err.kind() == std::io::ErrorKind::WouldBlock
        {
            bail!(
                "TaskNullifierRegistry: lock file {} is already held exclusively by another process (refusing concurrent writers to {})",
                lock_path.display(),
                db_path.display()
            );
        }
        return Err(err).with_context(|| {
            format!(
                "acquire exclusive flock on TaskNullifierRegistry lock file {}",
                lock_path.display()
            )
        });
    }

    // [R10-NS-M1] Recheck `fstat(lock_fd)` (`nlink == 1`) AND compare `(dev, ino)` against the
    // live `fstatat(dir_fd, lock_name, AT_SYMLINK_NOFOLLOW)` entry AFTER acquiring `flock`.
    let (dev, ino) =
        verify_held_registry_flock_at_dirfd(dir_fd, &lock_file, lock_name, None, db_path)?;

    Ok(HeldRegistryFlock {
        file: lock_file,
        lock_name: lock_name.clone(),
        dev,
        ino,
    })
}

/// [R11-NS-H1] Short-lived exclusive `flock(LOCK_EX)` held on a fresh open-file-description of the
/// verified parent directory inode (`openat(dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)`).
///
/// Serializes BOTH:
/// 1. `open_or_create_bound_internal` (acquiring `<db>.lock` + verifying sidecar identity + reading
///    the DB snapshot), AND
/// 2. `write_registry_atomic_at_dirfd`'s final `(recheck target + recheck live sidecar nlink==1 &
///    (dev, ino) + renameat + fsync(dir_fd))`
/// so no opener can slip between a writer's sidecar-identity check and `renameat` if the sidecar
/// pathname is replaced externally.
#[cfg(unix)]
struct ParentDirFlockGuard {
    file: fs::File,
}

#[cfg(unix)]
impl ParentDirFlockGuard {
    fn acquire(dir_fd: std::os::fd::RawFd, display_path: &Path) -> Result<Self> {
        use std::os::fd::{AsRawFd as _, FromRawFd as _};

        // SAFETY: `dir_fd` is a verified open directory fd and `c"."` is NUL-terminated.
        let lock_fd = unsafe {
            libc::openat(
                dir_fd,
                c".".as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if lock_fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(err).with_context(|| {
                format!(
                    "openat parent directory lock fd for TaskNullifierRegistry at {}",
                    display_path.display()
                )
            });
        }
        // SAFETY: `lock_fd` was just returned by `openat` and is exclusively owned here.
        let file = unsafe { fs::File::from_raw_fd(lock_fd) };
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open directory fd owned by `file`.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc == 0 {
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err).with_context(|| {
                format!(
                    "acquire exclusive parent-directory flock for TaskNullifierRegistry at {}",
                    display_path.display()
                )
            });
        }
        Ok(Self { file })
    }
}

#[cfg(unix)]
impl Drop for ParentDirFlockGuard {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd as _;
        loop {
            // SAFETY: `self.file.as_raw_fd()` is a valid open directory fd owned by `self`.
            let rc = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
            if rc == 0 {
                break;
            }
            if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                break;
            }
        }
    }
}

/// [R10-NS-H1] Portable exclusive non-blocking sidecar lock (`std::fs::File::try_lock`) on
/// `<db>.lock` (unit-tested helper; persistent non-Unix registries fail closed with `Unsupported`).
#[cfg(test)]
fn acquire_registry_std_try_lock(db_path: &Path) -> Result<fs::File> {
    let lock_path = sidecar_lock_path(db_path);
    match fs::symlink_metadata(&lock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "TaskNullifierRegistry: refusing to open lock file symlink at {}",
                    lock_path.display()
                );
            }
            if !meta.file_type().is_file() {
                bail!(
                    "TaskNullifierRegistry: lock file path is not a regular file: {}",
                    lock_path.display()
                );
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "stat TaskNullifierRegistry lock file at {}",
                    lock_path.display()
                )
            });
        }
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let lock_file = opts.open(&lock_path).with_context(|| {
        format!(
            "open TaskNullifierRegistry lock file at {}",
            lock_path.display()
        )
    })?;
    let meta = lock_file.metadata().with_context(|| {
        format!(
            "stat TaskNullifierRegistry lock file at {}",
            lock_path.display()
        )
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "TaskNullifierRegistry: lock file is not a regular file: {}",
            lock_path.display()
        );
    }

    match lock_file.try_lock() {
        Ok(()) => Ok(lock_file),
        Err(fs::TryLockError::WouldBlock) => {
            bail!(
                "TaskNullifierRegistry: lock file {} is already held exclusively by another process (refusing concurrent writers to {})",
                lock_path.display(),
                db_path.display()
            );
        }
        Err(fs::TryLockError::Error(err)) => Err(err).with_context(|| {
            format!(
                "acquire exclusive lock on TaskNullifierRegistry lock file {}",
                lock_path.display()
            )
        }),
    }
}

#[cfg(unix)]
fn read_bounded_registry_file_at_dirfd(
    dir_fd: std::os::fd::RawFd,
    target_name: &CString,
    display_path: &Path,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::MetadataExt as _;

    // SAFETY: `dir_fd` is a verified open directory fd and `target_name` is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            dir_fd,
            target_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        if err.raw_os_error() == Some(libc::ELOOP) {
            bail!(
                "TaskNullifierRegistry: refusing to open symlink at {}",
                display_path.display()
            );
        }
        return Err(err).with_context(|| {
            format!("openat TaskNullifierRegistry at {}", display_path.display())
        });
    }
    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
    let file = unsafe { fs::File::from_raw_fd(fd) };
    let meta = file.metadata().with_context(|| {
        format!("fstat TaskNullifierRegistry at {}", display_path.display())
    })?;
    if !meta.file_type().is_file() {
        bail!(
            "TaskNullifierRegistry: path is not a regular file: {}",
            display_path.display()
        );
    }
    // [R9-NS-M1] Verify the opened registry inode has a single hard link (`st_nlink == 1`).
    if meta.nlink() != 1 {
        bail!(
            "TaskNullifierRegistry: existing DB at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
            display_path.display(),
            meta.nlink()
        );
    }
    // SAFETY: `geteuid()` has no preconditions.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        bail!(
            "TaskNullifierRegistry: existing DB at {} is owned by uid {} (expected euid {euid})",
            display_path.display(),
            meta.uid()
        );
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        bail!(
            "TaskNullifierRegistry: existing DB at {} has group/world-writable mode {:04o} (must satisfy mode & 0o022 == 0)",
            display_path.display(),
            mode
        );
    }
    // [R12-NS-H1] Reject existing registry DB files carrying any extended/POSIX ACL.
    verify_no_unsafe_acl_on_fd(
        file.as_raw_fd(),
        display_path,
        "existing DB",
        false,
        false,
    )?;
    if meta.len() > max_bytes as u64 {
        bail!(
            "TaskNullifierRegistry at {} exceeds maximum allowed size ({} > {max_bytes} bytes)",
            display_path.display(),
            meta.len()
        );
    }

    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("read TaskNullifierRegistry at {}", display_path.display()))?;
    if bytes.len() > max_bytes {
        bail!(
            "TaskNullifierRegistry at {} exceeds maximum allowed size ({max_bytes} bytes)",
            display_path.display()
        );
    }
    Ok(Some(bytes))
}

/// Verifier-side persistent uniqueness registry enforcing that no `(task_id, account_nullifier_sha384)`
/// pair can be accepted more than once (blocks multi-submission Sybil attacks per task).
#[derive(Debug)]
pub struct TaskNullifierRegistry {
    state: Mutex<RegistryState>,
    path: Option<PathBuf>,
    signing_key_fingerprint_sha384: Option<String>,
    epoch: Option<String>,
    max_tasks: usize,
    max_total_entries: usize,
    max_tasks_per_account: usize,
    max_db_file_bytes: usize,
    #[cfg(unix)]
    dir_fd: Option<fs::File>,
    #[cfg(unix)]
    target_file_name: Option<CString>,
    #[cfg(unix)]
    held_lock: Option<HeldRegistryFlock>,
    #[cfg(test)]
    fail_post_rename_sync: bool,
}

impl Default for TaskNullifierRegistry {
    fn default() -> Self {
        Self::new_in_memory()
    }
}

impl TaskNullifierRegistry {
    /// Creates an ephemeral in-memory registry (no disk persistence).
    pub fn new_in_memory() -> Self {
        Self {
            state: Mutex::new(RegistryState::default()),
            path: None,
            signing_key_fingerprint_sha384: None,
            epoch: None,
            max_tasks: MAX_NULLIFIER_TASKS,
            max_total_entries: MAX_NULLIFIER_TOTAL_ENTRIES,
            max_tasks_per_account: MAX_NULLIFIER_TASKS_PER_ACCOUNT,
            max_db_file_bytes: MAX_NULLIFIER_DB_FILE_BYTES,
            #[cfg(unix)]
            dir_fd: None,
            #[cfg(unix)]
            target_file_name: None,
            #[cfg(unix)]
            held_lock: None,
            #[cfg(test)]
            fail_post_rename_sync: false,
        }
    }

    #[cfg(test)]
    fn with_limits(mut self, max_tasks: usize, max_total_entries: usize) -> Self {
        self.max_tasks = max_tasks;
        self.max_total_entries = max_total_entries;
        self
    }

    #[cfg(test)]
    fn with_per_account_limit(mut self, max_tasks_per_account: usize) -> Self {
        self.max_tasks_per_account = max_tasks_per_account;
        self
    }

    #[cfg(test)]
    fn with_max_file_bytes(mut self, max_db_file_bytes: usize) -> Self {
        self.max_db_file_bytes = max_db_file_bytes;
        self
    }

    #[cfg(test)]
    fn with_fail_post_rename_sync(mut self, fail: bool) -> Self {
        self.fail_post_rename_sync = fail;
        self
    }

    /// Returns the persisted/configured verifier signing key fingerprint bound to this registry, if any.
    pub fn signing_key_fingerprint_sha384(&self) -> Option<&str> {
        self.signing_key_fingerprint_sha384.as_deref()
    }

    /// Returns the persisted/configured nullifier epoch bound to this registry, if any.
    pub fn epoch(&self) -> Option<&str> {
        self.epoch.as_deref()
    }

    /// [R6-N-M11] Validates that this registry's persisted/configured identity binding matches
    /// the verifier's active `(signing_key_fingerprint_sha384, epoch)` before serving connections.
    ///
    /// - Rejects empty/whitespace `signing_key_fingerprint_sha384` or `epoch`.
    /// - If this registry has a bound `signing_key_fingerprint_sha384` or `epoch`, fails closed
    ///   unless BOTH match the verifier's active serving values.
    /// - If this is a persistent (disk-backed) registry missing either binding field, fails closed
    ///   so an unbound persistent database cannot be silently attached to an arbitrary verifier key
    ///   or epoch (open with [`Self::open_or_create_bound`] or [`Self::migrate_legacy_binding`]).
    /// - Unbound ephemeral in-memory registries created via [`Self::new_in_memory`] pass cleanly.
    pub fn verify_binding(
        &self,
        signing_key_fingerprint_sha384: &str,
        epoch: &str,
    ) -> Result<()> {
        if signing_key_fingerprint_sha384.trim().is_empty() {
            bail!("TaskNullifierRegistry::verify_binding: signing_key_fingerprint_sha384 must not be empty");
        }
        if epoch.trim().is_empty() {
            bail!("TaskNullifierRegistry::verify_binding: epoch must not be empty");
        }
        if let Some(bound_fp) = self.signing_key_fingerprint_sha384.as_deref()
            && bound_fp != signing_key_fingerprint_sha384
        {
            bail!(
                "TaskNullifierRegistry binding mismatch: registry is bound to signing_key_fingerprint_sha384={bound_fp:?}, \
                 but verifier is serving with {signing_key_fingerprint_sha384:?}"
            );
        }
        if let Some(bound_epoch) = self.epoch.as_deref()
            && bound_epoch != epoch
        {
            bail!(
                "TaskNullifierRegistry binding mismatch: registry is bound to epoch={bound_epoch:?}, \
                 but verifier is configured with epoch={epoch:?}"
            );
        }
        if let Some(path) = self.path.as_deref()
            && (self.signing_key_fingerprint_sha384.is_none() || self.epoch.is_none())
        {
            bail!(
                "TaskNullifierRegistry at {} is a persistent registry missing required key/epoch binding \
                 (signing_key_fingerprint_sha384={:?}, epoch={:?}); open via open_or_create_bound() or migrate_legacy_binding()",
                path.display(),
                self.signing_key_fingerprint_sha384,
                self.epoch
            );
        }
        Ok(())
    }

    /// Opens an existing JSON registry file at `path`, or atomically creates an empty `0o600`
    /// registry file if `path` does not yet exist (backward-compatible unbound wrapper around
    /// [`Self::open_or_create_bound`]).
    pub fn open_or_create(path: &Path) -> Result<Self> {
        Self::open_or_create_bound(path, None, None)
    }

    /// Opens an existing JSON registry file at `path`, or atomically creates an empty `0o600`
    /// registry file bound to optional `(signing_key_fingerprint_sha384, epoch)` metadata.
    ///
    /// - If an existing DB stores a `signing_key_fingerprint_sha384` or `epoch` and the caller
    ///   supplies a different value, FAILS CLOSED (preventing silent cross-key / cross-epoch DB reuse).
    /// - [R6-N-H3] Automatically adopts a new binding ONLY on empty legacy/unbound registries
    ///   (`total_entries == 0`). Populated legacy unbound registries are REJECTED and require an
    ///   explicit operator-verified call to [`Self::migrate_legacy_binding`].
    /// - On Unix, opens the verified parent directory FD (`O_DIRECTORY | O_NOFOLLOW`, owned by euid
    ///   or root, `mode & 0o022 == 0`) ONCE, retains it inside [`TaskNullifierRegistry`], acquires
    ///   an exclusive non-blocking `flock` on `<path>.lock` relative to `dir_fd`, verifies `fstat`
    ///   (`uid == euid` and `mode & 0o022 == 0`) on existing DB files before parsing, and performs
    ///   all subsequent temp-file writes, atomic renames, and `fsync(dir_fd)` calls relative to
    ///   that locked dirfd.
    pub fn open_or_create_bound(
        path: &Path,
        signing_key_fingerprint_sha384: Option<&str>,
        epoch: Option<&str>,
    ) -> Result<Self> {
        Self::open_or_create_bound_internal(
            path,
            signing_key_fingerprint_sha384,
            epoch,
            false,
            false,
        )
    }

    /// [R6-N-H3] Explicitly migrates an existing populated legacy/unbound registry file at `path`
    /// to be durably bound to `(signing_key_fingerprint_sha384, epoch)`.
    ///
    /// Operators MUST only call this after independently verifying that the historical entries in
    /// `path` were generated under `signing_key_fingerprint_sha384` and `epoch`. Fails closed if
    /// `path` does not exist, if either binding field is empty, or if `path` already stores a
    /// conflicting `signing_key_fingerprint_sha384` or `epoch`.
    pub fn migrate_legacy_binding(
        path: &Path,
        signing_key_fingerprint_sha384: &str,
        epoch: &str,
    ) -> Result<Self> {
        if signing_key_fingerprint_sha384.trim().is_empty() {
            bail!("TaskNullifierRegistry::migrate_legacy_binding: signing_key_fingerprint_sha384 must not be empty");
        }
        if epoch.trim().is_empty() {
            bail!("TaskNullifierRegistry::migrate_legacy_binding: epoch must not be empty");
        }
        Self::open_or_create_bound_internal(
            path,
            Some(signing_key_fingerprint_sha384),
            Some(epoch),
            true,
            true,
        )
    }

    fn open_or_create_bound_internal(
        path: &Path,
        signing_key_fingerprint_sha384: Option<&str>,
        epoch: Option<&str>,
        allow_populated_legacy_migration: bool,
        require_existing: bool,
    ) -> Result<Self> {
        #[cfg(not(unix))]
        {
            let _ = (
                signing_key_fingerprint_sha384,
                epoch,
                allow_populated_legacy_migration,
                require_existing,
            );
            Err(unsupported_non_unix_registry_err(path, "open or create"))
        }

        #[cfg(unix)]
        {
        if signing_key_fingerprint_sha384.is_some_and(|s| s.trim().is_empty()) {
            bail!("TaskNullifierRegistry: signing_key_fingerprint_sha384 must not be empty");
        }
        if epoch.is_some_and(|s| s.trim().is_empty()) {
            bail!("TaskNullifierRegistry: epoch must not be empty");
        }
        // [R12-NS-M2] Reject directory-form paths (trailing `/`, `.`, `..`, empty, NUL) BEFORE
        // touching the filesystem or deriving the sidecar lockfile.
        let file_name = validate_registry_db_path(path)?;
        let _validated_lock_path = registry_sidecar_lock_path(path)?;

        // Pre-validate target path BEFORE creating parent directories or opening `<path>.lock`.
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    bail!(
                        "TaskNullifierRegistry: refusing to open symlink at {}",
                        path.display()
                    );
                }
                if !meta.file_type().is_file() {
                    bail!(
                        "TaskNullifierRegistry: path is not a regular file: {}",
                        path.display()
                    );
                }
                {
                    use std::os::unix::fs::MetadataExt as _;
                    if meta.nlink() != 1 {
                        bail!(
                            "TaskNullifierRegistry: registry file at {} has hard-link count {} (expected 1; refusing hard-linked inode)",
                            path.display(),
                            meta.nlink()
                        );
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if require_existing {
                    bail!(
                        "TaskNullifierRegistry::migrate_legacy_binding: registry file does not exist at {}",
                        path.display()
                    );
                }
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("stat TaskNullifierRegistry at {}", path.display())
                });
            }
        }

        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };

        let (dir_fd_file, target_file_name, held_lock, raw_opt) = {
            use std::os::fd::AsRawFd as _;
            // [R7-N-M3 + R7-N-M4] Verify every existing ancestor from `/` down to `parent`,
            // create any missing parent directories step-by-step (`0o700`) with immediate
            // containing-parent `fsync`, and return the locked-in `O_DIRECTORY | O_NOFOLLOW` fd.
            let dir_file = open_or_create_verified_dir_fd(parent, !require_existing)?;
            let dir_raw_fd = dir_file.as_raw_fd();
            let target_cstr = os_str_to_cstring(file_name, "registry file name")?;

            let mut lock_os = file_name.to_os_string();
            lock_os.push(".lock");
            let lock_cstr = os_str_to_cstring(&lock_os, "registry lock file name")?;

            // [R11-NS-H1] Hold short-lived exclusive parent-directory flock across target check,
            // sidecar lock acquisition + identity verification, and DB snapshot read so no
            // concurrent writer can slip between its sidecar check and `renameat`.
            let _parent_dir_lock = ParentDirFlockGuard::acquire(dir_raw_fd, parent)?;

            // Re-validate any pre-existing target file relative to dir_fd BEFORE creating lock file.
            if let Some(st) = fstatat_nofollow(dir_raw_fd, &target_cstr)
                .with_context(|| format!("fstatat TaskNullifierRegistry at {}", path.display()))?
            {
                validate_existing_file_stat(&st, "registry file", path)?;
            }

            let held_lock = Some(acquire_registry_flock_at_dirfd(dir_raw_fd, &lock_cstr, path)?);

            let raw_opt = read_bounded_registry_file_at_dirfd(
                dir_raw_fd,
                &target_cstr,
                path,
                MAX_NULLIFIER_DB_FILE_BYTES,
            )?;
            drop(_parent_dir_lock);
            (Some(dir_file), Some(target_cstr), held_lock, raw_opt)
        };

        let (
            entries,
            total_entries,
            account_quota_counts,
            effective_fp,
            effective_epoch,
            needs_persist,
        ) = match raw_opt {
            Some(raw) => {
                let (parsed, account_quota_counts, stored_fp, stored_epoch) =
                    match serde_json::from_slice::<TaskNullifierDbOnDisk>(&raw).with_context(
                        || format!("parse TaskNullifierRegistry JSON at {}", path.display()),
                    )? {
                        TaskNullifierDbOnDisk::V2(db) => (
                            db.entries,
                            db.account_quota_counts,
                            db.signing_key_fingerprint_sha384,
                            db.epoch,
                        ),
                        TaskNullifierDbOnDisk::Legacy(entries) => {
                            (entries, BTreeMap::new(), None, None)
                        }
                    };

                if stored_fp.as_deref().is_some_and(|s| s.trim().is_empty()) {
                    bail!(
                        "TaskNullifierRegistry at {} contains empty signing_key_fingerprint_sha384",
                        path.display()
                    );
                }
                if stored_epoch.as_deref().is_some_and(|s| s.trim().is_empty()) {
                    bail!(
                        "TaskNullifierRegistry at {} contains empty epoch",
                        path.display()
                    );
                }

                // [A3-H1] Fail closed on signing_key_fingerprint_sha384 or epoch mismatch!
                if let (Some(stored), Some(expected)) =
                    (stored_fp.as_deref(), signing_key_fingerprint_sha384)
                    && stored != expected
                {
                    bail!(
                        "TaskNullifierRegistry at {} is bound to signing_key_fingerprint_sha384={stored:?}, refusing to open with mismatched fingerprint {expected:?}",
                        path.display()
                    );
                }
                if let (Some(stored), Some(expected)) = (stored_epoch.as_deref(), epoch)
                    && stored != expected
                {
                    bail!(
                        "TaskNullifierRegistry at {} is bound to epoch={stored:?}, refusing to open with mismatched epoch {expected:?}",
                        path.display()
                    );
                }

                if parsed.len() > MAX_NULLIFIER_TASKS {
                    bail!(
                        "TaskNullifierRegistry at {} exceeds maximum task count ({} > {MAX_NULLIFIER_TASKS})",
                        path.display(),
                        parsed.len()
                    );
                }
                // [R6-N-L2 + R13-L3] Normalize/prune empty task arrays AND canonicalize/deduplicate
                // any legacy uppercase SHA-384 hex digests BEFORE computing `total_entries` and
                // cached `serialized_bytes` so exact byte-delta accounting, pre-rename rollback,
                // and backend digest identity remain strictly invariant.
                let mut normalized_legacy_digests = false;
                let mut normalized_entries: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                for (task_id, seen) in parsed {
                    if task_id.is_empty() {
                        bail!(
                            "TaskNullifierRegistry at {} contains empty task_id",
                            path.display()
                        );
                    }
                    if seen.is_empty() {
                        continue;
                    }
                    let mut canon_set: BTreeSet<String> = BTreeSet::new();
                    for raw_digest in seen {
                        let (canon, changed) =
                            normalize_legacy_sha384_hex(&raw_digest, "nullifier_sha384", path)?;
                        let inserted = canon_set.insert(canon);
                        if changed || !inserted {
                            normalized_legacy_digests = true;
                        }
                    }
                    if !canon_set.is_empty() {
                        normalized_entries.insert(task_id, canon_set);
                    }
                }
                let parsed = normalized_entries;

                let total_entries = parsed
                    .values()
                    .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
                    .ok_or_else(|| anyhow!("TaskNullifierRegistry entry count overflow"))?;
                if total_entries > MAX_NULLIFIER_TOTAL_ENTRIES {
                    bail!(
                        "TaskNullifierRegistry at {} exceeds maximum total entries ({total_entries} > {MAX_NULLIFIER_TOTAL_ENTRIES})",
                        path.display()
                    );
                }
                if account_quota_counts.len() > MAX_NULLIFIER_TOTAL_ENTRIES {
                    bail!(
                        "TaskNullifierRegistry at {} exceeds maximum account quota key count ({} > {MAX_NULLIFIER_TOTAL_ENTRIES})",
                        path.display(),
                        account_quota_counts.len()
                    );
                }
                let mut normalized_quotas: BTreeMap<String, usize> = BTreeMap::new();
                for (qkey, cnt) in account_quota_counts {
                    if qkey.is_empty() {
                        bail!(
                            "TaskNullifierRegistry at {} contains empty account quota key",
                            path.display()
                        );
                    }
                    let (canon_qkey, changed) =
                        normalize_legacy_sha384_hex(&qkey, "account_quota_key", path)?;
                    if changed {
                        normalized_legacy_digests = true;
                    }
                    if cnt == 0 {
                        continue;
                    }
                    if cnt > MAX_NULLIFIER_TASKS_PER_ACCOUNT {
                        bail!(
                            "TaskNullifierRegistry at {} exceeds maximum per-account task cap ({cnt} > {MAX_NULLIFIER_TASKS_PER_ACCOUNT})",
                            path.display()
                        );
                    }
                    let merged = normalized_quotas
                        .get(&canon_qkey)
                        .copied()
                        .unwrap_or(0)
                        .checked_add(cnt)
                        .ok_or_else(|| anyhow!("TaskNullifierRegistry account quota count overflow"))?;
                    if merged > MAX_NULLIFIER_TASKS_PER_ACCOUNT {
                        bail!(
                            "TaskNullifierRegistry at {} exceeds maximum per-account task cap ({merged} > {MAX_NULLIFIER_TASKS_PER_ACCOUNT})",
                            path.display()
                        );
                    }
                    if normalized_quotas.insert(canon_qkey, merged).is_some() {
                        normalized_legacy_digests = true;
                    }
                }
                let account_quota_counts = normalized_quotas;

                let effective_fp = stored_fp
                    .clone()
                    .or_else(|| signing_key_fingerprint_sha384.map(str::to_owned));
                let effective_epoch = stored_epoch
                    .clone()
                    .or_else(|| epoch.map(str::to_owned));
                let adopted_new_binding =
                    effective_fp != stored_fp || effective_epoch != stored_epoch;

                // [R6-N-H3] Auto-bind ONLY empty legacy/unbound registries (`total_entries == 0`).
                // Populated legacy unbound registries require explicit operator migration after
                // confirming the historical verifier signing key & epoch!
                if adopted_new_binding
                    && !allow_populated_legacy_migration
                    && (total_entries > 0 || !account_quota_counts.is_empty())
                {
                    bail!(
                        "TaskNullifierRegistry at {} is a populated legacy/unbound registry ({total_entries} entries) \
                         missing persisted key/epoch binding (stored_fp={stored_fp:?}, stored_epoch={stored_epoch:?}); \
                         refusing to auto-bind in open_or_create_bound(). Verify the historical signing key & epoch \
                         and explicitly migrate via TaskNullifierRegistry::migrate_legacy_binding().",
                        path.display()
                    );
                }

                (
                    parsed,
                    total_entries,
                    account_quota_counts,
                    effective_fp,
                    effective_epoch,
                    adopted_new_binding || normalized_legacy_digests,
                )
            }
            None => {
                if require_existing {
                    bail!(
                        "TaskNullifierRegistry::migrate_legacy_binding: registry file does not exist at {}",
                        path.display()
                    );
                }
                (
                    BTreeMap::new(),
                    0,
                    BTreeMap::new(),
                    signing_key_fingerprint_sha384.map(str::to_owned),
                    epoch.map(str::to_owned),
                    true,
                )
            }
        };

        let serialized_bytes = compute_serialized_registry_bytes(
            &entries,
            &account_quota_counts,
            effective_fp.as_deref(),
            effective_epoch.as_deref(),
        );
        if serialized_bytes > MAX_NULLIFIER_DB_FILE_BYTES {
            bail!(
                "TaskNullifierRegistry at {} serialized size ({serialized_bytes} bytes) exceeds MAX_NULLIFIER_DB_FILE_BYTES ({MAX_NULLIFIER_DB_FILE_BYTES})",
                path.display()
            );
        }

        let reg = Self {
            state: Mutex::new(RegistryState {
                entries,
                total_entries,
                account_quota_counts,
                serialized_bytes,
            }),
            path: Some(path.to_path_buf()),
            signing_key_fingerprint_sha384: effective_fp,
            epoch: effective_epoch,
            max_tasks: MAX_NULLIFIER_TASKS,
            max_total_entries: MAX_NULLIFIER_TOTAL_ENTRIES,
            max_tasks_per_account: MAX_NULLIFIER_TASKS_PER_ACCOUNT,
            max_db_file_bytes: MAX_NULLIFIER_DB_FILE_BYTES,
            dir_fd: dir_fd_file,
            target_file_name,
            held_lock,
            #[cfg(test)]
            fail_post_rename_sync: false,
        };

        if needs_persist {
            let guard = reg
                .state
                .lock()
                .map_err(|_| anyhow!("TaskNullifierRegistry mutex poisoned"))?;
            match reg.persist_locked(&guard) {
                PersistOutcome::Persisted => {}
                PersistOutcome::PreRenameFailure(err)
                | PersistOutcome::IndeterminatePostRename(err) => return Err(err),
            }
        }

        Ok(reg)
        }
    }

    fn persist_locked(&self, state: &RegistryState) -> PersistOutcome {
        let Some(path) = self.path.as_deref() else {
            return PersistOutcome::Persisted;
        };
        #[cfg(not(unix))]
        {
            let _ = state;
            PersistOutcome::PreRenameFailure(unsupported_non_unix_registry_err(path, "persist"))
        }
        #[cfg(unix)]
        {
        let bytes = match serialize_registry_payload(
            &state.entries,
            &state.account_quota_counts,
            self.signing_key_fingerprint_sha384.as_deref(),
            self.epoch.as_deref(),
        ) {
            Ok(b) => b,
            Err(e) => return PersistOutcome::PreRenameFailure(e),
        };
        if bytes.len() > self.max_db_file_bytes {
            return PersistOutcome::PreRenameFailure(anyhow!(
                "TaskNullifierRegistry serialized size ({} bytes) exceeds max_db_file_bytes ({})",
                bytes.len(),
                self.max_db_file_bytes
            ));
        }

        #[cfg(test)]
        let force_post_rename_fail = self.fail_post_rename_sync;
        #[cfg(not(test))]
        let force_post_rename_fail = false;

        {
            use std::os::fd::AsRawFd as _;
            let (Some(dir_file), Some(target_cstr), Some(held_lock)) = (
                self.dir_fd.as_ref(),
                self.target_file_name.as_ref(),
                self.held_lock.as_ref(),
            ) else {
                return PersistOutcome::PreRenameFailure(anyhow!(
                    "TaskNullifierRegistry missing retained dir_fd or lock for {}",
                    path.display()
                ));
            };
            write_registry_atomic_at_dirfd(
                dir_file.as_raw_fd(),
                target_cstr,
                held_lock,
                path,
                &bytes,
                force_post_rename_fail,
            )
        }
        }
    }

    /// [R6-N-M3] Strictly membership- and account-independent pre-authentication capacity check.
    ///
    /// Checks ONLY global task-count, total-entry, and serialized byte-size headroom for `task_id`
    /// WITHOUT inspecting whether any candidate `(task_id, nullifier)` or `account_quota_key` is
    /// already present — ensuring seen and unseen credentials are 100% indistinguishable before
    /// upstream authentication (HTTP 2xx / WS 101).
    pub fn check_capacity_pre_auth(&self, task_id: &str) -> Result<()> {
        if task_id.is_empty() {
            bail!("TaskNullifierRegistry: task_id must not be empty");
        }

        let guard = self
            .state
            .lock()
            .map_err(|_| anyhow!("TaskNullifierRegistry mutex poisoned"))?;

        let is_new_task = !guard.entries.contains_key(task_id);
        if is_new_task && guard.entries.len() >= self.max_tasks {
            bail!(
                "TaskNullifierRegistry: maximum task capacity reached ({})",
                self.max_tasks
            );
        }
        if guard.total_entries >= self.max_total_entries {
            bail!(
                "TaskNullifierRegistry: maximum total entry capacity reached ({})",
                self.max_total_entries
            );
        }

        let entry_delta = if let Some(existing) = guard.entries.get(task_id) {
            if existing.is_empty() {
                SHA384_HEX_JSON_LEN
            } else {
                1usize.saturating_add(SHA384_HEX_JSON_LEN)
            }
        } else {
            let sep = usize::from(!guard.entries.is_empty());
            sep.saturating_add(json_encoded_str_len(task_id))
                .saturating_add(SHA384_HEX_JSON_LEN)
                .saturating_add(3)
        };
        let projected_bytes = guard.serialized_bytes.saturating_add(entry_delta);
        if projected_bytes > self.max_db_file_bytes {
            bail!(
                "TaskNullifierRegistry: projected serialized size ({projected_bytes} bytes) exceeds maximum ({} bytes)",
                self.max_db_file_bytes
            );
        }

        Ok(())
    }

    /// [R6-N-M3] Read-only membership-independent capacity check verifying whether inserting a
    /// new entry `(task_id, account_nullifier_sha384, account_quota_key)` fits within global task,
    /// total entry, per-account task, and exact serialized file-size limits without mutating state
    /// or short-circuiting on existing `(task_id, account_nullifier_sha384)` membership.
    pub fn check_capacity_for_new_entry(
        &self,
        task_id: &str,
        account_nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<()> {
        if task_id.is_empty() {
            bail!("TaskNullifierRegistry: task_id must not be empty");
        }
        validate_canonical_sha384_hex(account_nullifier_sha384, "nullifier_sha384")?;
        if let Some(qkey) = account_quota_key {
            validate_canonical_sha384_hex(qkey, "account_quota_key")?;
        }

        let guard = self
            .state
            .lock()
            .map_err(|_| anyhow!("TaskNullifierRegistry mutex poisoned"))?;

        self.projected_registry_bytes(
            &guard,
            task_id,
            account_nullifier_sha384,
            account_quota_key,
        )?;
        Ok(())
    }

    /// Apply identical limits under the caller's lock without probing nullifier membership.
    fn projected_registry_bytes(
        &self,
        guard: &RegistryState,
        task_id: &str,
        account_nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<usize> {
        let is_new_task = !guard.entries.contains_key(task_id);
        if is_new_task && guard.entries.len() >= self.max_tasks {
            bail!(
                "TaskNullifierRegistry: maximum task capacity reached ({})",
                self.max_tasks
            );
        }
        if guard.total_entries >= self.max_total_entries {
            bail!(
                "TaskNullifierRegistry: maximum total entry capacity reached ({})",
                self.max_total_entries
            );
        }
        if let Some(qkey) = account_quota_key {
            let acct_count = guard.account_quota_counts.get(qkey);
            // Persisted quota keys can outnumber entries in a legacy snapshot.
            if acct_count.is_none() && guard.account_quota_counts.len() >= self.max_total_entries {
                bail!(
                    "TaskNullifierRegistry: maximum account quota key count reached ({})",
                    self.max_total_entries
                );
            }
            if acct_count.is_some_and(|&count| count >= self.max_tasks_per_account) {
                bail!(
                    "TaskNullifierRegistry: per-account task capacity reached ({})",
                    self.max_tasks_per_account
                );
            }
        }
        // [A3-L15] Enforce exact serialized compact JSON byte limit pre-send.
        let delta = exact_candidate_serialized_byte_delta(
            guard,
            task_id,
            account_nullifier_sha384,
            account_quota_key,
        );
        let projected_bytes = guard.serialized_bytes.saturating_add(delta);
        if projected_bytes > self.max_db_file_bytes {
            bail!(
                "TaskNullifierRegistry: projected serialized size ({projected_bytes} bytes) exceeds maximum ({} bytes)",
                self.max_db_file_bytes
            );
        }

        Ok(projected_bytes)
    }

    /// Atomically checks whether `(task_id, nullifier_sha384)` has already been seen and records it
    /// if fresh.
    ///
    /// - Returns `Ok(true)` if fresh and durably recorded.
    /// - Returns `Ok(false)` if **SYBIL DUPLICATE** (already recorded for `task_id`).
    /// - Returns `Err` if inputs are empty, anti-DoS caps are reached, or atomic persistence fails.
    ///   On pre-rename persistence failure, rolls back in-memory state cleanly; on post-rename
    ///   directory-sync failure (`PersistOutcome::IndeterminatePostRename`), retains the already-renamed
    ///   entry in memory and fails closed so retries cannot double-spend the slot.
    pub fn check_and_record(
        &self,
        task_id: &str,
        nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<bool> {
        if task_id.is_empty() {
            bail!("TaskNullifierRegistry: task_id must not be empty");
        }
        validate_canonical_sha384_hex(nullifier_sha384, "nullifier_sha384")?;
        if let Some(qkey) = account_quota_key {
            validate_canonical_sha384_hex(qkey, "account_quota_key")?;
        }

        let mut guard = self
            .state
            .lock()
            .map_err(|_| anyhow!("TaskNullifierRegistry mutex poisoned"))?;

        if guard
            .entries
            .get(task_id)
            .is_some_and(|seen| seen.contains(nullifier_sha384))
        {
            return Ok(false);
        }

        let projected_bytes =
            self.projected_registry_bytes(&guard, task_id, nullifier_sha384, account_quota_key)?;

        guard
            .entries
            .entry(task_id.to_string())
            .or_default()
            .insert(nullifier_sha384.to_string());
        guard.total_entries += 1;
        if let Some(qkey) = account_quota_key {
            *guard
                .account_quota_counts
                .entry(qkey.to_string())
                .or_insert(0) += 1;
        }

        debug_assert_eq!(
            projected_bytes,
            compute_serialized_registry_bytes(
                &guard.entries,
                &guard.account_quota_counts,
                self.signing_key_fingerprint_sha384.as_deref(),
                self.epoch.as_deref(),
            ),
            "exact_candidate_serialized_byte_delta diverged from actual serialized size"
        );

        match self.persist_locked(&guard) {
            PersistOutcome::Persisted => {
                guard.serialized_bytes = projected_bytes;
                Ok(true)
            }
            PersistOutcome::PreRenameFailure(err) => {
                // Safe to roll back in-memory insertion: rename never succeeded on disk.
                let (removed, became_empty) = if let Some(seen) = guard.entries.get_mut(task_id) {
                    let removed = seen.remove(nullifier_sha384);
                    (removed, seen.is_empty())
                } else {
                    (false, false)
                };
                if removed {
                    guard.total_entries = guard.total_entries.saturating_sub(1);
                    if let Some(qkey) = account_quota_key
                        && let Some(cnt) = guard.account_quota_counts.get_mut(qkey)
                    {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            guard.account_quota_counts.remove(qkey);
                        }
                    }
                }
                if became_empty {
                    guard.entries.remove(task_id);
                }
                Err(err)
            }
            PersistOutcome::IndeterminatePostRename(err) => {
                // [A3-M9] Rename already committed on disk: NEVER roll back in-memory state!
                // Keep the entry recorded in RAM and fail closed on the indeterminate dir sync.
                guard.serialized_bytes = projected_bytes;
                Err(err)
            }
        }
    }

    /// Returns `true` iff `(task_id, nullifier_sha384)` is currently recorded in the registry.
    pub fn contains(&self, task_id: &str, nullifier_sha384: &str) -> bool {
        if !is_canonical_sha384_hex(nullifier_sha384) {
            return false;
        }
        self.state
            .lock()
            .ok()
            .is_some_and(|guard| {
                guard
                    .entries
                    .get(task_id)
                    .is_some_and(|seen| seen.contains(nullifier_sha384))
            })
    }
}

impl NullifierStore for TaskNullifierRegistry {
    fn check_and_record(
        &self,
        task_id: &str,
        account_nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<bool> {
        TaskNullifierRegistry::check_and_record(
            self,
            task_id,
            account_nullifier_sha384,
            account_quota_key,
        )
    }

    fn contains(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool> {
        validate_canonical_sha384_hex(account_nullifier_sha384, "nullifier_sha384")?;
        let guard = self
            .state
            .lock()
            .map_err(|_| anyhow!("TaskNullifierRegistry mutex poisoned"))?;
        Ok(guard
            .entries
            .get(task_id)
            .is_some_and(|seen| seen.contains(account_nullifier_sha384)))
    }

    fn check_capacity_for_new_entry(
        &self,
        task_id: &str,
        account_nullifier_sha384: &str,
        account_quota_key: Option<&str>,
    ) -> Result<()> {
        TaskNullifierRegistry::check_capacity_for_new_entry(
            self,
            task_id,
            account_nullifier_sha384,
            account_quota_key,
        )
    }

    fn check_capacity_pre_auth(&self, task_id: &str) -> Result<()> {
        TaskNullifierRegistry::check_capacity_pre_auth(self, task_id)
    }

    fn verify_binding(
        &self,
        signing_key_fingerprint_sha384: &str,
        epoch: &str,
    ) -> Result<()> {
        TaskNullifierRegistry::verify_binding(self, signing_key_fingerprint_sha384, epoch)
    }
}

#[cfg(unix)]
fn verify_retained_parent_dir_fd_for_write(
    dir_fd: std::os::fd::RawFd,
    display_path: &Path,
) -> Result<()> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is a valid open directory fd and `st` is writable memory.
    if unsafe { libc::fstat(dir_fd, &mut st) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(err).with_context(|| {
            format!(
                "fstat retained parent directory for TaskNullifierRegistry at {}",
                display_path.display()
            )
        });
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        bail!(
            "TaskNullifierRegistry: retained parent fd for {} is not a directory",
            display_path.display()
        );
    }
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    if st.st_uid != euid && st.st_uid != 0 {
        bail!(
            "TaskNullifierRegistry: parent directory for {} is owned by uid {} (expected euid {euid} or root)",
            display_path.display(),
            st.st_uid
        );
    }
    let mode = st.st_mode & 0o7777;
    if (mode & 0o077) != 0 {
        bail!(
            "TaskNullifierRegistry: parent directory for {} has group/world-accessible mode {:04o} (must satisfy mode & 0o077 == 0)",
            display_path.display(),
            mode
        );
    }
    verify_no_unsafe_acl_on_fd(dir_fd, display_path, "parent directory", true, false)?;
    Ok(())
}

/// Atomically writes `bytes` into `target_name` relative to the locked parent `dir_fd`,
/// re-verifying the held sidecar lock inode identity before staging and immediately before
/// `renameat`, and distinguishing pre-rename errors from post-rename `fsync(dir_fd)` indeterminate
/// failures.
#[cfg(unix)]
fn write_registry_atomic_at_dirfd(
    dir_fd: std::os::fd::RawFd,
    target_name: &CString,
    held_lock: &HeldRegistryFlock,
    display_path: &Path,
    bytes: &[u8],
    force_post_rename_fail: bool,
) -> PersistOutcome {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::fs::PermissionsExt as _;

    // [R12-NS-H1 + R12-NS-M1] Re-verify the retained parent directory fd is still owner-only
    // (`mode & 0o077 == 0`) with NO extended/POSIX ACL BEFORE creating any replacement temp file.
    if let Err(err) = verify_retained_parent_dir_fd_for_write(dir_fd, display_path) {
        return PersistOutcome::PreRenameFailure(err);
    }

    // [R10-NS-M1] Fail fast before staging if the held lock pathname was unlinked, hard-linked,
    // or replaced while open.
    if let Err(err) = verify_held_registry_flock_at_dirfd(
        dir_fd,
        &held_lock.file,
        &held_lock.lock_name,
        Some((held_lock.dev, held_lock.ino)),
        display_path,
    ) {
        return PersistOutcome::PreRenameFailure(err);
    }

    // Pre-check target via fstatat(AT_SYMLINK_NOFOLLOW) inside the locked dirfd.
    match fstatat_nofollow(dir_fd, target_name) {
        Ok(Some(st)) => {
            if let Err(err) = validate_existing_file_stat(&st, "registry file", display_path) {
                return PersistOutcome::PreRenameFailure(err);
            }
        }
        Ok(None) => {}
        Err(err) => {
            return PersistOutcome::PreRenameFailure(
                anyhow!(err)
                    .context(format!("fstatat TaskNullifierRegistry at {}", display_path.display())),
            );
        }
    }

    let mut rand_suffix = [0u8; 16];
    if SystemRandom::new().fill(&mut rand_suffix).is_err() {
        return PersistOutcome::PreRenameFailure(anyhow!(
            "OS CSPRNG failed for TaskNullifierRegistry temp file suffix"
        ));
    }
    // [R14-L2] Short fixed-prefix temp basename (independent of destination basename length) so a
    // valid long registry filename (e.g., 230 bytes) never triggers ENAMETOOLONG on NAME_MAX=255.
    let tmp_str = format!(
        ".noldor-reg-{}-{}.tmp",
        std::process::id(),
        hex::encode(rand_suffix)
    );
    let tmp_cstr = match CString::new(tmp_str) {
        Ok(c) => c,
        Err(_) => {
            return PersistOutcome::PreRenameFailure(anyhow!(
                "invalid temporary file name for TaskNullifierRegistry"
            ));
        }
    };

    // SAFETY: `dir_fd` is an open directory fd, `tmp_cstr` is NUL-terminated, variadic mode is `c_uint`.
    let tmp_fd = unsafe {
        libc::openat(
            dir_fd,
            tmp_cstr.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if tmp_fd < 0 {
        let err = std::io::Error::last_os_error();
        return PersistOutcome::PreRenameFailure(anyhow!(err).context(format!(
            "openat temporary TaskNullifierRegistry file for {}",
            display_path.display()
        )));
    }
    // SAFETY: `tmp_fd` was just returned by `openat` and is exclusively owned here.
    let mut tmp_file = unsafe { fs::File::from_raw_fd(tmp_fd) };

    let fail_with_cleanup = |err: anyhow::Error| {
        // SAFETY: `dir_fd` is valid and `tmp_cstr` is NUL-terminated.
        if unsafe { libc::unlinkat(dir_fd, tmp_cstr.as_ptr(), 0) } != 0 {
            let cleanup = std::io::Error::last_os_error();
            let summary =
                format!("{err:#}. Temporary registry file cleanup also failed: {cleanup}");
            return PersistOutcome::PreRenameFailure(err.context(summary));
        }
        PersistOutcome::PreRenameFailure(err)
    };

    // [R12-NS-H1] Enforce 0o600 via fchmod and verify/clear any extended ACL BEFORE writing bytes.
    if let Err(err) = tmp_file.set_permissions(fs::Permissions::from_mode(0o600)) {
        drop(tmp_file);
        return fail_with_cleanup(anyhow!(err).context(format!(
            "fchmod 0600 temporary TaskNullifierRegistry file for {}",
            display_path.display()
        )));
    }
    if let Err(err) = clear_and_verify_no_unsafe_acl_on_fd(
        tmp_file.as_raw_fd(),
        display_path,
        "temporary registry file",
        false,
    ) {
        drop(tmp_file);
        return fail_with_cleanup(err);
    }
    if let Err(err) = tmp_file.write_all(bytes) {
        drop(tmp_file);
        return fail_with_cleanup(anyhow!(err).context(format!(
            "write temporary TaskNullifierRegistry file for {}",
            display_path.display()
        )));
    }
    if let Err(err) = tmp_file.sync_all() {
        drop(tmp_file);
        return fail_with_cleanup(anyhow!(err).context(format!(
            "fsync temporary TaskNullifierRegistry file for {}",
            display_path.display()
        )));
    }
    drop(tmp_file);

    // [R11-NS-H1] Serialize the final target validation, live sidecar lock identity check
    // (`nlink == 1` & `(dev, ino)`), `renameat`, and `fsync(dir_fd)` under a short-lived exclusive
    // parent-directory flock so another process opening the registry cannot interleave between
    // sidecar-identity verification and `renameat`.
    let _parent_dir_lock = match ParentDirFlockGuard::acquire(dir_fd, display_path) {
        Ok(guard) => guard,
        Err(err) => {
            return fail_with_cleanup(err);
        }
    };

    // Re-verify parent directory security invariants + target + held lock inode identity
    // immediately before atomic renameat inside the same dirfd under the parent-directory flock.
    if let Err(err) = verify_retained_parent_dir_fd_for_write(dir_fd, display_path) {
        return fail_with_cleanup(err);
    }
    match fstatat_nofollow(dir_fd, target_name) {
        Ok(Some(st)) => {
            if let Err(err) = validate_existing_file_stat(&st, "registry file", display_path) {
                return fail_with_cleanup(err);
            }
        }
        Ok(None) => {}
        Err(err) => {
            return fail_with_cleanup(anyhow!(err).context(format!(
                "fstatat TaskNullifierRegistry at {}",
                display_path.display()
            )));
        }
    }
    if let Err(err) = verify_held_registry_flock_at_dirfd(
        dir_fd,
        &held_lock.file,
        &held_lock.lock_name,
        Some((held_lock.dev, held_lock.ino)),
        display_path,
    ) {
        return fail_with_cleanup(err);
    }

    // SAFETY: `dir_fd` is an open directory fd; both `tmp_cstr` and `target_name` are NUL-terminated.
    let rename_rc =
        unsafe { libc::renameat(dir_fd, tmp_cstr.as_ptr(), dir_fd, target_name.as_ptr()) };
    if rename_rc != 0 {
        let err = std::io::Error::last_os_error();
        return fail_with_cleanup(anyhow!(err).context(format!(
            "renameat TaskNullifierRegistry into {}",
            display_path.display()
        )));
    }

    // Post-rename directory fsync: from this point on the entry IS visible on disk, so ANY sync
    // failure MUST return `PersistOutcome::IndeterminatePostRename` (never rolling back RAM!).
    if force_post_rename_fail {
        return PersistOutcome::IndeterminatePostRename(anyhow!(
            "post-rename directory fsync failed (injected) for TaskNullifierRegistry at {}",
            display_path.display()
        ));
    }
    // SAFETY: `dir_fd` is a valid open directory file descriptor.
    let fsync_rc = unsafe { libc::fsync(dir_fd) };
    if fsync_rc != 0 {
        let err = std::io::Error::last_os_error();
        return PersistOutcome::IndeterminatePostRename(anyhow!(err).context(format!(
            "post-rename fsync(dir_fd) failed for TaskNullifierRegistry at {}",
            display_path.display()
        )));
    }

    drop(_parent_dir_lock);
    PersistOutcome::Persisted
}

// ============================================================================
// 6. Exhaustive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use mpz_common::context::test_st_context;
    use mpz_vm_core::Execute;
    use mpz_zk::{Prover as ZkProver, Verifier as ZkVerifier};

    use crate::zk_engine::{DualFerretClient, DualFerretServer};

    const B64URL_ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    fn create_private_test_dir(dir: &Path) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(dir)?;
        }
        Ok(())
    }

    fn encode_b64url_no_pad(data: &[u8]) -> String {
        let mut out = String::with_capacity((data.len() * 4).div_ceil(3));
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
            out.push(B64URL_ALPHABET[(b0 >> 2) as usize] as char);
            out.push(B64URL_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(B64URL_ALPHABET[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            }
            if chunk.len() > 2 {
                out.push(B64URL_ALPHABET[(b2 & 0x3f) as usize] as char);
            }
        }
        out
    }

    fn bytes_to_lsb0_bits(bytes: &[u8]) -> Vec<bool> {
        let mut bits = Vec::with_capacity(bytes.len() * 8);
        for &b in bytes {
            for bit in 0..8 {
                bits.push(((b >> bit) & 1) != 0);
            }
        }
        bits
    }

    fn lsb0_bits_to_bytes(bits: &[bool]) -> Vec<u8> {
        assert_eq!(bits.len() % 8, 0);
        bits.chunks_exact(8)
            .map(|chunk| {
                let mut byte = 0u8;
                for (bit, &val) in chunk.iter().enumerate() {
                    if val {
                        byte |= 1u8 << bit;
                    }
                }
                byte
            })
            .collect()
    }

    /// Builds a realistic HTTP/1.1 `Record0Layout` + concatenated `secret_bytes` containing a
    /// preceding secret header (`chatgpt-account-id`) plus `Authorization: Bearer <jwt>`.
    fn make_chatgpt_record0(jwt: &[u8], account_id_hdr: &[u8]) -> (Record0Layout, Vec<u8>) {
        let mut masked = Vec::new();
        let mut spans = Vec::new();
        let mut secret_bytes = Vec::new();

        masked.extend_from_slice(
            b"POST /backend-api/codex/responses HTTP/1.1\r\nHost: chatgpt.com\r\n",
        );

        // Span 0: spoofable chatgpt-account-id header (to also exercise non-zero auth_span_index!)
        masked.extend_from_slice(b"chatgpt-account-id: ");
        let s0_start = masked.len();
        masked.extend(std::iter::repeat_n(0u8, account_id_hdr.len()));
        let s0_end = masked.len();
        spans.push(SecretSpan {
            header_name: "chatgpt-account-id".to_string(),
            start: s0_start,
            end: s0_end,
        });
        secret_bytes.extend_from_slice(account_id_hdr);
        masked.extend_from_slice(b"\r\n");

        // Span 1: Authorization: Bearer <JWT>
        masked.extend_from_slice(b"Authorization: Bearer ");
        let s1_start = masked.len();
        masked.extend(std::iter::repeat_n(0u8, jwt.len()));
        let s1_end = masked.len();
        spans.push(SecretSpan {
            header_name: "authorization".to_string(),
            start: s1_start,
            end: s1_end,
        });
        secret_bytes.extend_from_slice(jwt);
        masked.extend_from_slice(b"\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n");

        let header_len = masked.len();
        masked.push(0x17); // TLS 1.3 CONTENT_APPLICATION_DATA

        let layout = Record0Layout {
            header_len,
            secret_spans: spans,
            masked_inner_plaintext: masked,
        };
        layout.validate().expect("test Record0Layout must be valid");
        (layout, secret_bytes)
    }

    /// Builds a realistic ~1,790-byte 3-segment OpenAI RS256 JWT.
    fn make_realistic_openai_jwt(
        chatgpt_user_id: &str,
        sub_value: &str,
        extra_prefix: &str,
        exp: u64,
        iat: u64,
        jti: &str,
        sig_seed: u8,
    ) -> String {
        let header_json = r#"{"alg":"RS256","kid":"openai-prod-2026-01","typ":"JWT"}"#;
        let header_b64 = encode_b64url_no_pad(header_json.as_bytes());

        // Construct payload JSON matching real ChatGPT / Codex OAuth JWT structure,
        // padded with realistic metadata so total JWT length is ~1,790 bytes.
        let base_payload = format!(
            concat!(
                r#"{{"https://api.openai.com/auth":{{"#,
                r#""chatgpt_account_id":"acct-01234567-89ab-cdef-0123-456789abcdef","#,
                r#""chatgpt_plan_type":"pro","#,
                r#""note":"{extra_prefix}","#,
                r#""chatgpt_user_id":"{chatgpt_user_id}","#,
                r#""chatgpt_subscription_active_start":"2026-01-01T00:00:00Z","#,
                r#""chatgpt_subscription_active_until":"2027-01-01T00:00:00Z","#,
                r#""groups":[],"#,
                r#""organizations":[{{"id":"org-0123456789abcdef01234567","is_default":true,"role":"owner","title":"Personal"}}],"#,
                r#""user_id":"{chatgpt_user_id}""#,
                r#"}},"https://api.openai.com/profile":{{"email":"builder@example.com","email_verified":true}},"#,
                r#""aud":["https://api.openai.com/v1"],"auth_provider":"google-oauth2","#,
                r#""auth_time":{iat},"exp":{exp},"iat":{iat},"iss":"https://auth.openai.com/","#,
                r#""jti":"{jti}","#,
                r#""scp":["openid","profile","email","offline_access","api.connectors.read","api.connectors.invoke","model.request","model.read","organization.read"],"#,
                r#""sub":"{sub_value}","#,
                r#""session_padding":""#,
            ),
            extra_prefix = extra_prefix,
            chatgpt_user_id = chatgpt_user_id,
            iat = iat,
            exp = exp,
            jti = jti,
            sub_value = sub_value,
        );

        // 256-byte RS256 signature -> 342 Base64URL chars.
        let sig_bytes: Vec<u8> = (0u16..256)
            .map(|i| sig_seed.wrapping_add((i.wrapping_mul(37)) as u8))
            .collect();
        let sig_b64 = encode_b64url_no_pad(&sig_bytes);
        assert_eq!(sig_b64.len(), 342);

        // Target ~1,790 bytes total: pad payload JSON up to ~1,030 bytes (~1,374 b64 chars).
        let target_payload_bytes = 1028usize;
        let pad_len = target_payload_bytes.saturating_sub(base_payload.len() + 2);
        let mut payload_json = base_payload;
        for i in 0..pad_len {
            payload_json.push(b"abcdef0123456789"[i % 16] as char);
        }
        payload_json.push_str(r#""}"#);

        let payload_b64 = encode_b64url_no_pad(payload_json.as_bytes());
        format!("{header_b64}.{payload_b64}.{sig_b64}")
    }

    async fn run_real_mpz_zk_nullifier(
        ferret_p: &DualFerretClient,
        ferret_v: &DualFerretServer,
        ctx_p: &mut mpz_common::Context,
        ctx_v: &mut mpz_common::Context,
        layout: &Record0Layout,
        secret_bytes: &[u8],
        spec: &JwtNullifierSpec,
        nullifier_salt: [u8; 32],
    ) -> (Result<[u8; 32]>, Result<[u8; 32]>) {
        let total_secret = layout.total_secret_bytes();
        tokio::join!(
            async {
                let mut prover = ZkProver::new(Default::default(), ferret_p.qs2_receiver().clone());
                let secret_ref: Vector<U8> = prover.alloc_vec(total_secret)?;
                prover.mark_private(secret_ref)?;
                prover.assign(secret_ref, secret_bytes.to_vec())?;
                prover.commit(secret_ref)?;
                let handles =
                    queue_qs2_jwt_nullifier(&mut prover, layout, secret_ref, spec, nullifier_salt)?;
                prover.execute_all(ctx_p).await?;
                handles.resolve()
            },
            async {
                let mut verifier = ZkVerifier::new(
                    Default::default(),
                    ferret_v.delta_v(),
                    ferret_v.qs2_sender().clone(),
                );
                let secret_ref: Vector<U8> = verifier.alloc_vec(total_secret)?;
                verifier.mark_blind(secret_ref)?;
                verifier.commit(secret_ref)?;
                let handles = queue_qs2_jwt_nullifier(
                    &mut verifier,
                    layout,
                    secret_ref,
                    spec,
                    nullifier_salt,
                )?;
                verifier.execute_all(ctx_v).await?;
                handles.resolve()
            }
        )
    }

    #[test]
    fn fleet_domain_id_matches_independent_utf8_vector() {
        let key = std::array::from_fn(|i| i as u8);
        assert_eq!(
            compute_nullifier_domain_id_sha384_hex(&key, "slice-β"),
            "22f6929a1269ebc05ecf7f10a9315da9e386870b28d598483afa4f5c7c4bed75212ddfd7944d1b81fa60bd90141f2fc8"
        );
    }

    #[tokio::test]
    async fn fleet_sync_adapter_runs_every_sync_method_off_worker() -> Result<()> {
        struct Spy(std::thread::ThreadId);
        impl Spy {
            fn observe(&self) {
                assert_ne!(self.0, std::thread::current().id());
            }
        }
        impl NullifierStore for Spy {
            fn check_and_record(&self, t: &str, n: &str, q: Option<&str>) -> Result<bool> {
                self.observe();
                assert_eq!((t, n, q), ("task", "hash", Some("quota")));
                Ok(false)
            }
            fn contains(&self, t: &str, n: &str) -> Result<bool> {
                self.observe();
                assert_eq!((t, n), ("task", "hash"));
                Ok(true)
            }
            fn check_capacity_for_new_entry(
                &self,
                _: &str,
                _: &str,
                q: Option<&str>,
            ) -> Result<()> {
                self.observe();
                assert!(q.is_none());
                bail!("fixture capacity")
            }
            fn check_capacity_pre_auth(&self, t: &str) -> Result<()> {
                self.observe();
                assert_eq!(t, "task");
                Ok(())
            }
            fn verify_binding(&self, id: &str, epoch: &str) -> Result<()> {
                self.observe();
                assert_eq!(id, "domain:abc");
                assert_eq!(epoch, "sample");
                Ok(())
            }
        }
        let adapter = SyncNullifierStoreAdapter(Arc::new(Spy(std::thread::current().id())));
        assert!(
            !adapter
                .check_and_record("task", "hash", Some("quota"))
                .await?
        );
        assert!(adapter.contains("task", "hash").await?);
        assert!(
            adapter
                .check_capacity_for_new_entry("task", "hash", None)
                .await
                .is_err()
        );
        adapter.check_capacity_pre_auth("task").await?;
        adapter
            .verify_binding(&StoreBinding::ClusterDomain {
                domain_id_sha384: "abc".into(),
                epoch: "sample".into(),
            })
            .await?;
        adapter.health_check().await
    }

    #[tokio::test]
    async fn fleet_file_binding_namespaces_cannot_cross_mount() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("noldor-binding-{:016x}", rand::random::<u64>()));
        create_private_test_dir(&dir)?;
        let digest = "5a".repeat(48);
        let legacy = StoreBinding::LegacySigningKey {
            signing_key_fingerprint_sha384: digest.clone(),
            epoch: "sample".into(),
        };
        let cluster = StoreBinding::ClusterDomain {
            domain_id_sha384: digest,
            epoch: "sample".into(),
        };
        for (file, correct, wrong) in [
            ("legacy", &legacy, &cluster),
            ("cluster", &cluster, &legacy),
        ] {
            let (id, epoch) = correct.file_binding();
            let path = dir.join(file);
            let reg = TaskNullifierRegistry::open_or_create_bound(&path, Some(&id), Some(epoch))?;
            let store = SyncNullifierStoreAdapter(Arc::new(reg));
            store.verify_binding(correct).await?;
            assert!(store.verify_binding(wrong).await.is_err());
            drop(store);
            let (id, epoch) = wrong.file_binding();
            assert!(
                TaskNullifierRegistry::open_or_create_bound(&path, Some(&id), Some(epoch)).is_err()
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn test_b64url_decode_circuit_all_256_bytes() {
        // 1. Exhaustively test `decode_b64url_char_circuit` across all 256 byte values 0x00..=0xFF.
        let mut builder = CircuitBuilder::new();
        let ch = read_input_byte(&mut builder);
        let (valid_bit, val6) = decode_b64url_char_circuit(&mut builder, &ch);
        let valid_out = builder.add_id_gate(valid_bit);
        builder.add_output(valid_out);
        for bit in val6 {
            let out = builder.add_id_gate(bit);
            builder.add_output(out);
        }
        let char_circ = builder.build().expect("valid single-char decode circuit");
        assert_eq!(char_circ.and_count(), 30);

        let mut valid_count = 0usize;
        for byte in 0u8..=255 {
            let out_bits = char_circ
                .evaluate(bytes_to_lsb0_bits(&[byte]))
                .expect("evaluate single-char decode");
            assert_eq!(out_bits.len(), 7);
            let got_valid = out_bits[0];
            let mut got_val6 = 0u8;
            for k in 0..6 {
                if out_bits[1 + k] {
                    got_val6 |= 1u8 << k;
                }
            }

            match decode_b64url_char(byte) {
                Some(expected) => {
                    valid_count += 1;
                    assert!(
                        got_valid,
                        "expected byte 0x{byte:02x} ({:?}) to be valid Base64URL",
                        byte as char
                    );
                    assert_eq!(
                        got_val6, expected,
                        "Base64URL value mismatch for byte 0x{byte:02x} ({:?})",
                        byte as char
                    );
                }
                None => {
                    assert!(
                        !got_valid,
                        "expected byte 0x{byte:02x} to be REJECTED as non-Base64URL"
                    );
                }
            }
        }
        assert_eq!(valid_count, 64, "exactly 64 bytes are valid RFC 4648 §5 Base64URL");

        // 2. Verify 4-char -> 3-byte bit packing matches native Base64URL decoding bit-for-bit.
        let mut pack_builder = CircuitBuilder::new();
        let mut s = [[pack_builder.get_const_zero(); 6]; 4];
        let mut valids = Vec::with_capacity(4);
        for slot in &mut s {
            let c = read_input_byte(&mut pack_builder);
            let (v, v6) = decode_b64url_char_circuit(&mut pack_builder, &c);
            valids.push(v);
            *slot = v6;
        }
        let all_valid = and_tree(&mut pack_builder, valids);
        let [d0, d1, d2] = pack_b64_quad(s[0], s[1], s[2], s[3]);
        emit_valid_byte(&mut pack_builder, all_valid);
        emit_output_byte(&mut pack_builder, &d0);
        emit_output_byte(&mut pack_builder, &d1);
        emit_output_byte(&mut pack_builder, &d2);
        let quad_circ = pack_builder.build().expect("valid quad pack circuit");
        assert_eq!(quad_circ.and_count(), 4 * 30 + 3);

        let triples: &[[u8; 3]] = &[
            [0x00, 0x00, 0x00],
            [0xff, 0xff, 0xff],
            [0x55, 0xaa, 0x3c],
            [0x01, 0x23, 0x45],
            [0xfb, 0xef, 0xfe], // exercises '-' (62) and '_' (63)
            *b"{\"c",
            *b"sub",
            *b"\":}",
        ];
        for &triple in triples {
            let encoded = encode_b64url_no_pad(&triple);
            assert_eq!(encoded.len(), 4);
            let out_bits = quad_circ
                .evaluate(bytes_to_lsb0_bits(encoded.as_bytes()))
                .expect("evaluate quad pack");
            let out_bytes = lsb0_bits_to_bytes(&out_bits);
            assert_eq!(out_bytes[0], 0xff);
            assert_eq!(&out_bytes[1..4], &triple);
            assert_eq!(
                decode_b64url_no_pad(encoded.as_bytes()).as_deref(),
                Some(triple.as_slice())
            );
        }

        // 3. Exhaustively verify `is_valid_uid_byte_circuit` across all 256 byte values 0x00..=0xFF.
        let mut uid_builder = CircuitBuilder::new();
        let u = read_input_byte(&mut uid_builder);
        let u_ok = is_valid_uid_byte_circuit(&mut uid_builder, &u);
        emit_valid_byte(&mut uid_builder, u_ok);
        let uid_circ = uid_builder.build().expect("valid uid byte check circuit");
        assert_eq!(uid_circ.and_count(), 22);

        for byte in 0u8..=255 {
            let out_bits = uid_circ
                .evaluate(bytes_to_lsb0_bits(&[byte]))
                .expect("evaluate uid byte check");
            let out_byte = lsb0_bits_to_bytes(&out_bits)[0];
            let expected = if is_valid_uid_byte_native(byte) {
                0xff
            } else {
                0x00
            };
            assert_eq!(
                out_byte, expected,
                "UID byte check mismatch at 0x{byte:02x}"
            );
        }

        // 4. Exhaustively verify `is_b64url_char_circuit` across all 256 byte values 0x00..=0xFF.
        let mut b64_check_builder = CircuitBuilder::new();
        let ch2 = read_input_byte(&mut b64_check_builder);
        let ch2_ok = is_b64url_char_circuit(&mut b64_check_builder, &ch2);
        emit_valid_byte(&mut b64_check_builder, ch2_ok);
        let b64_check_circ = b64_check_builder
            .build()
            .expect("valid single-char b64url check circuit");
        assert_eq!(b64_check_circ.and_count(), 24);

        let mut check_valid_count = 0usize;
        for byte in 0u8..=255 {
            let out_bits = b64_check_circ
                .evaluate(bytes_to_lsb0_bits(&[byte]))
                .expect("evaluate single-char b64url check");
            let out_byte = lsb0_bits_to_bytes(&out_bits)[0];
            let expected = if decode_b64url_char(byte).is_some() {
                check_valid_count += 1;
                0xff
            } else {
                0x00
            };
            assert_eq!(
                out_byte, expected,
                "is_b64url_char_circuit mismatch at 0x{byte:02x}"
            );
        }
        assert_eq!(
            check_valid_count, 64,
            "is_b64url_char_circuit must accept exactly the 64 RFC 4648 §5 Base64URL bytes"
        );
    }

    #[tokio::test]
    async fn test_jwt_claim_extract_and_nullifier_real_mpz_zk() -> Result<()> {
        let uid = "user-RealAccount9876543210AB";
        let sub = "auth0|user-RealAccount9876543210AB";

        // Build two refreshed ~1,790-byte JWTs for the SAME account with:
        // - different exp, iat, jti, RS256 signature
        // - different payload alignment (prefix_skip changes!)
        // - DIFFERENT spoofed `chatgpt-account-id` request headers!
        let jwt1 = make_realistic_openai_jwt(uid, sub, "", 1_770_864_000, 1_770_000_000, "jti-1111", 0x11);
        let jwt2 = make_realistic_openai_jwt(uid, sub, "x", 1_771_999_999, 1_771_111_111, "jti-2222-refreshed", 0x99);
        assert!(
            (1770..=1810).contains(&jwt1.len()),
            "realistic OpenAI JWT1 should be ~1,790 B, got {}",
            jwt1.len()
        );
        assert!(
            (1770..=1810).contains(&jwt2.len()),
            "realistic OpenAI JWT2 should be ~1,790 B, got {}",
            jwt2.len()
        );

        let (layout1, secret1) = make_chatgpt_record0(jwt1.as_bytes(), b"acct-honest-001");
        let (layout2, secret2) = make_chatgpt_record0(jwt2.as_bytes(), b"acct-spoofed-sybil-999");

        let spec1 = locate_jwt_nullifier_spec(&layout1, &secret1)?
            .expect("must locate chatgpt_user_id in JWT1");
        let spec2 = locate_jwt_nullifier_spec(&layout2, &secret2)?
            .expect("must locate chatgpt_user_id in JWT2");
        assert_eq!(spec1.claim_key, JwtClaimKey::ChatgptUserId);
        assert_eq!(spec2.claim_key, JwtClaimKey::ChatgptUserId);
        assert_eq!(spec1.val_len, uid.len());
        assert_eq!(spec2.val_len, uid.len());
        assert_ne!(
            spec1.prefix_skip, spec2.prefix_skip,
            "refreshed JWT2 should exercise a different Base64URL 3-byte alignment"
        );

        // Verify exact AND-gate count on dot-check and bounded AND-gate count on full-payload FSM.
        let dot_circ = jwt_segment2_dot_check_circuit(jwt1.len(), spec1.dot1_rel, spec1.dot2_rel);
        assert_eq!(dot_circ.and_count(), 25 * jwt1.len() - 35);
        let payload1_b64_len = spec1.dot2_rel - (spec1.dot1_rel + 1);
        let claim1_dec_delim_pos = (spec1.claim_b64_rel / 4) * 3 + (spec1.prefix_skip as usize);
        let ext_circ = jwt_b64url_claim_extract_circuit(
            payload1_b64_len,
            claim1_dec_delim_pos,
            spec1.claim_key,
            spec1.val_len,
        );
        assert!(
            ext_circ.and_count() > 40_000 && ext_circ.and_count() < 260_000,
            "full-payload QS-2 JSON FSM circuit AND-gate count ({}) out of expected fast range",
            ext_circ.and_count()
        );

        let k_epoch = derive_nullifier_epoch_key(b"verifier-master-seed-test-32bytes", "2026-W50");
        let salt_task_a = derive_nullifier_salt(&k_epoch, "chatgpt.com", "task-alpha");
        let salt_task_b = derive_nullifier_salt(&k_epoch, "chatgpt.com", "task-beta");
        assert_ne!(salt_task_a, salt_task_b);

        let expected_hash_a = compute_native_qs2_nullifier_hash(&salt_task_a, uid.as_bytes());
        let expected_hash_b = compute_native_qs2_nullifier_hash(&salt_task_b, uid.as_bytes());

        // Prewarm a single DualFerret pair for real mpz-zk execution.
        let (mut ctx_p, mut ctx_v) = test_st_context(1 << 20);
        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 0, 1_200_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 0, 1_200_000),
        )?;

        // Run 1: JWT1 on task-alpha
        let (p1, v1) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout1,
            &secret1,
            &spec1,
            salt_task_a,
        )
        .await;
        let hash1_p = p1?;
        let hash1_v = v1?;
        assert_eq!(hash1_p, expected_hash_a);
        assert_eq!(hash1_v, expected_hash_a);

        // Run 2: Refreshed JWT2 (different exp/iat/jti/sig/alignment/spoofed header) on task-alpha
        let (p2, v2) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout2,
            &secret2,
            &spec2,
            salt_task_a,
        )
        .await;
        let hash2_p = p2?;
        let hash2_v = v2?;
        assert_eq!(hash2_p, expected_hash_a);
        assert_eq!(hash2_v, expected_hash_a);

        let nullifier_1 = finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-alpha", &hash1_v);
        let nullifier_2 = finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-alpha", &hash2_v);
        assert_eq!(nullifier_1.len(), 96);
        assert!(nullifier_1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert_eq!(
            nullifier_1, nullifier_2,
            "refreshed JWTs for the same chatgpt_user_id MUST yield the exact same account_nullifier_sha384"
        );

        // Run 3: Same JWT1 on a DIFFERENT task_id (`task-beta`) -> unlinkable nullifier
        let (p3, v3) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout1,
            &secret1,
            &spec1,
            salt_task_b,
        )
        .await;
        let hash3_p = p3?;
        let hash3_v = v3?;
        assert_eq!(hash3_p, expected_hash_b);
        assert_eq!(hash3_v, expected_hash_b);
        assert_ne!(hash3_v, hash1_v);

        let nullifier_task_b =
            finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-beta", &hash3_v);
        assert_eq!(nullifier_task_b.len(), 96);
        assert_ne!(
            nullifier_task_b, nullifier_1,
            "different task_id MUST yield an unlinkable nullifier"
        );

        // Verify `Sub` fallback when `chatgpt_user_id` is absent.
        let sub_only_hdr = encode_b64url_no_pad(br#"{"alg":"RS256","typ":"JWT"}"#);
        let sub_only_pay = encode_b64url_no_pad(
            br#"{"iss":"https://auth.openai.com/","sub":"auth0|fallback-user-77","exp":1770864000}"#,
        );
        let sub_only_sig = encode_b64url_no_pad(&[0x42u8; 32]);
        let sub_jwt = format!("{sub_only_hdr}.{sub_only_pay}.{sub_only_sig}");
        let (sub_layout, sub_secret) = make_chatgpt_record0(sub_jwt.as_bytes(), b"acct-sub");
        let sub_spec = locate_jwt_nullifier_spec(&sub_layout, &sub_secret)?
            .expect("must fall back to sub claim");
        assert_eq!(sub_spec.claim_key, JwtClaimKey::Sub);
        assert_eq!(sub_spec.val_len, "auth0|fallback-user-77".len());

        // Verify Verifier-RAM nullifier helpers for Anthropic / OpenAI API / Antigravity.
        let anth_a = compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-alpha", "org_12345");
        let anth_b = compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-beta", "org_12345");
        let oai_a = compute_ram_nullifier_sha384(&k_epoch, "api.openai.com", "task-alpha", "org_12345");
        let agy_a = compute_ram_nullifier_sha384(
            &k_epoch,
            "daily-cloudcode-pa.googleapis.com",
            "task-alpha",
            "proj-xyz",
        );
        for n in [&anth_a, &anth_b, &oai_a, &agy_a] {
            assert_eq!(n.len(), 96);
            assert!(n.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        }
        assert_ne!(anth_a, anth_b);
        assert_ne!(anth_a, oai_a);
        assert_ne!(anth_a, agy_a);

        Ok(())
    }

    #[tokio::test]
    async fn test_sybil_attacks_rejected() -> Result<()> {
        let k_epoch = derive_nullifier_epoch_key(b"sybil-test-seed", "2026-W50");
        let salt = derive_nullifier_salt(&k_epoch, "chatgpt.com", "task-sybil");

        let (mut ctx_p, mut ctx_v) = test_st_context(1 << 20);
        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 0, 900_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 0, 900_000),
        )?;

        let header_b64 = encode_b64url_no_pad(br#"{"alg":"RS256","typ":"JWT"}"#);
        let sig_b64 = encode_b64url_no_pad(&[0xABu8; 64]);

        // --------------------------------------------------------------------
        // Attack 1: Fake "chatgpt_user_id":"user-evil" embedded inside "name"
        // (JSON-escaped `\"` -> MUST be skipped by locator AND rejected by QS-2!)
        // --------------------------------------------------------------------
        let evil_name_payload = br#"{"name":"Alice,\"chatgpt_user_id\":\"user-evil\"","https://api.openai.com/auth":{"chatgpt_user_id":"user-real123456"},"exp":1770864000}"#;
        let evil_pay_b64 = encode_b64url_no_pad(evil_name_payload);
        let jwt_attack1 = format!("{header_b64}.{evil_pay_b64}.{sig_b64}");
        let (layout1, secret1) = make_chatgpt_record0(jwt_attack1.as_bytes(), b"acct-1");

        // Honest locator MUST skip the escaped fake claim and extract the real UID.
        let honest_spec1 = locate_jwt_nullifier_spec(&layout1, &secret1)?
            .expect("honest locator must find real chatgpt_user_id");
        assert_eq!(honest_spec1.val_len, "user-real123456".len());

        // Malicious prover manually crafts a spec pointing at the escaped fake inside "name":
        let fake_marker = br#"\"chatgpt_user_id\":\"user-evil\""#;
        let fake_backslash_pos = evil_name_payload
            .windows(fake_marker.len())
            .position(|w| w == fake_marker)
            .expect("marker present");
        // Byte at `fake_backslash_pos` is `b'\\'`, immediately preceding `b'"'` of chatgpt_user_id.
        let dec_start = (fake_backslash_pos / 3) * 3;
        let prefix_skip = (fake_backslash_pos - dec_start) as u8;
        let claim_b64_rel = (dec_start / 3) * 4;
        let fake_val_len = "user-evil".len();
        let needed = (prefix_skip as usize) + 1 + JwtClaimKey::ChatgptUserId.key_bytes().len() + fake_val_len + 2;
        let evil_spec1 = JwtNullifierSpec {
            auth_span_index: honest_spec1.auth_span_index,
            dot1_rel: honest_spec1.dot1_rel,
            dot2_rel: honest_spec1.dot2_rel,
            claim_b64_rel,
            slice_b64_len: needed.div_ceil(3) * 4,
            prefix_skip,
            val_len: fake_val_len,
            claim_key: JwtClaimKey::ChatgptUserId,
        };
        validate_jwt_nullifier_spec(&layout1, &evil_spec1)?;

        let (p_res1, v_res1) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout1,
            &secret1,
            &evil_spec1,
            salt,
        )
        .await;
        assert!(p_res1.is_err(), "Attack 1 (escaped claim inside name) MUST fail on prover");
        assert!(v_res1.is_err(), "Attack 1 (escaped claim inside name) MUST fail on verifier");

        // --------------------------------------------------------------------
        // Attack 2: Truncated `val_len` ("user-abc" instead of "user-abc123")
        // -> closing '"' check MUST fail!
        // --------------------------------------------------------------------
        let trunc_payload = br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-abc123"},"exp":1770864000}"#;
        let trunc_pay_b64 = encode_b64url_no_pad(trunc_payload);
        let jwt_attack2 = format!("{header_b64}.{trunc_pay_b64}.{sig_b64}");
        let (layout2, secret2) = make_chatgpt_record0(jwt_attack2.as_bytes(), b"acct-2");
        let honest_spec2 = locate_jwt_nullifier_spec(&layout2, &secret2)?
            .expect("honest locator must find user-abc123");
        assert_eq!(honest_spec2.val_len, "user-abc123".len());

        let mut evil_spec2 = honest_spec2.clone();
        evil_spec2.val_len = "user-abc".len(); // truncated from 11 to 8 bytes!
        validate_jwt_nullifier_spec(&layout2, &evil_spec2)?;

        let (p_res2, v_res2) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout2,
            &secret2,
            &evil_spec2,
            salt,
        )
        .await;
        assert!(p_res2.is_err(), "Attack 2 (truncated val_len) MUST fail on prover");
        assert!(v_res2.is_err(), "Attack 2 (truncated val_len) MUST fail on verifier");

        // --------------------------------------------------------------------
        // Attack 3: Shifted `dot1_rel` trying to point into `sig_b64`
        // -> `jwt_segment2_dot_check_circuit` MUST fail because real dot1 sits
        // inside `0..evil_dot1_rel`!
        // --------------------------------------------------------------------
        let fake_sig_claim_b64 =
            encode_b64url_no_pad(br#"{"chatgpt_user_id":"user-sybil-sig","x":1}"#);
        let jwt_attack3 = format!("{header_b64}.{trunc_pay_b64}.{fake_sig_claim_b64}.trailingSig");
        let (layout3, secret3) = make_chatgpt_record0(jwt_attack3.as_bytes(), b"acct-3");
        // Shift dot1_rel to the 2nd dot (end of real payload) and dot2_rel to the 3rd dot!
        let evil_dot1 = header_b64.len() + 1 + trunc_pay_b64.len();
        let evil_dot2 = evil_dot1 + 1 + fake_sig_claim_b64.len();
        let fake_uid_len = "user-sybil-sig".len();
        let needed3 = 1 + JwtClaimKey::ChatgptUserId.key_bytes().len() + fake_uid_len + 2;
        let evil_spec3 = JwtNullifierSpec {
            auth_span_index: 1,
            dot1_rel: evil_dot1,
            dot2_rel: evil_dot2,
            claim_b64_rel: 0,
            slice_b64_len: needed3.div_ceil(3) * 4,
            prefix_skip: 0,
            val_len: fake_uid_len,
            claim_key: JwtClaimKey::ChatgptUserId,
        };
        validate_jwt_nullifier_spec(&layout3, &evil_spec3)?;

        let (p_res3, v_res3) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout3,
            &secret3,
            &evil_spec3,
            salt,
        )
        .await;
        assert!(
            p_res3.is_err() && p_res3.unwrap_err().to_string().contains("dot-delimiter"),
            "Attack 3 (shifted dot1_rel into sig_b64) MUST fail dot-delimiter check on prover"
        );
        assert!(
            v_res3.is_err() && v_res3.unwrap_err().to_string().contains("dot-delimiter"),
            "Attack 3 (shifted dot1_rel into sig_b64) MUST fail dot-delimiter check on verifier"
        );

        // --------------------------------------------------------------------
        // Attack 4: Non-canonical invalid Base64URL characters (`+`, `/`, `=`)
        // -> Base64URL decoder MUST reject ALL three!
        // --------------------------------------------------------------------
        for bad_char in [b'+', b'/', b'='] {
            let mut corrupted_pay_b64 = trunc_pay_b64.as_bytes().to_vec();
            let corrupt_idx = honest_spec2.claim_b64_rel + honest_spec2.slice_b64_len - 1;
            corrupted_pay_b64[corrupt_idx] = bad_char;

            let mut jwt_attack4 = Vec::new();
            jwt_attack4.extend_from_slice(header_b64.as_bytes());
            jwt_attack4.push(b'.');
            jwt_attack4.extend_from_slice(&corrupted_pay_b64);
            jwt_attack4.push(b'.');
            jwt_attack4.extend_from_slice(sig_b64.as_bytes());

            let (layout4, secret4) = make_chatgpt_record0(&jwt_attack4, b"acct-4");
            // Verify direct circuit rejection AND real mpz-zk rejection on '+'.
            let claim4_dec_delim_pos =
                (honest_spec2.claim_b64_rel / 4) * 3 + (honest_spec2.prefix_skip as usize);
            let circ4 = jwt_b64url_claim_extract_circuit(
                corrupted_pay_b64.len(),
                claim4_dec_delim_pos,
                honest_spec2.claim_key,
                honest_spec2.val_len,
            );
            let out_bits = circ4
                .evaluate(bytes_to_lsb0_bits(&corrupted_pay_b64))
                .expect("evaluate invalid b64url");
            let out_bytes = lsb0_bits_to_bytes(&out_bits);
            assert_eq!(
                out_bytes[0], 0x00,
                "Attack 4: non-canonical Base64URL char {:?} MUST evaluate claim_ok == 0x00",
                bad_char as char
            );

            let (p_res4, v_res4) = run_real_mpz_zk_nullifier(
                &ferret_p,
                &ferret_v,
                &mut ctx_p,
                &mut ctx_v,
                &layout4,
                &secret4,
                &honest_spec2,
                salt,
            )
            .await;
            assert!(
                p_res4.is_err(),
                "Attack 4 ({:?}) MUST fail on prover in real mpz-zk",
                bad_char as char
            );
            assert!(
                v_res4.is_err(),
                "Attack 4 ({:?}) MUST fail on verifier in real mpz-zk",
                bad_char as char
            );
        }

        // --------------------------------------------------------------------
        // Attack 5: Smuggling inside segment #3 (`(dot2_rel + 1)..span_len`)
        // (5a: `, Bearer <real_jwt>`, 5b: extra `.` in segment #3)
        // -> full-span `jwt_segment2_dot_check_circuit` MUST reject BOTH in real mpz-zk!
        // --------------------------------------------------------------------
        let real_pay_b64 = encode_b64url_no_pad(
            br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-real-victim"},"exp":1770864000}"#,
        );
        let smuggled_bearer_jwt = format!(
            "{header_b64}.{trunc_pay_b64}.{sig_b64}, Bearer {header_b64}.{real_pay_b64}.{sig_b64}"
        );
        let (layout5a, secret5a) = make_chatgpt_record0(smuggled_bearer_jwt.as_bytes(), b"acct-5a");
        assert!(
            locate_jwt_nullifier_spec(&layout5a, &secret5a)?.is_none(),
            "honest locator MUST ignore Authorization value containing smuggled `, Bearer ...`"
        );
        validate_jwt_nullifier_spec(&layout5a, &honest_spec2)?;
        let (p_res5a, v_res5a) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout5a,
            &secret5a,
            &honest_spec2,
            salt,
        )
        .await;
        assert!(
            p_res5a.is_err() && p_res5a.unwrap_err().to_string().contains("dot-delimiter"),
            "Attack 5a (smuggled `, Bearer <real_jwt>` in segment #3) MUST fail full-span check on prover"
        );
        assert!(
            v_res5a.is_err() && v_res5a.unwrap_err().to_string().contains("dot-delimiter"),
            "Attack 5a (smuggled `, Bearer <real_jwt>` in segment #3) MUST fail full-span check on verifier"
        );

        let extra_dot_jwt = format!("{header_b64}.{trunc_pay_b64}.{sig_b64}.extraSegment");
        let (layout5b, secret5b) = make_chatgpt_record0(extra_dot_jwt.as_bytes(), b"acct-5b");
        assert!(
            locate_jwt_nullifier_spec(&layout5b, &secret5b)?.is_none(),
            "honest locator MUST ignore 4-segment JWT with extra '.' in segment #3"
        );
        validate_jwt_nullifier_spec(&layout5b, &honest_spec2)?;
        let (p_res5b, v_res5b) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &layout5b,
            &secret5b,
            &honest_spec2,
            salt,
        )
        .await;
        assert!(
            p_res5b.is_err() && p_res5b.unwrap_err().to_string().contains("dot-delimiter"),
            "Attack 5b (extra '.' inside segment #3) MUST fail full-span check on prover"
        );
        assert!(
            v_res5b.is_err() && v_res5b.unwrap_err().to_string().contains("dot-delimiter"),
            "Attack 5b (extra '.' inside segment #3) MUST fail full-span check on verifier"
        );

        Ok(())
    }

    #[test]
    fn jwt_outer_segments_require_canonical_base64url() -> Result<()> {
        let payload = encode_b64url_no_pad(br#"{"sub":"sample-account"}"#);
        let locate = |header: &str, signature: &str| {
            let jwt = format!("{header}.{payload}.{signature}");
            let (layout, secret) = make_chatgpt_record0(jwt.as_bytes(), b"sample");
            locate_jwt_nullifier_spec(&layout, &secret)
        };
        assert!(locate("AAAAAA", "AAAAAAA")?.is_some());
        for invalid in ["AAAAA", "AAAAAB", "AAAAAAB"] {
            assert!(locate(invalid, "AAAAAAA")?.is_none());
            assert!(locate("AAAAAA", invalid)?.is_none());
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn registry_creates_nested_directories_under_restrictive_umask() -> Result<()> {
        const CHILD: &str = "NOLDOR_REGISTRY_UMASK_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "jwt_nullifier::tests::registry_creates_nested_directories_under_restrictive_umask"])
                .env(CHILD, "1")
                .status()?;
            assert!(status.success());
            return Ok(());
        }

        let root = std::env::temp_dir().join(format!("noldor-reg-umask-{}", std::process::id()));
        let nested = root.join("nested");
        let path = nested.join("registry.json");
        // SAFETY: only this test runs in the child process.
        let previous = unsafe { libc::umask(0o777) };
        let opened = TaskNullifierRegistry::open_or_create(&path);
        unsafe {
            libc::umask(previous);
        }
        drop(opened?);
        for dir in [&root, &nested] {
            assert_eq!(fs::metadata(dir)?.permissions().mode() & 0o777, 0o700);
        }
        drop(TaskNullifierRegistry::open_or_create(&path)?);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn registry_quota_key_cap_survives_reopen() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("noldor-reg-quota-{}", std::process::id()));
        let path = dir.join("registry.json");
        drop(TaskNullifierRegistry::open_or_create(&path)?);

        // A valid snapshot may have a full quota map but spare nullifier capacity.
        let mut file = std::io::BufWriter::new(fs::File::create(&path)?);
        file.write_all(br#"{"entries":{},"account_quota_counts":{"#)?;
        for i in 0..MAX_NULLIFIER_TOTAL_ENTRIES {
            if i != 0 {
                file.write_all(b",")?;
            }
            write!(file, r#""{i:096x}":1"#)?;
        }
        file.write_all(b"}}")?;
        file.flush()?;
        drop(file);

        let reg = TaskNullifierRegistry::open_or_create(&path)?;
        let nullifier = "ab".repeat(48);
        let new = "ff".repeat(48);
        let existing = "00".repeat(48);
        assert!(
            reg.check_capacity_for_new_entry("task", &nullifier, Some(&new))
                .is_err()
        );
        assert!(
            reg.check_and_record("task", &nullifier, Some(&new))
                .is_err()
        );
        reg.check_capacity_for_new_entry("task", &nullifier, Some(&existing))?;
        assert!(reg.check_and_record("task", &nullifier, Some(&existing))?);
        drop(reg);

        let reopened = TaskNullifierRegistry::open_or_create(&path)?;
        assert!(reopened.contains("task", &nullifier));
        assert_eq!(
            reopened.state.lock().unwrap().account_quota_counts[&existing],
            2
        );
        drop(reopened);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn test_task_nullifier_registry_blocks_sybil_and_persists() -> Result<()> {
        let k_epoch = derive_nullifier_epoch_key(b"registry-test-seed", "2026-W50");
        let n_acct1_task1 =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-1", "org-alice");
        let n_acct2_task1 =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-1", "org-bob");
        let n_acct1_task2 =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-2", "org-alice");

        let q_acct1 =
            compute_ram_account_quota_key_sha384(&k_epoch, "api.anthropic.com", "org-alice");
        let q_acct2 =
            compute_ram_account_quota_key_sha384(&k_epoch, "api.anthropic.com", "org-bob");

        // 1. In-memory registry checks.
        let mem = TaskNullifierRegistry::new_in_memory();
        assert!(!mem.contains("task-1", &n_acct1_task1));
        assert!(mem.check_and_record("task-1", &n_acct1_task1, Some(&q_acct1))?);
        assert!(mem.contains("task-1", &n_acct1_task1));
        assert!(
            !mem.check_and_record("task-1", &n_acct1_task1, Some(&q_acct1))?,
            "Sybil duplicate on same task MUST return Ok(false)"
        );
        assert!(mem.check_and_record("task-1", &n_acct2_task1, Some(&q_acct2))?);
        assert!(mem.check_and_record("task-2", &n_acct1_task2, Some(&q_acct1))?);

        // 2. Persistent atomic 0o600 registry checks across reopen.
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "noldor-nullifier-test-{}-{seq}",
            std::process::id()
        ));
        let reg_path = dir.join("nullifiers.json");

        {
            let reg = TaskNullifierRegistry::open_or_create(&reg_path)?;
            #[cfg(unix)]
            {
                let mode = fs::metadata(&reg_path)?.permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "newly created registry MUST have 0o600 permissions");
            }

            assert!(reg.check_and_record("task-1", &n_acct1_task1, Some(&q_acct1))?);
            assert!(
                !reg.check_and_record("task-1", &n_acct1_task1, Some(&q_acct1))?,
                "Sybil duplicate MUST be blocked before restart"
            );
            assert!(reg.check_and_record("task-1", &n_acct2_task1, Some(&q_acct2))?);
            assert!(reg.check_and_record("task-2", &n_acct1_task2, Some(&q_acct1))?);

            #[cfg(unix)]
            {
                let mode = fs::metadata(&reg_path)?.permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "updated registry MUST retain 0o600 permissions");
            }
        }

        // Reopen from disk and confirm persistence + Sybil blocking survive restart.
        {
            let reopened = TaskNullifierRegistry::open_or_create(&reg_path)?;
            assert!(reopened.contains("task-1", &n_acct1_task1));
            assert!(reopened.contains("task-1", &n_acct2_task1));
            assert!(reopened.contains("task-2", &n_acct1_task2));
            assert!(
                !reopened.check_and_record("task-1", &n_acct1_task1, Some(&q_acct1))?,
                "Sybil duplicate MUST remain blocked after reopen"
            );
            assert!(
                !reopened.check_and_record("task-2", &n_acct1_task2, Some(&q_acct1))?,
                "task-2 duplicate MUST remain blocked after reopen"
            );
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_nullifier_kdf_host_case_insensitivity() {
        let k_epoch = derive_nullifier_epoch_key(b"case-insensitivity-seed", "2026-W50");
        let qs2_hash = compute_native_qs2_nullifier_hash(&[0x55u8; 32], b"user-case-test");

        // 1. `derive_nullifier_salt` MUST be invariant to ASCII host casing.
        let salt_lower = derive_nullifier_salt(&k_epoch, "chatgpt.com", "task-case-1");
        let salt_mixed = derive_nullifier_salt(&k_epoch, "ChatGPT.com", "task-case-1");
        let salt_upper = derive_nullifier_salt(&k_epoch, "CHATGPT.COM", "task-case-1");
        assert_eq!(salt_lower, salt_mixed);
        assert_eq!(salt_lower, salt_upper);
        assert_ne!(
            salt_lower,
            derive_nullifier_salt(&k_epoch, "api.openai.com", "task-case-1")
        );

        // 2. `finalize_qs2_nullifier_sha384` MUST be invariant to ASCII host casing.
        let qs2_lower = finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-case-1", &qs2_hash);
        let qs2_mixed = finalize_qs2_nullifier_sha384(&k_epoch, "ChatGPT.com", "task-case-1", &qs2_hash);
        let qs2_upper = finalize_qs2_nullifier_sha384(&k_epoch, "CHATGPT.COM", "task-case-1", &qs2_hash);
        assert_eq!(qs2_lower, qs2_mixed);
        assert_eq!(qs2_lower, qs2_upper);
        assert_ne!(
            qs2_lower,
            finalize_qs2_nullifier_sha384(&k_epoch, "api.openai.com", "task-case-1", &qs2_hash)
        );

        // 3. `compute_ram_nullifier_sha384` MUST be invariant to ASCII host casing.
        let anth_lower =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-case-1", "org_abc");
        let anth_mixed =
            compute_ram_nullifier_sha384(&k_epoch, "API.Anthropic.COM", "task-case-1", "org_abc");
        let oai_lower =
            compute_ram_nullifier_sha384(&k_epoch, "api.openai.com", "task-case-1", "org_abc");
        let oai_mixed =
            compute_ram_nullifier_sha384(&k_epoch, "Api.OpenAI.Com", "task-case-1", "org_abc");
        assert_eq!(anth_lower, anth_mixed);
        assert_eq!(oai_lower, oai_mixed);
        assert_ne!(anth_lower, oai_lower);
    }

    #[test]
    fn test_validate_rejects_duplicate_auth_and_non_bearer_prefix() -> Result<()> {
        let header_b64 = encode_b64url_no_pad(br#"{"alg":"RS256","typ":"JWT"}"#);
        let payload_b64 = encode_b64url_no_pad(
            br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-prefix-test"},"exp":1770864000}"#,
        );
        let sig_b64 = encode_b64url_no_pad(&[0x33u8; 32]);
        let jwt = format!("{header_b64}.{payload_b64}.{sig_b64}");

        // Obtain a valid baseline spec for `jwt` (with auth_span_index adjusted to 0 below).
        let (base_layout, base_secret) = make_chatgpt_record0(jwt.as_bytes(), b"acct-0");
        let base_spec = locate_jwt_nullifier_spec(&base_layout, &base_secret)?
            .expect("baseline spec must be found");
        let mut spec_idx0 = base_spec.clone();
        spec_idx0.auth_span_index = 0;

        // Helper to construct a Record0Layout with custom Authorization header line(s).
        let build_layout =
            |lines: &[(&str, Option<(&str, &[u8])>, &str)]| -> (Record0Layout, Vec<u8>) {
                let mut masked = Vec::new();
                let mut spans = Vec::new();
                let mut secret_bytes = Vec::new();
                masked.extend_from_slice(
                    b"POST /backend-api/codex/responses HTTP/1.1\r\nHost: chatgpt.com\r\n",
                );
                for (prefix, span_opt, suffix) in lines {
                    masked.extend_from_slice(prefix.as_bytes());
                    if let Some((hdr_name, secret)) = span_opt {
                        let start = masked.len();
                        masked.extend(std::iter::repeat_n(0u8, secret.len()));
                        let end = masked.len();
                        spans.push(SecretSpan {
                            header_name: (*hdr_name).to_string(),
                            start,
                            end,
                        });
                        secret_bytes.extend_from_slice(secret);
                    }
                    masked.extend_from_slice(suffix.as_bytes());
                    masked.extend_from_slice(b"\r\n");
                }
                masked.extend_from_slice(b"\r\n");
                let header_len = masked.len();
                masked.push(0x17);
                let layout = Record0Layout {
                    header_len,
                    secret_spans: spans,
                    masked_inner_plaintext: masked,
                };
                layout.validate().expect("custom test layout must be valid");
                (layout, secret_bytes)
            };

        // 1. Duplicate "authorization" spans MUST be rejected by both validator and locator.
        let (dup_layout, dup_secret) = build_layout(&[
            ("Authorization: Bearer ", Some(("authorization", jwt.as_bytes())), ""),
            ("Authorization: Bearer ", Some(("authorization", jwt.as_bytes())), ""),
        ]);
        assert!(
            validate_jwt_nullifier_spec(&dup_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject duplicate authorization spans"
        );
        assert!(
            locate_jwt_nullifier_spec(&dup_layout, &dup_secret).is_err(),
            "locate_jwt_nullifier_spec MUST reject duplicate authorization spans"
        );

        // Mixed-case duplicate span header_name ("Authorization" + "authorization") also rejected.
        let (dup_case_layout, dup_case_secret) = build_layout(&[
            ("Authorization: Bearer ", Some(("Authorization", jwt.as_bytes())), ""),
            ("authorization: Bearer ", Some(("authorization", jwt.as_bytes())), ""),
        ]);
        assert!(validate_jwt_nullifier_spec(&dup_case_layout, &spec_idx0).is_err());
        assert!(locate_jwt_nullifier_spec(&dup_case_layout, &dup_case_secret).is_err());

        // Duplicate unmasked second `Authorization:` header line also rejected.
        let (dup_cleartext_layout, _) = build_layout(&[
            ("Authorization: Bearer ", Some(("authorization", jwt.as_bytes())), ""),
            ("Authorization: Bearer cleartext.jwt.here", None, ""),
        ]);
        assert!(
            validate_jwt_nullifier_spec(&dup_cleartext_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject duplicate cleartext Authorization header"
        );

        // 2. Empty prefix (`Authorization: <jwt>`) MUST be rejected.
        let (empty_prefix_layout, empty_prefix_secret) = build_layout(&[(
            "Authorization: ",
            Some(("authorization", jwt.as_bytes())),
            "",
        )]);
        assert!(
            validate_jwt_nullifier_spec(&empty_prefix_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject empty Authorization prefix"
        );
        assert!(
            locate_jwt_nullifier_spec(&empty_prefix_layout, &empty_prefix_secret).is_err(),
            "locate_jwt_nullifier_spec MUST reject empty Authorization prefix"
        );

        // 3. `Basic ` prefix (`Authorization: Basic <jwt>`) MUST be rejected.
        let (basic_layout, basic_secret) = build_layout(&[(
            "Authorization: Basic ",
            Some(("authorization", jwt.as_bytes())),
            "",
        )]);
        assert!(
            validate_jwt_nullifier_spec(&basic_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject Basic Authorization prefix"
        );
        assert!(
            locate_jwt_nullifier_spec(&basic_layout, &basic_secret).is_err(),
            "locate_jwt_nullifier_spec MUST reject Basic Authorization prefix"
        );

        // 4. Smuggled prefix (`Authorization: Foo, Bearer <jwt>`) MUST be rejected.
        let (smuggled_prefix_layout, _) = build_layout(&[(
            "Authorization: Foo, Bearer ",
            Some(("authorization", jwt.as_bytes())),
            "",
        )]);
        assert!(
            validate_jwt_nullifier_spec(&smuggled_prefix_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject non-OWS text before Bearer prefix"
        );

        // 5. Cleartext trailing suffix (`Authorization: Bearer <jwt>, Bearer real.jwt.sig`) rejected.
        let (trailing_suffix_layout, _) = build_layout(&[(
            "Authorization: Bearer ",
            Some(("authorization", jwt.as_bytes())),
            ", Bearer real.jwt.sig",
        )]);
        assert!(
            validate_jwt_nullifier_spec(&trailing_suffix_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject cleartext suffix after Authorization span"
        );

        // 6. Exact case-sensitive `"Bearer "` with lowercase header name and valid HTTP OWS
        //    after `:` MUST be accepted, while lowercase `"bearer "` and mixed-case `"bEaReR "`
        //    MUST be rejected (blocks auth-header differential smuggling).
        let (ows_bearer_layout, ows_bearer_secret) = build_layout(&[(
            "authorization:\t  Bearer ",
            Some(("authorization", jwt.as_bytes())),
            "",
        )]);
        let located = locate_jwt_nullifier_spec(&ows_bearer_layout, &ows_bearer_secret)?
            .expect("exact Bearer with lowercase header name and OWS must succeed");
        validate_jwt_nullifier_spec(&ows_bearer_layout, &located)?;

        for bad_prefix in ["authorization:\t  bearer ", "Authorization: bEaReR ", "Authorization: BEARER "] {
            let (bad_case_layout, bad_case_secret) = build_layout(&[(
                bad_prefix,
                Some(("authorization", jwt.as_bytes())),
                "",
            )]);
            assert!(
                validate_jwt_nullifier_spec(&bad_case_layout, &spec_idx0).is_err(),
                "validate_jwt_nullifier_spec MUST reject non-exact Bearer prefix {bad_prefix:?}"
            );
            assert!(
                locate_jwt_nullifier_spec(&bad_case_layout, &bad_case_secret).is_err(),
                "locate_jwt_nullifier_spec MUST reject non-exact Bearer prefix {bad_prefix:?}"
            );
        }

        // 7. Oversized JWT span (`MAX_JWT_SPAN_LEN + 1`) MUST be rejected.
        let oversized_sig = "A".repeat(MAX_JWT_SPAN_LEN + 1 - header_b64.len() - payload_b64.len() - 2);
        let oversized_jwt = format!("{header_b64}.{payload_b64}.{oversized_sig}");
        assert_eq!(oversized_jwt.len(), MAX_JWT_SPAN_LEN + 1);
        let (oversized_layout, _) = build_layout(&[(
            "Authorization: Bearer ",
            Some(("authorization", oversized_jwt.as_bytes())),
            "",
        )]);
        assert!(
            validate_jwt_nullifier_spec(&oversized_layout, &spec_idx0).is_err(),
            "validate_jwt_nullifier_spec MUST reject JWT span exceeding MAX_JWT_SPAN_LEN"
        );

        Ok(())
    }

    #[test]
    fn test_locate_jwt_nullifier_spec_with_key_pinning() -> Result<()> {
        let uid = "user-PinnedChatGptId001";
        let sub = "auth0|user-PinnedChatGptId001";
        let openai_jwt =
            make_realistic_openai_jwt(uid, sub, "", 1_770_864_000, 1_770_000_000, "jti-pin", 0x22);
        let (oai_layout, oai_secret) = make_chatgpt_record0(openai_jwt.as_bytes(), b"acct-pin");

        let pinned_uid = locate_jwt_nullifier_spec_with_key(
            &oai_layout,
            &oai_secret,
            JwtClaimKey::ChatgptUserId,
        )?;
        assert_eq!(pinned_uid.claim_key, JwtClaimKey::ChatgptUserId);
        assert_eq!(pinned_uid.val_len, uid.len());

        let pinned_sub =
            locate_jwt_nullifier_spec_with_key(&oai_layout, &oai_secret, JwtClaimKey::Sub)?;
        assert_eq!(pinned_sub.claim_key, JwtClaimKey::Sub);
        assert_eq!(pinned_sub.val_len, sub.len());

        // JWT containing ONLY `"sub"` (no `"chatgpt_user_id"`):
        // - `locate_jwt_nullifier_spec` still falls back to `Sub`
        // - `locate_jwt_nullifier_spec_with_key(..., ChatgptUserId)` MUST fail cleanly!
        let sub_hdr = encode_b64url_no_pad(br#"{"alg":"RS256","typ":"JWT"}"#);
        let sub_pay = encode_b64url_no_pad(
            br#"{"iss":"https://auth.openai.com/","sub":"auth0|only-sub-user-42","exp":1770864000}"#,
        );
        let sub_sig = encode_b64url_no_pad(&[0x77u8; 32]);
        let sub_only_jwt = format!("{sub_hdr}.{sub_pay}.{sub_sig}");
        let (sub_layout, sub_secret) = make_chatgpt_record0(sub_only_jwt.as_bytes(), b"acct-sub");

        let fallback = locate_jwt_nullifier_spec(&sub_layout, &sub_secret)?
            .expect("unpinned locator must fall back to sub");
        assert_eq!(fallback.claim_key, JwtClaimKey::Sub);

        assert!(
            locate_jwt_nullifier_spec_with_key(&sub_layout, &sub_secret, JwtClaimKey::ChatgptUserId)
                .is_err(),
            "pinned ChatgptUserId locator MUST fail cleanly on sub-only JWT"
        );

        let pinned_sub_only =
            locate_jwt_nullifier_spec_with_key(&sub_layout, &sub_secret, JwtClaimKey::Sub)?;
        assert_eq!(pinned_sub_only.claim_key, JwtClaimKey::Sub);
        assert_eq!(pinned_sub_only.val_len, "auth0|only-sub-user-42".len());

        Ok(())
    }

    #[test]
    fn test_validate_unique_authorization_bearer_span_strict_framing_hardening() -> Result<()> {
        let header_b64 = encode_b64url_no_pad(br#"{"alg":"RS256","typ":"JWT"}"#);
        let payload_b64 = encode_b64url_no_pad(
            br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-hardening-01"},"exp":1770864000}"#,
        );
        let sig_b64 = encode_b64url_no_pad(&[0x44u8; 32]);
        let jwt = format!("{header_b64}.{payload_b64}.{sig_b64}");

        let make_raw_layout =
            |raw: &[u8], spans: Vec<SecretSpan>| -> Record0Layout {
                let mut masked = raw.to_vec();
                for s in &spans {
                    for b in &mut masked[s.start..s.end] {
                        *b = 0;
                    }
                }
                let header_len = masked.len();
                masked.push(0x17);
                let layout = Record0Layout {
                    header_len,
                    secret_spans: spans,
                    masked_inner_plaintext: masked,
                };
                layout.validate().expect("synthetic layout must satisfy base invariants");
                layout
            };

        let find_jwt_span = |raw: &[u8]| -> SecretSpan {
            let start = raw
                .windows(jwt.len())
                .position(|w| w == jwt.as_bytes())
                .expect("jwt present");
            SecretSpan {
                header_name: "authorization".to_string(),
                start,
                end: start + jwt.len(),
            }
        };

        // 1. Bare CR inside header block MUST be rejected.
        let bare_cr = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\rAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let l_bare_cr = make_raw_layout(bare_cr.as_bytes(), vec![find_jwt_span(bare_cr.as_bytes())]);
        assert!(
            validate_unique_authorization_bearer_span(&l_bare_cr).is_err(),
            "bare CR in header block MUST be rejected"
        );

        // 2. Bare LF / bare `\n\n` smuggling MUST be rejected.
        let bare_lf_lf = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\n\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let l_bare_lf_lf = make_raw_layout(
            bare_lf_lf.as_bytes(),
            vec![find_jwt_span(bare_lf_lf.as_bytes())],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_bare_lf_lf).is_err(),
            "bare \\n\\n in header block MUST be rejected"
        );

        let bare_lf = format!(
            "POST /v1 HTTP/1.1\nHost: chatgpt.com\r\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let l_bare_lf = make_raw_layout(bare_lf.as_bytes(), vec![find_jwt_span(bare_lf.as_bytes())]);
        assert!(
            validate_unique_authorization_bearer_span(&l_bare_lf).is_err(),
            "bare LF on request line MUST be rejected"
        );

        // 3. Premature `\r\n\r\n` or missing trailing `\r\n\r\n` MUST be rejected.
        let premature = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\n\r\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let l_premature =
            make_raw_layout(premature.as_bytes(), vec![find_jwt_span(premature.as_bytes())]);
        assert!(
            validate_unique_authorization_bearer_span(&l_premature).is_err(),
            "premature CRLFCRLF inside head MUST be rejected"
        );

        let no_term = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\nAuthorization: Bearer {jwt}\r\n"
        );
        let l_no_term = make_raw_layout(no_term.as_bytes(), vec![find_jwt_span(no_term.as_bytes())]);
        assert!(
            validate_unique_authorization_bearer_span(&l_no_term).is_err(),
            "missing trailing CRLFCRLF MUST be rejected"
        );

        // 4. Second SecretSpan masking header name `"Authorization"` (or overlapping `:`) MUST be rejected.
        let masked_name = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\nAuthorization: Bearer real_hidden_tok\r\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let first_auth_off = masked_name.find("Authorization: Bearer real_hidden_tok").unwrap();
        let jwt_span_4 = find_jwt_span(masked_name.as_bytes());
        let l_masked_name = make_raw_layout(
            masked_name.as_bytes(),
            vec![
                SecretSpan {
                    header_name: "x-decoy".to_string(),
                    start: first_auth_off,
                    end: first_auth_off + "Authorization".len(),
                },
                jwt_span_4,
            ],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_masked_name).is_err(),
            "second SecretSpan masking header name \"Authorization\" MUST be rejected"
        );

        let colon_overlap = format!(
            "POST /v1 HTTP/1.1\r\nX-Tag: abc\r\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let colon_pos = colon_overlap.find("X-Tag:").unwrap() + "X-Tag".len();
        let jwt_span_colon = find_jwt_span(colon_overlap.as_bytes());
        let l_colon_overlap = make_raw_layout(
            colon_overlap.as_bytes(),
            vec![
                SecretSpan {
                    header_name: "x-tag".to_string(),
                    start: colon_pos,
                    end: colon_pos + 2,
                },
                jwt_span_colon,
            ],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_colon_overlap).is_err(),
            "SecretSpan overlapping ':' byte MUST be rejected"
        );

        // 5. obs-fold continuation lines (leading ' ' or '\t') MUST be rejected.
        for fold in [" continuation", "\tcontinuation"] {
            let obs_fold = format!(
                "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\n{fold}\r\nAuthorization: Bearer {jwt}\r\n\r\n"
            );
            let l_obs = make_raw_layout(
                obs_fold.as_bytes(),
                vec![find_jwt_span(obs_fold.as_bytes())],
            );
            assert!(
                validate_unique_authorization_bearer_span(&l_obs).is_err(),
                "obs-fold line {fold:?} MUST be rejected"
            );
        }

        // 6. OWS before ':' MUST be rejected (both on Authorization and on other headers).
        for bad_hdr in [
            format!("POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\nAuthorization : Bearer {jwt}\r\n\r\n"),
            format!("POST /v1 HTTP/1.1\r\nX-Foo : bar\r\nAuthorization: Bearer {jwt}\r\n\r\n"),
        ] {
            let l_ows_colon = make_raw_layout(
                bad_hdr.as_bytes(),
                vec![find_jwt_span(bad_hdr.as_bytes())],
            );
            assert!(
                validate_unique_authorization_bearer_span(&l_ows_colon).is_err(),
                "OWS before ':' MUST be rejected"
            );
        }

        // 7. Line-0 Authorization (and ANY SecretSpan overlapping line 0) MUST be rejected.
        let line0_auth = format!("Authorization: Bearer {jwt}\r\nHost: chatgpt.com\r\n\r\n");
        let l_line0_auth = make_raw_layout(
            line0_auth.as_bytes(),
            vec![find_jwt_span(line0_auth.as_bytes())],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_line0_auth).is_err(),
            "Authorization placed on line 0 MUST be rejected"
        );

        let line0_other_span = format!(
            "POST /secret HTTP/1.1\r\nHost: chatgpt.com\r\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let secret_off = line0_other_span.find("secret").unwrap();
        let jwt_span_l0 = find_jwt_span(line0_other_span.as_bytes());
        let l_line0_span = make_raw_layout(
            line0_other_span.as_bytes(),
            vec![
                SecretSpan {
                    header_name: "x-line0".to_string(),
                    start: secret_off,
                    end: secret_off + 6,
                },
                jwt_span_l0,
            ],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_line0_span).is_err(),
            "ANY SecretSpan overlapping line 0 MUST be rejected"
        );

        // 8. Mixed-case `bEaReR ` MUST be rejected; exact `Bearer ` succeeds.
        let mixed_bearer = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\nAuthorization: bEaReR {jwt}\r\n\r\n"
        );
        let l_mixed = make_raw_layout(
            mixed_bearer.as_bytes(),
            vec![find_jwt_span(mixed_bearer.as_bytes())],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_mixed).is_err(),
            "mixed-case `bEaReR ` prefix MUST be rejected"
        );

        let exact_bearer = format!(
            "POST /v1 HTTP/1.1\r\nHost: chatgpt.com\r\nAuthorization: Bearer {jwt}\r\n\r\n"
        );
        let l_exact = make_raw_layout(
            exact_bearer.as_bytes(),
            vec![find_jwt_span(exact_bearer.as_bytes())],
        );
        assert!(
            validate_unique_authorization_bearer_span(&l_exact).is_ok(),
            "strictly framed CRLF headers with exact `Bearer ` MUST succeed"
        );

        Ok(())
    }

    #[test]
    fn test_nullifier_store_trait_object_arc_dyn() -> Result<()> {
        let k_epoch = derive_nullifier_epoch_key(b"trait-object-seed", "2026-W50");
        let n1 = compute_ram_nullifier_sha384(&k_epoch, "api.openai.com", "task-trait-1", "org-1");
        let n2 = compute_ram_nullifier_sha384(&k_epoch, "api.openai.com", "task-trait-1", "org-2");

        // 1. In-memory backend behind `Arc<dyn NullifierStore>`.
        let q1 = compute_ram_account_quota_key_sha384(&k_epoch, "api.openai.com", "org-1");
        let q2 = compute_ram_account_quota_key_sha384(&k_epoch, "api.openai.com", "org-2");
        let store: Arc<dyn NullifierStore> = Arc::new(TaskNullifierRegistry::new_in_memory());
        assert!(!store.contains("task-trait-1", &n1)?);
        assert!(store.check_and_record("task-trait-1", &n1, Some(&q1))?);
        assert!(store.contains("task-trait-1", &n1)?);
        assert!(
            !store.check_and_record("task-trait-1", &n1, Some(&q1))?,
            "duplicate nullifier via Arc<dyn NullifierStore> MUST return Ok(false)"
        );
        assert!(store.check_and_record("task-trait-1", &n2, Some(&q2))?);
        assert!(store.contains("task-trait-1", &n2)?);
        assert!(store.check_and_record("", &n1, Some(&q1)).is_err());
        assert!(store.check_and_record("task-trait-1", "", Some(&q1)).is_err());
        assert!(store.check_and_record("task-trait-1", &n1, Some("")).is_err());

        // Verify `Send + Sync` trait-object sharing across OS threads.
        let store_clone = Arc::clone(&store);
        let n1_clone = n1.clone();
        let q1_clone = q1.clone();
        let seen_in_thread = std::thread::spawn(move || -> Result<bool> {
            let dup = store_clone.check_and_record("task-trait-1", &n1_clone, Some(&q1_clone))?;
            assert!(!dup);
            store_clone.contains("task-trait-1", &n1_clone)
        })
        .join()
        .expect("worker thread must not panic")?;
        assert!(seen_in_thread);

        // 2. Disk-persisted backend behind `Arc<dyn NullifierStore>`.
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "noldor-nullifier-store-trait-test-{}-{seq}",
            std::process::id()
        ));
        let reg_path = dir.join("nullifiers.json");
        {
            let disk_store: Arc<dyn NullifierStore> =
                Arc::new(TaskNullifierRegistry::open_or_create(&reg_path)?);
            assert!(!disk_store.contains("task-trait-2", &n1)?);
            assert!(disk_store.check_and_record("task-trait-2", &n1, Some(&q1))?);
            assert!(disk_store.contains("task-trait-2", &n1)?);
            assert!(!disk_store.check_and_record("task-trait-2", &n1, Some(&q1))?);
        }
        {
            let reopened_store: Arc<dyn NullifierStore> =
                Arc::new(TaskNullifierRegistry::open_or_create(&reg_path)?);
            assert!(reopened_store.contains("task-trait-2", &n1)?);
            assert!(!reopened_store.check_and_record("task-trait-2", &n1, Some(&q1))?);
        }
        let _ = fs::remove_dir_all(&dir);

        Ok(())
    }

    #[test]
    fn test_m17_nullifier_registry_hardened_io_and_dos_caps() -> Result<()> {
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "noldor-nullifier-m17-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&dir)?;

        // 1. Directory (non-regular file) MUST be rejected by open_or_create.
        let sub_dir = dir.join("subdir");
        fs::create_dir_all(&sub_dir)?;
        assert!(
            TaskNullifierRegistry::open_or_create(&sub_dir).is_err(),
            "directory path MUST be rejected by TaskNullifierRegistry::open_or_create"
        );

        // 2. Oversized DB (> MAX_NULLIFIER_DB_FILE_BYTES) MUST be rejected cleanly without unbounded read.
        let oversized_path = dir.join("oversized.json");
        {
            let f = fs::File::create(&oversized_path)?;
            f.set_len((MAX_NULLIFIER_DB_FILE_BYTES + 1) as u64)?;
        }
        assert!(
            TaskNullifierRegistry::open_or_create(&oversized_path).is_err(),
            "registry file exceeding MAX_NULLIFIER_DB_FILE_BYTES MUST be rejected"
        );

        // 3. Symlinks (both live and dangling) MUST be rejected by open_or_create and writes.
        #[cfg(unix)]
        {
            let real_target = dir.join("real.json");
            fs::write(&real_target, b"{}\n")?;
            let live_link = dir.join("live-link.json");
            std::os::unix::fs::symlink(&real_target, &live_link)?;
            assert!(
                TaskNullifierRegistry::open_or_create(&live_link).is_err(),
                "live symlink MUST be rejected by TaskNullifierRegistry::open_or_create"
            );

            let dangling_target = dir.join("does-not-exist.json");
            let dangling_link = dir.join("dangling-link.json");
            std::os::unix::fs::symlink(&dangling_target, &dangling_link)?;
            assert!(
                TaskNullifierRegistry::open_or_create(&dangling_link).is_err(),
                "dangling symlink MUST be rejected by TaskNullifierRegistry::open_or_create"
            );
            assert!(
                !dangling_target.exists(),
                "dangling symlink target MUST NOT be created"
            );
        }

        // 4. Anti-DoS caps: MAX_NULLIFIER_TASKS & MAX_NULLIFIER_TOTAL_ENTRIES enforced before insert.
        let null_a = "11".repeat(48);
        let null_b = "22".repeat(48);
        let capped = TaskNullifierRegistry::new_in_memory().with_limits(2, 3);
        assert!(capped.check_and_record("task-1", &null_a, None)?);
        assert!(capped.check_and_record("task-2", &null_a, None)?);
        // Distinct 3rd task MUST be rejected cleanly without mutating state.
        assert!(
            capped.check_and_record("task-3", &null_a, None).is_err(),
            "new task beyond max_tasks MUST fail"
        );
        assert!(!capped.contains("task-3", &null_a));
        // Existing duplicate still returns Ok(false) even when task cap is reached.
        assert!(!capped.check_and_record("task-1", &null_a, None)?);
        // Existing task can still accept a new nullifier until max_total_entries is reached.
        assert!(capped.check_and_record("task-1", &null_b, None)?);
        // 4th total entry MUST be rejected cleanly without mutating state.
        assert!(
            capped.check_and_record("task-2", &null_b, None).is_err(),
            "new entry beyond max_total_entries MUST fail"
        );
        assert!(!capped.contains("task-2", &null_b));
        // Existing duplicate still returns Ok(false) even when total entry cap is reached.
        assert!(!capped.check_and_record("task-1", &null_b, None)?);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_r2_m5_flock_exclusion_per_account_cap_compact_json_and_capacity_precheck() -> Result<()> {
        // 1. [R3-M1] Per-account task cap + read-only `check_capacity_for_new_entry` using REAL
        //    task-scoped `compute_ram_nullifier_sha384` (distinct 384-bit hash per task!) paired
        //    with `compute_ram_account_quota_key_sha384` (internal cross-task quota key).
        let k_epoch = derive_nullifier_epoch_key(b"r3-m1-per-account-quota-seed", "2026-W50");
        let host = "api.anthropic.com";
        let q_sybil = compute_ram_account_quota_key_sha384(&k_epoch, host, "org-sybil");
        let q_sybil_upper =
            compute_ram_account_quota_key_sha384(&k_epoch, "API.Anthropic.COM", "org-sybil");
        assert_eq!(
            q_sybil, q_sybil_upper,
            "account quota key MUST be ASCII host-case-insensitive"
        );
        assert_eq!(q_sybil.len(), 96);
        let q_honest = compute_ram_account_quota_key_sha384(&k_epoch, host, "org-honest");
        assert_ne!(q_sybil, q_honest);
        assert_ne!(
            q_sybil,
            compute_ram_account_quota_key_sha384(&k_epoch, "api.openai.com", "org-sybil"),
            "account quota key MUST be domain-separated by host"
        );

        let n_sybil_t1 = compute_ram_nullifier_sha384(&k_epoch, host, "task-1", "org-sybil");
        let n_sybil_t2 = compute_ram_nullifier_sha384(&k_epoch, host, "task-2", "org-sybil");
        let n_sybil_t3 = compute_ram_nullifier_sha384(&k_epoch, host, "task-3", "org-sybil");
        let n_sybil_t4 = compute_ram_nullifier_sha384(&k_epoch, host, "task-4", "org-sybil");
        let n_honest_t3 = compute_ram_nullifier_sha384(&k_epoch, host, "task-3", "org-honest");
        let n_honest_t4 = compute_ram_nullifier_sha384(&k_epoch, host, "task-4", "org-honest");
        // All task-scoped nullifiers for the SAME account are cryptographically distinct!
        assert_ne!(n_sybil_t1, n_sybil_t2);
        assert_ne!(n_sybil_t2, n_sybil_t3);
        assert_ne!(n_sybil_t1, q_sybil);

        let reg = TaskNullifierRegistry::new_in_memory()
            .with_limits(10, 20)
            .with_per_account_limit(2);
        reg.check_capacity_for_new_entry("task-1", &n_sybil_t1, Some(&q_sybil))?;
        assert!(reg.check_and_record("task-1", &n_sybil_t1, Some(&q_sybil))?);
        reg.check_capacity_for_new_entry("task-2", &n_sybil_t2, Some(&q_sybil))?;
        assert!(reg.check_and_record("task-2", &n_sybil_t2, Some(&q_sybil))?);

        // 3rd distinct task for the same account MUST fail BOTH capacity precheck AND check_and_record
        // even though `n_sybil_t3` is a brand-new 384-bit nullifier hash!
        let cap_err = reg
            .check_capacity_for_new_entry("task-3", &n_sybil_t3, Some(&q_sybil))
            .expect_err("per-account cap MUST fail check_capacity_for_new_entry on distinct task nullifier");
        assert!(format!("{cap_err:#}").contains("per-account task capacity"));
        assert!(
            reg.check_and_record("task-3", &n_sybil_t3, Some(&q_sybil))
                .is_err(),
            "per-account cap MUST block 3rd task for same account"
        );
        assert!(!reg.contains("task-3", &n_sybil_t3));

        // [R6-N-M3] Capacity precheck is strictly membership-independent (does NOT short-circuit
        // to Ok(()) on seen pairs when account/global caps are reached), while atomic post-auth
        // `check_and_record` still returns Ok(false) for existing duplicates.
        assert!(
            reg.check_capacity_for_new_entry("task-1", &n_sybil_t1, Some(&q_sybil))
                .is_err(),
            "seen pair at per-account cap MUST NOT short-circuit check_capacity_for_new_entry"
        );
        reg.check_capacity_pre_auth("task-1")?;
        assert!(!reg.check_and_record("task-1", &n_sybil_t1, Some(&q_sybil))?);

        // A DIFFERENT honest account is NOT blocked by the Sybil account hitting its per-account cap!
        reg.check_capacity_for_new_entry("task-3", &n_honest_t3, Some(&q_honest))?;
        assert!(reg.check_and_record("task-3", &n_honest_t3, Some(&q_honest))?);
        assert!(reg.contains("task-3", &n_honest_t3));

        // Passing `None` (e.g. unlinkable QS-2 nullifiers) MUST NOT populate `account_quota_counts`.
        let qs2_unlinked_1 = finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-q1", &[0x11; 32]);
        let qs2_unlinked_2 = finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-q2", &[0x22; 32]);
        let qs2_unlinked_3 = finalize_qs2_nullifier_sha384(&k_epoch, "chatgpt.com", "task-q3", &[0x33; 32]);
        assert!(reg.check_and_record("task-q1", &qs2_unlinked_1, None)?);
        assert!(reg.check_and_record("task-q2", &qs2_unlinked_2, None)?);
        assert!(reg.check_and_record("task-q3", &qs2_unlinked_3, None)?);
        {
            let guard = reg.state.lock().unwrap();
            assert_eq!(
                guard.account_quota_counts.len(),
                2,
                "only keyed RAM quota entries (org-sybil, org-honest) should inhabit account_quota_counts"
            );
            assert_eq!(guard.account_quota_counts.get(&q_sybil), Some(&2));
            assert_eq!(guard.account_quota_counts.get(&q_honest), Some(&1));
        }

        // Trait-object `Arc<dyn NullifierStore>::check_capacity_for_new_entry` enforces identical caps!
        let trait_store: Arc<dyn NullifierStore> = Arc::new(reg);
        assert!(
            trait_store
                .check_capacity_for_new_entry("task-4", &n_sybil_t4, Some(&q_sybil))
                .is_err()
        );
        assert!(
            trait_store
                .check_capacity_for_new_entry("task-4", &n_honest_t4, Some(&q_honest))
                .is_ok()
        );

        // 2. Compact JSON persistence + backward compatibility with legacy pretty-printed JSON
        //    (including a legacy file with a task literally named `"entries"`) + cross-restart
        //    persistence of `account_quota_counts`.
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "noldor-nullifier-r2-m5-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&dir)?;
        let reg_path = dir.join("nullifiers.json");

        // Pre-seed a legacy pretty-printed JSON file on disk (with both a normal task AND a task
        // literally named `"entries"`) and confirm open_or_create reads it unambiguously.
        let acct_named_entries = "aa".repeat(48);
        let acct_legacy = "bb".repeat(48);
        let legacy_pretty = format!(
            "{{\n  \"entries\": [\n    \"{acct_named_entries}\"\n  ],\n  \"legacy-task\": [\n    \"{acct_legacy}\"\n  ]\n}}\n"
        );
        fs::write(&reg_path, legacy_pretty.as_bytes())?;
        #[cfg(unix)]
        fs::set_permissions(&reg_path, fs::Permissions::from_mode(0o600))?;
        {
            let opened = TaskNullifierRegistry::open_or_create(&reg_path)?;
            assert!(opened.contains("legacy-task", &acct_legacy));
            assert!(opened.contains("entries", &acct_named_entries));
            assert!(opened.check_and_record("task-1", &n_sybil_t1, Some(&q_sybil))?);
            assert!(opened.check_and_record("task-2", &n_sybil_t2, Some(&q_sybil))?);

            // Persisted file MUST now be compact JSON (single line + trailing newline).
            let on_disk = fs::read_to_string(&reg_path)?;
            assert_eq!(
                on_disk.lines().count(),
                1,
                "TaskNullifierRegistry MUST persist compact single-line JSON, got: {on_disk:?}"
            );
            assert!(
                on_disk.contains("account_quota_counts"),
                "persisted V2 JSON MUST record account_quota_counts"
            );

            // 3. Unix `flock` exclusion: second open_or_create AND cross-process flock MUST fail!
            #[cfg(unix)]
            {
                let lock_path = sidecar_lock_path(&reg_path);
                let lock_mode = fs::metadata(&lock_path)?.permissions().mode() & 0o777;
                assert_eq!(lock_mode, 0o600, "sidecar lock file MUST have 0o600 permissions");

                // Independent open file description in same process MUST fail closed with flock error.
                let err_same = TaskNullifierRegistry::open_or_create(&reg_path)
                    .expect_err("concurrent open_or_create while lock is held MUST fail closed");
                assert!(
                    format!("{err_same:#}").contains("already held exclusively"),
                    "unexpected flock error: {err_same:#}"
                );

                // Cross-process `flock(LOCK_EX | LOCK_NB)` check via child python3 process.
                if let Ok(status) = std::process::Command::new("python3")
                    .arg("-c")
                    .arg("import fcntl, sys\nf = open(sys.argv[1], 'r+')\ntry:\n    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n    sys.exit(0)\nexcept BlockingIOError:\n    sys.exit(42)\n")
                    .arg(&lock_path)
                    .status()
                {
                    assert_eq!(
                        status.code(),
                        Some(42),
                        "separate OS process MUST observe EWOULDBLOCK on TaskNullifierRegistry flock"
                    );
                }
            }
        }

        // After dropping `opened`, lock is released: reopen succeeds AND cross-process lock holder
        // blocks our `open_or_create`!
        #[cfg(unix)]
        {
            let lock_path = sidecar_lock_path(&reg_path);
            if let Ok(mut child) = std::process::Command::new("python3")
                .arg("-c")
                .arg("import fcntl, sys\nf = open(sys.argv[1], 'r+')\nfcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\nsys.stdout.write('LOCKED\\n')\nsys.stdout.flush()\nsys.stdin.read()\n")
                .arg(&lock_path)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
            {
                use std::io::{BufRead as _, BufReader};
                let stdout = child.stdout.take().expect("child stdout");
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                reader.read_line(&mut line)?;
                assert_eq!(line.trim(), "LOCKED");

                let cross_err = TaskNullifierRegistry::open_or_create(&reg_path)
                    .expect_err("open_or_create MUST fail closed when another OS process holds flock");
                assert!(
                    format!("{cross_err:#}").contains("already held exclusively"),
                    "unexpected cross-process flock error: {cross_err:#}"
                );

                drop(child.stdin.take());
                let _ = child.wait();
            }
        }

        // Once all holders exit, open_or_create succeeds cleanly, sees persisted entries AND
        // persisted `account_quota_counts` so per-account cap survives restarts!
        let reopened = TaskNullifierRegistry::open_or_create(&reg_path)?.with_per_account_limit(2);
        assert!(reopened.contains("legacy-task", &acct_legacy));
        assert!(reopened.contains("entries", &acct_named_entries));
        assert!(reopened.contains("task-1", &n_sybil_t1));
        assert!(reopened.contains("task-2", &n_sybil_t2));
        assert!(
            reopened
                .check_capacity_for_new_entry("task-3", &n_sybil_t3, Some(&q_sybil))
                .is_err(),
            "persisted account_quota_counts MUST continue enforcing per-account cap after reopen"
        );
        assert!(
            reopened
                .check_and_record("task-3", &n_sybil_t3, Some(&q_sybil))
                .is_err()
        );
        drop(reopened);

        // 4. Verify full rollback (entries + total_entries + account_quota_counts) on persist failure.
        {
            let rollback_dir = dir.join("rollback-sub");
            create_private_test_dir(&rollback_dir)?;
            let rollback_path = rollback_dir.join("nullifiers.json");
            let reg_rb = TaskNullifierRegistry::open_or_create(&rollback_path)?;
            // Replace target file with a directory to force atomic persist failure!
            fs::remove_file(&rollback_path)?;
            fs::create_dir(&rollback_path)?;
            assert!(
                reg_rb
                    .check_and_record("task-rb", &n_sybil_t1, Some(&q_sybil))
                    .is_err(),
                "persist failure onto directory path MUST fail"
            );
            assert!(!reg_rb.contains("task-rb", &n_sybil_t1));
            let guard = reg_rb.state.lock().unwrap();
            assert_eq!(guard.total_entries, 0, "total_entries MUST roll back on persist failure");
            assert!(guard.entries.is_empty(), "entries MUST roll back on persist failure");
            assert!(
                guard.account_quota_counts.is_empty(),
                "account_quota_counts MUST roll back on persist failure"
            );
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_r5_bound_db_dirfd_hardening_post_rename_indeterminate_and_exact_byte_cap() -> Result<()>
    {
        let dir = std::env::temp_dir().join(format!(
            "noldor-r5-nullifier-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        create_private_test_dir(&dir)?;

        // 1. [A3-H1] `open_or_create_bound` binds signing_key_fingerprint_sha384 + epoch and
        //    fails closed on mismatch while preserving backward compatibility via `open_or_create`.
        let fp1 = "a".repeat(96);
        let fp2 = "b".repeat(96);
        let epoch1 = "epoch-2026-q1";
        let epoch2 = "epoch-2026-q2";
        let nul_b1 = "1a".repeat(48);
        let acct_b1 = "1b".repeat(48);
        let nul_b2 = "2a".repeat(48);
        let acct_b2 = "2b".repeat(48);
        let n_leg = "3c".repeat(48);
        let bound_path = dir.join("bound-nullifiers.json");
        {
            let reg = TaskNullifierRegistry::open_or_create_bound(
                &bound_path,
                Some(&fp1),
                Some(epoch1),
            )?;
            assert!(reg.check_and_record("task-b1", &nul_b1, Some(&acct_b1))?);
            let on_disk = fs::read_to_string(&bound_path)?;
            assert!(on_disk.contains(&fp1));
            assert!(on_disk.contains(epoch1));
        }

        // Reopen with matching fingerprint + epoch succeeds & preserves entries.
        {
            let reg = TaskNullifierRegistry::open_or_create_bound(
                &bound_path,
                Some(&fp1),
                Some(epoch1),
            )?;
            assert!(reg.contains("task-b1", &nul_b1));
        }

        // Reopen with mismatched fingerprint FAILS CLOSED.
        let err_fp = TaskNullifierRegistry::open_or_create_bound(
            &bound_path,
            Some(&fp2),
            Some(epoch1),
        )
        .expect_err("mismatched signing_key_fingerprint_sha384 MUST fail closed");
        assert!(
            format!("{err_fp:#}").contains("signing_key_fingerprint_sha384"),
            "unexpected err_fp: {err_fp:#}"
        );

        // Reopen with mismatched epoch FAILS CLOSED.
        let err_epoch = TaskNullifierRegistry::open_or_create_bound(
            &bound_path,
            Some(&fp1),
            Some(epoch2),
        )
        .expect_err("mismatched epoch MUST fail closed");
        assert!(
            format!("{err_epoch:#}").contains("epoch"),
            "unexpected err_epoch: {err_epoch:#}"
        );

        // Backward-compatible `open_or_create` preserves stored bindings on disk across writes!
        {
            let reg = TaskNullifierRegistry::open_or_create(&bound_path)?;
            assert!(reg.contains("task-b1", &nul_b1));
            assert!(reg.check_and_record("task-b2", &nul_b2, Some(&acct_b2))?);
        }
        assert!(
            TaskNullifierRegistry::open_or_create_bound(&bound_path, Some(&fp2), Some(epoch1))
                .is_err(),
            "open_or_create MUST preserve stored fingerprint binding across writes"
        );

        // [R6-N-H3] Populated legacy unbound DB MUST be rejected by `open_or_create_bound`
        // and require explicit operator migration via `migrate_legacy_binding`.
        let legacy_path = dir.join("legacy-adopt.json");
        fs::write(&legacy_path, format!(r#"{{"t-leg":["{n_leg}"]}}"#))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&legacy_path, fs::Permissions::from_mode(0o600))?;
        }
        let populated_err = TaskNullifierRegistry::open_or_create_bound(
            &legacy_path,
            Some(&fp1),
            Some(epoch1),
        )
        .expect_err("populated legacy unbound DB MUST fail closed in open_or_create_bound");
        assert!(format!("{populated_err:#}").contains("migrate_legacy_binding"));
        {
            let reg = TaskNullifierRegistry::migrate_legacy_binding(&legacy_path, &fp1, epoch1)?;
            assert!(reg.contains("t-leg", &n_leg));
            reg.verify_binding(&fp1, epoch1)?;
        }
        assert!(
            TaskNullifierRegistry::open_or_create_bound(&legacy_path, Some(&fp2), Some(epoch1))
                .is_err(),
            "migrated binding on legacy DB MUST be persisted and enforced on reopen"
        );

        // Empty legacy unbound DB (`{}`) IS automatically bound by `open_or_create_bound`.
        let empty_legacy_path = dir.join("legacy-empty.json");
        fs::write(&empty_legacy_path, r#"{}"#)?;
        #[cfg(unix)]
        fs::set_permissions(&empty_legacy_path, fs::Permissions::from_mode(0o600))?;
        {
            let reg = TaskNullifierRegistry::open_or_create_bound(
                &empty_legacy_path,
                Some(&fp1),
                Some(epoch1),
            )?;
            reg.verify_binding(&fp1, epoch1)?;
        }
        assert!(
            TaskNullifierRegistry::open_or_create_bound(&empty_legacy_path, Some(&fp2), Some(epoch1))
                .is_err(),
            "auto-bound empty legacy DB MUST persist and enforce binding on reopen"
        );

        // 2. [A3-M8/M13] Unix fstat mode check (`mode & 0o022 == 0`) & `O_DIRECTORY | O_NOFOLLOW`
        //    on parent directory.
        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt as _, symlink};

            let bad_mode_path = dir.join("group-writable.json");
            fs::write(&bad_mode_path, r#"{"entries":{}}"#)?;
            fs::set_permissions(&bad_mode_path, fs::Permissions::from_mode(0o660))?;
            let mode_err = TaskNullifierRegistry::open_or_create(&bad_mode_path)
                .expect_err("group-writable 0o660 DB file MUST fail closed");
            assert!(format!("{mode_err:#}").contains("group/world-writable"));

            fs::set_permissions(&bad_mode_path, fs::Permissions::from_mode(0o606))?;
            assert!(
                TaskNullifierRegistry::open_or_create(&bad_mode_path).is_err(),
                "world-writable 0o606 DB file MUST fail closed"
            );

            // Symlinked parent directory MUST be rejected by `O_DIRECTORY | O_NOFOLLOW`!
            let real_sub = dir.join("real-sub");
            create_private_test_dir(&real_sub)?;
            let sym_sub = dir.join("sym-sub");
            symlink(&real_sub, &sym_sub)?;
            let sym_parent_db = sym_sub.join("nullifiers.json");
            let sym_err = TaskNullifierRegistry::open_or_create(&sym_parent_db)
                .expect_err("symlinked parent directory MUST be rejected by O_DIRECTORY|O_NOFOLLOW");
            assert!(
                format!("{sym_err:#}").contains("symlink")
                    || format!("{sym_err:#}").contains("parent directory"),
                "unexpected symlink parent error: {sym_err:#}"
            );
        }

        // 3. [A3-M9] Post-rename dir-sync failure (`PersistOutcome::IndeterminatePostRename`)
        //    MUST fail closed WITHOUT rolling back the already-renamed entry in memory!
        {
            let nul_indet = "4a".repeat(48);
            let acct_indet = "4b".repeat(48);
            let indet_path = dir.join("indeterminate.json");
            let reg = TaskNullifierRegistry::open_or_create(&indet_path)?
                .with_fail_post_rename_sync(true);
            let err = reg
                .check_and_record("task-indet", &nul_indet, Some(&acct_indet))
                .expect_err("post-rename dir-sync failure MUST return Err (fail closed)");
            assert!(format!("{err:#}").contains("indeterminate"));
            assert!(
                reg.contains("task-indet", &nul_indet),
                "already-renamed entry MUST NOT be rolled back in RAM on post-rename sync failure"
            );
            // Retry of same (task, nullifier) MUST return Ok(false) (SYBIL_DUPLICATE), never double-accept!
            assert!(
                !reg.check_and_record("task-indet", &nul_indet, Some(&acct_indet))?,
                "subsequent retry after indeterminate post-rename sync MUST detect duplicate"
            );
            let on_disk = fs::read_to_string(&indet_path)?;
            assert!(
                on_disk.contains(&nul_indet),
                "renamed file on disk already contains the committed nullifier"
            );
        }

        // 4. [A3-L15] `check_capacity_for_new_entry` enforces exact compact JSON serialized byte
        //    delta against `max_db_file_bytes` pre-send!
        {
            let n_cap_1 = "51".repeat(48);
            let q_cap_1 = "61".repeat(48);
            let n_cap_2 = "52".repeat(48);
            let q_cap_2 = "62".repeat(48);
            let cap_path = dir.join("exact-cap.json");
            let reg_probe = TaskNullifierRegistry::open_or_create_bound(
                &cap_path,
                Some(&fp1),
                Some(epoch1),
            )?;
            assert!(reg_probe.check_and_record("t-cap-1", &n_cap_1, Some(&q_cap_1))?);
            let base_bytes = fs::read(&cap_path)?.len();

            // Measure exact serialized size with one additional entry (new task + new quota key).
            let exact_after = {
                let mut probe_entries: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                probe_entries.insert("t-cap-1".into(), [n_cap_1.clone()].into_iter().collect());
                probe_entries.insert("t-cap-2".into(), [n_cap_2.clone()].into_iter().collect());
                let mut probe_quotas: BTreeMap<String, usize> = BTreeMap::new();
                probe_quotas.insert(q_cap_1.clone(), 1);
                probe_quotas.insert(q_cap_2.clone(), 1);
                compute_serialized_registry_bytes(
                    &probe_entries,
                    &probe_quotas,
                    Some(&fp1),
                    Some(epoch1),
                )
            };
            assert!(exact_after > base_bytes);
            drop(reg_probe);

            // Set cap to `exact_after - 1`: pre-send check AND check_and_record MUST reject!
            let reg_tight = TaskNullifierRegistry::open_or_create_bound(
                &cap_path,
                Some(&fp1),
                Some(epoch1),
            )?
            .with_max_file_bytes(exact_after - 1);
            let pre_err = reg_tight
                .check_capacity_for_new_entry("t-cap-2", &n_cap_2, Some(&q_cap_2))
                .expect_err("exact_after - 1 MUST fail pre-send capacity check");
            assert!(format!("{pre_err:#}").contains("serialized size"));
            assert!(
                reg_tight
                    .check_and_record("t-cap-2", &n_cap_2, Some(&q_cap_2))
                    .is_err()
            );
            assert!(!reg_tight.contains("t-cap-2", &n_cap_2));
            drop(reg_tight);

            // Set cap to `exact_after`: pre-send check AND check_and_record MUST succeed with exact length!
            let reg_exact = TaskNullifierRegistry::open_or_create_bound(
                &cap_path,
                Some(&fp1),
                Some(epoch1),
            )?
            .with_max_file_bytes(exact_after);
            reg_exact.check_capacity_for_new_entry("t-cap-2", &n_cap_2, Some(&q_cap_2))?;
            assert!(reg_exact.check_and_record("t-cap-2", &n_cap_2, Some(&q_cap_2))?);
            assert_eq!(fs::read(&cap_path)?.len(), exact_after);
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[tokio::test]
    async fn test_r6_qs2_full_payload_json_path_pinning_duplicates_and_unpadded_tails()
    -> Result<()> {
        let header_b64 = encode_b64url_no_pad(br#"{"alg":"RS256","typ":"JWT"}"#);
        let sig_b64 = encode_b64url_no_pad(&[0xCDu8; 64]);
        let k_epoch = derive_nullifier_epoch_key(b"r6-m2-l1-test-seed", "2026-W51");
        let salt = derive_nullifier_salt(&k_epoch, "chatgpt.com", "task-r6-m2-l1");

        // Helper to craft a raw `JwtNullifierSpec` pointing at an arbitrary byte offset `delim_pos`
        // inside `payload_bytes`, bypassing the honest locator so we can prove in-ZK rejection.
        let craft_manual_spec = |layout: &Record0Layout,
                                 jwt: &str,
                                 payload_bytes: &[u8],
                                 delim_pos: usize,
                                 claim_key: JwtClaimKey,
                                 val_len: usize|
         -> Result<JwtNullifierSpec> {
            let dot1_rel = jwt.find('.').expect("dot1");
            let dot2_rel = jwt.rfind('.').expect("dot2");
            let payload_b64_len = dot2_rel - (dot1_rel + 1);
            let dec_start = (delim_pos / 3) * 3;
            let prefix_skip = (delim_pos - dec_start) as u8;
            let claim_b64_rel = (dec_start / 3) * 4;
            let needed_dec = (prefix_skip as usize) + 1 + claim_key.key_bytes().len() + val_len + 2;
            assert!(delim_pos + 1 + claim_key.key_bytes().len() + val_len + 2 <= payload_bytes.len());
            let remaining_b64 = payload_b64_len - claim_b64_rel;
            let full_quad = needed_dec.div_ceil(3) * 4;
            let slice_b64_len = if full_quad <= remaining_b64 {
                full_quad
            } else {
                remaining_b64
            };
            let spec = JwtNullifierSpec {
                auth_span_index: 1,
                dot1_rel,
                dot2_rel,
                claim_b64_rel,
                slice_b64_len,
                prefix_skip,
                val_len,
                claim_key,
            };
            validate_jwt_nullifier_spec(layout, &spec)?;
            Ok(spec)
        };

        let (mut ctx_p, mut ctx_v) = test_st_context(1 << 20);
        let mut ferret_p = DualFerretClient::new();
        let mut ferret_v = DualFerretServer::new();
        tokio::try_join!(
            ferret_p.prewarm_sequential(&mut ctx_p, 0, 900_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 0, 900_000),
        )?;

        // --------------------------------------------------------------------
        // 1. [R6-N-L1] Canonical 2-char AND 3-char unpadded final Base64URL tails!
        //    Both `Sub` and `ChatgptUserId` whose closing `}` sits in the partial tail MUST pass,
        //    while flipping an unused trailing bit (RFC 4648 §3.5) MUST fail in-ZK!
        // --------------------------------------------------------------------
        let tail_cases: &[(&[u8], JwtClaimKey, &str, usize)] = &[
            // 16 bytes -> 22 b64 chars (rem 2)
            (br#"{"sub":"user-1"}"#, JwtClaimKey::Sub, "user-1", 2),
            // 17 bytes -> 23 b64 chars (rem 3)
            (br#"{"sub":"user-12"}"#, JwtClaimKey::Sub, "user-12", 3),
            // 64 bytes -> 86 b64 chars (rem 2)
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-tail1"}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-tail1",
                2,
            ),
            // 65 bytes -> 87 b64 chars (rem 3)
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-tail12"}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-tail12",
                3,
            ),
        ];

        for &(payload, expected_key, expected_uid, expected_rem) in tail_cases {
            let pay_b64 = encode_b64url_no_pad(payload);
            assert_eq!(
                pay_b64.len() % 4,
                expected_rem,
                "test vector must exercise rem={expected_rem} unpadded Base64URL tail"
            );
            let jwt = format!("{header_b64}.{pay_b64}.{sig_b64}");
            let (layout, secret) = make_chatgpt_record0(jwt.as_bytes(), b"acct-tail");
            let spec = locate_jwt_nullifier_spec_with_key(&layout, &secret, expected_key)?;
            assert_eq!(spec.claim_key, expected_key);
            assert_eq!(spec.val_len, expected_uid.len());

            // Verify direct circuit + real mpz-zk acceptance!
            let (p_ok, v_ok) = run_real_mpz_zk_nullifier(
                &ferret_p,
                &ferret_v,
                &mut ctx_p,
                &mut ctx_v,
                &layout,
                &secret,
                &spec,
                salt,
            )
            .await;
            let expected_hash = compute_native_qs2_nullifier_hash(&salt, expected_uid.as_bytes());
            assert_eq!(p_ok?, expected_hash);
            assert_eq!(v_ok?, expected_hash);

            // Corrupt an unused trailing bit in the final Base64URL char (non-canonical RFC 4648 §3.5):
            // low bit 0 of the final 6-bit symbol is ALWAYS an unused trailing bit for rem 2 and rem 3!
            let mut noncanon_b64 = pay_b64.as_bytes().to_vec();
            let last_val = decode_b64url_char(*noncanon_b64.last().unwrap()).unwrap();
            let flipped_val = last_val ^ 0x01;
            *noncanon_b64.last_mut().unwrap() = B64URL_ALPHABET[flipped_val as usize];
            assert!(
                decode_b64url_no_pad(&noncanon_b64).is_none(),
                "native decoder must reject non-zero unused tail bit"
            );
            let delim_pos = (spec.claim_b64_rel / 4) * 3 + (spec.prefix_skip as usize);
            let circ = jwt_b64url_claim_extract_circuit(
                noncanon_b64.len(),
                delim_pos,
                spec.claim_key,
                spec.val_len,
            );
            let out_bytes = lsb0_bits_to_bytes(&circ.evaluate(bytes_to_lsb0_bits(&noncanon_b64))?);
            assert_eq!(
                out_bytes[0], 0x00,
                "circuit MUST reject non-zero RFC 4648 §3.5 trailing bits for rem={expected_rem}"
            );
        }

        // --------------------------------------------------------------------
        // 2. [R6-N-M2] Out-of-path decoys MUST be ignored by locator AND rejected in-ZK!
        // --------------------------------------------------------------------
        // (a) Decoy `chatgpt_user_id` inside `"https://api.openai.com/profile"` + real inside `/auth`:
        let profile_decoy_pay = br#"{"https://api.openai.com/profile":{"chatgpt_user_id":"user-decoy-prof"},"https://api.openai.com/auth":{"chatgpt_user_id":"user-real-auth"}}"#;
        let profile_decoy_b64 = encode_b64url_no_pad(profile_decoy_pay);
        let profile_decoy_jwt = format!("{header_b64}.{profile_decoy_b64}.{sig_b64}");
        let (prof_layout, prof_secret) = make_chatgpt_record0(profile_decoy_jwt.as_bytes(), b"a");
        let honest_prof = locate_jwt_nullifier_spec_with_key(
            &prof_layout,
            &prof_secret,
            JwtClaimKey::ChatgptUserId,
        )?;
        assert_eq!(honest_prof.val_len, "user-real-auth".len());
        let (p_real, v_real) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &prof_layout,
            &prof_secret,
            &honest_prof,
            salt,
        )
        .await;
        assert_eq!(
            p_real?,
            compute_native_qs2_nullifier_hash(&salt, b"user-real-auth")
        );
        assert_eq!(
            v_real?,
            compute_native_qs2_nullifier_hash(&salt, b"user-real-auth")
        );

        // Adversarial prover crafts spec pointing at decoy inside `/profile`: MUST fail in-ZK!
        let decoy_marker = br#"{"chatgpt_user_id":"user-decoy-prof""#;
        let decoy_delim = profile_decoy_pay
            .windows(decoy_marker.len())
            .position(|w| w == decoy_marker)
            .unwrap();
        let evil_prof_spec = craft_manual_spec(
            &prof_layout,
            &profile_decoy_jwt,
            profile_decoy_pay,
            decoy_delim,
            JwtClaimKey::ChatgptUserId,
            "user-decoy-prof".len(),
        )?;
        let (p_decoy, v_decoy) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &prof_layout,
            &prof_secret,
            &evil_prof_spec,
            salt,
        )
        .await;
        assert!(p_decoy.is_err(), "decoy inside /profile MUST fail on prover");
        assert!(v_decoy.is_err(), "decoy inside /profile MUST fail on verifier");

        // (b) Top-level decoy `chatgpt_user_id` (depth 1, outside `/auth`): MUST fail in-ZK!
        let toplevel_decoy_pay = br#"{"chatgpt_user_id":"user-top-decoy","https://api.openai.com/auth":{"chatgpt_user_id":"user-real-auth"}}"#;
        let toplevel_decoy_b64 = encode_b64url_no_pad(toplevel_decoy_pay);
        let toplevel_decoy_jwt = format!("{header_b64}.{toplevel_decoy_b64}.{sig_b64}");
        let (top_layout, top_secret) = make_chatgpt_record0(toplevel_decoy_jwt.as_bytes(), b"a");
        let evil_top_spec = craft_manual_spec(
            &top_layout,
            &toplevel_decoy_jwt,
            toplevel_decoy_pay,
            0,
            JwtClaimKey::ChatgptUserId,
            "user-top-decoy".len(),
        )?;
        let top_circ = jwt_b64url_claim_extract_circuit(
            toplevel_decoy_b64.len(),
            0,
            JwtClaimKey::ChatgptUserId,
            "user-top-decoy".len(),
        );
        assert_eq!(
            lsb0_bits_to_bytes(&top_circ.evaluate(bytes_to_lsb0_bits(toplevel_decoy_b64.as_bytes()))?)[0],
            0x00,
            "top-level chatgpt_user_id outside /auth MUST fail in-ZK"
        );
        let honest_top = locate_jwt_nullifier_spec_with_key(
            &top_layout,
            &top_secret,
            JwtClaimKey::ChatgptUserId,
        )?;
        assert_eq!(honest_top.val_len, "user-real-auth".len());
        let _ = evil_top_spec;

        // (c) Nested decoy `"sub"` inside sub-object MUST fail in-ZK when targeted by `JwtClaimKey::Sub`!
        let nested_sub_pay = br#"{"nested":{"sub":"user-nested-decoy"},"sub":"user-real-sub"}"#;
        let nested_sub_b64 = encode_b64url_no_pad(nested_sub_pay);
        let nested_sub_delim = nested_sub_pay
            .windows(br#"{"sub":"user-nested-decoy""#.len())
            .position(|w| w == br#"{"sub":"user-nested-decoy""#)
            .unwrap();
        let nested_sub_circ = jwt_b64url_claim_extract_circuit(
            nested_sub_b64.len(),
            nested_sub_delim,
            JwtClaimKey::Sub,
            "user-nested-decoy".len(),
        );
        assert_eq!(
            lsb0_bits_to_bytes(&nested_sub_circ.evaluate(bytes_to_lsb0_bits(nested_sub_b64.as_bytes()))?)[0],
            0x00,
            "nested sub inside sub-object MUST fail in-ZK"
        );

        // --------------------------------------------------------------------
        // 3. [R6-N-M2] Duplicate keys, duplicate auth objects, whitespace-padded duplicates,
        //    unicode-escaped keys, and concatenated root objects MUST ALL fail in-ZK!
        // --------------------------------------------------------------------
        let dup_cases: &[(&[u8], JwtClaimKey, &str, &str)] = &[
            // Duplicate `chatgpt_user_id` inside `/auth`
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-one","chatgpt_user_id":"user-two"}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-one",
                "duplicate chatgpt_user_id inside /auth",
            ),
            // Duplicate `"https://api.openai.com/auth"` objects
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-one"},"https://api.openai.com/auth":{"chatgpt_user_id":"user-two"}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-one",
                "duplicate https://api.openai.com/auth objects",
            ),
            // Whitespace-padded duplicate `"https://api.openai.com/auth" : { ... }`
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-one"}, "https://api.openai.com/auth" : {"x":1}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-one",
                "whitespace-padded duplicate /auth key",
            ),
            // Duplicate top-level `"sub"`
            (
                br#"{"sub":"user-one","sub":"user-two"}"#,
                JwtClaimKey::Sub,
                "user-one",
                "duplicate top-level sub",
            ),
            // Whitespace-padded duplicate top-level `"sub" : "user-two"`
            (
                br#"{"sub":"user-one", "sub" : "user-two"}"#,
                JwtClaimKey::Sub,
                "user-one",
                "whitespace-padded duplicate sub",
            ),
            // Unicode-escaped key at depth 1 (`\u0073ub`)
            (
                br#"{"sub":"user-one","\u0073ub":"user-two"}"#,
                JwtClaimKey::Sub,
                "user-one",
                "unicode-escaped depth-1 key",
            ),
            // Unicode-escaped key inside `/auth`
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-one","chatgpt_\u0075ser_id":"user-two"}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-one",
                "unicode-escaped depth-2 auth key",
            ),
            // Concatenated root JSON objects `{"sub":"user-one"}{"sub":"user-two"}`
            (
                br#"{"sub":"user-one"}{"sub":"user-two"}"#,
                JwtClaimKey::Sub,
                "user-one",
                "concatenated root JSON objects",
            ),
        ];

        for &(pay, key, val, desc) in dup_cases {
            let pay_b64 = encode_b64url_no_pad(pay);
            let jwt = format!("{header_b64}.{pay_b64}.{sig_b64}");
            let (layout, secret) = make_chatgpt_record0(jwt.as_bytes(), b"acct-dup");
            assert!(
                locate_jwt_nullifier_spec_with_key(&layout, &secret, key).is_err(),
                "locator MUST reject {desc}"
            );
            let needle = format!("{}{val}\"", String::from_utf8_lossy(key.key_bytes()));
            let key_pos = pay
                .windows(needle.len())
                .position(|w| w == needle.as_bytes())
                .expect("first occurrence present");
            let delim_pos = key_pos - 1;
            let circ = jwt_b64url_claim_extract_circuit(pay_b64.len(), delim_pos, key, val.len());
            let out = lsb0_bits_to_bytes(&circ.evaluate(bytes_to_lsb0_bits(pay_b64.as_bytes()))?);
            assert_eq!(out[0], 0x00, "in-ZK circuit MUST reject {desc}");
        }

        // Also run a real mpz-zk rejection on duplicate `chatgpt_user_id` inside `/auth`!
        let dup_uid_pay = br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-one","chatgpt_user_id":"user-two"}}"#;
        let dup_uid_b64 = encode_b64url_no_pad(dup_uid_pay);
        let dup_uid_jwt = format!("{header_b64}.{dup_uid_b64}.{sig_b64}");
        let (dup_layout, dup_secret) = make_chatgpt_record0(dup_uid_jwt.as_bytes(), b"acct-dup");
        let dup_delim = dup_uid_pay
            .windows(br#"{"chatgpt_user_id":"user-one""#.len())
            .position(|w| w == br#"{"chatgpt_user_id":"user-one""#)
            .unwrap();
        let dup_spec = craft_manual_spec(
            &dup_layout,
            &dup_uid_jwt,
            dup_uid_pay,
            dup_delim,
            JwtClaimKey::ChatgptUserId,
            "user-one".len(),
        )?;
        let (p_dup, v_dup) = run_real_mpz_zk_nullifier(
            &ferret_p,
            &ferret_v,
            &mut ctx_p,
            &mut ctx_v,
            &dup_layout,
            &dup_secret,
            &dup_spec,
            salt,
        )
        .await;
        assert!(p_dup.is_err(), "duplicate chatgpt_user_id MUST fail on prover in mpz-zk");
        assert!(v_dup.is_err(), "duplicate chatgpt_user_id MUST fail on verifier in mpz-zk");

        Ok(())
    }

    #[test]
    fn test_r6_registry_dir_permissions_legacy_migration_preauth_capacity_binding_and_empty_tasks()
    -> Result<()> {
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "noldor-r6-nullifier-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&root)?;

        // 1. [R6-N-H2] On Unix, group-writable (`0o770`), world-writable (`0o777`), AND sticky
        //    world-writable (`0o1777`, like `/tmp`) parent directories MUST be rejected BEFORE
        //    creating `<db>.lock`!
        #[cfg(unix)]
        {
            for (label, mode) in [
                ("group-writable-770", 0o770u32),
                ("world-writable-777", 0o777u32),
                ("sticky-world-writable-1777", 0o1777u32),
            ] {
                let bad_dir = root.join(label);
                fs::create_dir_all(&bad_dir)?;
                fs::set_permissions(&bad_dir, fs::Permissions::from_mode(mode))?;
                let bad_db = bad_dir.join("nullifiers.json");
                let err = TaskNullifierRegistry::open_or_create(&bad_db)
                    .expect_err(&format!("{label} parent directory MUST be rejected"));
                assert!(
                    format!("{err:#}").contains("group/world-writable"),
                    "unexpected error for {label}: {err:#}"
                );
                assert!(
                    !sidecar_lock_path(&bad_db).exists(),
                    "sidecar lock file MUST NOT be created in rejected parent dir {label}"
                );
                // Restore 0o700 so remove_dir_all cleans up reliably.
                let _ = fs::set_permissions(&bad_dir, fs::Permissions::from_mode(0o700));
            }
        }

        // 2. [R6-N-H3 + R6-N-M11] Explicit legacy migration + `verify_binding` on both concrete
        //    `TaskNullifierRegistry` and `Arc<dyn NullifierStore>`.
        let fp1 = "1".repeat(96);
        let fp2 = "2".repeat(96);
        let ep1 = "epoch-r6-1";
        let ep2 = "epoch-r6-2";

        // Unbound in-memory registry passes `verify_binding`.
        let mem = TaskNullifierRegistry::new_in_memory();
        mem.verify_binding(&fp1, ep1)?;
        assert!(mem.verify_binding("", ep1).is_err());
        assert!(mem.verify_binding(&fp1, "  ").is_err());

        // `migrate_legacy_binding` rejects non-existent file.
        assert!(
            TaskNullifierRegistry::migrate_legacy_binding(&root.join("missing.json"), &fp1, ep1)
                .is_err()
        );

        // Populated legacy DB rejected by `open_or_create_bound`, migrated by `migrate_legacy_binding`.
        let nul_hist = "71".repeat(48);
        let pop_legacy = root.join("pop-legacy.json");
        fs::write(&pop_legacy, format!(r#"{{"task-hist":["{nul_hist}"]}}"#))?;
        #[cfg(unix)]
        fs::set_permissions(&pop_legacy, fs::Permissions::from_mode(0o600))?;

        // Opening unbound via `open_or_create` works for backward compat, but `verify_binding`
        // rejects an unbound persistent DB so it cannot be attached silently to a Verifier!
        {
            let unbound = TaskNullifierRegistry::open_or_create(&pop_legacy)?;
            assert!(
                unbound.verify_binding(&fp1, ep1).is_err(),
                "unbound persistent registry MUST fail verify_binding"
            );
        }
        assert!(
            TaskNullifierRegistry::open_or_create_bound(&pop_legacy, Some(&fp1), Some(ep1))
                .is_err()
        );
        {
            let migrated = TaskNullifierRegistry::migrate_legacy_binding(&pop_legacy, &fp1, ep1)?;
            assert!(migrated.contains("task-hist", &nul_hist));
            assert_eq!(migrated.signing_key_fingerprint_sha384(), Some(fp1.as_str()));
            assert_eq!(migrated.epoch(), Some(ep1));
            migrated.verify_binding(&fp1, ep1)?;
            assert!(migrated.verify_binding(&fp2, ep1).is_err());
            assert!(migrated.verify_binding(&fp1, ep2).is_err());
            let trait_store: Arc<dyn NullifierStore> = Arc::new(migrated);
            trait_store.verify_binding(&fp1, ep1)?;
            assert!(trait_store.verify_binding(&fp2, ep1).is_err());
            assert!(trait_store.verify_binding(&fp1, ep2).is_err());
        }
        // Conflicting migration MUST fail closed!
        assert!(TaskNullifierRegistry::migrate_legacy_binding(&pop_legacy, &fp2, ep1).is_err());
        assert!(TaskNullifierRegistry::migrate_legacy_binding(&pop_legacy, &fp1, ep2).is_err());

        // 3. [R6-N-M3] Membership-independent `check_capacity_pre_auth` & `check_capacity_for_new_entry`.
        let cap_reg = TaskNullifierRegistry::new_in_memory().with_limits(2, 2);
        let n_seen = "a".repeat(96);
        let n_unseen = "b".repeat(96);
        assert!(cap_reg.check_and_record("t1", &n_seen, None)?);
        assert!(cap_reg.check_and_record("t2", &n_seen, None)?);
        // Now at `max_total_entries = 2` and `max_tasks = 2`:
        // Seen AND unseen nullifiers MUST receive the EXACT same capacity error!
        let err_seen = cap_reg
            .check_capacity_for_new_entry("t1", &n_seen, None)
            .expect_err("seen pair at max_total_entries MUST fail capacity check");
        let err_unseen = cap_reg
            .check_capacity_for_new_entry("t1", &n_unseen, None)
            .expect_err("unseen pair at max_total_entries MUST fail capacity check");
        assert_eq!(err_seen.to_string(), err_unseen.to_string());
        assert!(
            cap_reg.check_capacity_pre_auth("t1").is_err(),
            "check_capacity_pre_auth MUST fail at max_total_entries"
        );
        assert!(
            cap_reg.check_capacity_pre_auth("t3").is_err(),
            "check_capacity_pre_auth MUST fail at max_tasks"
        );
        // Post-auth `check_and_record` still detects seen duplicate cleanly as `Ok(false)`.
        assert!(!cap_reg.check_and_record("t1", &n_seen, None)?);

        // 4. [R6-N-L2] Empty task arrays on disk MUST be normalized before computing cached
        //    `serialized_bytes` so inserting into that task neither panics in debug builds nor
        //    overcounts bytes, and pre-rename rollback restores cleanly.
        let n_real = "72".repeat(48);
        let n_first = "73".repeat(48);
        let n_only_empty = "74".repeat(48);
        let empty_arr_path = root.join("empty-task-arr.json");
        fs::write(
            &empty_arr_path,
            format!(r#"{{"entries":{{"t-empty":[],"t-real":["{n_real}"]}}}}"#),
        )?;
        #[cfg(unix)]
        fs::set_permissions(&empty_arr_path, fs::Permissions::from_mode(0o600))?;
        {
            let reg = TaskNullifierRegistry::open_or_create(&empty_arr_path)?;
            {
                let guard = reg.state.lock().unwrap();
                assert!(
                    !guard.entries.contains_key("t-empty"),
                    "empty task array must be pruned on load"
                );
                assert_eq!(
                    guard.serialized_bytes,
                    compute_serialized_registry_bytes(
                        &guard.entries,
                        &guard.account_quota_counts,
                        reg.signing_key_fingerprint_sha384(),
                        reg.epoch(),
                    )
                );
            }
            // First insertion into `"t-empty"` triggers debug_assert_eq! for exact byte delta!
            assert!(reg.check_and_record("t-empty", &n_first, None)?);
            let on_disk = fs::read(&empty_arr_path)?;
            let guard = reg.state.lock().unwrap();
            assert_eq!(on_disk.len(), guard.serialized_bytes);
        }

        // Legacy file with ONLY an empty task array (`{"t-only-empty":[]}`) is treated as empty
        // and can be auto-bound cleanly by `open_or_create_bound`!
        let only_empty_path = root.join("only-empty-task.json");
        fs::write(&only_empty_path, r#"{"t-only-empty":[]}"#)?;
        #[cfg(unix)]
        fs::set_permissions(&only_empty_path, fs::Permissions::from_mode(0o600))?;
        {
            let reg = TaskNullifierRegistry::open_or_create_bound(
                &only_empty_path,
                Some(&fp1),
                Some(ep1),
            )?;
            assert!(reg.check_and_record("t-only-empty", &n_only_empty, None)?);
        }

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn test_r7_ancestor_dir_verification_durable_creation_and_trailing_comma_rejection()
    -> Result<()> {
        // --------------------------------------------------------------------
        // 1. [R7-N-M3 + R7-N-M4] Unix ancestor verification & durable step-by-step creation.
        // --------------------------------------------------------------------
        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt as _, symlink};

            let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "noldor-r7-nullifier-test-{}-{seq}",
                std::process::id()
            ));
            create_private_test_dir(&root)?;

            // (a) Non-sticky group-writable (0o770) and world-writable (0o777) ancestors MUST be
            //     rejected even when the immediate parent directory is strict 0o700!
            for (label, ancestor_mode) in [
                ("ancestor-770", 0o770u32),
                ("ancestor-777", 0o777u32),
            ] {
                let bad_ancestor = root.join(label);
                fs::create_dir_all(&bad_ancestor)?;
                let private_child = bad_ancestor.join("private-700");
                create_private_test_dir(&private_child)?;
                fs::set_permissions(&bad_ancestor, fs::Permissions::from_mode(ancestor_mode))?;

                let db_path = private_child.join("nullifiers.json");
                let err = TaskNullifierRegistry::open_or_create(&db_path).expect_err(&format!(
                    "non-sticky writable ancestor {label} MUST be rejected even with 0o700 child"
                ));
                assert!(
                    format!("{err:#}").contains("non-sticky"),
                    "unexpected ancestor error for {label}: {err:#}"
                );
                assert!(
                    !sidecar_lock_path(&db_path).exists(),
                    "sidecar lock MUST NOT be created under rejected ancestor {label}"
                );

                // Missing child under an untrusted ancestor MUST be rejected BEFORE creating child!
                let missing_child = bad_ancestor.join("should-not-exist");
                let missing_db = missing_child.join("nullifiers.json");
                assert!(
                    TaskNullifierRegistry::open_or_create(&missing_db).is_err(),
                    "missing child under untrusted ancestor {label} MUST fail closed"
                );
                assert!(
                    !missing_child.exists(),
                    "missing child directory MUST NOT be created beneath untrusted ancestor {label}"
                );

                // Intermediate symlink traversing into untrusted ancestor MUST also be rejected!
                let sym_link = root.join(format!("sym-to-{label}"));
                symlink(&bad_ancestor, &sym_link)?;
                let sym_db = sym_link.join("private-700").join("nullifiers.json");
                assert!(
                    TaskNullifierRegistry::open_or_create(&sym_db).is_err(),
                    "intermediate symlink to untrusted ancestor {label} MUST be rejected"
                );

                // Restore 0o700 for reliable cleanup.
                let _ = fs::set_permissions(&bad_ancestor, fs::Permissions::from_mode(0o700));
            }

            // (b) Sticky ancestor (0o1777, like `/tmp`) with a private 0o700 child MUST succeed,
            //     while placing the DB directly in the 0o1777 dir MUST still fail closed!
            let sticky_ancestor = root.join("ancestor-sticky-1777");
            fs::create_dir_all(&sticky_ancestor)?;
            fs::set_permissions(&sticky_ancestor, fs::Permissions::from_mode(0o1777))?;
            let direct_sticky_db = sticky_ancestor.join("direct.json");
            assert!(
                TaskNullifierRegistry::open_or_create(&direct_sticky_db).is_err(),
                "DB directly inside sticky 0o1777 parent MUST still be rejected"
            );
            let nested_under_sticky_db = sticky_ancestor.join("priv-child").join("nullifiers.json");
            let nul_sticky = "81".repeat(48);
            {
                let reg = TaskNullifierRegistry::open_or_create(&nested_under_sticky_db)?;
                assert!(reg.check_and_record("task-sticky", &nul_sticky, None)?);
            }
            assert_eq!(
                fs::metadata(sticky_ancestor.join("priv-child"))?
                    .permissions()
                    .mode()
                    & 0o777,
                0o700,
                "newly created child under sticky ancestor must be 0o700"
            );
            let _ = fs::set_permissions(&sticky_ancestor, fs::Permissions::from_mode(0o700));

            // (c) [R7-N-M4] Step-by-step durable creation of 3 nested missing directories enforces
            //     0o700 on every level and fsyncs the containing parent directory at every level.
            let before_fsyncs = REGISTRY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
            let lvl1 = root.join("durable-a");
            let lvl2 = lvl1.join("durable-b");
            let lvl3 = lvl2.join("durable-c");
            let deep_db = lvl3.join("nullifiers.json");
            let nul_deep = "82".repeat(48);
            {
                let reg = TaskNullifierRegistry::open_or_create(&deep_db)?;
                assert!(reg.check_and_record("task-deep", &nul_deep, None)?);
            }
            let after_fsyncs = REGISTRY_DIR_CREATE_PARENT_FSYNCS.load(Ordering::Relaxed);
            assert!(
                after_fsyncs.saturating_sub(before_fsyncs) >= 3,
                "expected >= 3 containing-parent fsync calls for 3 created directory levels (got {})",
                after_fsyncs.saturating_sub(before_fsyncs)
            );
            for dir in [&lvl1, &lvl2, &lvl3] {
                assert_eq!(
                    fs::metadata(dir)?.permissions().mode() & 0o777,
                    0o700,
                    "created directory {} must have strict 0o700 mode",
                    dir.display()
                );
            }

            let _ = fs::remove_dir_all(&root);
        }

        // --------------------------------------------------------------------
        // 2. [R7-N-L1] Trailing commas (`,}` / `,]`) & consecutive commas (`,,`) MUST be rejected
        //    identically in BOTH `scan_jwt_payload_json_paths` AND `jwt_b64url_claim_extract_circuit`,
        //    while commas inside JSON strings and empty `{}`/`[]` remain valid!
        // --------------------------------------------------------------------
        let bad_comma_cases: &[(&[u8], JwtClaimKey, &str, &str)] = &[
            (
                br#"{"sub":"user-1",}"#,
                JwtClaimKey::Sub,
                "user-1",
                "trailing object comma at depth 1",
            ),
            (
                br#"{"sub":"user-1" , }"#,
                JwtClaimKey::Sub,
                "user-1",
                "trailing object comma with whitespace at depth 1",
            ),
            (
                br#"{"https://api.openai.com/auth":{"chatgpt_user_id":"user-1",}}"#,
                JwtClaimKey::ChatgptUserId,
                "user-1",
                "trailing object comma inside /auth",
            ),
            (
                br#"{"arr":[1,],"sub":"user-1"}"#,
                JwtClaimKey::Sub,
                "user-1",
                "trailing array comma",
            ),
            (
                br#"{"a":1,,"sub":"user-1"}"#,
                JwtClaimKey::Sub,
                "user-1",
                "consecutive commas",
            ),
        ];
        for &(pay, key, val, desc) in bad_comma_cases {
            assert!(
                scan_jwt_payload_json_paths(pay).is_none(),
                "native scanner MUST reject {desc}"
            );
            let pay_b64 = encode_b64url_no_pad(pay);
            let needle = format!("{}{val}\"", String::from_utf8_lossy(key.key_bytes()));
            let key_pos = pay
                .windows(needle.len())
                .position(|w| w == needle.as_bytes())
                .expect("claim needle present");
            let circ =
                jwt_b64url_claim_extract_circuit(pay_b64.len(), key_pos - 1, key, val.len());
            let out = lsb0_bits_to_bytes(&circ.evaluate(bytes_to_lsb0_bits(pay_b64.as_bytes()))?);
            assert_eq!(out[0], 0x00, "in-ZK circuit MUST reject {desc}");
        }

        // Valid JSON containing `,}`, `,]`, `,,` inside string literals plus empty `{}`/`[]` MUST pass!
        let valid_pay = br#"{"msg":",},],,","empty_obj":{},"empty_arr":[],"sub":"user-ok"}"#;
        assert!(
            scan_jwt_payload_json_paths(valid_pay).is_some(),
            "native scanner must accept valid JSON with comma-like strings and empty containers"
        );
        let valid_b64 = encode_b64url_no_pad(valid_pay);
        let sub_pos = valid_pay
            .windows(br#""sub":"user-ok""#.len())
            .position(|w| w == br#""sub":"user-ok""#)
            .unwrap();
        let valid_circ = jwt_b64url_claim_extract_circuit(
            valid_b64.len(),
            sub_pos - 1,
            JwtClaimKey::Sub,
            "user-ok".len(),
        );
        let valid_out =
            lsb0_bits_to_bytes(&valid_circ.evaluate(bytes_to_lsb0_bits(valid_b64.as_bytes()))?);
        assert_eq!(
            valid_out[0], 0xff,
            "in-ZK circuit must accept valid JSON with comma-like strings and empty containers"
        );
        assert_eq!(&valid_out[1..], b"user-ok");

        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_r8_m6_retry_after_failed_parent_fsync_still_syncs_existing_dir_parent() -> Result<()> {
        struct HookResetGuard;
        impl Drop for HookResetGuard {
            fn drop(&mut self) {
                TEST_DIR_FSYNC_HOOK.with(|hook| {
                    let mut h = hook.borrow_mut();
                    h.fail_on_path = None;
                    h.synced_paths.clear();
                });
            }
        }
        let _reset_guard = HookResetGuard;

        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "noldor-r8-m6-nullifier-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&root)?;
        let canon_root = fs::canonicalize(&root)?;

        let lvl1 = root.join("retry-a");
        let lvl2 = lvl1.join("retry-b");
        let db_path = lvl2.join("nullifiers.json");

        // 1. Attempt 1: inject parent fsync failure on `canon_root` right after `mkdirat("retry-a")`.
        //    `retry-a` is left visible on disk, while the durability barrier failed!
        TEST_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.fail_on_path = Some(canon_root.clone());
            h.synced_paths.clear();
        });
        let err1 = TaskNullifierRegistry::open_or_create(&db_path)
            .expect_err("attempt 1 must fail when containing-parent fsync fails");
        assert!(
            format!("{err1:#}").contains("injected fsync failure"),
            "unexpected attempt-1 error: {err1:#}"
        );
        assert!(
            lvl1.is_dir(),
            "mkdirat must have left lvl1 visible on disk before parent fsync failed"
        );
        assert!(
            !lvl2.exists(),
            "lvl2 must not be created after lvl1 parent fsync failed"
        );

        // 2. Attempt 2: retry while the fault on `canon_root` is STILL active.
        //    `lvl1` now takes the existing-directory branch — MUST STILL fail closed on `canon_root`!
        TEST_DIR_FSYNC_HOOK.with(|hook| {
            hook.borrow_mut().synced_paths.clear();
        });
        let err2 = TaskNullifierRegistry::open_or_create(&db_path)
            .expect_err("retry MUST NOT skip failed durability barrier on existing-directory branch");
        assert!(
            format!("{err2:#}").contains("injected fsync failure"),
            "unexpected attempt-2 error: {err2:#}"
        );
        assert!(
            !lvl2.exists(),
            "lvl2 must still not be created while lvl1 containing-parent fsync fails"
        );

        // 3. Attempt 3: clear the injected failure and retry.
        //    Existing-directory branch MUST sync `canon_root`, then durably create & sync `lvl2`.
        TEST_DIR_FSYNC_HOOK.with(|hook| {
            let mut h = hook.borrow_mut();
            h.fail_on_path = None;
            h.synced_paths.clear();
        });
        {
            let nul_r8_m6 = "83".repeat(48);
            let reg = TaskNullifierRegistry::open_or_create(&db_path)?;
            assert!(reg.check_and_record("task-r8-m6", &nul_r8_m6, None)?);
        }
        let canon_lvl1 = fs::canonicalize(&lvl1)?;
        let canon_lvl2 = fs::canonicalize(&lvl2)?;
        TEST_DIR_FSYNC_HOOK.with(|hook| {
            let synced = &hook.borrow().synced_paths;
            assert!(
                synced.iter().any(|p| p == &canon_root),
                "retry MUST fsync containing parent {} on existing-directory branch (synced={synced:?})",
                canon_root.display()
            );
            assert!(
                synced.iter().any(|p| p == &canon_lvl1),
                "retry MUST fsync lvl1 {} (synced={synced:?})",
                canon_lvl1.display()
            );
            assert!(
                synced.iter().any(|p| p == &canon_lvl2),
                "retry MUST fsync final parent lvl2 {} (synced={synced:?})",
                canon_lvl2.display()
            );
        });

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_r9_m1_hard_linked_registry_and_lock_inodes_rejected_on_open_and_replace() -> Result<()>
    {
        use std::os::unix::fs::MetadataExt as _;

        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "noldor-r9-m1-hardlink-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&root)?;

        let db_a = root.join("registry-a.json");
        let db_b = root.join("registry-b.json");
        let nul_1 = "1".repeat(96);
        let nul_2 = "2".repeat(96);

        // 1. Create a valid single-link registry and record one entry.
        {
            let reg = TaskNullifierRegistry::open_or_create(&db_a)?;
            assert!(reg.check_and_record("task-1", &nul_1, None)?);
        }
        assert_eq!(fs::metadata(&db_a)?.nlink(), 1);

        // 2. Hard-link `db_a` to `db_b`: opening EITHER path MUST fail closed before acquiring a
        //    second filename-derived lock, and MUST NOT create `registry-b.json.lock`!
        fs::hard_link(&db_a, &db_b)?;
        assert_eq!(fs::metadata(&db_a)?.nlink(), 2);

        let err_a = TaskNullifierRegistry::open_or_create(&db_a)
            .expect_err("hard-linked registry-a MUST be rejected on open");
        assert!(
            format!("{err_a:#}").contains("hard-link count"),
            "unexpected error for hard-linked db_a: {err_a:#}"
        );
        let err_b = TaskNullifierRegistry::open_or_create(&db_b)
            .expect_err("hard-linked registry-b MUST be rejected on open");
        assert!(
            format!("{err_b:#}").contains("hard-link count"),
            "unexpected error for hard-linked db_b: {err_b:#}"
        );
        assert!(
            !sidecar_lock_path(&db_b).exists(),
            "hard-linked alias db_b MUST NOT create a separate lockfile"
        );

        // 3. Remove the extra hard link -> `db_a` opens cleanly again.
        fs::remove_file(&db_b)?;
        assert_eq!(fs::metadata(&db_a)?.nlink(), 1);
        {
            let reg = TaskNullifierRegistry::open_or_create(&db_a)?;
            assert!(reg.contains("task-1", &nul_1));

            // 4. Add a hard link AFTER opening, right before atomic replacement in
            //    `write_registry_atomic_at_dirfd`: persistence MUST fail pre-rename, roll back
            //    in-memory state, and leave the two links unsplit on the same inode!
            let ino_before = fs::metadata(&db_a)?.ino();
            fs::hard_link(&db_a, &db_b)?;
            let err_write = reg
                .check_and_record("task-2", &nul_2, None)
                .expect_err("hard-linked registry MUST fail pre-rename replacement");
            assert!(
                format!("{err_write:#}").contains("hard-link count"),
                "unexpected pre-rename hard-link error: {err_write:#}"
            );
            assert!(
                !reg.contains("task-2", &nul_2),
                "pre-rename hard-link rejection must roll back in-memory insertion cleanly"
            );
            assert_eq!(
                fs::metadata(&db_a)?.ino(),
                ino_before,
                "registry-a inode must remain untouched on pre-rename failure"
            );
            assert_eq!(
                fs::metadata(&db_b)?.ino(),
                ino_before,
                "registry-b must remain unsplit on pre-rename failure"
            );

            // Once the extra link is removed, writes succeed cleanly again.
            fs::remove_file(&db_b)?;
            assert!(reg.check_and_record("task-2", &nul_2, None)?);
        }

        // 5. Hard-linked lockfile MUST also be rejected on open!
        let db_c = root.join("registry-c.json");
        let lock_c = sidecar_lock_path(&db_c);
        let lock_alias = root.join("lock-alias.tmp");
        fs::write(&lock_c, b"")?;
        fs::set_permissions(&lock_c, fs::Permissions::from_mode(0o600))?;
        fs::hard_link(&lock_c, &lock_alias)?;
        let err_lock = TaskNullifierRegistry::open_or_create(&db_c)
            .expect_err("hard-linked lockfile MUST be rejected on open");
        assert!(
            format!("{err_lock:#}").contains("hard-link count"),
            "unexpected hard-linked lock error: {err_lock:#}"
        );

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn test_r10_h1_std_sidecar_try_lock_contention_release_and_non_regular_rejection() -> Result<()>
    {
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "noldor-r10-h1-stdlock-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&root)?;

        // 1. Exclusive non-blocking sidecar lock (`std::fs::File::try_lock`) rejects concurrent
        //    acquisition with an explicit contention error until the first holder unlocks.
        let db_path = root.join("nullifiers.json");
        {
            let held = acquire_registry_std_try_lock(&db_path)?;
            assert!(
                sidecar_lock_path(&db_path).is_file(),
                "sidecar <db>.lock file must exist while held"
            );
            let err_contended = acquire_registry_std_try_lock(&db_path)
                .expect_err("second concurrent std try_lock MUST fail with contention error");
            assert!(
                format!("{err_contended:#}").contains("already held exclusively"),
                "unexpected contention error: {err_contended:#}"
            );
            // Match HeldRegistryFlock. Concurrent tests can fork while the
            // descriptor is open and keep a drop-only lock alive until exec.
            held.unlock()?;
        }

        // After release, re-acquiring succeeds cleanly.
        {
            let _reacquired = acquire_registry_std_try_lock(&db_path)?;
        }

        // 2. Non-regular lock path (directory) and symlink lock path MUST fail closed.
        let dir_lock_db = root.join("dir-lock.json");
        fs::create_dir(sidecar_lock_path(&dir_lock_db))?;
        let err_dir = acquire_registry_std_try_lock(&dir_lock_db)
            .expect_err("directory at <db>.lock MUST be rejected");
        assert!(
            format!("{err_dir:#}").contains("not a regular file"),
            "unexpected directory lock error: {err_dir:#}"
        );

        #[cfg(unix)]
        {
            let sym_lock_db = root.join("sym-lock.json");
            let target = root.join("target-lock.txt");
            fs::write(&target, b"")?;
            std::os::unix::fs::symlink(&target, sidecar_lock_path(&sym_lock_db))?;
            let err_sym = acquire_registry_std_try_lock(&sym_lock_db)
                .expect_err("symlink at <db>.lock MUST be rejected");
            assert!(
                format!("{err_sym:#}").contains("symlink"),
                "unexpected symlink lock error: {err_sym:#}"
            );
        }

        // 3. [R11-NS-H1/H2/M4] On non-Unix, persistent `TaskNullifierRegistry::open_or_create`
        //    fails closed with `io::ErrorKind::Unsupported`, while `new_in_memory` remains usable.
        #[cfg(not(unix))]
        {
            let persistent_db = root.join("persistent-non-unix.json");
            let err = TaskNullifierRegistry::open_or_create(&persistent_db)
                .expect_err("persistent non-Unix TaskNullifierRegistry MUST fail closed with Unsupported");
            let io_err = err
                .downcast_ref::<std::io::Error>()
                .expect("non-Unix rejection MUST carry io::Error");
            assert_eq!(io_err.kind(), std::io::ErrorKind::Unsupported);
            let mem = TaskNullifierRegistry::new_in_memory();
            let nul = "a".repeat(96);
            assert!(mem.check_and_record("task-1", &nul, None)?);
            assert!(!mem.check_and_record("task-1", &nul, None)?);
        }

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_r10_m1_unix_lock_inode_identity_verified_on_acquire_and_before_commit() -> Result<()> {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::MetadataExt as _;

        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "noldor-r10-m1-lock-id-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&root)?;

        let nul_1 = "1".repeat(96);
        let nul_2 = "2".repeat(96);

        // 1. Unlinking `<db>.lock` while open MUST fail pre-rename commit and roll back RAM.
        let db1 = root.join("reg-unlink.json");
        let lock1 = sidecar_lock_path(&db1);
        let reg1 = TaskNullifierRegistry::open_or_create(&db1)?;
        assert!(reg1.check_and_record("task-1", &nul_1, None)?);
        let db1_before = fs::read(&db1)?;
        fs::remove_file(&lock1)?;

        let err_unlinked = reg1
            .check_and_record("task-2", &nul_2, None)
            .expect_err("commit after unlinking sidecar lock MUST fail closed pre-rename");
        assert!(
            format!("{err_unlinked:#}").contains("hard-link count 0")
                || format!("{err_unlinked:#}").contains("unlinked"),
            "unexpected unlinked-lock error: {err_unlinked:#}"
        );
        assert!(
            !reg1.contains("task-2", &nul_2),
            "pre-rename lock failure MUST roll back in-memory insertion"
        );
        assert_eq!(
            fs::read(&db1)?,
            db1_before,
            "on-disk DB MUST remain untouched when held lock was unlinked"
        );

        // A second verifier opening `db1` after unlink creates a new lock inode; `reg1` (still
        // holding the detached inode) MUST STILL fail closed while `reg2` commits cleanly!
        let reg2 = TaskNullifierRegistry::open_or_create(&db1)?;
        assert!(reg2.contains("task-1", &nul_1));
        let err_detached = reg1
            .check_and_record("task-2", &nul_2, None)
            .expect_err("detached first verifier MUST fail closed after second verifier locks replacement");
        assert!(
            format!("{err_detached:#}").contains("hard-link count 0")
                || format!("{err_detached:#}").contains("replaced"),
            "unexpected detached-lock error: {err_detached:#}"
        );
        assert!(reg2.check_and_record("task-2", &nul_2, None)?);
        drop(reg2);
        drop(reg1);

        // 2. `nlink == 1`-preserving lock replacement (`hard_link` + `rename` over `<db>.lock`):
        //    BOTH the held fd AND the live `<db>.lock` have `nlink == 1`, so ONLY `(dev, ino)`
        //    comparison against `fstatat(dir_fd, lock_name, AT_SYMLINK_NOFOLLOW)` detects the swap!
        let db2 = root.join("reg-replace.json");
        let lock2 = sidecar_lock_path(&db2);
        let reg3 = TaskNullifierRegistry::open_or_create(&db2)?;
        assert!(reg3.check_and_record("task-a", &nul_1, None)?);
        let db2_before = fs::read(&db2)?;
        let old_lock_ino = fs::metadata(&lock2)?.ino();

        let detached_link = root.join("detached-lock-link.tmp");
        fs::hard_link(&lock2, &detached_link)?;
        let replacement_lock = root.join("replacement-lock.tmp");
        fs::write(&replacement_lock, b"")?;
        fs::set_permissions(&replacement_lock, fs::Permissions::from_mode(0o600))?;
        fs::rename(&replacement_lock, &lock2)?;
        assert_eq!(fs::metadata(&detached_link)?.nlink(), 1);
        assert_eq!(fs::metadata(&lock2)?.nlink(), 1);
        assert_ne!(fs::metadata(&lock2)?.ino(), old_lock_ino);

        let err_replaced = reg3
            .check_and_record("task-b", &nul_2, None)
            .expect_err("nlink-preserving lock pathname replacement MUST fail closed on (dev, ino) check");
        assert!(
            format!("{err_replaced:#}").contains("replaced while lock was held"),
            "unexpected replaced-lock error: {err_replaced:#}"
        );
        assert!(!reg3.contains("task-b", &nul_2));
        assert_eq!(fs::read(&db2)?, db2_before);
        drop(reg3);

        // 3. Hard-linking `<db>.lock` while open (`nlink == 2`) MUST fail pre-rename commit and
        //    recover cleanly once the extra link is removed.
        let db3 = root.join("reg-hardlink.json");
        let lock3 = sidecar_lock_path(&db3);
        let reg4 = TaskNullifierRegistry::open_or_create(&db3)?;
        let extra_link = root.join("extra-lock-link.tmp");
        fs::hard_link(&lock3, &extra_link)?;
        let err_nlink = reg4
            .check_and_record("task-c", &nul_1, None)
            .expect_err("hard-linked held lockfile MUST fail pre-rename commit");
        assert!(
            format!("{err_nlink:#}").contains("hard-link count 2"),
            "unexpected hard-link error: {err_nlink:#}"
        );
        assert!(!reg4.contains("task-c", &nul_1));
        fs::remove_file(&extra_link)?;
        assert!(reg4.check_and_record("task-c", &nul_1, None)?);
        drop(reg4);

        // 4. Direct verification of `acquire_registry_flock_at_dirfd` + `verify_held_registry_flock_at_dirfd`
        //    recording `(dev, ino)` and rejecting a subsequent pathname inode swap.
        let db4 = root.join("reg-direct-verify.json");
        let lock4 = sidecar_lock_path(&db4);
        let dir_fd_file = open_or_create_verified_dir_fd(&root, false)?;
        let lock4_name = CString::new("reg-direct-verify.json.lock").unwrap();
        let held = acquire_registry_flock_at_dirfd(dir_fd_file.as_raw_fd(), &lock4_name, &db4)?;
        let verified = verify_held_registry_flock_at_dirfd(
            dir_fd_file.as_raw_fd(),
            &held.file,
            &held.lock_name,
            Some((held.dev, held.ino)),
            &db4,
        )?;
        assert_eq!(verified, (held.dev, held.ino));

        let detached4 = root.join("detached4.tmp");
        let repl4 = root.join("repl4.tmp");
        fs::hard_link(&lock4, &detached4)?;
        fs::write(&repl4, b"")?;
        fs::set_permissions(&repl4, fs::Permissions::from_mode(0o600))?;
        fs::rename(&repl4, &lock4)?;
        let err_verify = verify_held_registry_flock_at_dirfd(
            dir_fd_file.as_raw_fd(),
            &held.file,
            &held.lock_name,
            Some((held.dev, held.ino)),
            &db4,
        )
        .expect_err("post-acquire lock identity check MUST reject replaced lock pathname");
        assert!(format!("{err_verify:#}").contains("replaced while lock was held"));

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn test_r11_h1_h2_m4_non_unix_unsupported_err_and_unix_parent_dir_serialization() -> Result<()> {
        // 1. Non-Unix error helper carries downcastable `io::ErrorKind::Unsupported`, and in-memory
        //    registries remain portable across all platforms.
        let non_unix_err =
            unsupported_non_unix_registry_err(Path::new("nullifiers.json"), "open or create");
        let io_err = non_unix_err
            .downcast_ref::<std::io::Error>()
            .expect("unsupported_non_unix_registry_err must wrap io::Error");
        assert_eq!(io_err.kind(), std::io::ErrorKind::Unsupported);
        let mem = TaskNullifierRegistry::new_in_memory();
        let mem_nul = "e".repeat(96);
        assert!(mem.check_and_record("task-mem", &mem_nul, None)?);
        assert!(!mem.check_and_record("task-mem", &mem_nul, None)?);

        // 2. [R11-NS-H1] On Unix, BOTH `open_or_create` AND `write_registry_atomic_at_dirfd`'s
        //    final `(check + renameat + fsync)` serialize under an exclusive parent-directory
        //    `flock`, preventing split ownership if `<db>.lock` is replaced before `renameat`.
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd as _;
            use std::sync::{
                Arc,
                atomic::{AtomicBool, Ordering as AtomicOrdering},
            };

            let seq = REGISTRY_TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "noldor-r11-h1-parent-dir-lock-{}-{seq}",
                std::process::id()
            ));
            create_private_test_dir(&root)?;

            let db_path = root.join("serialized.json");
            let lock_path = sidecar_lock_path(&db_path);
            let dir_fd_file = open_or_create_verified_dir_fd(&root, false)?;

            // (a) Holding exclusive parent-directory flock blocks `open_or_create` until released.
            let parent_guard = ParentDirFlockGuard::acquire(dir_fd_file.as_raw_fd(), &root)?;
            let open_done = Arc::new(AtomicBool::new(false));
            let open_done_bg = Arc::clone(&open_done);
            let db_open_bg = db_path.clone();
            let opener = std::thread::spawn(move || {
                let reg = TaskNullifierRegistry::open_or_create(&db_open_bg)
                    .expect("open_or_create must succeed once parent dir flock drops");
                open_done_bg.store(true, AtomicOrdering::SeqCst);
                reg
            });
            std::thread::sleep(std::time::Duration::from_millis(60));
            assert!(
                !open_done.load(AtomicOrdering::SeqCst),
                "open_or_create MUST block while parent-directory flock is held"
            );
            drop(parent_guard);
            let reg = Arc::new(opener.join().expect("opener thread panicked"));
            assert!(open_done.load(AtomicOrdering::SeqCst));

            let nul_1 = "1".repeat(96);
            let nul_2 = "2".repeat(96);
            let nul_3 = "3".repeat(96);
            assert!(reg.check_and_record("task-1", &nul_1, None)?);

            // (b) Holding exclusive parent-directory flock blocks commit's final check-and-rename;
            //     once released without sidecar tampering, commit completes cleanly.
            let parent_guard2 = ParentDirFlockGuard::acquire(dir_fd_file.as_raw_fd(), &root)?;
            let commit_done = Arc::new(AtomicBool::new(false));
            let commit_done_bg = Arc::clone(&commit_done);
            let reg_bg = Arc::clone(&reg);
            let nul_2_bg = nul_2.clone();
            let committer = std::thread::spawn(move || {
                let inserted = reg_bg
                    .check_and_record("task-2", &nul_2_bg, None)
                    .expect("commit must succeed once parent dir flock drops");
                assert!(inserted);
                commit_done_bg.store(true, AtomicOrdering::SeqCst);
            });
            std::thread::sleep(std::time::Duration::from_millis(60));
            assert!(
                !commit_done.load(AtomicOrdering::SeqCst),
                "commit final check-and-rename MUST block while parent-directory flock is held"
            );
            drop(parent_guard2);
            committer.join().expect("committer thread panicked");
            assert!(commit_done.load(AtomicOrdering::SeqCst));
            assert!(reg.contains("task-2", &nul_2));

            // (c) While parent-directory flock blocks commit BEFORE check-and-rename, replace
            //     `<db>.lock` with a fresh `nlink == 1` inode and release parent-directory flock:
            //     the blocked commit MUST observe the replaced sidecar under the parent-directory
            //     flock, abort pre-rename, roll back RAM, and leave `<db>` untouched!
            let db_before = fs::read(&db_path)?;
            let parent_guard3 = ParentDirFlockGuard::acquire(dir_fd_file.as_raw_fd(), &root)?;
            let commit3_done = Arc::new(AtomicBool::new(false));
            let commit3_done_bg = Arc::clone(&commit3_done);
            let reg_bg3 = Arc::clone(&reg);
            let nul_3_bg = nul_3.clone();
            let committer3 = std::thread::spawn(move || {
                let res = reg_bg3.check_and_record("task-3", &nul_3_bg, None);
                commit3_done_bg.store(true, AtomicOrdering::SeqCst);
                res
            });
            std::thread::sleep(std::time::Duration::from_millis(60));
            assert!(
                !commit3_done.load(AtomicOrdering::SeqCst),
                "commit MUST remain serialized behind parent-directory flock"
            );

            // Replace `<db>.lock` with a fresh `nlink == 1` inode while holding parent-dir flock.
            let detached = root.join("detached-h1.tmp");
            let repl = root.join("repl-h1.tmp");
            fs::hard_link(&lock_path, &detached)?;
            fs::write(&repl, b"")?;
            fs::set_permissions(&repl, fs::Permissions::from_mode(0o600))?;
            fs::rename(&repl, &lock_path)?;
            drop(parent_guard3);

            let err = committer3
                .join()
                .expect("committer3 thread panicked")
                .expect_err("commit MUST fail closed when sidecar was replaced before check-and-rename");
            assert!(
                format!("{err:#}").contains("replaced while lock was held"),
                "unexpected error after sidecar swap under parent-dir serialization: {err:#}"
            );
            assert!(
                !reg.contains("task-3", &nul_3),
                "pre-rename sidecar-swap rejection MUST roll back in-memory state"
            );
            assert_eq!(
                fs::read(&db_path)?,
                db_before,
                "on-disk DB MUST remain unchanged when sidecar swap is caught under parent-dir lock"
            );

            drop(reg);
            let _ = fs::remove_dir_all(&root);
        }

        Ok(())
    }

    #[test]
    fn test_r12_h1_m1_m2_acl_rejection_owner_only_parent_and_directory_form_paths() -> Result<()> {
        // 1. [R12-NS-M2] Directory-form database paths MUST be rejected by BOTH
        //    `registry_sidecar_lock_path` AND `TaskNullifierRegistry::open_or_create` BEFORE
        //    creating any directory or sidecar lock file!
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "noldor-r12-nullifier-test-{}-{seq}",
            std::process::id()
        ));
        create_private_test_dir(&root)?;

        let bad_paths = [
            PathBuf::from(""),
            PathBuf::from("."),
            PathBuf::from(".."),
            PathBuf::from("/"),
            root.join("trailing-slash/"),
            root.join("double-slash//"),
            root.join("cur-dot/."),
            root.join("parent-dot/.."),
            PathBuf::from(format!("{}/absent-dir/", root.display())),
        ];
        for bad in &bad_paths {
            assert!(
                registry_sidecar_lock_path(bad).is_err(),
                "registry_sidecar_lock_path MUST reject directory-form path {}",
                bad.display()
            );
            assert!(
                TaskNullifierRegistry::open_or_create(bad).is_err(),
                "open_or_create MUST reject directory-form path {}",
                bad.display()
            );
        }
        assert!(
            !root.join("absent-dir").exists()
                && !root.join("absent-dir.lock").exists()
                && !root.join("trailing-slash.lock").exists(),
            "rejected directory-form paths MUST NOT create directories or sidecar locks"
        );

        let good_db = root.join("clean.json");
        assert_eq!(
            registry_sidecar_lock_path(&good_db)?,
            root.join("clean.json.lock")
        );

        // 2. [R12-NS-M1] Non-owner-accessible parent directories (`0o755`, `0o750`, `0o711`, `0o705`)
        //    MUST be rejected BEFORE creating `<db>.lock` so other local users cannot open the
        //    parent directory to hold a conflicting `flock` indefinitely.
        #[cfg(unix)]
        {
            for (label, mode) in [
                ("dir-755", 0o755u32),
                ("dir-750", 0o750u32),
                ("dir-711", 0o711u32),
                ("dir-705", 0o705u32),
            ] {
                let d = root.join(label);
                fs::create_dir_all(&d)?;
                fs::set_permissions(&d, fs::Permissions::from_mode(mode))?;
                let db = d.join("nullifiers.json");
                let err = TaskNullifierRegistry::open_or_create(&db)
                    .expect_err(&format!("{label} (mode {mode:04o}) MUST be rejected"));
                assert!(
                    format!("{err:#}").contains("group/world-accessible"),
                    "unexpected error for {label}: {err:#}"
                );
                assert!(
                    !registry_sidecar_lock_path(&db)?.exists(),
                    "sidecar lock MUST NOT be created inside rejected {label}"
                );
                let _ = fs::set_permissions(&d, fs::Permissions::from_mode(0o700));
            }
        }

        // 3. [R12-NS-H1] On macOS, extended ACLs on the registry parent dir, existing DB file,
        //    existing lock file, post-open parent dir, and ALLOW-granting ancestors MUST fail
        //    closed, while non-granting DENY-only ancestors (like macOS `/Users/<user>`'s
        //    `group:everyone deny delete`) remain accepted.
        #[cfg(target_os = "macos")]
        {
            let acl_dir = root.join("acl-parent");
            create_private_test_dir(&acl_dir)?;
            let attach_ok = std::process::Command::new("chmod")
                .args(["+a", "everyone allow read,write,file_inherit,directory_inherit"])
                .arg(&acl_dir)
                .status()
                .is_ok_and(|s| s.success());
            if attach_ok {
                let acl_db = acl_dir.join("nullifiers.json");
                let err = TaskNullifierRegistry::open_or_create(&acl_db)
                    .expect_err("parent directory with extended ACL MUST be rejected");
                assert!(
                    format!("{err:#}").contains("extended ACL"),
                    "unexpected parent ACL error: {err:#}"
                );
                assert!(
                    !registry_sidecar_lock_path(&acl_db)?.exists(),
                    "lock file MUST NOT be created in ACL-bearing parent dir"
                );
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&acl_dir)
                    .status();

                // Existing DB with extended ACL in clean 0o700 dir MUST be rejected.
                let db_acl_dir = root.join("db-acl");
                create_private_test_dir(&db_acl_dir)?;
                let existing_db = db_acl_dir.join("existing.json");
                fs::write(&existing_db, b"{}\n")?;
                fs::set_permissions(&existing_db, fs::Permissions::from_mode(0o600))?;
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow write"])
                    .arg(&existing_db)
                    .status();
                let err_db = TaskNullifierRegistry::open_or_create(&existing_db)
                    .expect_err("existing DB with extended ACL MUST be rejected");
                assert!(
                    format!("{err_db:#}").contains("extended ACL"),
                    "unexpected existing-DB ACL error: {err_db:#}"
                );
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&existing_db)
                    .status();

                // Existing lock file with extended ACL in clean 0o700 dir MUST be rejected.
                let lock_acl_dir = root.join("lock-acl");
                create_private_test_dir(&lock_acl_dir)?;
                let lock_db = lock_acl_dir.join("locked.json");
                let lock_p = registry_sidecar_lock_path(&lock_db)?;
                fs::write(&lock_p, b"")?;
                fs::set_permissions(&lock_p, fs::Permissions::from_mode(0o600))?;
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow read"])
                    .arg(&lock_p)
                    .status();
                let err_lock = TaskNullifierRegistry::open_or_create(&lock_db)
                    .expect_err("existing lock file with extended ACL MUST be rejected");
                assert!(
                    format!("{err_lock:#}").contains("extended ACL"),
                    "unexpected lock ACL error: {err_lock:#}"
                );
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&lock_p)
                    .status();

                // Post-open ACL added to parent directory before commit MUST fail pre-rename and
                // roll back RAM cleanly!
                let live_dir = root.join("post-open-acl");
                create_private_test_dir(&live_dir)?;
                let live_db = live_dir.join("live.json");
                let reg = TaskNullifierRegistry::open_or_create(&live_db)?;
                let nul1 = "a".repeat(96);
                let nul2 = "b".repeat(96);
                assert!(reg.check_and_record("t1", &nul1, None)?);
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow write,file_inherit"])
                    .arg(&live_dir)
                    .status();
                let err_commit = reg
                    .check_and_record("t2", &nul2, None)
                    .expect_err("commit MUST fail closed if extended ACL added to parent dir");
                assert!(format!("{err_commit:#}").contains("extended ACL"));
                assert!(
                    !reg.contains("t2", &nul2),
                    "pre-rename parent-ACL rejection MUST roll back RAM state"
                );
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&live_dir)
                    .status();
                drop(reg);

                // Ancestor with non-granting DENY-only ACE (`everyone deny delete`, matching macOS
                // `/Users/<user>`) MUST allow opening a clean 0o700 child directory, while an
                // ALLOW-granting ancestor MUST fail closed!
                let deny_anc = root.join("deny-ancestor");
                create_private_test_dir(&deny_anc)?;
                let deny_child = deny_anc.join("child-700");
                create_private_test_dir(&deny_child)?;
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone deny delete"])
                    .arg(&deny_anc)
                    .status();
                {
                    let reg_ok = TaskNullifierRegistry::open_or_create(&deny_child.join("ok.json"))?;
                    assert!(reg_ok.check_and_record("t-anc", &nul1, None)?);
                }
                let _ = std::process::Command::new("chmod")
                    .args(["+a", "everyone allow add_file"])
                    .arg(&deny_anc)
                    .status();
                assert!(
                    TaskNullifierRegistry::open_or_create(&deny_child.join("ok.json")).is_err(),
                    "ALLOW-granting ancestor ACL MUST be rejected"
                );
                let _ = std::process::Command::new("chmod")
                    .args(["-N"])
                    .arg(&deny_anc)
                    .status();
            }
        }

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn test_r13_m3_l2_l3_linux_acl_le_remote_fs_and_canonical_lowercase_digests() -> Result<()> {
        // 1. [R13-L2] Linux POSIX ACL xattr parser MUST use little-endian byte order for
        //    `a_version`, `e_tag`, and `e_perm`.
        let build_acl = |version: [u8; 4], entries: &[([u8; 2], [u8; 2], u32)]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&version);
            for &(tag, perm, id) in entries {
                buf.extend_from_slice(&tag);
                buf.extend_from_slice(&perm);
                buf.extend_from_slice(&id.to_le_bytes());
            }
            buf
        };
        // Valid LE v2 read-only ACL (owner rwx, group rx, mask rx, other rx): NO non-owner write!
        let ro_acl = build_acl(
            2u32.to_le_bytes(),
            &[
                (0x01u16.to_le_bytes(), 0x07u16.to_le_bytes(), u32::MAX), // ACL_USER_OBJ rwx
                (0x02u16.to_le_bytes(), 0x07u16.to_le_bytes(), 1000),     // ACL_USER rwx (masked down)
                (0x04u16.to_le_bytes(), 0x05u16.to_le_bytes(), u32::MAX), // ACL_GROUP_OBJ r-x
                (0x10u16.to_le_bytes(), 0x05u16.to_le_bytes(), u32::MAX), // ACL_MASK r-x (strips write)
                (0x20u16.to_le_bytes(), 0x05u16.to_le_bytes(), u32::MAX), // ACL_OTHER r-x
            ],
        );
        assert!(
            !linux_posix_acl_grants_non_owner_write(&ro_acl),
            "read-only LE v2 POSIX ACL must be accepted for ancestors"
        );
        // Same entries with big-endian version MUST fail closed (treated as invalid version).
        let be_version_acl = build_acl(
            2u32.to_be_bytes(),
            &[(0x01u16.to_le_bytes(), 0x07u16.to_le_bytes(), u32::MAX)],
        );
        assert!(linux_posix_acl_grants_non_owner_write(&be_version_acl));
        // LE v2 ACL granting named user write when mask permits write MUST fail closed!
        let rw_user_acl = build_acl(
            2u32.to_le_bytes(),
            &[
                (0x01u16.to_le_bytes(), 0x07u16.to_le_bytes(), u32::MAX),
                (0x02u16.to_le_bytes(), 0x06u16.to_le_bytes(), 1000),
                (0x10u16.to_le_bytes(), 0x07u16.to_le_bytes(), u32::MAX),
            ],
        );
        assert!(linux_posix_acl_grants_non_owner_write(&rw_user_acl));
        // LE v2 ACL granting ACL_OTHER write MUST fail closed!
        let rw_other_acl = build_acl(
            2u32.to_le_bytes(),
            &[
                (0x01u16.to_le_bytes(), 0x07u16.to_le_bytes(), u32::MAX),
                (0x20u16.to_le_bytes(), 0x02u16.to_le_bytes(), u32::MAX),
            ],
        );
        assert!(linux_posix_acl_grants_non_owner_write(&rw_other_acl));

        // 2. [R13-M3] Linux remote ACL filesystem magic classifier rejects NFS/SMB/CIFS/SMB2
        //    (including 32-bit sign-extended magic values) while allowing local filesystems.
        assert!(linux_fs_type_uses_uninspected_remote_acls(0x6969)); // NFS_SUPER_MAGIC
        assert!(linux_fs_type_uses_uninspected_remote_acls(0x517B)); // SMB_SUPER_MAGIC
        assert!(linux_fs_type_uses_uninspected_remote_acls(0xFF53_4D42u32 as i64)); // CIFS 64-bit
        assert!(linux_fs_type_uses_uninspected_remote_acls((0xFF53_4D42u32 as i32) as i64)); // CIFS 32-bit sign-extended
        assert!(linux_fs_type_uses_uninspected_remote_acls((0xFE53_4D42u32 as i32) as i64)); // SMB2 32-bit sign-extended
        assert!(!linux_fs_type_uses_uninspected_remote_acls(0xEF53)); // EXT4_SUPER_MAGIC
        assert!(!linux_fs_type_uses_uninspected_remote_acls(0x0102_1994)); // TMPFS_MAGIC

        // 3. [R13-L3] Canonical lowercase 96-hex SHA-384 digest validation at all store boundaries
        //    AND normalization/deduplication of legacy uppercase entries on load!
        let lower_n = "ab".repeat(48);
        let upper_n = "AB".repeat(48);
        let mixed_n = format!("A{}", &lower_n[1..]);
        let lower_q = "cd".repeat(48);
        let upper_q = "CD".repeat(48);

        let mem = TaskNullifierRegistry::new_in_memory();
        for bad in [&upper_n, &mixed_n, &"ab".repeat(47), &"zz".repeat(48), ""] {
            assert!(mem.check_and_record("t1", bad, None).is_err());
            assert!(mem.check_capacity_for_new_entry("t1", bad, None).is_err());
            assert!(!mem.contains("t1", bad));
            assert!(NullifierStore::contains(&mem, "t1", bad).is_err());
        }
        assert!(mem.check_and_record("t1", &lower_n, Some(&upper_q)).is_err());
        assert!(
            mem.check_capacity_for_new_entry("t1", &lower_n, Some(&upper_q))
                .is_err()
        );
        assert!(mem.check_and_record("t1", &lower_n, Some(&lower_q))?);
        assert!(mem.contains("t1", &lower_n));
        assert!(NullifierStore::contains(&mem, "t1", &lower_n)?);
        assert!(!mem.contains("t1", &upper_n));
        assert!(NullifierStore::contains(&mem, "t1", &upper_n).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "noldor-r13-l3-nullifier-test-{}-{seq}",
                std::process::id()
            ));
            create_private_test_dir(&root)?;

            // Legacy file containing both uppercase and lowercase versions of the same digest
            // AND mixed-case quota keys MUST normalize, deduplicate, merge quota counts, and
            // rewrite canonical lowercase JSON on open!
            let legacy_upper = root.join("legacy-upper.json");
            let json_upper = format!(
                r#"{{"entries":{{"t1":["{upper_n}","{lower_n}","{mixed_n}"]}},"account_quota_counts":{{"{upper_q}":1,"{lower_q}":1}}}}"#
            );
            fs::write(&legacy_upper, json_upper.as_bytes())?;
            fs::set_permissions(&legacy_upper, fs::Permissions::from_mode(0o600))?;
            {
                let reg = TaskNullifierRegistry::open_or_create(&legacy_upper)?
                    .with_per_account_limit(2);
                assert!(reg.contains("t1", &lower_n));
                assert!(!reg.check_and_record("t1", &lower_n, Some(&lower_q))?);
                let guard = reg.state.lock().unwrap();
                assert_eq!(guard.total_entries, 1, "case variants must deduplicate to 1 entry");
                assert_eq!(
                    guard.account_quota_counts.get(&lower_q),
                    Some(&2),
                    "case-variant quota keys must merge their counts"
                );
                assert_eq!(
                    guard.serialized_bytes,
                    fs::read(&legacy_upper)?.len(),
                    "normalized canonical registry must be persisted and byte-accurate"
                );
            }
            let persisted = fs::read_to_string(&legacy_upper)?;
            assert!(persisted.contains(&lower_n));
            assert!(!persisted.contains(&upper_n));
            assert!(persisted.contains(&lower_q));
            assert!(!persisted.contains(&upper_q));

            // Malformed non-96-hex entry on disk MUST fail closed on load!
            let bad_db = root.join("bad-digest.json");
            fs::write(&bad_db, r#"{"entries":{"t1":["not-a-sha384-digest"]}}"#)?;
            fs::set_permissions(&bad_db, fs::Permissions::from_mode(0o600))?;
            assert!(
                TaskNullifierRegistry::open_or_create(&bad_db).is_err(),
                "non-SHA-384 entry in persisted registry MUST fail closed"
            );

            let _ = fs::remove_dir_all(&root);
        }

        Ok(())
    }

    #[test]
    fn test_r14_m4_l2_duplicate_json_keys_long_basename_and_mount_allowlists() -> Result<()> {
        // 1. [R14 + R15-H2] macOS mount-permission classifier enforces MNT_LOCAL &&
        //    !MNT_IGNORE_OWNERSHIP && persistent local POSIX fstype allowlist on the final
        //    persistent registry directory (rejecting volatile `tmpfs`), while allowing `tmpfs`
        //    only on strict ancestor directories.
        const MNT_LOCAL: u32 = 0x0000_1000;
        const MNT_IGNORE_OWNERSHIP: u32 = 0x0020_0000;
        for fs_ok in ["apfs", "APFS", "hfs", "ufs", "zfs"] {
            assert!(
                macos_mount_enforces_posix_permissions(MNT_LOCAL, fs_ok, false).is_ok(),
                "persistent local POSIX macOS fstype {fs_ok:?} should be accepted"
            );
            assert!(
                macos_mount_enforces_posix_permissions(MNT_LOCAL, fs_ok, true).is_ok(),
                "persistent local POSIX macOS fstype {fs_ok:?} should be accepted for ancestors"
            );
            assert!(
                macos_mount_enforces_posix_permissions(0, fs_ok, false).is_err(),
                "non-local macOS mount for {fs_ok:?} MUST be rejected"
            );
            assert!(
                macos_mount_enforces_posix_permissions(
                    MNT_LOCAL | MNT_IGNORE_OWNERSHIP,
                    fs_ok,
                    false
                )
                .is_err(),
                "MNT_IGNORE_OWNERSHIP mount for {fs_ok:?} MUST be rejected"
            );
        }
        for volatile_fs in ["tmpfs", "TMPFS"] {
            assert!(
                macos_mount_enforces_posix_permissions(MNT_LOCAL, volatile_fs, false).is_err(),
                "volatile macOS {volatile_fs:?} MUST be rejected for final persistent registry storage"
            );
            assert!(
                macos_mount_enforces_posix_permissions(MNT_LOCAL, volatile_fs, true).is_ok(),
                "macOS {volatile_fs:?} may remain allowed on strict ancestor directories"
            );
        }
        for fs_bad in [
            "msdos", "exfat", "ntfs", "ufsd_ntfs", "smbfs", "nfs", "afpfs", "webdav", "fuse",
            "macfuse", "osxfuse", "lifs", "devfs", "autofs", "",
        ] {
            assert!(
                macos_mount_enforces_posix_permissions(MNT_LOCAL, fs_bad, false).is_err(),
                "non-POSIX/untrusted macOS fstype {fs_bad:?} MUST be rejected"
            );
            assert!(
                macos_mount_enforces_posix_permissions(MNT_LOCAL, fs_bad, true).is_err(),
                "non-POSIX/untrusted macOS fstype {fs_bad:?} MUST be rejected on ancestors too"
            );
        }

        // 2. [R14 + R15-H2] Linux strict local POSIX filesystem allowlist accepts persistent
        //    filesystems on both ancestors and final registry storage, admits volatile `tmpfs`/
        //    `ramfs` ONLY for strict ancestors, and rejects `tmpfs`/`ramfs` on final persistent
        //    storage as well as FUSE/SSHFS/NFS/CIFS/SMB/VFAT/exFAT/NTFS/9p/unknown magics.
        for magic in [
            0x0000_EF53i64,                        // ext2/3/4
            0x5846_5342i64,                        // xfs
            0x9123_683Eu32 as i64,                 // btrfs 64-bit
            (0x9123_683Eu32 as i32) as i64,        // btrfs 32-bit sign-extended
            0x794C_7630i64,                        // overlayfs
            0x2FC1_2FC1i64,                        // zfs
            0xF2F5_2010u32 as i64,                 // f2fs 64-bit
            (0xF2F5_2010u32 as i32) as i64,        // f2fs 32-bit sign-extended
            0xCA45_1A4Eu32 as i64,                 // bcachefs 64-bit
            (0xCA45_1A4Eu32 as i32) as i64,        // bcachefs 32-bit sign-extended
            0x0000_F15Fi64,                        // ecryptfs
            0x3153_464Ai64,                        // jfs
            0x5265_4973i64,                        // reiserfs
        ] {
            assert!(
                linux_fs_type_is_trusted_local_posix(magic),
                "allowlisted Linux magic 0x{:x} should be accepted on ancestors",
                magic as u64
            );
            assert!(
                linux_fs_type_is_trusted_persistent_local_posix(magic),
                "persistent allowlisted Linux magic 0x{:x} should be accepted for final storage",
                magic as u64
            );
        }
        for volatile_magic in [
            0x0102_1994i64,                 // tmpfs
            0x8584_58F6u32 as i64,          // ramfs 64-bit
            (0x8584_58F6u32 as i32) as i64, // ramfs 32-bit sign-extended
        ] {
            assert!(
                linux_fs_type_is_volatile_memory(volatile_magic),
                "volatile Linux magic 0x{:x} must be identified as volatile memory",
                volatile_magic as u64
            );
            assert!(
                linux_fs_type_is_trusted_local_posix(volatile_magic),
                "volatile Linux magic 0x{:x} remains allowed on strict ancestor directories",
                volatile_magic as u64
            );
            assert!(
                !linux_fs_type_is_trusted_persistent_local_posix(volatile_magic),
                "volatile Linux magic 0x{:x} MUST be rejected on final persistent registry storage",
                volatile_magic as u64
            );
        }
        for bad_magic in [
            0x6573_5546i64,                        // FUSE / SSHFS / virtiofs
            0x0000_6969i64,                        // NFS
            0x0000_517Bi64,                        // SMB
            0xFF53_4D42u32 as i64,                 // CIFS
            (0xFF53_4D42u32 as i32) as i64,        // CIFS sign-extended
            (0xFE53_4D42u32 as i32) as i64,        // SMB2 sign-extended
            0x0000_4D44i64,                        // VFAT / MSDOS
            0x2011_BAB0i64,                        // exFAT
            0x5346_544Ei64,                        // NTFS
            0x7366_746Ei64,                        // NTFS3
            0x0102_1997i64,                        // 9p
            0x0001_0000_0000_EF53u64 as i64,       // spoofed upper 32 bits
        ] {
            assert!(
                !linux_fs_type_is_trusted_local_posix(bad_magic),
                "untrusted Linux magic 0x{:x} MUST be rejected",
                bad_magic as u64
            );
            assert!(
                !linux_fs_type_is_trusted_persistent_local_posix(bad_magic),
                "untrusted Linux magic 0x{:x} MUST be rejected for final storage too",
                bad_magic as u64
            );
        }

        // 3. [R14-M4] Duplicate JSON object keys MUST be rejected in BOTH V2 and Legacy formats
        //    (preventing silent nullifier discard or quota count reduction).
        let n1 = "11".repeat(48);
        let n2 = "22".repeat(48);
        let q1 = "33".repeat(48);
        let duplicate_cases = [
            (
                "V2 duplicate task key in entries",
                format!(r#"{{"entries":{{"t1":["{n1}"],"t1":["{n2}"]}}}}"#),
            ),
            (
                "V2 duplicate quota key in account_quota_counts",
                format!(
                    r#"{{"entries":{{"t1":["{n1}"]}},"account_quota_counts":{{"{q1}":5,"{q1}":1}}}}"#
                ),
            ),
            (
                "V2 duplicate top-level entries key",
                format!(r#"{{"entries":{{"t1":["{n1}"]}},"entries":{{"t2":["{n2}"]}}}}"#),
            ),
            (
                "V2 duplicate top-level epoch key",
                format!(r#"{{"epoch":"e1","epoch":"e2","entries":{{"t1":["{n1}"]}}}}"#),
            ),
            (
                "Legacy duplicate task key",
                format!(r#"{{"t1":["{n1}"],"t1":["{n2}"]}}"#),
            ),
            (
                "Legacy duplicate entries-named task key",
                format!(r#"{{"entries":["{n1}"],"entries":["{n2}"]}}"#),
            ),
        ];
        for (case_name, json) in &duplicate_cases {
            let err = serde_json::from_str::<TaskNullifierDbOnDisk>(json)
                .expect_err(&format!("{case_name} MUST fail deserialization"));
            assert!(
                err.to_string().contains("duplicate JSON key"),
                "{case_name} produced unexpected error: {err}"
            );
        }
        // Valid V2, valid Legacy (including task named "entries"/"epoch"), and `{}` remain valid.
        assert!(matches!(
            serde_json::from_str::<TaskNullifierDbOnDisk>("{}")?,
            TaskNullifierDbOnDisk::Legacy(m) if m.is_empty()
        ));
        assert!(matches!(
            serde_json::from_str::<TaskNullifierDbOnDisk>(&format!(
                r#"{{"epoch":["{n1}"],"entries":["{n2}"]}}"#
            ))?,
            TaskNullifierDbOnDisk::Legacy(m) if m.len() == 2
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "noldor-r14-m4-l2-nullifier-test-{}-{seq}",
                std::process::id()
            ));
            create_private_test_dir(&root)?;

            // End-to-end open_or_create rejection of duplicate JSON keys on disk.
            for (idx, (case_name, json)) in duplicate_cases.iter().enumerate() {
                let dup_path = root.join(format!("dup-{idx}.json"));
                fs::write(&dup_path, json.as_bytes())?;
                fs::set_permissions(&dup_path, fs::Permissions::from_mode(0o600))?;
                let err = TaskNullifierRegistry::open_or_create(&dup_path)
                    .err()
                    .expect(&format!("open_or_create MUST reject {case_name}"));
                assert!(
                    format!("{err:#}").contains("duplicate JSON key"),
                    "{case_name} produced unexpected error: {err:#}"
                );
            }

            // 4. [R14-L2] Long 230-byte registry basename (whose `.lock` sidecar is 235 bytes
            //    <= 255) MUST persist cleanly without ENAMETOOLONG from embedding basename in tmp!
            let long_name = format!("{}.json", "a".repeat(225));
            assert_eq!(long_name.len(), 230);
            let long_path = root.join(&long_name);
            {
                let reg = TaskNullifierRegistry::open_or_create(&long_path)?;
                assert!(reg.check_and_record("task-long", &n1, Some(&q1))?);
                assert!(!reg.check_and_record("task-long", &n1, Some(&q1))?);
            }
            let reopened = TaskNullifierRegistry::open_or_create(&long_path)?;
            assert!(reopened.contains("task-long", &n1));

            let _ = fs::remove_dir_all(&root);
        }

        Ok(())
    }

    #[test]
    fn test_r15_h2_l1_reject_volatile_fs_and_streaming_task_limit() -> Result<()> {
        use std::cell::Cell;
        use std::io::Read;
        use std::rc::Rc;

        // 1. [R15-H2] Explicit volatile filesystem rejection checks (macOS tmpfs, Linux tmpfs/ramfs).
        const MNT_LOCAL: u32 = 0x0000_1000;
        let mac_err = macos_mount_enforces_posix_permissions(MNT_LOCAL, "tmpfs", false)
            .expect_err("macOS tmpfs must be rejected for final persistent registry directory");
        assert!(
            mac_err.contains("volatile"),
            "unexpected macOS tmpfs rejection reason: {mac_err}"
        );
        assert!(macos_mount_enforces_posix_permissions(MNT_LOCAL, "tmpfs", true).is_ok());
        assert!(macos_mount_enforces_posix_permissions(MNT_LOCAL, "apfs", false).is_ok());

        assert!(!linux_fs_type_is_trusted_persistent_local_posix(0x0102_1994i64)); // tmpfs
        assert!(!linux_fs_type_is_trusted_persistent_local_posix(0x8584_58F6u32 as i64)); // ramfs
        assert!(!linux_fs_type_is_trusted_persistent_local_posix((0x8584_58F6u32 as i32) as i64)); // ramfs sign-extended
        assert!(linux_fs_type_is_trusted_persistent_local_posix(0x0000_EF53i64)); // ext4

        // 2. [R15-L1] Streaming JSON generator feeding 1,000,000 tasks into `TaskNullifierDbOnDisk`
        //    MUST abort inside the Serde `MapAccess` visitor right after `MAX_NULLIFIER_TASKS`
        //    (50,000) in BOTH V2 (`entries`) and Legacy formats without reading/allocating the
        //    remaining 950,000 tasks!
        struct StreamingTasksReader {
            v2: bool,
            total_tasks: usize,
            emitted: Rc<Cell<usize>>,
            buf: Vec<u8>,
            pos: usize,
            started: bool,
            finished: bool,
        }

        impl StreamingTasksReader {
            fn new(v2: bool, total_tasks: usize, emitted: Rc<Cell<usize>>) -> Self {
                Self {
                    v2,
                    total_tasks,
                    emitted,
                    buf: Vec::new(),
                    pos: 0,
                    started: false,
                    finished: false,
                }
            }
        }

        impl Read for StreamingTasksReader {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                if self.pos >= self.buf.len() {
                    self.buf.clear();
                    self.pos = 0;
                    if !self.started {
                        self.started = true;
                        if self.v2 {
                            self.buf.extend_from_slice(br#"{"entries":{"#);
                        } else {
                            self.buf.extend_from_slice(br#"{"#);
                        }
                    } else if self.emitted.get() < self.total_tasks {
                        let idx = self.emitted.get();
                        if idx > 0 {
                            self.buf.push(b',');
                        }
                        self.buf
                            .extend_from_slice(format!(r#""t{idx}":[]"#).as_bytes());
                        self.emitted.set(idx + 1);
                    } else if !self.finished {
                        self.finished = true;
                        if self.v2 {
                            self.buf.extend_from_slice(b"}}");
                        } else {
                            self.buf.extend_from_slice(b"}");
                        }
                    } else {
                        return Ok(0);
                    }
                }
                let avail = self.buf.len() - self.pos;
                let n = avail.min(out.len());
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
        }

        for v2 in [true, false] {
            let emitted = Rc::new(Cell::new(0usize));
            let reader = StreamingTasksReader::new(v2, 1_000_000, Rc::clone(&emitted));
            let err = serde_json::from_reader::<_, TaskNullifierDbOnDisk>(reader)
                .err()
                .expect("1,000,000 tasks MUST be rejected inside Serde visitor");
            assert!(
                err.to_string().contains("exceeds maximum task count"),
                "unexpected task-limit error (v2={v2}): {err}"
            );
            let count = emitted.get();
            assert!(
                count <= MAX_NULLIFIER_TASKS + 2,
                "Serde visitor MUST abort immediately at MAX_NULLIFIER_TASKS + 1 (v2={v2}, emitted={count})"
            );
        }

        // Exact boundary `MAX_NULLIFIER_TASKS` (50,000) still deserializes cleanly in both formats.
        for v2 in [true, false] {
            let emitted = Rc::new(Cell::new(0usize));
            let reader = StreamingTasksReader::new(v2, MAX_NULLIFIER_TASKS, Rc::clone(&emitted));
            let parsed = serde_json::from_reader::<_, TaskNullifierDbOnDisk>(reader)?;
            match (v2, parsed) {
                (true, TaskNullifierDbOnDisk::V2(db)) => {
                    assert_eq!(db.entries.len(), MAX_NULLIFIER_TASKS);
                }
                (false, TaskNullifierDbOnDisk::Legacy(m)) => {
                    assert_eq!(m.len(), MAX_NULLIFIER_TASKS);
                }
                _ => panic!("unexpected format variant"),
            }
        }

        // V2 duplicate `epoch: null` is still detected after removing `seen_top_keys` set.
        let err_null_dup = serde_json::from_str::<TaskNullifierDbOnDisk>(
            r#"{"epoch":null,"epoch":null,"entries":{}}"#,
        )
        .err()
        .expect("duplicate null V2 field must be rejected");
        assert!(err_null_dup.to_string().contains("duplicate JSON key"));

        Ok(())
    }
}
