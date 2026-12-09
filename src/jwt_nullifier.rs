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
//!    - [`jwt_b64url_claim_extract_circuit`]: strictly decodes the 4-char-aligned Base64URL slice
//!      (RFC 4648 §5, rejecting `+`, `/`, `=`, and all non-Base64URL bytes; **30 AND gates/char**,
//!      0 AND gates for 4×6 -> 3×8 bit packing), enforces structural anti-Sybil JSON checks
//!      (`{` or `,` immediately preceding `"chatgpt_user_id":"` or `"sub":"`, printable non-quote
//!      non-backslash UID bytes `0x21..=0x7E`, closing `"`, trailing `,` or `}`), and outputs
//!      `valid_byte` (`0xFF` iff valid) plus private `uid[0..val_len]`.
//!      Exact AND-gate count: **`31 * slice_b64_len + 8 * key_len + 23 * val_len + 37`**.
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
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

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
/// Minimum Base64URL slice length (multiple of 4).
const MIN_SLICE_B64_LEN: usize = 16;
/// Maximum Base64URL slice length (multiple of 4).
const MAX_SLICE_B64_LEN: usize = 128;
/// Maximum extracted user ID length in bytes.
const MAX_UID_VAL_LEN: usize = 64;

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

/// Strictly decodes an unpadded RFC 4648 §5 Base64URL byte slice (as used in RFC 7515 JWTs).
fn decode_b64url_no_pad(input: &[u8]) -> Option<Vec<u8>> {
    let rem = input.len() % 4;
    if rem == 1 {
        return None;
    }
    let full_groups = input.len() / 4;
    let out_cap = full_groups * 3 + match rem {
        0 => 0,
        2 => 1,
        3 => 2,
        _ => unreachable!(),
    };
    let mut out = Vec::with_capacity(out_cap);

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
            if (s1 & 0x0f) != 0 {
                return None;
            }
            out.push((s0 << 2) | (s1 >> 4));
        }
        3 => {
            let s0 = decode_b64url_char(tail[0])?;
            let s1 = decode_b64url_char(tail[1])?;
            let s2 = decode_b64url_char(tail[2])?;
            if (s2 & 0x03) != 0 {
                return None;
            }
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
        if layout
            .secret_spans
            .iter()
            .any(|s| s.start <= colon_abs && s.end > line_start)
        {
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

    if spec.claim_b64_rel % 4 != 0 {
        bail!(
            "JwtNullifierSpec: claim_b64_rel ({}) must be a multiple of 4",
            spec.claim_b64_rel
        );
    }
    if spec.slice_b64_len < MIN_SLICE_B64_LEN
        || spec.slice_b64_len % 4 != 0
        || spec.slice_b64_len > MAX_SLICE_B64_LEN
    {
        bail!(
            "JwtNullifierSpec: slice_b64_len ({}) must be a multiple of 4 in {MIN_SLICE_B64_LEN}..={MAX_SLICE_B64_LEN}",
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

    let b64_slice_end = spec
        .dot1_rel
        .checked_add(1)
        .and_then(|v| v.checked_add(spec.claim_b64_rel))
        .and_then(|v| v.checked_add(spec.slice_b64_len))
        .ok_or_else(|| anyhow!("JwtNullifierSpec: Base64URL slice offset overflow"))?;
    if b64_slice_end > spec.dot2_rel {
        bail!(
            "JwtNullifierSpec: Base64URL slice end ({b64_slice_end}) exceeds dot2_rel ({})",
            spec.dot2_rel
        );
    }

    let decoded_cap = (spec.slice_b64_len / 4) * 3;
    let needed = (spec.prefix_skip as usize) + 1 + spec.claim_key.key_bytes().len() + spec.val_len + 2;
    if decoded_cap < needed {
        bail!(
            "JwtNullifierSpec: decoded capacity ({decoded_cap} B) < required claim bytes ({needed} B)"
        );
    }

    Ok(())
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
    {
        return Ok(None);
    }

    let payload_b64 = &jwt[dot1_rel + 1..dot2_rel];
    let Some(decoded_raw) = decode_b64url_no_pad(payload_b64) else {
        return Ok(None);
    };
    let decoded = Zeroizing::new(decoded_raw);

    for &claim_key in allowed_keys {
        let key = claim_key.key_bytes();
        let mut search_from = 0usize;
        while search_from + key.len() < decoded.len() {
            let Some(rel) = decoded[search_from..]
                .windows(key.len())
                .position(|w| w == key)
            else {
                break;
            };
            let raw_pos = search_from + rel;
            search_from = raw_pos + 1;

            // Strict JSON object-key boundary: byte before opening '"' must be '{' or ','.
            if raw_pos < 1 {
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

            let delim_pos = raw_pos - 1;
            let dec_start = (delim_pos / 3) * 3;
            let prefix_skip = (delim_pos - dec_start) as u8;
            let claim_b64_rel = (dec_start / 3) * 4;
            let needed_dec = (prefix_skip as usize) + 1 + key.len() + val_len + 2;
            let slice_b64_len = needed_dec.div_ceil(3) * 4;

            if slice_b64_len < MIN_SLICE_B64_LEN || slice_b64_len > MAX_SLICE_B64_LEN {
                continue;
            }
            if dot1_rel + 1 + claim_b64_rel + slice_b64_len > dot2_rel {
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
fn and_tree(builder: &mut CircuitBuilder, mut wires: Vec<Wire>) -> Wire {
    assert!(!wires.is_empty(), "and_tree requires at least one wire");
    while wires.len() > 1 {
        let mut next = Vec::with_capacity(wires.len().div_ceil(2));
        let mut i = 0;
        while i + 1 < wires.len() {
            next.push(builder.add_and_gate(wires[i], wires[i + 1]));
            i += 2;
        }
        if i < wires.len() {
            next.push(wires[i]);
        }
        wires = next;
    }
    wires[0]
}

/// Equality check against an 8-bit constant `constant` (7 AND gates).
fn eq_const_byte(builder: &mut CircuitBuilder, byte: &Byte, constant: u8) -> Wire {
    let bits: Vec<Wire> = (0..8)
        .map(|bit| {
            if ((constant >> bit) & 1) != 0 {
                byte[bit]
            } else {
                builder.add_inv_gate(byte[bit])
            }
        })
        .collect();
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
    let is_20_or_22 = and_tree(
        builder,
        vec![not_u6, u[5], not_u4, not_u3, not_u2, not_u0],
    );
    let ne_20_22 = builder.add_inv_gate(is_20_or_22);

    // Exclude 0x5C ('\\' = 0b0101_1100) under u[7]==0 (6 ANDs).
    let is_5c = and_tree(
        builder,
        vec![u[6], not_u5, u[4], u[3], u[2], not_u1, not_u0],
    );
    let ne_5c = builder.add_inv_gate(is_5c);

    // Exclude 0x7F (DEL = 0b0111_1111) under u[7]==0 (6 ANDs).
    let is_7f = and_tree(builder, vec![u[6], u[5], u[4], u[3], u[2], u[1], u[0]]);
    let ne_7f = builder.add_inv_gate(is_7f);

    // Combine 5 conditions (4 ANDs). Total = 1 + 5 + 6 + 6 + 4 = 22 ANDs.
    and_tree(builder, vec![lt_80, ge_20, ne_20_22, ne_5c, ne_7f])
}

/// Builds the Base64URL-decode + anti-Sybil JSON claim-extraction boolean circuit.
///
/// - **Input:** `b64_slice: Vector<U8>` of length `slice_b64_len` (multiple of 4, `16..=128`).
/// - **Steps:**
///   - A. Strictly decodes every Base64URL character via RFC 4648 §5 (`30` ANDs/char).
///   - B. Packs each 4-char group into 3 LSB0 decoded bytes (`0` ANDs).
///   - C. Verifies:
///     - `dec[prefix_skip]` is `b'{'` or `b','`
///     - `dec[prefix_skip + 1 .. prefix_skip + 1 + key_len] == claim_key.key_bytes()`
///     - Every byte of `uid = dec[val_start .. val_start + val_len]` satisfies
///       `0x21 <= b <= 0x7E`, `b != b'"'`, `b != b'\\'`
///     - `dec[val_start + val_len] == b'"'`
///     - `dec[val_start + val_len + 1]` is `b','` or `b'}'`
/// - **Output:** `U8` (`valid_byte`: `0xFF` iff all checks pass, else `0x00`) followed by
///   `val_len` `U8` bytes (`uid[0..val_len]`), all routed through `add_id_gate`.
/// - **Exact AND-gate count:** `31 * slice_b64_len + 8 * key_len + 23 * val_len + 37`.
pub fn jwt_b64url_claim_extract_circuit(
    slice_b64_len: usize,
    prefix_skip: u8,
    claim_key: JwtClaimKey,
    val_len: usize,
) -> Arc<Circuit> {
    assert!(
        slice_b64_len >= MIN_SLICE_B64_LEN
            && slice_b64_len % 4 == 0
            && slice_b64_len <= MAX_SLICE_B64_LEN,
        "slice_b64_len ({slice_b64_len}) must be a multiple of 4 in {MIN_SLICE_B64_LEN}..={MAX_SLICE_B64_LEN}"
    );
    assert!(prefix_skip <= 2, "prefix_skip ({prefix_skip}) must be <= 2");
    assert!(
        (1..=MAX_UID_VAL_LEN).contains(&val_len),
        "val_len ({val_len}) must be in 1..={MAX_UID_VAL_LEN}"
    );

    let key = claim_key.key_bytes();
    let p = prefix_skip as usize;
    let val_start = p + 1 + key.len();
    let dec_len = (slice_b64_len / 4) * 3;
    assert!(
        dec_len >= val_start + val_len + 2,
        "decoded capacity ({dec_len}) < required claim bytes ({})",
        val_start + val_len + 2
    );

    let mut builder = CircuitBuilder::new();
    let mut checks = Vec::with_capacity(slice_b64_len + key.len() + val_len + 3);
    let mut dec: Vec<Byte> = Vec::with_capacity(dec_len);

    // Step A & B: Decode Base64URL quads and pack into LSB0 decoded bytes.
    for _ in 0..(slice_b64_len / 4) {
        let mut s = [[builder.get_const_zero(); 6]; 4];
        for slot in &mut s {
            let ch = read_input_byte(&mut builder);
            let (valid, val6) = decode_b64url_char_circuit(&mut builder, &ch);
            checks.push(valid);
            *slot = val6;
        }
        let [d0, d1, d2] = pack_b64_quad(s[0], s[1], s[2], s[3]);
        dec.push(d0);
        dec.push(d1);
        dec.push(d2);
    }

    // Step C.1: Preceding JSON delimiter dec[p] is '{' or ',' (disjoint -> XOR, 14 ANDs).
    let eq_lbrace = eq_const_byte(&mut builder, &dec[p], b'{');
    let eq_comma_pre = eq_const_byte(&mut builder, &dec[p], b',');
    checks.push(builder.add_xor_gate(eq_lbrace, eq_comma_pre));

    // Step C.2: Exact claim key bytes dec[p + 1 .. p + 1 + key.len()].
    for (j, &kb) in key.iter().enumerate() {
        checks.push(eq_const_byte(&mut builder, &dec[p + 1 + j], kb));
    }

    // Step C.3: Every UID byte is strict printable non-quote non-backslash ASCII.
    for k in 0..val_len {
        checks.push(is_valid_uid_byte_circuit(&mut builder, &dec[val_start + k]));
    }

    // Step C.4: Closing quote '"' at dec[val_start + val_len].
    checks.push(eq_const_byte(&mut builder, &dec[val_start + val_len], b'"'));

    // Step C.5: Trailing JSON delimiter dec[val_start + val_len + 1] is ',' or '}' (14 ANDs).
    let eq_comma_post = eq_const_byte(&mut builder, &dec[val_start + val_len + 1], b',');
    let eq_rbrace = eq_const_byte(&mut builder, &dec[val_start + val_len + 1], b'}');
    checks.push(builder.add_xor_gate(eq_comma_post, eq_rbrace));

    // Emit valid_byte (U8) followed by uid[0..val_len] (val_len U8 bytes).
    let all_ok = and_tree(&mut builder, checks);
    emit_valid_byte(&mut builder, all_ok);
    for k in 0..val_len {
        emit_output_byte(&mut builder, &dec[val_start + k]);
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

    let b64_start = auth_off + spec.dot1_rel + 1 + spec.claim_b64_rel;
    let b64_end = b64_start + spec.slice_b64_len;
    let b64_slice: Vector<U8> = secret_ref
        .get(b64_start..b64_end)
        .ok_or_else(|| anyhow!("queue_qs2_jwt_nullifier: b64_slice out of bounds"))?;

    // 1. Full-span JWT structural proof on jwt[0..span_len]:
    //    strictly `<b64url>.<b64url>.<b64url>` with `.` ONLY at `dot1_rel` and `dot2_rel`.
    let dot_circ = jwt_segment2_dot_check_circuit(span_len, spec.dot1_rel, spec.dot2_rel);
    let dot_ok_ref: U8 = vm.call(Call::builder(dot_circ).arg(jwt_full).build()?)?;
    let dot_ok = vm.decode(dot_ok_ref)?;

    // 2. Base64URL decode + JSON anti-Sybil structural checks + private UID extraction.
    let extract_circ = jwt_b64url_claim_extract_circuit(
        spec.slice_b64_len,
        spec.prefix_skip,
        spec.claim_key,
        spec.val_len,
    );
    let extract_out: Vector<U8> = vm.call(Call::builder(extract_circ).arg(b64_slice).build()?)?;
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
/// Implementations store ONLY `(task_id, account_nullifier_sha384)` hashes—never prompts,
/// credentials, or user PII—allowing drop-in local JSON, SQLite, Postgres, or Redis backends.
pub trait NullifierStore: Send + Sync {
    /// Atomically checks whether `(task_id, account_nullifier_sha384)` has already been attested
    /// and records it if unseen. Returns `Ok(true)` if newly inserted, `Ok(false)` if duplicate.
    fn check_and_record(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool>;

    /// Checks whether `(task_id, account_nullifier_sha384)` is already present without inserting.
    fn contains(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool>;

    /// Read-only pre-flight check verifying whether inserting `(task_id, account_nullifier_sha384)`
    /// fits within global and per-account capacity limits without mutating state.
    fn check_capacity_for_new_entry(
        &self,
        _task_id: &str,
        _account_nullifier_sha384: &str,
    ) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Default)]
struct RegistryState {
    entries: BTreeMap<String, BTreeSet<String>>,
    total_entries: usize,
    account_task_counts: BTreeMap<String, usize>,
}

/// Computes the sidecar lock file path (`<db>.lock`) paired with a persistent registry file.
#[cfg(unix)]
fn sidecar_lock_path(db_path: &Path) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

/// Acquires an exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` on `<db>.lock`
/// (`O_CREAT | O_RDWR | O_NOFOLLOW`, `0o600`), failing closed if another process holds the lock.
#[cfg(unix)]
fn acquire_registry_flock(db_path: &Path) -> Result<fs::File> {
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

    let lock_path = sidecar_lock_path(db_path);
    match fs::symlink_metadata(&lock_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "TaskNullifierRegistry: refusing to open lock symlink at {}",
                    lock_path.display()
                );
            }
            if !meta.file_type().is_file() {
                bail!(
                    "TaskNullifierRegistry: lock path is not a regular file: {}",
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

    let lock_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&lock_path)
        .with_context(|| {
            format!(
                "open TaskNullifierRegistry lock file at {}",
                lock_path.display()
            )
        })?;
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
    lock_file
        .set_permissions(fs::Permissions::from_mode(0o600))
        .with_context(|| {
            format!(
                "fchmod 0600 TaskNullifierRegistry lock file at {}",
                lock_path.display()
            )
        })?;

    // SAFETY: `lock_file.as_raw_fd()` is a valid open file descriptor held in `TaskNullifierRegistry`.
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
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

    Ok(lock_file)
}

/// Verifier-side persistent uniqueness registry enforcing that no `(task_id, account_nullifier_sha384)`
/// pair can be accepted more than once (blocks multi-submission Sybil attacks per task).
#[derive(Debug)]
pub struct TaskNullifierRegistry {
    state: Mutex<RegistryState>,
    path: Option<PathBuf>,
    max_tasks: usize,
    max_total_entries: usize,
    max_tasks_per_account: usize,
    _lock_file: Option<fs::File>,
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
            max_tasks: MAX_NULLIFIER_TASKS,
            max_total_entries: MAX_NULLIFIER_TOTAL_ENTRIES,
            max_tasks_per_account: MAX_NULLIFIER_TASKS_PER_ACCOUNT,
            _lock_file: None,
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

    /// Opens an existing JSON registry file at `path`, or atomically creates an empty `0o600`
    /// registry file if `path` does not yet exist.
    ///
    /// On Unix, acquires an exclusive non-blocking `flock` on `<path>.lock` and holds it for the
    /// lifetime of the [`TaskNullifierRegistry`] so concurrent verifier processes cannot overwrite
    /// each other's updates. Rejects symlinks (including dangling symlinks), non-regular files,
    /// files exceeding [`MAX_NULLIFIER_DB_FILE_BYTES`], and registries exceeding anti-DoS
    /// global/per-account caps.
    pub fn open_or_create(path: &Path) -> Result<Self> {
        if path.file_name().is_none() {
            bail!(
                "TaskNullifierRegistry: refusing to open path without a regular file name: {}",
                path.display()
            );
        }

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
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("stat TaskNullifierRegistry at {}", path.display())
                });
            }
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "create parent directory {} for TaskNullifierRegistry",
                    parent.display()
                )
            })?;
        }

        #[cfg(unix)]
        let lock_file = Some(acquire_registry_flock(path)?);
        #[cfg(not(unix))]
        let lock_file: Option<fs::File> = None;

        let (entries, total_entries, account_task_counts) = match fs::symlink_metadata(path) {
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
                let raw = crate::summary::read_bounded_regular_file_nofollow(
                    path,
                    MAX_NULLIFIER_DB_FILE_BYTES,
                )
                .with_context(|| format!("read TaskNullifierRegistry at {}", path.display()))?;
                let parsed: BTreeMap<String, BTreeSet<String>> = serde_json::from_slice(&raw)
                    .with_context(|| {
                        format!("parse TaskNullifierRegistry JSON at {}", path.display())
                    })?;
                if parsed.len() > MAX_NULLIFIER_TASKS {
                    bail!(
                        "TaskNullifierRegistry at {} exceeds maximum task count ({} > {MAX_NULLIFIER_TASKS})",
                        path.display(),
                        parsed.len()
                    );
                }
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
                let mut account_task_counts: BTreeMap<String, usize> = BTreeMap::new();
                for seen in parsed.values() {
                    for nul in seen {
                        let cnt = account_task_counts.entry(nul.clone()).or_insert(0);
                        *cnt = cnt.checked_add(1).ok_or_else(|| {
                            anyhow!("TaskNullifierRegistry per-account count overflow")
                        })?;
                        if *cnt > MAX_NULLIFIER_TASKS_PER_ACCOUNT {
                            bail!(
                                "TaskNullifierRegistry at {} exceeds maximum per-account task cap ({} > {MAX_NULLIFIER_TASKS_PER_ACCOUNT})",
                                path.display(),
                                *cnt
                            );
                        }
                    }
                }
                (parsed, total_entries, account_task_counts)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let empty = BTreeMap::new();
                write_registry_atomic(path, &empty)?;
                (empty, 0, BTreeMap::new())
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("stat TaskNullifierRegistry at {}", path.display())
                });
            }
        };

        Ok(Self {
            state: Mutex::new(RegistryState {
                entries,
                total_entries,
                account_task_counts,
            }),
            path: Some(path.to_path_buf()),
            max_tasks: MAX_NULLIFIER_TASKS,
            max_total_entries: MAX_NULLIFIER_TOTAL_ENTRIES,
            max_tasks_per_account: MAX_NULLIFIER_TASKS_PER_ACCOUNT,
            _lock_file: lock_file,
        })
    }

    /// Read-only pre-flight check verifying whether inserting `(task_id, account_nullifier_sha384)`
    /// would fit within global task, total entry, and per-account task limits without mutating state.
    pub fn check_capacity_for_new_entry(
        &self,
        task_id: &str,
        account_nullifier_sha384: &str,
    ) -> Result<()> {
        if task_id.is_empty() {
            bail!("TaskNullifierRegistry: task_id must not be empty");
        }
        if account_nullifier_sha384.is_empty() {
            bail!("TaskNullifierRegistry: nullifier_sha384 must not be empty");
        }

        let guard = self
            .state
            .lock()
            .map_err(|_| anyhow!("TaskNullifierRegistry mutex poisoned"))?;

        if guard
            .entries
            .get(task_id)
            .is_some_and(|seen| seen.contains(account_nullifier_sha384))
        {
            return Ok(());
        }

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
        let acct_count = guard
            .account_task_counts
            .get(account_nullifier_sha384)
            .copied()
            .unwrap_or(0);
        if acct_count >= self.max_tasks_per_account {
            bail!(
                "TaskNullifierRegistry: per-account task capacity reached ({})",
                self.max_tasks_per_account
            );
        }

        Ok(())
    }

    /// Atomically checks whether `(task_id, nullifier_sha384)` has already been seen and records it
    /// if fresh.
    ///
    /// - Returns `Ok(true)` if fresh and durably recorded.
    /// - Returns `Ok(false)` if **SYBIL DUPLICATE** (already recorded for `task_id`).
    /// - Returns `Err` if inputs are empty, anti-DoS caps are reached, or atomic persistence fails.
    pub fn check_and_record(&self, task_id: &str, nullifier_sha384: &str) -> Result<bool> {
        if task_id.is_empty() {
            bail!("TaskNullifierRegistry: task_id must not be empty");
        }
        if nullifier_sha384.is_empty() {
            bail!("TaskNullifierRegistry: nullifier_sha384 must not be empty");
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
        let acct_count = guard
            .account_task_counts
            .get(nullifier_sha384)
            .copied()
            .unwrap_or(0);
        if acct_count >= self.max_tasks_per_account {
            bail!(
                "TaskNullifierRegistry: per-account task capacity reached ({})",
                self.max_tasks_per_account
            );
        }

        guard
            .entries
            .entry(task_id.to_string())
            .or_default()
            .insert(nullifier_sha384.to_string());
        guard.total_entries += 1;
        *guard
            .account_task_counts
            .entry(nullifier_sha384.to_string())
            .or_insert(0) += 1;

        if let Some(path) = &self.path
            && let Err(err) = write_registry_atomic(path, &guard.entries)
        {
            // Roll back in-memory insertion if atomic persistence fails.
            let (removed, became_empty) = if let Some(seen) = guard.entries.get_mut(task_id) {
                let removed = seen.remove(nullifier_sha384);
                (removed, seen.is_empty())
            } else {
                (false, false)
            };
            if removed {
                guard.total_entries = guard.total_entries.saturating_sub(1);
                if let Some(cnt) = guard.account_task_counts.get_mut(nullifier_sha384) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        guard.account_task_counts.remove(nullifier_sha384);
                    }
                }
            }
            if became_empty {
                guard.entries.remove(task_id);
            }
            return Err(err);
        }

        Ok(true)
    }

    /// Returns `true` iff `(task_id, nullifier_sha384)` is currently recorded in the registry.
    pub fn contains(&self, task_id: &str, nullifier_sha384: &str) -> bool {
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
    fn check_and_record(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool> {
        TaskNullifierRegistry::check_and_record(self, task_id, account_nullifier_sha384)
    }

    fn contains(&self, task_id: &str, account_nullifier_sha384: &str) -> Result<bool> {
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
    ) -> Result<()> {
        TaskNullifierRegistry::check_capacity_for_new_entry(self, task_id, account_nullifier_sha384)
    }
}

/// Atomically writes `entries` as compact JSON via [`crate::summary::write_private_file_atomic`]
/// (`O_NOFOLLOW`, CSPRNG temp filename, fd-`fchmod(0o600)`, `sync_all`, parent-dir `fsync`, and
/// symlink/non-regular-file refusal).
fn write_registry_atomic(path: &Path, entries: &BTreeMap<String, BTreeSet<String>>) -> Result<()> {
    let mut bytes = serde_json::to_vec(entries).context("serialize TaskNullifierRegistry JSON")?;
    bytes.push(b'\n');
    if bytes.len() > MAX_NULLIFIER_DB_FILE_BYTES {
        bail!(
            "TaskNullifierRegistry serialized size ({} bytes) exceeds MAX_NULLIFIER_DB_FILE_BYTES ({MAX_NULLIFIER_DB_FILE_BYTES})",
            bytes.len()
        );
    }
    crate::summary::write_private_file_atomic(path, &bytes).with_context(|| {
        format!(
            "atomically persist TaskNullifierRegistry at {}",
            path.display()
        )
    })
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
                let mut prover = ZkProver::new(Default::default(), ferret_p.qs2_receiver.clone());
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
                    ferret_v.delta_v,
                    ferret_v.qs2_sender.clone(),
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

        // Verify exact AND-gate counts on the real JWT circuits.
        let dot_circ = jwt_segment2_dot_check_circuit(jwt1.len(), spec1.dot1_rel, spec1.dot2_rel);
        assert_eq!(dot_circ.and_count(), 25 * jwt1.len() - 35);
        let ext_circ = jwt_b64url_claim_extract_circuit(
            spec1.slice_b64_len,
            spec1.prefix_skip,
            spec1.claim_key,
            spec1.val_len,
        );
        assert_eq!(
            ext_circ.and_count(),
            31 * spec1.slice_b64_len + 8 * spec1.claim_key.key_bytes().len() + 23 * spec1.val_len + 37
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
            ferret_p.prewarm_sequential(&mut ctx_p, 0, 450_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 0, 450_000),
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
            ferret_p.prewarm_sequential(&mut ctx_p, 0, 550_000),
            ferret_v.prewarm_sequential(&mut ctx_v, 0, 550_000),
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
            let circ4 = jwt_b64url_claim_extract_circuit(
                honest_spec2.slice_b64_len,
                honest_spec2.prefix_skip,
                honest_spec2.claim_key,
                honest_spec2.val_len,
            );
            let slice_slice = &corrupted_pay_b64
                [honest_spec2.claim_b64_rel..honest_spec2.claim_b64_rel + honest_spec2.slice_b64_len];
            let out_bits = circ4
                .evaluate(bytes_to_lsb0_bits(slice_slice))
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
    fn test_task_nullifier_registry_blocks_sybil_and_persists() -> Result<()> {
        let k_epoch = derive_nullifier_epoch_key(b"registry-test-seed", "2026-W50");
        let n_acct1_task1 =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-1", "org-alice");
        let n_acct2_task1 =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-1", "org-bob");
        let n_acct1_task2 =
            compute_ram_nullifier_sha384(&k_epoch, "api.anthropic.com", "task-2", "org-alice");

        // 1. In-memory registry checks.
        let mem = TaskNullifierRegistry::new_in_memory();
        assert!(!mem.contains("task-1", &n_acct1_task1));
        assert!(mem.check_and_record("task-1", &n_acct1_task1)?);
        assert!(mem.contains("task-1", &n_acct1_task1));
        assert!(
            !mem.check_and_record("task-1", &n_acct1_task1)?,
            "Sybil duplicate on same task MUST return Ok(false)"
        );
        assert!(mem.check_and_record("task-1", &n_acct2_task1)?);
        assert!(mem.check_and_record("task-2", &n_acct1_task2)?);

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

            assert!(reg.check_and_record("task-1", &n_acct1_task1)?);
            assert!(
                !reg.check_and_record("task-1", &n_acct1_task1)?,
                "Sybil duplicate MUST be blocked before restart"
            );
            assert!(reg.check_and_record("task-1", &n_acct2_task1)?);
            assert!(reg.check_and_record("task-2", &n_acct1_task2)?);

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
                !reopened.check_and_record("task-1", &n_acct1_task1)?,
                "Sybil duplicate MUST remain blocked after reopen"
            );
            assert!(
                !reopened.check_and_record("task-2", &n_acct1_task2)?,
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
        let store: Arc<dyn NullifierStore> = Arc::new(TaskNullifierRegistry::new_in_memory());
        assert!(!store.contains("task-trait-1", &n1)?);
        assert!(store.check_and_record("task-trait-1", &n1)?);
        assert!(store.contains("task-trait-1", &n1)?);
        assert!(
            !store.check_and_record("task-trait-1", &n1)?,
            "duplicate nullifier via Arc<dyn NullifierStore> MUST return Ok(false)"
        );
        assert!(store.check_and_record("task-trait-1", &n2)?);
        assert!(store.contains("task-trait-1", &n2)?);
        assert!(store.check_and_record("", &n1).is_err());
        assert!(store.check_and_record("task-trait-1", "").is_err());

        // Verify `Send + Sync` trait-object sharing across OS threads.
        let store_clone = Arc::clone(&store);
        let n1_clone = n1.clone();
        let seen_in_thread = std::thread::spawn(move || -> Result<bool> {
            let dup = store_clone.check_and_record("task-trait-1", &n1_clone)?;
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
            assert!(disk_store.check_and_record("task-trait-2", &n1)?);
            assert!(disk_store.contains("task-trait-2", &n1)?);
            assert!(!disk_store.check_and_record("task-trait-2", &n1)?);
        }
        {
            let reopened_store: Arc<dyn NullifierStore> =
                Arc::new(TaskNullifierRegistry::open_or_create(&reg_path)?);
            assert!(reopened_store.contains("task-trait-2", &n1)?);
            assert!(!reopened_store.check_and_record("task-trait-2", &n1)?);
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
        fs::create_dir_all(&dir)?;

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
        let capped = TaskNullifierRegistry::new_in_memory().with_limits(2, 3);
        assert!(capped.check_and_record("task-1", "null-a")?);
        assert!(capped.check_and_record("task-2", "null-a")?);
        // Distinct 3rd task MUST be rejected cleanly without mutating state.
        assert!(
            capped.check_and_record("task-3", "null-a").is_err(),
            "new task beyond max_tasks MUST fail"
        );
        assert!(!capped.contains("task-3", "null-a"));
        // Existing duplicate still returns Ok(false) even when task cap is reached.
        assert!(!capped.check_and_record("task-1", "null-a")?);
        // Existing task can still accept a new nullifier until max_total_entries is reached.
        assert!(capped.check_and_record("task-1", "null-b")?);
        // 4th total entry MUST be rejected cleanly without mutating state.
        assert!(
            capped.check_and_record("task-2", "null-b").is_err(),
            "new entry beyond max_total_entries MUST fail"
        );
        assert!(!capped.contains("task-2", "null-b"));
        // Existing duplicate still returns Ok(false) even when total entry cap is reached.
        assert!(!capped.check_and_record("task-1", "null-b")?);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn test_r2_m5_flock_exclusion_per_account_cap_compact_json_and_capacity_precheck() -> Result<()> {
        // 1. Per-account task cap + read-only `check_capacity_for_new_entry` pre-flight check.
        let reg = TaskNullifierRegistry::new_in_memory()
            .with_limits(10, 20)
            .with_per_account_limit(2);
        reg.check_capacity_for_new_entry("task-1", "acct-sybil")?;
        assert!(reg.check_and_record("task-1", "acct-sybil")?);
        reg.check_capacity_for_new_entry("task-2", "acct-sybil")?;
        assert!(reg.check_and_record("task-2", "acct-sybil")?);

        // 3rd distinct task for the same account MUST fail BOTH capacity precheck AND check_and_record!
        let cap_err = reg
            .check_capacity_for_new_entry("task-3", "acct-sybil")
            .expect_err("per-account cap MUST fail check_capacity_for_new_entry");
        assert!(format!("{cap_err:#}").contains("per-account task capacity"));
        assert!(
            reg.check_and_record("task-3", "acct-sybil").is_err(),
            "per-account cap MUST block 3rd task for same account"
        );
        assert!(!reg.contains("task-3", "acct-sybil"));

        // Existing duplicate still passes capacity precheck and returns Ok(false) on check_and_record.
        reg.check_capacity_for_new_entry("task-1", "acct-sybil")?;
        assert!(!reg.check_and_record("task-1", "acct-sybil")?);

        // A DIFFERENT honest account is NOT blocked by the Sybil account hitting its per-account cap!
        reg.check_capacity_for_new_entry("task-3", "acct-honest")?;
        assert!(reg.check_and_record("task-3", "acct-honest")?);
        assert!(reg.contains("task-3", "acct-honest"));

        // Trait-object `Arc<dyn NullifierStore>::check_capacity_for_new_entry` enforces identical caps!
        let trait_store: Arc<dyn NullifierStore> = Arc::new(reg);
        assert!(
            trait_store
                .check_capacity_for_new_entry("task-4", "acct-sybil")
                .is_err()
        );
        assert!(
            trait_store
                .check_capacity_for_new_entry("task-4", "acct-honest")
                .is_ok()
        );

        // 2. Compact JSON persistence + backward compatibility with legacy pretty-printed JSON.
        let seq = REGISTRY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "noldor-nullifier-r2-m5-test-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        let reg_path = dir.join("nullifiers.json");

        // Pre-seed a legacy pretty-printed JSON file on disk and confirm open_or_create reads it.
        let legacy_pretty = "{\n  \"legacy-task\": [\n    \"acct-legacy\"\n  ]\n}\n";
        fs::write(&reg_path, legacy_pretty.as_bytes())?;
        {
            let opened = TaskNullifierRegistry::open_or_create(&reg_path)?;
            assert!(opened.contains("legacy-task", "acct-legacy"));
            assert!(opened.check_and_record("new-task", "acct-new")?);

            // Persisted file MUST now be compact JSON (single line + trailing newline).
            let on_disk = fs::read_to_string(&reg_path)?;
            assert_eq!(
                on_disk.lines().count(),
                1,
                "TaskNullifierRegistry MUST persist compact single-line JSON, got: {on_disk:?}"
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

        // Once all holders exit, open_or_create succeeds cleanly and sees persisted data.
        let reopened = TaskNullifierRegistry::open_or_create(&reg_path)?;
        assert!(reopened.contains("legacy-task", "acct-legacy"));
        assert!(reopened.contains("new-task", "acct-new"));
        drop(reopened);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
