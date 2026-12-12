//! Shared wire/crypto layout types across `tls13`, `vole_ghash`, `zk_engine`, `http`, and `protocol`.

use std::fmt;

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
};
use zeroize::{Zeroize, Zeroizing};

/// Bincode 1 encodes byte buffers and sequences of u8 identically. Process
/// each buffer in bulk while keeping the existing JSON array representation.
pub(crate) mod wire_bytes {
    use super::*;

    pub fn serialize<S: serde::Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            bytes.serialize(s)
        } else {
            s.serialize_bytes(bytes)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        if d.is_human_readable() {
            return Vec::deserialize(d);
        }
        struct Bytes;
        impl Visitor<'_> for Bytes {
            type Value = Vec<u8>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a byte buffer")
            }

            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Vec<u8>, E> {
                Ok(bytes.to_vec())
            }

            fn visit_byte_buf<E: de::Error>(self, bytes: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(bytes)
            }
        }

        // Control frames are size-bounded slices. Bincode verifies the entire
        // buffer is present before allocating space for the owned copy.
        d.deserialize_byte_buf(Bytes)
    }
}

/// Maximum TLS 1.3 single-record plaintext length (RFC 8446 §5.1, `2^14` bytes).
const MAX_TLS_PLAINTEXT: usize = 16384;

/// Maximum `Record0Layout::masked_inner_plaintext` byte length (`header_len <= 16384` + `0x17`).
pub const MAX_RECORD0_PLAINTEXT_BYTES: usize = MAX_TLS_PLAINTEXT + 1;

/// Maximum number of `SecretSpan` entries permitted in a single `Record0Layout`.
pub const MAX_RECORD0_SECRET_SPANS: usize = 4096;

/// Maximum aggregate UTF-8 byte length across all `SecretSpan::header_name` fields in a
/// single `Record0Layout`.
pub const MAX_RECORD0_HEADER_NAME_BYTES: usize = MAX_TLS_PLAINTEXT;

/// A contiguous secret byte span `[start, end)` inside the plaintext of Record 0
/// (e.g., the value bytes of `Authorization`, `x-api-key`, `chatgpt-account-id`, `Cookie`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SecretSpan {
    /// Header name (lowercase), for metadata/receipt transparency (NEVER the value).
    pub header_name: String,
    /// Inclusive byte offset into Record 0's HTTP plaintext (before the TLS 1.3 inner content-type byte).
    pub start: usize,
    /// Exclusive byte offset into Record 0's HTTP plaintext.
    pub end: usize,
}

/// Public layout of Record 0 (HTTP request headers — shared with Verifier; contains ZERO secret bytes).
///
/// The full TLS 1.3 inner plaintext of Record 0 is `header_plaintext || [0x17]` (`CONTENT_APPLICATION_DATA`),
/// length `inner_len = header_len + 1`, occupying `num_blocks = inner_len.div_ceil(16)` AES-128-GCM blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Record0Layout {
    /// Total length of the HTTP header bytes (excluding the trailing TLS 1.3 `0x17` inner content-type byte).
    pub header_len: usize,
    /// Sorted, non-overlapping secret spans inside `[0, header_len)`.
    pub secret_spans: Vec<SecretSpan>,
    /// Full `inner_len = header_len + 1` bytes with every byte in `secret_spans` zeroed out (`0x00`),
    /// and the final byte set to `0x17` (`CONTENT_APPLICATION_DATA`).
    ///
    /// Both Prover and Verifier know every non-secret byte and the exact secret byte offsets;
    /// Verifier NEVER sees the true bytes inside `secret_spans`.
    pub masked_inner_plaintext: Vec<u8>,
}

struct BoundedStringSeed {
    max_len: usize,
}

impl<'de> DeserializeSeed<'de> for BoundedStringSeed {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct BoundedStringVisitor {
            max_len: usize,
        }

        impl Visitor<'_> for BoundedStringVisitor {
            type Value = String;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a UTF-8 string of at most {} bytes", self.max_len)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.len() > self.max_len {
                    return Err(E::custom(format!(
                        "SecretSpan header_name ({} B) exceeds remaining limit ({} B)",
                        v.len(),
                        self.max_len
                    )));
                }
                Ok(v.to_owned())
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                if v.len() > self.max_len {
                    return Err(E::custom(format!(
                        "SecretSpan header_name ({} B) exceeds remaining limit ({} B)",
                        v.len(),
                        self.max_len
                    )));
                }
                Ok(v)
            }
        }

        deserializer.deserialize_str(BoundedStringVisitor {
            max_len: self.max_len,
        })
    }
}

struct BoundedSecretSpanSeed {
    max_name_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for BoundedSecretSpanSeed {
    type Value = SecretSpan;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        enum Field {
            HeaderName,
            Start,
            End,
            Ignore,
        }

        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("`header_name`, `start`, or `end`")
                    }

                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                        match v {
                            "header_name" => Ok(Field::HeaderName),
                            "start" => Ok(Field::Start),
                            "end" => Ok(Field::End),
                            _ => Ok(Field::Ignore),
                        }
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct SecretSpanVisitor {
            max_name_bytes: usize,
        }

        impl<'de> Visitor<'de> for SecretSpanVisitor {
            type Value = SecretSpan;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("struct SecretSpan")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let header_name = seq
                    .next_element_seed(BoundedStringSeed {
                        max_len: self.max_name_bytes,
                    })?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let start = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let end = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                Ok(SecretSpan {
                    header_name,
                    start,
                    end,
                })
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut header_name: Option<String> = None;
                let mut start: Option<usize> = None;
                let mut end: Option<usize> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::HeaderName => {
                            if header_name.is_some() {
                                return Err(de::Error::duplicate_field("header_name"));
                            }
                            header_name = Some(map.next_value_seed(BoundedStringSeed {
                                max_len: self.max_name_bytes,
                            })?);
                        }
                        Field::Start => {
                            if start.is_some() {
                                return Err(de::Error::duplicate_field("start"));
                            }
                            start = Some(map.next_value()?);
                        }
                        Field::End => {
                            if end.is_some() {
                                return Err(de::Error::duplicate_field("end"));
                            }
                            end = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                Ok(SecretSpan {
                    header_name: header_name
                        .ok_or_else(|| de::Error::missing_field("header_name"))?,
                    start: start.ok_or_else(|| de::Error::missing_field("start"))?,
                    end: end.ok_or_else(|| de::Error::missing_field("end"))?,
                })
            }
        }

        const FIELDS: &[&str] = &["header_name", "start", "end"];
        deserializer.deserialize_struct(
            "SecretSpan",
            FIELDS,
            SecretSpanVisitor {
                max_name_bytes: self.max_name_bytes,
            },
        )
    }
}

impl<'de> Deserialize<'de> for SecretSpan {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        BoundedSecretSpanSeed {
            max_name_bytes: MAX_RECORD0_HEADER_NAME_BYTES,
        }
        .deserialize(deserializer)
    }
}

struct BoundedSecretSpansSeed;

impl<'de> DeserializeSeed<'de> for BoundedSecretSpansSeed {
    type Value = Vec<SecretSpan>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct BoundedSecretSpansVisitor;

        impl<'de> Visitor<'de> for BoundedSecretSpansVisitor {
            type Value = Vec<SecretSpan>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a sequence of at most {MAX_RECORD0_SECRET_SPANS} SecretSpan entries"
                )
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if let Some(hint) = seq.size_hint()
                    && hint > MAX_RECORD0_SECRET_SPANS
                {
                    return Err(de::Error::custom(format!(
                        "Record0Layout: secret_spans len ({hint}) exceeds limit ({MAX_RECORD0_SECRET_SPANS})"
                    )));
                }
                let mut spans = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(64));
                let mut remaining_name_bytes = MAX_RECORD0_HEADER_NAME_BYTES;

                loop {
                    let seed = BoundedSecretSpanSeed {
                        max_name_bytes: if spans.len() >= MAX_RECORD0_SECRET_SPANS {
                            0
                        } else {
                            remaining_name_bytes
                        },
                    };
                    let Some(span) = seq.next_element_seed(seed)? else {
                        break;
                    };
                    if spans.len() >= MAX_RECORD0_SECRET_SPANS {
                        return Err(de::Error::custom(format!(
                            "Record0Layout: secret_spans count exceeds limit ({MAX_RECORD0_SECRET_SPANS})"
                        )));
                    }
                    remaining_name_bytes =
                        remaining_name_bytes.saturating_sub(span.header_name.len());
                    spans.push(span);
                }
                Ok(spans)
            }
        }

        deserializer.deserialize_seq(BoundedSecretSpansVisitor)
    }
}

struct BoundedPlaintextSeed;

impl<'de> DeserializeSeed<'de> for BoundedPlaintextSeed {
    type Value = Vec<u8>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct BoundedPlaintextVisitor;

        impl<'de> Visitor<'de> for BoundedPlaintextVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a byte sequence of at most {MAX_RECORD0_PLAINTEXT_BYTES} bytes"
                )
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if let Some(hint) = seq.size_hint()
                    && hint > MAX_RECORD0_PLAINTEXT_BYTES
                {
                    return Err(de::Error::custom(format!(
                        "Record0Layout: masked_inner_plaintext len ({hint}) exceeds limit ({MAX_RECORD0_PLAINTEXT_BYTES})"
                    )));
                }
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
                while let Some(b) = seq.next_element::<u8>()? {
                    if out.len() >= MAX_RECORD0_PLAINTEXT_BYTES {
                        return Err(de::Error::custom(format!(
                            "Record0Layout: masked_inner_plaintext exceeds limit ({MAX_RECORD0_PLAINTEXT_BYTES})"
                        )));
                    }
                    out.push(b);
                }
                Ok(out)
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() > MAX_RECORD0_PLAINTEXT_BYTES {
                    return Err(E::custom(format!(
                        "Record0Layout: masked_inner_plaintext len ({}) exceeds limit ({MAX_RECORD0_PLAINTEXT_BYTES})",
                        v.len()
                    )));
                }
                Ok(v.to_vec())
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                if v.len() > MAX_RECORD0_PLAINTEXT_BYTES {
                    return Err(E::custom(format!(
                        "Record0Layout: masked_inner_plaintext len ({}) exceeds limit ({MAX_RECORD0_PLAINTEXT_BYTES})",
                        v.len()
                    )));
                }
                Ok(v)
            }
        }

        deserializer.deserialize_seq(BoundedPlaintextVisitor)
    }
}

impl<'de> Deserialize<'de> for Record0Layout {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        enum Field {
            HeaderLen,
            SecretSpans,
            MaskedInnerPlaintext,
            Ignore,
        }

        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("`header_len`, `secret_spans`, or `masked_inner_plaintext`")
                    }

                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                        match v {
                            "header_len" => Ok(Field::HeaderLen),
                            "secret_spans" => Ok(Field::SecretSpans),
                            "masked_inner_plaintext" => Ok(Field::MaskedInnerPlaintext),
                            _ => Ok(Field::Ignore),
                        }
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct Record0LayoutVisitor;

        impl<'de> Visitor<'de> for Record0LayoutVisitor {
            type Value = Record0Layout;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("struct Record0Layout")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let header_len: usize = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                Record0Layout::validate_header_len(header_len).map_err(de::Error::custom)?;
                let secret_spans = seq
                    .next_element_seed(BoundedSecretSpansSeed)?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let masked_inner_plaintext = seq
                    .next_element_seed(BoundedPlaintextSeed)?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                let layout = Record0Layout {
                    header_len,
                    secret_spans,
                    masked_inner_plaintext,
                };
                layout.validate().map_err(de::Error::custom)?;
                Ok(layout)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut header_len: Option<usize> = None;
                let mut secret_spans: Option<Vec<SecretSpan>> = None;
                let mut masked_inner_plaintext: Option<Vec<u8>> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::HeaderLen => {
                            if header_len.is_some() {
                                return Err(de::Error::duplicate_field("header_len"));
                            }
                            let hl: usize = map.next_value()?;
                            Record0Layout::validate_header_len(hl).map_err(de::Error::custom)?;
                            header_len = Some(hl);
                        }
                        Field::SecretSpans => {
                            if secret_spans.is_some() {
                                return Err(de::Error::duplicate_field("secret_spans"));
                            }
                            secret_spans = Some(map.next_value_seed(BoundedSecretSpansSeed)?);
                        }
                        Field::MaskedInnerPlaintext => {
                            if masked_inner_plaintext.is_some() {
                                return Err(de::Error::duplicate_field("masked_inner_plaintext"));
                            }
                            masked_inner_plaintext =
                                Some(map.next_value_seed(BoundedPlaintextSeed)?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }

                let layout = Record0Layout {
                    header_len: header_len.ok_or_else(|| de::Error::missing_field("header_len"))?,
                    secret_spans: secret_spans
                        .ok_or_else(|| de::Error::missing_field("secret_spans"))?,
                    masked_inner_plaintext: masked_inner_plaintext
                        .ok_or_else(|| de::Error::missing_field("masked_inner_plaintext"))?,
                };
                layout.validate().map_err(de::Error::custom)?;
                Ok(layout)
            }
        }

        const FIELDS: &[&str] = &["header_len", "secret_spans", "masked_inner_plaintext"];
        deserializer.deserialize_struct("Record0Layout", FIELDS, Record0LayoutVisitor)
    }
}

impl Record0Layout {
    fn validate_header_len(header_len: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            (1..=MAX_TLS_PLAINTEXT).contains(&header_len),
            "Record0Layout: header_len ({header_len}) must be in 1..={MAX_TLS_PLAINTEXT}"
        );
        Ok(())
    }

    /// Total inner plaintext length (`header_len + 1` for TLS 1.3 inner content-type byte `0x17`).
    pub fn inner_len(&self) -> usize {
        self.masked_inner_plaintext.len()
    }

    /// Number of 16-byte AES-128-GCM blocks in Record 0 (`ceil(inner_len / 16)`).
    pub fn num_blocks(&self) -> usize {
        self.inner_len().div_ceil(16)
    }

    /// Returns `true` if byte offset `pos` falls inside any secret span.
    pub fn is_secret_byte(&self, pos: usize) -> bool {
        self.secret_spans
            .iter()
            .any(|s| pos >= s.start && pos < s.end)
    }

    /// Builds an `O(header_len)` byte-membership bitmap over `[0, header_len)` where
    /// `bitmap[pos]` is `true` iff `pos` falls inside any span in `self.secret_spans`.
    ///
    /// Bounds-clamped to `MAX_TLS_PLAINTEXT` (16 KiB) so it never panics or over-allocates
    /// even if invoked on an unvalidated layout.
    pub fn secret_byte_bitmap(&self) -> Vec<bool> {
        let len = self.header_len.min(MAX_TLS_PLAINTEXT);
        let mut bitmap = vec![false; len];
        for span in &self.secret_spans {
            if span.start < span.end && span.start < len {
                let end = span.end.min(len);
                bitmap[span.start..end].fill(true);
            }
        }
        bitmap
    }

    /// Sorted list of 16-byte block indices (`0..num_blocks()`) that contain at least one secret byte.
    pub fn secret_block_indices(&self) -> Vec<usize> {
        let inner_len = self.inner_len();
        let num_blocks = self.num_blocks();
        if num_blocks == 0 || self.secret_spans.is_empty() {
            return Vec::new();
        }
        let mut has_secret = vec![false; num_blocks];
        for span in &self.secret_spans {
            let start = span.start.min(inner_len);
            let end = span.end.min(inner_len);
            if start < end {
                let first_blk = start / 16;
                let last_blk = (end - 1) / 16;
                for slot in &mut has_secret[first_blk..=last_blk] {
                    *slot = true;
                }
            }
        }
        has_secret
            .into_iter()
            .enumerate()
            .filter_map(|(blk, hit)| hit.then_some(blk))
            .collect()
    }

    /// Returns the total number of secret bytes across all secret spans (saturating, never panics).
    pub fn total_secret_bytes(&self) -> usize {
        self.secret_spans.iter().fold(0usize, |acc, s| {
            acc.saturating_add(s.end.saturating_sub(s.start))
        })
    }

    /// Validates internal invariants (bounds, non-overlapping sorted spans, trailing `0x17`, zeroed secret slots).
    pub fn validate(&self) -> anyhow::Result<()> {
        Self::validate_header_len(self.header_len)?;
        let expected_inner_len = self
            .header_len
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Record0Layout: header_len overflow"))?;
        if self.masked_inner_plaintext.len() != expected_inner_len {
            anyhow::bail!(
                "Record0Layout: masked_inner_plaintext len {} != header_len + 1 ({expected_inner_len})",
                self.masked_inner_plaintext.len()
            );
        }
        if *self.masked_inner_plaintext.last().unwrap_or(&0) != 0x17 {
            anyhow::bail!("Record0Layout: trailing inner content type byte must be 0x17");
        }
        if self.secret_spans.len() > MAX_RECORD0_SECRET_SPANS {
            anyhow::bail!(
                "Record0Layout: secret_spans count ({}) exceeds limit ({MAX_RECORD0_SECRET_SPANS})",
                self.secret_spans.len()
            );
        }
        let mut prev_end = 0usize;
        let mut total_name_bytes = 0usize;
        for span in &self.secret_spans {
            total_name_bytes = total_name_bytes
                .checked_add(span.header_name.len())
                .ok_or_else(|| anyhow::anyhow!("Record0Layout: aggregate header_name len overflow"))?;
            if total_name_bytes > MAX_RECORD0_HEADER_NAME_BYTES {
                anyhow::bail!(
                    "Record0Layout: aggregate secret_spans header_name bytes ({total_name_bytes}) exceeds limit ({MAX_RECORD0_HEADER_NAME_BYTES})"
                );
            }
            if span.start >= span.end || span.end > self.header_len {
                anyhow::bail!("Record0Layout: invalid secret span {:?}", span);
            }
            if span.start < prev_end {
                anyhow::bail!("Record0Layout: secret spans must be sorted and non-overlapping");
            }
            for pos in span.start..span.end {
                if self.masked_inner_plaintext[pos] != 0 {
                    anyhow::bail!(
                        "Record0Layout: secret byte at offset {pos} must be zeroed in masked_inner_plaintext"
                    );
                }
            }
            prev_end = span.end;
        }
        Ok(())
    }

    /// Reconstructs the true `k` 16-byte plaintext blocks for `secret_block_indices()` by splicing
    /// `secret_bytes` (concatenated in span order) into the masked template.
    /// Trailing partial-block bytes past `inner_len` are padded with `0x00` for GHASH / XOR alignment.
    pub fn build_secret_plaintext_blocks(&self, secret_bytes: &[u8]) -> anyhow::Result<Vec<[u8; 16]>> {
        self.validate()?;
        let expected_secret = self.total_secret_bytes();
        if secret_bytes.len() != expected_secret {
            anyhow::bail!(
                "secret_bytes len {} != expected {}",
                secret_bytes.len(),
                expected_secret
            );
        }
        let mut full = Zeroizing::new(self.masked_inner_plaintext.clone());
        let mut off = 0usize;
        for span in &self.secret_spans {
            let n = span.end - span.start;
            full[span.start..span.end].copy_from_slice(&secret_bytes[off..off + n]);
            off += n;
        }
        let secret_blocks = self.secret_block_indices();
        // [R9-Crypto-L2] Preallocate the exact number of secret blocks so pushing never
        // reallocates and drops earlier plaintext blocks unzeroized.
        let mut out = Vec::with_capacity(secret_blocks.len());
        for blk in secret_blocks {
            let start = blk * 16;
            let end = (start + 16).min(full.len());
            out.push([0u8; 16]);
            let dst = out.last_mut().expect("block pushed");
            dst[..end - start].copy_from_slice(&full[start..end]);
        }
        full.zeroize();
        Ok(out)
    }

    /// For a given 16-byte block index `blk`, returns the exact number of valid (in-record)
    /// inner-plaintext bytes in that block (`0..=16`, or `0` if `blk` is out of range).
    pub fn secret_block_byte_len(&self, blk: usize) -> usize {
        let Some(start) = blk.checked_mul(16) else {
            return 0;
        };
        let end = start.saturating_add(16).min(self.inner_len());
        end.saturating_sub(start)
    }
}

/// Exact delta encoding of an HTTP request body relative to the previous turn on the same session.
#[derive(Clone, Serialize, Deserialize, Zeroize)]
pub enum BodyPayload {
    /// Raw uncompressed body bytes.
    Raw(#[serde(with = "wire_bytes")] Vec<u8>),
    /// Zstd-compressed full body (used on Turn 1 when beneficial).
    ZstdFull(#[serde(with = "wire_bytes")] Vec<u8>),
    /// Delta against previous turn's exact body bytes:
    /// `new_body = prev_body[..prefix_len] || middle || prev_body[prev_len - suffix_len..]`,
    /// where `middle` is zstd-compressed if `middle_zstd` is true.
    PrefixSuffixDelta {
        prev_body_sha256: [u8; 32],
        prefix_len: usize,
        suffix_len: usize,
        middle_zstd: bool,
        #[serde(with = "wire_bytes")]
        middle: Vec<u8>,
    },
}

impl fmt::Debug for BodyPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Raw(bytes) => f
                .debug_tuple("Raw")
                .field(&format_args!("<REDACTED {} B>", bytes.len()))
                .finish(),
            Self::ZstdFull(bytes) => f
                .debug_tuple("ZstdFull")
                .field(&format_args!("<REDACTED {} B>", bytes.len()))
                .finish(),
            Self::PrefixSuffixDelta {
                prev_body_sha256,
                prefix_len,
                suffix_len,
                middle_zstd,
                middle,
            } => f
                .debug_struct("PrefixSuffixDelta")
                .field("prev_body_sha256", &hex::encode(prev_body_sha256))
                .field("prefix_len", prefix_len)
                .field("suffix_len", suffix_len)
                .field("middle_zstd", middle_zstd)
                .field("middle_len", &middle.len())
                .finish(),
        }
    }
}

/// Phase-by-phase wire & timing metrics recorded for every attested turn.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WireMetrics {
    pub ferret_cold_up_bytes: usize,
    pub ferret_cold_down_bytes: usize,
    pub handshake_up_bytes: usize,
    pub handshake_down_bytes: usize,
    pub qs1_up_bytes: usize,
    pub qs1_down_bytes: usize,
    pub qs2_up_bytes: usize,
    pub qs2_down_bytes: usize,
    pub ole_ghash_up_bytes: usize,
    pub ole_ghash_down_bytes: usize,
    pub body_up_bytes: usize,
    pub body_down_bytes: usize,
    pub response_up_bytes: usize,
    pub response_down_bytes: usize,
    pub total_up_bytes: usize,
    pub total_down_bytes: usize,
    pub reused_tls_connection: bool,
    pub reused_ferret_pool: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_bytes_keep_wire_lengths_layout_and_json() -> anyhow::Result<()> {
        use crate::tls13::RawRecord;
        for n in [0, 127, 16_384, 65_536] {
            let bytes: Vec<u8> = (0..n).map(|i| i as u8).collect();
            let record = RawRecord {
                typ: 23,
                version: [3, 3],
                payload: bytes.clone(),
            };
            let old = bincode::serialize(&(record.typ, record.version, &bytes))?;
            assert_eq!(bincode::serialize(&record)?, old);
            assert_eq!(bincode::deserialize::<RawRecord>(&old)?.payload, bytes);

            let delta = BodyPayload::PrefixSuffixDelta {
                prev_body_sha256: [7; 32],
                prefix_len: 4,
                suffix_len: 8,
                middle_zstd: false,
                middle: bytes.clone(),
            };
            let cases = [
                (
                    BodyPayload::Raw(bytes.clone()),
                    bincode::serialize(&(0u32, &bytes))?,
                ),
                (
                    BodyPayload::ZstdFull(bytes.clone()),
                    bincode::serialize(&(1u32, &bytes))?,
                ),
                (
                    delta,
                    bincode::serialize(&(2u32, [7u8; 32], 4usize, 8usize, false, &bytes))?,
                ),
            ];
            for (payload, old) in cases {
                assert_eq!(bincode::serialized_size(&payload)?, old.len() as u64);
                assert_eq!(bincode::serialize(&payload)?, old);
                assert_eq!(
                    bincode::serialize(&bincode::deserialize::<BodyPayload>(&old)?)?,
                    old
                );
                assert!(bincode::deserialize::<BodyPayload>(&old[..old.len() - 1]).is_err());
            }
        }
        let malformed = bincode::serialize(&(0u32, u64::MAX))?;
        assert!(bincode::deserialize::<BodyPayload>(&malformed).is_err());
        let json = r#"{"Raw":[0,129,255]}"#;
        assert_eq!(
            serde_json::to_string(&serde_json::from_str::<BodyPayload>(json)?)?,
            json
        );
        assert!(serde_json::from_str::<BodyPayload>(r#"{"Raw":"abc"}"#).is_err());
        Ok(())
    }

    #[test]
    fn test_record0_layout_bounds_and_no_panic_on_unvalidated() {
        // header_len == usize::MAX must fail validate() cleanly without overflow panic.
        let overflow_layout = Record0Layout {
            header_len: usize::MAX,
            secret_spans: vec![
                SecretSpan {
                    header_name: "authorization".into(),
                    start: 10,
                    end: 5, // inverted span
                },
                SecretSpan {
                    header_name: "cookie".into(),
                    start: 0,
                    end: usize::MAX,
                },
                SecretSpan {
                    header_name: "x-api-key".into(),
                    start: 0,
                    end: usize::MAX,
                },
            ],
            masked_inner_plaintext: vec![0x17],
        };
        assert!(overflow_layout.validate().is_err());
        assert_eq!(overflow_layout.total_secret_bytes(), usize::MAX);
        assert!(overflow_layout.build_secret_plaintext_blocks(&[]).is_err());
        assert_eq!(overflow_layout.secret_block_byte_len(usize::MAX), 0);
        assert_eq!(overflow_layout.secret_block_byte_len(1), 0);
        assert_eq!(overflow_layout.secret_block_byte_len(0), 1);

        // header_len == 0 must be rejected.
        let zero_layout = Record0Layout {
            header_len: 0,
            secret_spans: Vec::new(),
            masked_inner_plaintext: vec![0x17],
        };
        assert!(zero_layout.validate().is_err());

        // header_len == 16385 (> MAX_TLS_PLAINTEXT) must be rejected.
        let mut oversized = vec![b'A'; MAX_TLS_PLAINTEXT + 1];
        oversized.push(0x17);
        let oversized_layout = Record0Layout {
            header_len: MAX_TLS_PLAINTEXT + 1,
            secret_spans: Vec::new(),
            masked_inner_plaintext: oversized,
        };
        assert!(oversized_layout.validate().is_err());

        // header_len == 16384 (exact MAX_TLS_PLAINTEXT) passes structural validation.
        let mut max_ok = vec![b'A'; MAX_TLS_PLAINTEXT];
        max_ok.push(0x17);
        let max_ok_layout = Record0Layout {
            header_len: MAX_TLS_PLAINTEXT,
            secret_spans: Vec::new(),
            masked_inner_plaintext: max_ok,
        };
        assert!(max_ok_layout.validate().is_ok());
        assert_eq!(max_ok_layout.secret_block_byte_len(1024), 1);
        assert_eq!(max_ok_layout.secret_block_byte_len(1025), 0);

        // build_secret_plaintext_blocks must call validate() (reject non-zeroed masked slot).
        let unzeroed = Record0Layout {
            header_len: 4,
            secret_spans: vec![SecretSpan {
                header_name: "x-api-key".into(),
                start: 1,
                end: 3,
            }],
            masked_inner_plaintext: vec![b'A', b'X', b'Y', b'B', 0x17],
        };
        assert!(unzeroed.build_secret_plaintext_blocks(b"ab").is_err());
    }

    #[test]
    fn test_a5_m11_secret_byte_bitmap_and_linear_block_indices() {
        // Construct a maximally dense layout with hundreds of small secret spans across 16 KiB.
        let mut spans = Vec::new();
        let mut masked = vec![b'x'; MAX_TLS_PLAINTEXT];
        let mut pos = 16usize;
        while pos + 4 <= MAX_TLS_PLAINTEXT - 16 {
            for b in &mut masked[pos..pos + 3] {
                *b = 0;
            }
            spans.push(SecretSpan {
                header_name: "x-api-key".into(),
                start: pos,
                end: pos + 3,
            });
            pos += 20;
        }
        masked.push(0x17);

        let layout = Record0Layout {
            header_len: MAX_TLS_PLAINTEXT,
            secret_spans: spans,
            masked_inner_plaintext: masked,
        };
        assert!(layout.validate().is_ok());

        let bitmap = layout.secret_byte_bitmap();
        assert_eq!(bitmap.len(), MAX_TLS_PLAINTEXT);
        for i in 0..MAX_TLS_PLAINTEXT {
            assert_eq!(bitmap[i], layout.is_secret_byte(i), "bitmap mismatch at {i}");
        }

        // Verify linear secret_block_indices matches reference block computation.
        let expected_blocks: Vec<usize> = (0..layout.num_blocks())
            .filter(|&blk| {
                let s = blk * 16;
                let e = (s + 16).min(layout.inner_len());
                (s..e).any(|p| p < bitmap.len() && bitmap[p])
            })
            .collect();
        assert_eq!(layout.secret_block_indices(), expected_blocks);

        // Unvalidated overflow layout must never panic in secret_byte_bitmap or secret_block_indices.
        let bogus = Record0Layout {
            header_len: usize::MAX,
            secret_spans: vec![
                SecretSpan {
                    header_name: "authorization".into(),
                    start: 20,
                    end: 5,
                },
                SecretSpan {
                    header_name: "cookie".into(),
                    start: 0,
                    end: usize::MAX,
                },
            ],
            masked_inner_plaintext: vec![0x17],
        };
        let bogus_bitmap = bogus.secret_byte_bitmap();
        assert_eq!(bogus_bitmap.len(), MAX_TLS_PLAINTEXT);
        assert!(bogus_bitmap.iter().all(|&b| b));
        assert_eq!(bogus.secret_block_indices(), vec![0]);
    }

    #[test]
    fn test_r6_m13_l7_record0_bounded_deserialize_and_body_payload_redacted_debug() {
        // 1. Valid Record0Layout round-trips cleanly through both bincode and JSON.
        let valid = Record0Layout {
            header_len: 8,
            secret_spans: vec![SecretSpan {
                header_name: "authorization".into(),
                start: 2,
                end: 5,
            }],
            masked_inner_plaintext: vec![b'a', b':', 0, 0, 0, b'z', b'\r', b'\n', 0x17],
        };
        let bin = bincode::serialize(&valid).expect("bincode serialize valid layout");
        let rt_bin: Record0Layout =
            bincode::deserialize(&bin).expect("bincode deserialize valid layout");
        assert_eq!(rt_bin, valid);

        let json = serde_json::to_string(&valid).expect("json serialize valid layout");
        let rt_json: Record0Layout =
            serde_json::from_str(&json).expect("json deserialize valid layout");
        assert_eq!(rt_json, valid);

        // 2. Forged bincode declaring 100 MiB masked_inner_plaintext is rejected BEFORE allocation
        //    (notice the wire buffer itself is tiny — just headers + fake length prefix!).
        let mut fake_huge_pt = Vec::new();
        fake_huge_pt.extend_from_slice(&(16u64).to_le_bytes()); // header_len = 16
        fake_huge_pt.extend_from_slice(&(0u64).to_le_bytes()); // secret_spans.len() = 0
        fake_huge_pt.extend_from_slice(&(100_000_000u64).to_le_bytes()); // huge claimed len!
        let err = bincode::deserialize::<Record0Layout>(&fake_huge_pt)
            .expect_err("oversized masked_inner_plaintext length must fail immediately");
        assert!(err.to_string().contains("exceeds limit"), "got: {err}");

        // 3. Forged bincode declaring > MAX_RECORD0_SECRET_SPANS is rejected BEFORE allocation.
        let mut fake_huge_spans = Vec::new();
        fake_huge_spans.extend_from_slice(&(16u64).to_le_bytes());
        fake_huge_spans.extend_from_slice(&((MAX_RECORD0_SECRET_SPANS as u64) + 1).to_le_bytes());
        let err_spans = bincode::deserialize::<Record0Layout>(&fake_huge_spans)
            .expect_err("oversized secret_spans count must fail immediately");
        assert!(err_spans.to_string().contains("exceeds limit"), "got: {err_spans}");

        // 4. Aggregate header_name bytes exceeding MAX_RECORD0_HEADER_NAME_BYTES is rejected
        //    during deserialization (in both bincode and JSON).
        let big_name = "x".repeat(MAX_RECORD0_HEADER_NAME_BYTES / 2 + 16);
        let bad_names_layout = Record0Layout {
            header_len: 8,
            secret_spans: vec![
                SecretSpan {
                    header_name: big_name.clone(),
                    start: 0,
                    end: 2,
                },
                SecretSpan {
                    header_name: big_name,
                    start: 3,
                    end: 5,
                },
            ],
            masked_inner_plaintext: vec![0, 0, b'a', 0, 0, b'b', b'\r', b'\n', 0x17],
        };
        let bad_names_bin = bincode::serialize(&bad_names_layout).unwrap();
        assert!(bincode::deserialize::<Record0Layout>(&bad_names_bin).is_err());
        let bad_names_json = serde_json::to_string(&bad_names_layout).unwrap();
        assert!(serde_json::from_str::<Record0Layout>(&bad_names_json).is_err());

        // 5. Structurally invalid Record0Layout (unzeroed secret slot / missing 0x17) fails validate()
        //    inside Deserialize.
        let unzeroed = Record0Layout {
            header_len: 4,
            secret_spans: vec![SecretSpan {
                header_name: "x-api-key".into(),
                start: 1,
                end: 3,
            }],
            masked_inner_plaintext: vec![b'A', b'X', b'Y', b'B', 0x17],
        };
        let unzeroed_bin = bincode::serialize(&unzeroed).unwrap();
        assert!(bincode::deserialize::<Record0Layout>(&unzeroed_bin).is_err());
        let unzeroed_json = serde_json::to_string(&unzeroed).unwrap();
        assert!(serde_json::from_str::<Record0Layout>(&unzeroed_json).is_err());

        // 6. [R6-H-L7] BodyPayload Debug MUST NOT leak private prompt bytes!
        let raw_p = BodyPayload::Raw(b"SUPER_PRIVATE_PROMPT_12345".to_vec());
        let dbg_raw = format!("{raw_p:?}");
        assert!(!dbg_raw.contains("SUPER_PRIVATE_PROMPT_12345"));
        assert!(!dbg_raw.contains("83, 85, 80")); // ASCII byte dump of "SUP"
        assert!(dbg_raw.contains("Raw(<REDACTED 26 B>)"));

        let zstd_p = BodyPayload::ZstdFull(b"COMPRESSED_SECRET_BYTES".to_vec());
        let dbg_zstd = format!("{zstd_p:?}");
        assert!(!dbg_zstd.contains("COMPRESSED_SECRET_BYTES"));
        assert!(dbg_zstd.contains("ZstdFull(<REDACTED 23 B>)"));

        let delta_p = BodyPayload::PrefixSuffixDelta {
            prev_body_sha256: [0xab; 32],
            prefix_len: 100,
            suffix_len: 50,
            middle_zstd: false,
            middle: b"DELTA_SECRET_PAYLOAD".to_vec(),
        };
        let dbg_delta = format!("{delta_p:?}");
        assert!(!dbg_delta.contains("DELTA_SECRET_PAYLOAD"));
        assert!(!dbg_delta.contains("68, 69, 76"));
        assert!(dbg_delta.contains("middle_len: 20"));
    }

    #[test]
    fn test_r9_crypto_l2_build_secret_plaintext_blocks_exact_prealloc() {
        // Construct a valid Record0Layout spanning 13 distinct 16-byte secret blocks (including
        // a trailing partial block ending with TLS 1.3 inner content type 0x17). With `Vec::new()`,
        // pushing 13 blocks reallocates 0 -> 4 -> 8 -> 16 (capacity 16); exact preallocation via
        // `Vec::with_capacity(secret_blocks.len())` avoids every intermediate reallocation!
        let header_len = 13 * 16 + 3; // inner_len = 13*16 + 4 -> 14 blocks (last block has 4 bytes)
        let mut masked = vec![b'P'; header_len];
        masked.push(0x17);

        let mut spans = Vec::new();
        let mut secrets = Vec::new();
        // Place one 4-byte secret span in blocks 0..12 and one spanning into trailing block 13
        // (13 secret blocks total: 0..=11 plus block 13, skipping block 12 to test sparse indices).
        for blk in 0..12 {
            let start = blk * 16 + 2;
            let end = start + 4;
            masked[start..end].fill(0);
            spans.push(SecretSpan {
                header_name: format!("x-secret-{blk}"),
                start,
                end,
            });
            secrets.extend_from_slice(&[b'A' + (blk as u8); 4]);
        }
        let tail_start = 13 * 16;
        let tail_end = header_len; // 3 secret bytes followed by 0x17 at byte index 3
        masked[tail_start..tail_end].fill(0);
        spans.push(SecretSpan {
            header_name: "x-secret-tail".into(),
            start: tail_start,
            end: tail_end,
        });
        secrets.extend_from_slice(b"XYZ");

        let layout = Record0Layout {
            header_len,
            secret_spans: spans,
            masked_inner_plaintext: masked,
        };
        assert_eq!(layout.secret_block_indices().len(), 13);

        let blocks = layout
            .build_secret_plaintext_blocks(&secrets)
            .expect("valid layout and secrets");
        assert_eq!(blocks.len(), 13);
        assert_eq!(
            blocks.capacity(),
            13,
            "R9-Crypto-L2: build_secret_plaintext_blocks must preallocate exact capacity without reallocating"
        );
        for (blk, block) in blocks.iter().take(12).enumerate() {
            let mut expected = [b'P'; 16];
            expected[2..6].fill(b'A' + (blk as u8));
            assert_eq!(block, &expected);
        }
        let mut expected_tail = [0u8; 16];
        expected_tail[0..3].copy_from_slice(b"XYZ");
        expected_tail[3] = 0x17;
        assert_eq!(blocks[12], expected_tail);
    }
}
