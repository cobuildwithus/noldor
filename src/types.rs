//! Shared wire/crypto layout types across `tls13`, `vole_ghash`, `zk_engine`, `http`, and `protocol`.

use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

/// Maximum TLS 1.3 single-record plaintext length (RFC 8446 §5.1, `2^14` bytes).
const MAX_TLS_PLAINTEXT: usize = 16384;

/// A contiguous secret byte span `[start, end)` inside the plaintext of Record 0
/// (e.g., the value bytes of `Authorization`, `x-api-key`, `chatgpt-account-id`, `Cookie`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

impl Record0Layout {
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

    /// Sorted list of 16-byte block indices (`0..num_blocks()`) that contain at least one secret byte.
    pub fn secret_block_indices(&self) -> Vec<usize> {
        let inner_len = self.inner_len();
        let mut blocks = Vec::new();
        for blk in 0..self.num_blocks() {
            let b_start = blk.saturating_mul(16);
            let b_end = b_start.saturating_add(16).min(inner_len);
            if (b_start..b_end).any(|p| self.is_secret_byte(p)) {
                blocks.push(blk);
            }
        }
        blocks
    }

    /// Returns the total number of secret bytes across all secret spans (saturating, never panics).
    pub fn total_secret_bytes(&self) -> usize {
        self.secret_spans.iter().fold(0usize, |acc, s| {
            acc.saturating_add(s.end.saturating_sub(s.start))
        })
    }

    /// Validates internal invariants (bounds, non-overlapping sorted spans, trailing `0x17`, zeroed secret slots).
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.header_len == 0 || self.header_len > MAX_TLS_PLAINTEXT {
            anyhow::bail!(
                "Record0Layout: header_len ({}) must be in 1..={MAX_TLS_PLAINTEXT}",
                self.header_len
            );
        }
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
        let mut prev_end = 0usize;
        for span in &self.secret_spans {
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
        let mut full = self.masked_inner_plaintext.clone();
        let mut off = 0usize;
        for span in &self.secret_spans {
            let n = span.end - span.start;
            full[span.start..span.end].copy_from_slice(&secret_bytes[off..off + n]);
            off += n;
        }
        let mut out = Vec::new();
        for blk in self.secret_block_indices() {
            let mut b = [0u8; 16];
            let start = blk * 16;
            let end = (start + 16).min(full.len());
            b[..end - start].copy_from_slice(&full[start..end]);
            out.push(b);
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
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BodyPayload {
    /// Raw uncompressed body bytes.
    Raw(Vec<u8>),
    /// Zstd-compressed full body (used on Turn 1 when beneficial).
    ZstdFull(Vec<u8>),
    /// Delta against previous turn's exact body bytes:
    /// `new_body = prev_body[..prefix_len] || middle || prev_body[prev_len - suffix_len..]`,
    /// where `middle` is zstd-compressed if `middle_zstd` is true.
    PrefixSuffixDelta {
        prev_body_sha256: [u8; 32],
        prefix_len: usize,
        suffix_len: usize,
        middle_zstd: bool,
        middle: Vec<u8>,
    },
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
}
