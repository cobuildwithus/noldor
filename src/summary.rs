//! Zero-Retention Summary Receipts (`noldor-cnsa2-summary-v1`), SHA-384 Merkle Trees &
//! Inclusion Proofs, Client-Held `AES-256-GCM` Encrypted Audit Archives (`audit.enc` / `audit.key`),
//! and Selective Turn Reveal (`noldor-reveal-v1`).
//!
//! Enables verifiable, zero-retention session attestation where the Verifier signs only a compact
//! [`NoldorSummaryReceipt`] containing cryptographic commitments (including a domain-separated
//! SHA-384 Merkle root over all attested turns), while the Prover retains an optional locally
//! encrypted [`LocalAuditArchive`] (`AES-256-GCM` + bounded `zstd`, `0o600` key/ciphertext files)
//! and can later selectively disclose individual turns with Merkle inclusion proofs via
//! [`reveal_turns_from_archive`] and [`verify_revealed_turns`].

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};

use aes_gcm::aead::{Aead as _, KeyInit as _, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use anyhow::{Context as _, Result, anyhow, bail};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha384};
use subtle::ConstantTimeEq as _;
use zeroize::Zeroizing;

use crate::http::zstd_decode_bounded;
use crate::pq::{PqDualKeypair, PqDualSignature, PqDualVerifyingKey};
use crate::protocol::{base64_decode, base64_encode};
use crate::tls13::sha384_bytes;

// ============================================================================
// 1. Protocol Constants & Domain Separators
// ============================================================================

/// Protocol identifier embedded in [`NoldorSummaryReceipt::protocol`].
pub const SUMMARY_RECEIPT_PROTOCOL: &str = "noldor-cnsa2-summary-v1";

/// Signing domain separator prepended to canonical JSON before Dual-PQ signing.
///
/// Strictly distinct from single-turn `NoldorReceipt`'s signing input (raw JSON starting with
/// `b'{'`) so single-turn and summary receipts can NEVER cross-verify.
pub const SUMMARY_RECEIPT_SIG_DOMAIN: &[u8] = b"noldor-cnsa2-summary-v1\0";

/// Protocol identifier embedded in [`RevealedTurnsBundle::protocol`].
pub const REVEAL_BUNDLE_PROTOCOL: &str = "noldor-reveal-v1";

/// Current schema version for [`LocalAuditArchive`].
pub const LOCAL_AUDIT_ARCHIVE_VERSION: u32 = 1;

/// RFC 6962-style leaf domain separator (`0x00` prefix) for SHA-384 turn leaves.
const MERKLE_LEAF_DOMAIN: &[u8] = b"\x00noldor/turn-leaf/v1\0";

/// RFC 6962-style internal node domain separator (`0x01` prefix) for SHA-384 Merkle nodes.
const MERKLE_NODE_DOMAIN: &[u8] = b"\x01noldor/turn-node/v1\0";

/// Domain separator for an empty Merkle tree root (`leaves.is_empty()`).
const EMPTY_MERKLE_DOMAIN: &[u8] = b"noldor/empty-merkle/v1";

/// Additional Authenticated Data bound into `AES-256-GCM` for encrypted local audit archives.
const AUDIT_ENC_AAD: &[u8] = b"noldor-audit-enc-v1";

/// 8-byte file magic prefix for `audit.enc` (`AUDIT_ENC_MAGIC || nonce_12B || ct_and_tag`).
const AUDIT_ENC_MAGIC: &[u8; 8] = b"NLDRAUD1";

/// AES-256-GCM nonce length in bytes (96 bits).
const AES_GCM_NONCE_LEN: usize = 12;

/// AES-256-GCM authentication tag length in bytes (128 bits).
const AES_GCM_TAG_LEN: usize = 16;

/// Maximum bounded zstd decompressed size for an encrypted [`LocalAuditArchive`] (128 MiB).
const MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES: usize = 128 << 20;

/// Maximum permitted ciphertext byte length for an encrypted `audit.enc` file (129 MiB).
pub const MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES: usize =
    MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES + (1 << 20);

/// Maximum bounded zstd decompressed size for a single turn's request or response body (64 MiB).
const MAX_TURN_BODY_DECOMPRESSED_BYTES: usize = 64 << 20;

/// Maximum cumulative decompressed request + response body bytes across all turns in a single
/// [`RevealedTurnsBundle`] (128 MiB).
const MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES: usize = 128 << 20;

/// Maximum allowed file size when reading an `audit.key` hex file (1 KiB).
const MAX_AUDIT_KEY_FILE_BYTES: usize = 1024;

// ============================================================================
// 2. Honest 3-Tier Assurance Classification
// ============================================================================

/// Honest 3-tier classification of what a [`NoldorSummaryReceipt`] cryptographically guarantees.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    clap::ValueEnum,
)]
#[serde(rename_all = "kebab-case")]
pub enum AssuranceTier {
    /// Private local repo / multi-turn tool use (proves API/model/effort/nullifier/continuity; local tools Prover-controlled).
    ApiProvenance,
    /// Pinned public repo commit / OCI digest with verifiable replay against encrypted audit archive.
    PinnedSandbox,
    /// 1 turn, zero tools, Turn-1 single user prompt, strict anti-forcing (genuinely end-to-end uncheatable XYZ -> ABC).
    PureInference,
}

impl AssuranceTier {
    /// Returns the canonical kebab-case identifier for this assurance tier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ApiProvenance => "api-provenance",
            Self::PinnedSandbox => "pinned-sandbox",
            Self::PureInference => "pure-inference",
        }
    }
}

impl fmt::Display for AssuranceTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validates that `s` is a well-formed pinned repository commit hash or OCI image digest:
/// - 40 ASCII hex characters (Git SHA-1), OR
/// - 64 ASCII hex characters (Git SHA-256), OR
/// - `"sha256:"` followed by exactly 64 ASCII hex characters (OCI SHA-256 image digest), OR
/// - `"sha384:"` followed by exactly 96 ASCII hex characters (OCI SHA-384 image digest).
///
/// Leading or trailing whitespace is strictly rejected.
pub fn is_valid_repo_commit_or_digest(s: &str) -> bool {
    let t = s.trim();
    if t != s {
        return false;
    }
    let is_ascii_hex = |h: &str, expected_len: usize| -> bool {
        h.len() == expected_len && h.bytes().all(|b| b.is_ascii_hexdigit())
    };
    if let Some(rest) = t.strip_prefix("sha256:") {
        is_ascii_hex(rest, 64)
    } else if let Some(rest) = t.strip_prefix("sha384:") {
        is_ascii_hex(rest, 96)
    } else {
        is_ascii_hex(t, 40) || is_ascii_hex(t, 64)
    }
}

/// Classifies an attested session into its honest [`AssuranceTier`]:
/// - `PureInference` iff `turns_count == 1 && !any_tools_seen && strict_anti_forcing_ok &&
///   pure_single_user_turn && all_turns_completed_2xx && chain_verified && anti_body_tamper_ok &&
///   !had_session_abort_or_error && crate::policy::is_known_llm_host(host)`
/// - Else `PinnedSandbox` iff `turns_count > 0 && strict_anti_forcing_ok &&
///   all_turns_completed_2xx && !had_session_abort_or_error && chain_verified &&
///   anti_body_tamper_ok && crate::policy::is_known_llm_host(host) &&
///   repo_commit_sha.is_some_and(is_valid_repo_commit_or_digest)`
/// - Else `ApiProvenance`.
#[allow(clippy::too_many_arguments)]
pub fn classify_assurance_tier(
    turns_count: usize,
    any_tools_seen: bool,
    strict_anti_forcing_ok: bool,
    pure_single_user_turn: bool,
    all_turns_completed_2xx: bool,
    chain_verified: bool,
    anti_body_tamper_ok: bool,
    had_session_abort_or_error: bool,
    host: &str,
    repo_commit_sha: Option<&str>,
) -> AssuranceTier {
    if turns_count == 1
        && !any_tools_seen
        && strict_anti_forcing_ok
        && pure_single_user_turn
        && all_turns_completed_2xx
        && chain_verified
        && anti_body_tamper_ok
        && !had_session_abort_or_error
        && crate::policy::is_known_llm_host(host)
    {
        AssuranceTier::PureInference
    } else if turns_count > 0
        && strict_anti_forcing_ok
        && all_turns_completed_2xx
        && !had_session_abort_or_error
        && chain_verified
        && anti_body_tamper_ok
        && crate::policy::is_known_llm_host(host)
        && repo_commit_sha.is_some_and(is_valid_repo_commit_or_digest)
    {
        AssuranceTier::PinnedSandbox
    } else {
        AssuranceTier::ApiProvenance
    }
}

// ============================================================================
// 3. SHA-384 Merkle Tree & Inclusion Proofs (RFC 6962-Style Domain Separation)
// ============================================================================

/// Canonical per-turn metadata committed into each leaf of a session's SHA-384 Merkle tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnLeafRecord {
    pub turn_index: u64,
    pub request_line: String,
    /// 96-char lowercase hex SHA-384 digest of the raw attested request body bytes.
    pub request_body_sha384: String,
    /// 96-char lowercase hex SHA-384 digest of the raw attested response body bytes.
    pub response_body_sha384: String,
    pub canonical_model: String,
    pub reasoning_effort: String,
    /// 96-char lowercase hex SHA-384 digest of attested tool calls (`SHA-384("")` when none).
    pub tool_calls_digest_sha384: String,
}

/// A single sibling step along a SHA-384 Merkle inclusion proof path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    pub sibling_sha384_hex: String,
    pub sibling_is_left: bool,
}

/// Self-describing SHA-384 Merkle inclusion proof for leaf `leaf_index` out of `total_leaves`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub total_leaves: usize,
    pub steps: Vec<MerkleProofStep>,
}

#[inline]
fn update_len_prefixed(hasher: &mut Sha384, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

/// Computes the domain-separated, length-prefixed SHA-384 leaf digest for a [`TurnLeafRecord`].
///
/// Prefixing with `MERKLE_LEAF_DOMAIN` (`\x00noldor/turn-leaf/v1\0`) and length-framing every
/// variable-length field eliminates both field-boundary ambiguity and leaf/internal-node
/// second-preimage collisions.
pub fn compute_turn_leaf_sha384(rec: &TurnLeafRecord) -> [u8; 48] {
    let mut hasher = Sha384::new();
    hasher.update(MERKLE_LEAF_DOMAIN);
    hasher.update(rec.turn_index.to_be_bytes());
    update_len_prefixed(&mut hasher, rec.request_line.as_bytes());
    update_len_prefixed(&mut hasher, rec.request_body_sha384.as_bytes());
    update_len_prefixed(&mut hasher, rec.response_body_sha384.as_bytes());
    update_len_prefixed(&mut hasher, rec.canonical_model.as_bytes());
    update_len_prefixed(&mut hasher, rec.reasoning_effort.as_bytes());
    update_len_prefixed(&mut hasher, rec.tool_calls_digest_sha384.as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

#[inline]
fn hash_merkle_node(left: &[u8; 48], right: &[u8; 48]) -> [u8; 48] {
    let mut hasher = Sha384::new();
    hasher.update(MERKLE_NODE_DOMAIN);
    hasher.update(left);
    hasher.update(right);
    let digest = hasher.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

/// Computes the domain-separated SHA-384 Merkle root over `leaves`.
///
/// - Empty slice: returns `SHA-384(b"noldor/empty-merkle/v1")`.
/// - Single leaf: returns `leaves[0]`.
/// - Odd layer counts: promotes the lone rightmost node directly to the parent layer without
///   self-duplication (avoiding CVE-2012-2459 trailing-leaf duplication collisions).
pub fn compute_merkle_root_sha384(leaves: &[[u8; 48]]) -> [u8; 48] {
    if leaves.is_empty() {
        return sha384_bytes(EMPTY_MERKLE_DOMAIN);
    }
    if leaves.len() == 1 {
        return leaves[0];
    }

    let mut layer = leaves.to_vec();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0;
        while i < layer.len() {
            if i + 1 < layer.len() {
                next.push(hash_merkle_node(&layer[i], &layer[i + 1]));
            } else {
                // Promote lone rightmost node cleanly to the next level.
                next.push(layer[i]);
            }
            i += 2;
        }
        layer = next;
    }
    layer[0]
}

/// Builds a [`MerkleProof`] proving inclusion of `leaves[index]` in the Merkle tree whose root
/// is computed by [`compute_merkle_root_sha384`].
pub fn compute_merkle_proof(leaves: &[[u8; 48]], index: usize) -> Result<MerkleProof> {
    if leaves.is_empty() {
        bail!("cannot compute Merkle proof for empty leaf list");
    }
    if index >= leaves.len() {
        bail!(
            "Merkle proof leaf index {} out of bounds for {} leaves",
            index,
            leaves.len()
        );
    }

    let mut layer = leaves.to_vec();
    let mut cur_idx = index;
    let mut steps = Vec::new();

    while layer.len() > 1 {
        if cur_idx % 2 == 1 {
            steps.push(MerkleProofStep {
                sibling_sha384_hex: hex::encode(layer[cur_idx - 1]),
                sibling_is_left: true,
            });
        } else if cur_idx + 1 < layer.len() {
            steps.push(MerkleProofStep {
                sibling_sha384_hex: hex::encode(layer[cur_idx + 1]),
                sibling_is_left: false,
            });
        }
        // Else: lone odd rightmost node promoted; no sibling step emitted at this level.

        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0;
        while i < layer.len() {
            if i + 1 < layer.len() {
                next.push(hash_merkle_node(&layer[i], &layer[i + 1]));
            } else {
                next.push(layer[i]);
            }
            i += 2;
        }
        layer = next;
        cur_idx /= 2;
    }

    Ok(MerkleProof {
        leaf_index: index,
        total_leaves: leaves.len(),
        steps,
    })
}

/// Verifies a [`MerkleProof`] for `leaf` against `expected_root`.
///
/// Enforces exact tree geometry implied by `(proof.leaf_index, proof.total_leaves)` — including
/// expected step count, exact `sibling_is_left` orientation at every level, and canonical
/// 96-char lowercase hex encoding of every sibling digest.
pub fn verify_merkle_proof(leaf: &[u8; 48], proof: &MerkleProof, expected_root: &[u8; 48]) -> bool {
    if proof.total_leaves == 0 || proof.leaf_index >= proof.total_leaves {
        return false;
    }

    let mut current = *leaf;
    let mut cur_len = proof.total_leaves;
    let mut cur_idx = proof.leaf_index;
    let mut step_cursor = 0usize;

    while cur_len > 1 {
        if cur_idx % 2 == 1 {
            let Some(step) = proof.steps.get(step_cursor) else {
                return false;
            };
            if !step.sibling_is_left {
                return false;
            }
            let Ok(sibling) = decode_sha384_hex(&step.sibling_sha384_hex) else {
                return false;
            };
            current = hash_merkle_node(&sibling, &current);
            step_cursor += 1;
        } else if cur_idx + 1 < cur_len {
            let Some(step) = proof.steps.get(step_cursor) else {
                return false;
            };
            if step.sibling_is_left {
                return false;
            }
            let Ok(sibling) = decode_sha384_hex(&step.sibling_sha384_hex) else {
                return false;
            };
            current = hash_merkle_node(&current, &sibling);
            step_cursor += 1;
        }
        // Else: lone odd rightmost node promoted without consuming a proof step.
        cur_idx /= 2;
        cur_len = cur_len.div_ceil(2);
    }

    if step_cursor != proof.steps.len() {
        return false;
    }

    bool::from(current.ct_eq(expected_root))
}

// ============================================================================
// 4. NoldorSummaryReceipt & Dual-PQ SignedSummaryReceipt
// ============================================================================

/// Zero-retention CNSA 2.0 session summary receipt payload (`noldor-cnsa2-summary-v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoldorSummaryReceipt {
    pub protocol: String,
    pub noldor_version: String,
    pub assurance_tier: AssuranceTier,
    pub host: String,
    pub conn_id: u64,
    pub timestamp_start_utc: String,
    pub timestamp_end_utc: String,
    pub tls_version: String,
    pub cipher_suite: String,
    pub key_exchange_group: String,
    pub base_ot: String,
    pub signature_scheme: String,
    pub server_cert_leaf_sha384: String,
    pub turns_count: usize,
    pub models_used: Vec<String>,
    pub min_reasoning_effort: Option<String>,
    pub policy_verified: bool,
    pub strict_anti_forcing_ok: bool,
    pub pure_single_user_turn: bool,
    pub all_turns_completed_2xx: bool,
    pub had_session_abort_or_error: bool,
    pub chain_verified: bool,
    pub anti_body_tamper_ok: bool,
    pub commit_before_decrypt: bool,
    pub verifier_require_commit_before_decrypt: bool,
    pub zero_retention: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_nullifier_sha384: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nullifier_source: Option<String>,
    pub initial_prompt_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_prompt_text: Option<String>,
    pub final_output_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_output_text: Option<String>,
    pub transcript_merkle_root_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_commit_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tee_attestation: Option<crate::tee::TeeAttestationBundle>,
}

/// [`NoldorSummaryReceipt`] signed with BOTH `ML-DSA-87` (FIPS 204) AND `SLH-DSA-SHA2-256f`
/// (FIPS 205) over `SUMMARY_RECEIPT_SIG_DOMAIN || serde_json::to_vec(&payload)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedSummaryReceipt {
    pub payload: NoldorSummaryReceipt,
    pub verifier_pubkey: PqDualVerifyingKey,
    pub mldsa87_sig_hex: String,
    pub slhdsa_sha2_256f_sig_hex: String,
}

/// Verified cryptographic outputs returned by [`SignedSummaryReceipt::verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSummaryReceipt {
    pub verifier_fingerprint_sha384: String,
    pub merkle_root_sha384: [u8; 48],
}

impl VerifiedSummaryReceipt {
    /// Returns `merkle_root_sha384` formatted as 96 lowercase hex characters.
    pub fn merkle_root_sha384_hex(&self) -> String {
        hex::encode(self.merkle_root_sha384)
    }
}

impl SignedSummaryReceipt {
    /// Produces the domain-separated canonical signing input:
    /// `SUMMARY_RECEIPT_SIG_DOMAIN || serde_json::to_vec(payload)`.
    pub fn canonical_signing_bytes(payload: &NoldorSummaryReceipt) -> Result<Vec<u8>> {
        let json = serde_json::to_vec(payload)
            .context("serialize canonical NoldorSummaryReceipt JSON")?;
        let mut msg = Vec::with_capacity(SUMMARY_RECEIPT_SIG_DOMAIN.len() + json.len());
        msg.extend_from_slice(SUMMARY_RECEIPT_SIG_DOMAIN);
        msg.extend_from_slice(&json);
        Ok(msg)
    }

    /// Signs `payload` with BOTH `ML-DSA-87` AND `SLH-DSA-SHA2-256f` under
    /// [`SUMMARY_RECEIPT_SIG_DOMAIN`].
    pub fn sign(payload: NoldorSummaryReceipt, keypair: &PqDualKeypair) -> Result<Self> {
        let msg = Self::canonical_signing_bytes(&payload)?;
        let sig = keypair.sign(&msg)?;
        Ok(Self {
            payload,
            verifier_pubkey: keypair.verifying_key(),
            mldsa87_sig_hex: sig.mldsa87_sig_hex,
            slhdsa_sha2_256f_sig_hex: sig.slhdsa_sha2_256f_sig_hex,
        })
    }

    /// Verifies cryptographic signatures and structural digest bindings ONLY (without enforcing
    /// session-completeness or assurance-tier invariants):
    /// 1. `payload.protocol == SUMMARY_RECEIPT_PROTOCOL`.
    /// 2. Pinned `expected_vk` equality (if `Some`).
    /// 3. BOTH `ML-DSA-87` AND `SLH-DSA-SHA2-256f` signatures over
    ///    `SUMMARY_RECEIPT_SIG_DOMAIN || serde_json::to_vec(&payload)`.
    /// 4. Valid canonical 96-hex `transcript_merkle_root_sha384`, `initial_prompt_sha384` (and
    ///    exact match with `initial_prompt_text` if `Some`), `final_output_sha384` (and exact
    ///    match with `final_output_text` if `Some`), `server_cert_leaf_sha384`, optional
    ///    `account_nullifier_sha384` (if `Some`), and optional
    ///    `tee_attestation.validate_well_formed()` (if `Some`).
    pub fn verify_signature_and_digests_only(
        &self,
        expected_vk: Option<&PqDualVerifyingKey>,
    ) -> Result<VerifiedSummaryReceipt> {
        if self.payload.protocol != SUMMARY_RECEIPT_PROTOCOL {
            bail!(
                "unsupported summary receipt protocol {:?} (expected {:?})",
                self.payload.protocol,
                SUMMARY_RECEIPT_PROTOCOL
            );
        }

        if let Some(exp) = expected_vk
            && &self.verifier_pubkey != exp
        {
            bail!(
                "verifier dual-PQ public key mismatch: summary receipt fingerprint={} expected={}",
                self.verifier_pubkey.fingerprint_sha384_hex(),
                exp.fingerprint_sha384_hex()
            );
        }

        let msg = Self::canonical_signing_bytes(&self.payload)?;
        let sig = PqDualSignature {
            mldsa87_sig_hex: self.mldsa87_sig_hex.clone(),
            slhdsa_sha2_256f_sig_hex: self.slhdsa_sha2_256f_sig_hex.clone(),
        };
        self.verifier_pubkey
            .verify(&msg, &sig)
            .context("dual post-quantum summary receipt signature verification failed")?;

        let merkle_root_sha384 = decode_sha384_hex(&self.payload.transcript_merkle_root_sha384)
            .context("invalid transcript_merkle_root_sha384 in summary receipt")?;

        decode_sha384_hex(&self.payload.initial_prompt_sha384)
            .context("invalid initial_prompt_sha384 in summary receipt")?;
        if let Some(prompt_text) = &self.payload.initial_prompt_text {
            let actual = hex::encode(sha384_bytes(prompt_text.as_bytes()));
            if actual != self.payload.initial_prompt_sha384 {
                bail!(
                    "initial_prompt_text SHA-384 mismatch: computed {} != receipt {}",
                    actual,
                    self.payload.initial_prompt_sha384
                );
            }
        }

        decode_sha384_hex(&self.payload.final_output_sha384)
            .context("invalid final_output_sha384 in summary receipt")?;
        if let Some(output_text) = &self.payload.final_output_text {
            let actual = hex::encode(sha384_bytes(output_text.as_bytes()));
            if actual != self.payload.final_output_sha384 {
                bail!(
                    "final_output_text SHA-384 mismatch: computed {} != receipt {}",
                    actual,
                    self.payload.final_output_sha384
                );
            }
        }

        decode_sha384_hex(&self.payload.server_cert_leaf_sha384)
            .context("invalid server_cert_leaf_sha384 in summary receipt")?;

        if let Some(nullifier) = &self.payload.account_nullifier_sha384 {
            decode_sha384_hex(nullifier)
                .context("invalid account_nullifier_sha384 in summary receipt")?;
        }

        if let Some(tee) = &self.payload.tee_attestation {
            tee.validate_well_formed()
                .context("invalid tee_attestation in summary receipt")?;
        }

        Ok(VerifiedSummaryReceipt {
            verifier_fingerprint_sha384: self.verifier_pubkey.fingerprint_sha384_hex(),
            merkle_root_sha384,
        })
    }

    /// Strictly verifies a [`SignedSummaryReceipt`], failing closed on any cryptographic,
    /// structural, integrity, or assurance-tier inconsistency:
    /// 1. All checks in [`Self::verify_signature_and_digests_only`].
    /// 2. `turns_count > 0`, `anti_body_tamper_ok == true`, `chain_verified == true`.
    /// 3. Tier consistency invariants for `PureInference` and `PinnedSandbox`.
    pub fn verify(
        &self,
        expected_vk: Option<&PqDualVerifyingKey>,
    ) -> Result<VerifiedSummaryReceipt> {
        let verified = self.verify_signature_and_digests_only(expected_vk)?;

        if self.payload.turns_count == 0 {
            bail!("summary receipt attests 0 turns (turns_count must be >= 1)");
        }
        if !self.payload.anti_body_tamper_ok {
            bail!("summary receipt failed anti-body-tamper check (anti_body_tamper_ok=false)");
        }
        if !self.payload.chain_verified {
            bail!("summary receipt failed transcript chain check (chain_verified=false)");
        }
        if self.payload.account_nullifier_sha384.is_some()
            && (self
                .payload
                .task_id
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
                || self
                    .payload
                    .nullifier_source
                    .as_deref()
                    .is_none_or(|s| s.trim().is_empty()))
        {
            bail!(
                "summary receipt includes account_nullifier_sha384 without required task_id and nullifier_source"
            );
        }

        match self.payload.assurance_tier {
            AssuranceTier::PureInference => {
                let pure_ok = self.payload.turns_count == 1
                    && self.payload.strict_anti_forcing_ok
                    && self.payload.pure_single_user_turn
                    && self.payload.all_turns_completed_2xx
                    && !self.payload.had_session_abort_or_error
                    && crate::policy::is_known_llm_host(&self.payload.host);
                if !pure_ok {
                    bail!(
                        "summary receipt claims PureInference tier but violates tier invariants \
                         (turns_count={}, strict_anti_forcing_ok={}, pure_single_user_turn={}, \
                         all_turns_completed_2xx={}, had_session_abort_or_error={}, host={:?})",
                        self.payload.turns_count,
                        self.payload.strict_anti_forcing_ok,
                        self.payload.pure_single_user_turn,
                        self.payload.all_turns_completed_2xx,
                        self.payload.had_session_abort_or_error,
                        self.payload.host,
                    );
                }
            }
            AssuranceTier::PinnedSandbox => {
                let pinned_ok = self.payload.strict_anti_forcing_ok
                    && self.payload.all_turns_completed_2xx
                    && !self.payload.had_session_abort_or_error
                    && crate::policy::is_known_llm_host(&self.payload.host)
                    && self
                        .payload
                        .repo_commit_sha
                        .as_deref()
                        .is_some_and(is_valid_repo_commit_or_digest);
                if !pinned_ok {
                    bail!(
                        "summary receipt claims PinnedSandbox tier but violates tier invariants \
                         (strict_anti_forcing_ok={}, all_turns_completed_2xx={}, \
                         had_session_abort_or_error={}, host={:?}, repo_commit_sha={:?})",
                        self.payload.strict_anti_forcing_ok,
                        self.payload.all_turns_completed_2xx,
                        self.payload.had_session_abort_or_error,
                        self.payload.host,
                        self.payload.repo_commit_sha,
                    );
                }
            }
            AssuranceTier::ApiProvenance => {}
        }

        Ok(verified)
    }
}

// ============================================================================
// 5. Client-Held Encrypted Audit Log (audit.enc / audit.key) & Selective Reveal
// ============================================================================

/// Single attested turn stored inside a Prover-held encrypted [`LocalAuditArchive`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAuditTurnEntry {
    pub leaf: TurnLeafRecord,
    pub request_body_encoding: String,
    pub request_body_zstd_b64: String,
    pub response_body_zstd_b64: String,
}

/// Prover-held local audit archive encrypted at rest into `audit.enc` under `audit.key`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAuditArchive {
    pub version: u32,
    pub host: String,
    pub conn_id: u64,
    pub turns: Vec<LocalAuditTurnEntry>,
}

/// Generates a fresh 256-bit `AES-256-GCM` audit archive key from the OS CSPRNG.
pub fn generate_audit_key() -> Result<Zeroizing<[u8; 32]>> {
    let mut key = Zeroizing::new([0u8; 32]);
    SystemRandom::new()
        .fill(key.as_mut())
        .map_err(|_| anyhow!("OS CSPRNG failed for audit archive key generation"))?;
    Ok(key)
}

/// Encrypts `archive` into `AUDIT_ENC_MAGIC || nonce_12B || AES-256-GCM(key, nonce, zstd(json), aad=AUDIT_ENC_AAD)`.
pub fn encrypt_audit_archive(archive: &LocalAuditArchive, key: &[u8; 32]) -> Result<Vec<u8>> {
    if archive.version != LOCAL_AUDIT_ARCHIVE_VERSION {
        bail!(
            "unsupported LocalAuditArchive version {} (expected {})",
            archive.version,
            LOCAL_AUDIT_ARCHIVE_VERSION
        );
    }

    let json =
        Zeroizing::new(serde_json::to_vec(archive).context("serialize LocalAuditArchive JSON")?);
    if json.len() > MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES {
        bail!(
            "LocalAuditArchive serialized JSON size {} exceeds maximum allowed {} bytes",
            json.len(),
            MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES
        );
    }
    let compressed = Zeroizing::new(
        zstd::encode_all(json.as_slice(), 3).context("zstd compress LocalAuditArchive")?,
    );

    let mut nonce_bytes = [0u8; AES_GCM_NONCE_LEN];
    SystemRandom::new()
        .fill(&mut nonce_bytes)
        .map_err(|_| anyhow!("OS CSPRNG failed for audit archive AES-GCM nonce"))?;

    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce_bytes),
            Payload {
                msg: compressed.as_slice(),
                aad: AUDIT_ENC_AAD,
            },
        )
        .map_err(|_| anyhow!("AES-256-GCM encryption of LocalAuditArchive failed"))?;

    let total_len = AUDIT_ENC_MAGIC.len() + AES_GCM_NONCE_LEN + ciphertext.len();
    if total_len > MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES {
        bail!(
            "encrypted audit archive size {} exceeds maximum allowed {} bytes",
            total_len,
            MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES
        );
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(AUDIT_ENC_MAGIC);
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Authenticates and decrypts an `audit.enc` payload into a [`LocalAuditArchive`], enforcing
/// ciphertext size bounds (`<= MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES`), magic-header verification,
/// `AES-256-GCM` tag + AAD verification, and bounded `zstd` decompression (`<= 128 MiB`).
pub fn decrypt_audit_archive(ciphertext: &[u8], key: &[u8; 32]) -> Result<LocalAuditArchive> {
    if ciphertext.len() > MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES {
        bail!(
            "encrypted audit archive too large: {} bytes (maximum {MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES} bytes)",
            ciphertext.len()
        );
    }

    let min_len = AUDIT_ENC_MAGIC.len() + AES_GCM_NONCE_LEN + AES_GCM_TAG_LEN;
    if ciphertext.len() < min_len {
        bail!(
            "encrypted audit archive too short: {} bytes (minimum {min_len} bytes)",
            ciphertext.len()
        );
    }

    if &ciphertext[..AUDIT_ENC_MAGIC.len()] != AUDIT_ENC_MAGIC {
        bail!("invalid encrypted audit archive magic header");
    }

    let nonce_start = AUDIT_ENC_MAGIC.len();
    let ct_start = nonce_start + AES_GCM_NONCE_LEN;
    let nonce_bytes = &ciphertext[nonce_start..ct_start];
    let ct_and_tag = &ciphertext[ct_start..];

    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let compressed = Zeroizing::new(
        cipher
            .decrypt(
                Nonce::from_slice(nonce_bytes),
                Payload {
                    msg: ct_and_tag,
                    aad: AUDIT_ENC_AAD,
                },
            )
            .map_err(|_| {
                anyhow!("AES-256-GCM authentication/decryption failed for encrypted audit archive")
            })?,
    );

    let json = Zeroizing::new(
        zstd_decode_bounded(compressed.as_slice(), MAX_AUDIT_ARCHIVE_DECOMPRESSED_BYTES)
            .context("bounded zstd decode encrypted audit archive")?,
    );

    let archive: LocalAuditArchive = serde_json::from_slice(json.as_slice())
        .context("deserialize LocalAuditArchive JSON")?;
    if archive.version != LOCAL_AUDIT_ARCHIVE_VERSION {
        bail!(
            "unsupported LocalAuditArchive version {} (expected {})",
            archive.version,
            LOCAL_AUDIT_ARCHIVE_VERSION
        );
    }
    Ok(archive)
}

/// Generates a fresh 256-bit key, encrypts `archive` into `enc_path`, and writes the hex-encoded
/// key to `key_path`, enforcing restrictive `0o600` permissions (and symlink refusal) on BOTH
/// files on Unix.
///
/// Pre-validates both target paths and stages both temporary files (`fchmod(0o600)` + `sync_all`)
/// BEFORE renaming either into place, ensuring a pre-existing `enc_path` is never clobbered if
/// `key_path` is invalid, a symlink, or unwritable.
pub fn write_encrypted_audit_files(
    archive: &LocalAuditArchive,
    enc_path: &Path,
    key_path: &Path,
) -> Result<()> {
    if paths_refer_to_same_target(enc_path, key_path)? {
        bail!(
            "encrypted audit archive path and key path must be distinct: {} vs {}",
            enc_path.display(),
            key_path.display()
        );
    }

    validate_private_write_target(enc_path, "encrypted audit archive")?;
    validate_private_write_target(key_path, "audit archive key")?;

    let key = generate_audit_key()?;
    let ciphertext = encrypt_audit_archive(archive, &key)?;

    // Format the 64-char lowercase hex key + '\n' directly into a stack Zeroizing<[u8; 65]>
    // buffer with zero unzeroized temporary String allocations.
    const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
    let mut key_hex_line = Zeroizing::new([0u8; 65]);
    for (i, &byte) in key.iter().enumerate() {
        key_hex_line[i * 2] = HEX_LOWER[(byte >> 4) as usize];
        key_hex_line[i * 2 + 1] = HEX_LOWER[(byte & 0x0f) as usize];
    }
    key_hex_line[64] = b'\n';

    let enc_tmp = stage_private_temp_file(enc_path, &ciphertext, "encrypted audit archive")?;
    let key_tmp = stage_private_temp_file(key_path, &key_hex_line[..], "audit archive key")?;

    // Re-validate both targets right before atomic rename so neither is swapped to a symlink.
    validate_private_write_target(enc_path, "encrypted audit archive")?;
    validate_private_write_target(key_path, "audit archive key")?;

    enc_tmp.commit(enc_path, "encrypted audit archive")?;
    key_tmp.commit(key_path, "audit archive key")?;
    Ok(())
}

/// Reads a 256-bit hex-encoded audit archive key from `key_path` into a [`Zeroizing`] buffer.
///
/// On Unix, refuses symlinks, non-regular files, and files with group or world permissions
/// (`mode & 0o077 != 0`).
pub fn read_audit_key_file(key_path: &Path) -> Result<Zeroizing<[u8; 32]>> {
    let raw = read_private_key_bytes(key_path)?;
    let text = std::str::from_utf8(raw.as_slice())
        .with_context(|| format!("audit key file {} is not valid UTF-8", key_path.display()))?;
    let trimmed = text.trim();
    if trimmed.len() != 64 {
        bail!(
            "invalid audit key hex length in {}: expected 64 hex chars (32 bytes), got {}",
            key_path.display(),
            trimmed.len()
        );
    }
    let mut key = Zeroizing::new([0u8; 32]);
    hex::decode_to_slice(trimmed, &mut key[..])
        .with_context(|| format!("invalid hex in audit key file {}", key_path.display()))?;
    Ok(key)
}

/// A single selectively disclosed turn accompanied by its raw base64 bodies, optional exact UTF-8
/// representation, and SHA-384 Merkle inclusion proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevealedTurn {
    pub leaf: TurnLeafRecord,
    pub merkle_proof: MerkleProof,
    pub request_body_b64: String,
    pub response_body_b64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_body_utf8: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_body_utf8: Option<String>,
}

/// Bundle produced by [`reveal_turns_from_archive`] (`noldor reveal`) and verified offline by
/// [`verify_revealed_turns`] against a [`SignedSummaryReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevealedTurnsBundle {
    pub protocol: String,
    pub summary_merkle_root_sha384: String,
    pub revealed_turns: Vec<RevealedTurn>,
}

/// Verifies that a decrypted [`LocalAuditArchive`]'s turn leaves match `summary`'s session
/// metadata and signed SHA-384 Merkle root **without** decompressing any turn request or response
/// bodies.
///
/// Validates protocol/schema versions, `conn_id`, case-insensitive `host`, non-empty turns
/// matching `summary.payload.turns_count`, unique `turn_index` values, and constant-time equality
/// against `summary.payload.transcript_merkle_root_sha384`.
pub fn verify_archive_merkle_root(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
) -> Result<()> {
    if summary.payload.protocol != SUMMARY_RECEIPT_PROTOCOL {
        bail!(
            "unsupported summary receipt protocol {:?} (expected {:?})",
            summary.payload.protocol,
            SUMMARY_RECEIPT_PROTOCOL
        );
    }
    if archive.version != LOCAL_AUDIT_ARCHIVE_VERSION {
        bail!(
            "unsupported LocalAuditArchive version {} (expected {})",
            archive.version,
            LOCAL_AUDIT_ARCHIVE_VERSION
        );
    }
    if archive.conn_id != summary.payload.conn_id {
        bail!(
            "LocalAuditArchive conn_id {} does not match summary receipt conn_id {}",
            archive.conn_id,
            summary.payload.conn_id
        );
    }
    if !archive.host.eq_ignore_ascii_case(&summary.payload.host) {
        bail!(
            "LocalAuditArchive host {:?} does not match summary receipt host {:?}",
            archive.host,
            summary.payload.host
        );
    }
    if archive.turns.is_empty() {
        bail!("LocalAuditArchive contains no turns");
    }
    if archive.turns.len() != summary.payload.turns_count {
        bail!(
            "LocalAuditArchive turn count {} does not match summary receipt turns_count {}",
            archive.turns.len(),
            summary.payload.turns_count
        );
    }

    let expected_root = decode_sha384_hex(&summary.payload.transcript_merkle_root_sha384)
        .context("invalid transcript_merkle_root_sha384 in summary receipt")?;

    let mut seen_turn_indices = HashSet::with_capacity(archive.turns.len());
    let mut leaves = Vec::with_capacity(archive.turns.len());
    for entry in &archive.turns {
        if !seen_turn_indices.insert(entry.leaf.turn_index) {
            bail!(
                "duplicate turn_index {} in LocalAuditArchive",
                entry.leaf.turn_index
            );
        }
        leaves.push(compute_turn_leaf_sha384(&entry.leaf));
    }

    let computed_root = compute_merkle_root_sha384(&leaves);
    if !bool::from(computed_root.ct_eq(&expected_root)) {
        bail!(
            "LocalAuditArchive Merkle root {} does not match summary receipt transcript_merkle_root_sha384 {}",
            hex::encode(computed_root),
            summary.payload.transcript_merkle_root_sha384
        );
    }

    Ok(())
}

/// Selectively reveals turns from a decrypted [`LocalAuditArchive`] with Merkle inclusion proofs
/// anchored to `summary.payload.transcript_merkle_root_sha384`.
///
/// - If `turn_indices` is empty, reveals ALL turns in archive order.
/// - Otherwise reveals the turns whose `leaf.turn_index` matches each requested index (deduplicating
///   duplicate requests while failing if any requested `turn_index` is absent).
pub fn reveal_turns_from_archive(
    summary: &SignedSummaryReceipt,
    archive: &LocalAuditArchive,
    turn_indices: &[u64],
) -> Result<RevealedTurnsBundle> {
    verify_archive_merkle_root(summary, archive)?;

    let leaves: Vec<[u8; 48]> = archive
        .turns
        .iter()
        .map(|entry| compute_turn_leaf_sha384(&entry.leaf))
        .collect();
    let computed_root_hex = summary.payload.transcript_merkle_root_sha384.clone();

    let selected_positions: Vec<usize> = if turn_indices.is_empty() {
        (0..archive.turns.len()).collect()
    } else {
        let mut seen = HashSet::with_capacity(turn_indices.len());
        let mut positions = Vec::with_capacity(turn_indices.len());
        for &req_turn_idx in turn_indices {
            let mut matched = false;
            for (pos, entry) in archive.turns.iter().enumerate() {
                if entry.leaf.turn_index == req_turn_idx {
                    matched = true;
                    if seen.insert(pos) {
                        positions.push(pos);
                    }
                }
            }
            if !matched {
                bail!("requested turn_index {req_turn_idx} not found in LocalAuditArchive");
            }
        }
        positions
    };

    let mut total_body_bytes: usize = 0;
    let mut revealed_turns = Vec::with_capacity(selected_positions.len());
    for pos in selected_positions {
        let entry = &archive.turns[pos];

        let req_zstd = Zeroizing::new(base64_decode(&entry.request_body_zstd_b64).with_context(
            || {
                format!(
                    "base64 decode request_body_zstd_b64 for turn_index {}",
                    entry.leaf.turn_index
                )
            },
        )?);
        let req_bytes = Zeroizing::new(
            zstd_decode_bounded(req_zstd.as_slice(), MAX_TURN_BODY_DECOMPRESSED_BYTES)
                .with_context(|| {
                    format!(
                        "bounded zstd decode request body for turn_index {}",
                        entry.leaf.turn_index
                    )
                })?,
        );
        total_body_bytes = total_body_bytes.saturating_add(req_bytes.len());
        if total_body_bytes > MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES {
            bail!(
                "cumulative revealed turn body bytes ({total_body_bytes}) exceeds maximum allowed ({MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES} bytes)"
            );
        }
        let actual_req_sha = hex::encode(sha384_bytes(req_bytes.as_slice()));
        if actual_req_sha != entry.leaf.request_body_sha384 {
            bail!(
                "audit archive request_body SHA-384 mismatch at leaf_index {} (turn_index {}): computed {} != leaf {}",
                pos,
                entry.leaf.turn_index,
                actual_req_sha,
                entry.leaf.request_body_sha384
            );
        }

        let resp_zstd = Zeroizing::new(base64_decode(&entry.response_body_zstd_b64).with_context(
            || {
                format!(
                    "base64 decode response_body_zstd_b64 for turn_index {}",
                    entry.leaf.turn_index
                )
            },
        )?);
        let resp_bytes = Zeroizing::new(
            zstd_decode_bounded(resp_zstd.as_slice(), MAX_TURN_BODY_DECOMPRESSED_BYTES)
                .with_context(|| {
                    format!(
                        "bounded zstd decode response body for turn_index {}",
                        entry.leaf.turn_index
                    )
                })?,
        );
        total_body_bytes = total_body_bytes.saturating_add(resp_bytes.len());
        if total_body_bytes > MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES {
            bail!(
                "cumulative revealed turn body bytes ({total_body_bytes}) exceeds maximum allowed ({MAX_REVEAL_BUNDLE_TOTAL_BODY_BYTES} bytes)"
            );
        }
        let actual_resp_sha = hex::encode(sha384_bytes(resp_bytes.as_slice()));
        if actual_resp_sha != entry.leaf.response_body_sha384 {
            bail!(
                "audit archive response_body SHA-384 mismatch at leaf_index {} (turn_index {}): computed {} != leaf {}",
                pos,
                entry.leaf.turn_index,
                actual_resp_sha,
                entry.leaf.response_body_sha384
            );
        }

        let merkle_proof = compute_merkle_proof(&leaves, pos)?;
        let request_body_b64 = base64_encode(req_bytes.as_slice());
        let response_body_b64 = base64_encode(resp_bytes.as_slice());
        let request_body_utf8 = std::str::from_utf8(req_bytes.as_slice())
            .ok()
            .map(str::to_owned);
        let response_body_utf8 = std::str::from_utf8(resp_bytes.as_slice())
            .ok()
            .map(str::to_owned);

        revealed_turns.push(RevealedTurn {
            leaf: entry.leaf.clone(),
            merkle_proof,
            request_body_b64,
            response_body_b64,
            request_body_utf8,
            response_body_utf8,
        });
    }

    Ok(RevealedTurnsBundle {
        protocol: REVEAL_BUNDLE_PROTOCOL.to_string(),
        summary_merkle_root_sha384: computed_root_hex,
        revealed_turns,
    })
}

/// Cryptographically verifies a [`RevealedTurnsBundle`] against a [`SignedSummaryReceipt`].
///
/// Checks:
/// 1. `bundle.protocol == "noldor-reveal-v1"`.
/// 2. Full [`SignedSummaryReceipt::verify`] (including Dual-PQ signatures & optional pinned `expected_vk`).
/// 3. `bundle.summary_merkle_root_sha384 == summary.payload.transcript_merkle_root_sha384`.
/// 4. Non-empty `revealed_turns` with unique `leaf_index` and `total_leaves == summary.payload.turns_count`.
/// 5. For EVERY revealed turn:
///    - `SHA-384(decoded request_body_b64) == leaf.request_body_sha384` (and exact byte match with
///      `request_body_utf8` if `Some`),
///    - `SHA-384(decoded response_body_b64) == leaf.response_body_sha384` (and exact byte match with
///      `response_body_utf8` if `Some`),
///    - [`verify_merkle_proof`] succeeds against `verified.merkle_root_sha384`.
///
/// Returns the number of verified revealed turns.
pub fn verify_revealed_turns(
    summary: &SignedSummaryReceipt,
    bundle: &RevealedTurnsBundle,
    expected_vk: Option<&PqDualVerifyingKey>,
) -> Result<usize> {
    if bundle.protocol != REVEAL_BUNDLE_PROTOCOL {
        bail!(
            "unsupported reveal bundle protocol {:?} (expected {:?})",
            bundle.protocol,
            REVEAL_BUNDLE_PROTOCOL
        );
    }

    let verified = summary.verify(expected_vk)?;

    if bundle.summary_merkle_root_sha384 != summary.payload.transcript_merkle_root_sha384 {
        bail!(
            "reveal bundle summary_merkle_root_sha384 {} does not match summary receipt {}",
            bundle.summary_merkle_root_sha384,
            summary.payload.transcript_merkle_root_sha384
        );
    }

    if bundle.revealed_turns.is_empty() {
        bail!("reveal bundle contains no revealed turns");
    }
    if bundle.revealed_turns.len() > summary.payload.turns_count {
        bail!(
            "reveal bundle contains {} turns, exceeding summary receipt turns_count {}",
            bundle.revealed_turns.len(),
            summary.payload.turns_count
        );
    }

    let mut seen_leaf_indices = HashSet::with_capacity(bundle.revealed_turns.len());
    for (idx, turn) in bundle.revealed_turns.iter().enumerate() {
        if turn.merkle_proof.total_leaves != summary.payload.turns_count {
            bail!(
                "revealed turn #{idx} proof total_leaves {} does not match summary turns_count {}",
                turn.merkle_proof.total_leaves,
                summary.payload.turns_count
            );
        }
        if !seen_leaf_indices.insert(turn.merkle_proof.leaf_index) {
            bail!(
                "duplicate leaf_index {} in RevealedTurnsBundle",
                turn.merkle_proof.leaf_index
            );
        }

        let req_bytes = base64_decode(&turn.request_body_b64).with_context(|| {
            format!(
                "base64 decode request_body_b64 for revealed turn #{idx} (leaf_index {})",
                turn.merkle_proof.leaf_index
            )
        })?;
        let actual_req_sha = hex::encode(sha384_bytes(&req_bytes));
        if actual_req_sha != turn.leaf.request_body_sha384 {
            bail!(
                "revealed turn #{idx} (leaf_index {}) request_body SHA-384 mismatch: computed {} != leaf {}",
                turn.merkle_proof.leaf_index,
                actual_req_sha,
                turn.leaf.request_body_sha384
            );
        }
        if let Some(req_utf8) = &turn.request_body_utf8
            && req_utf8.as_bytes() != req_bytes.as_slice()
        {
            bail!(
                "revealed turn #{idx} (leaf_index {}) request_body_utf8 does not match decoded request_body_b64",
                turn.merkle_proof.leaf_index
            );
        }

        let resp_bytes = base64_decode(&turn.response_body_b64).with_context(|| {
            format!(
                "base64 decode response_body_b64 for revealed turn #{idx} (leaf_index {})",
                turn.merkle_proof.leaf_index
            )
        })?;
        let actual_resp_sha = hex::encode(sha384_bytes(&resp_bytes));
        if actual_resp_sha != turn.leaf.response_body_sha384 {
            bail!(
                "revealed turn #{idx} (leaf_index {}) response_body SHA-384 mismatch: computed {} != leaf {}",
                turn.merkle_proof.leaf_index,
                actual_resp_sha,
                turn.leaf.response_body_sha384
            );
        }
        if let Some(resp_utf8) = &turn.response_body_utf8
            && resp_utf8.as_bytes() != resp_bytes.as_slice()
        {
            bail!(
                "revealed turn #{idx} (leaf_index {}) response_body_utf8 does not match decoded response_body_b64",
                turn.merkle_proof.leaf_index
            );
        }

        let leaf_hash = compute_turn_leaf_sha384(&turn.leaf);
        if !verify_merkle_proof(&leaf_hash, &turn.merkle_proof, &verified.merkle_root_sha384) {
            bail!(
                "Merkle inclusion proof verification failed for revealed turn #{idx} (leaf_index {}, turn_index {})",
                turn.merkle_proof.leaf_index,
                turn.leaf.turn_index
            );
        }
    }

    Ok(bundle.revealed_turns.len())
}

// ============================================================================
// 6. Internal Helpers (Canonical Hex Validation & Atomic 0o600 Private File I/O)
// ============================================================================

fn decode_sha384_hex(s: &str) -> Result<[u8; 48]> {
    if s.len() != 96 {
        bail!("expected 96 hex chars (48 bytes) for SHA-384, got {}", s.len());
    }
    if !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("SHA-384 hex digest must be canonical lowercase [0-9a-f]");
    }
    let decoded = hex::decode(s).map_err(|e| anyhow!("SHA-384 hex decode failed: {e}"))?;
    if decoded.len() != 48 {
        bail!("expected 48 decoded SHA-384 bytes, got {}", decoded.len());
    }
    let mut out = [0u8; 48];
    out.copy_from_slice(&decoded);
    Ok(out)
}

fn canonicalize_dir_allowing_missing(dir: &Path) -> Result<PathBuf> {
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    match fs::canonicalize(dir) {
        Ok(canon) => Ok(canon),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let abs = if dir.is_absolute() {
                dir.to_path_buf()
            } else {
                std::env::current_dir()
                    .context("failed to determine current working directory")?
                    .join(dir)
            };
            let mut resolved = PathBuf::new();
            let mut existing = true;
            for comp in abs.components() {
                match comp {
                    Component::Prefix(p) => resolved.push(p.as_os_str()),
                    Component::RootDir => resolved.push(comp.as_os_str()),
                    Component::CurDir => {}
                    Component::ParentDir => {
                        if existing {
                            match fs::canonicalize(resolved.join("..")) {
                                Ok(canon) => resolved = canon,
                                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                                    existing = false;
                                    resolved.pop();
                                }
                                Err(err) => {
                                    return Err(err).with_context(|| {
                                        format!(
                                            "failed to canonicalize parent directory of {}",
                                            resolved.display()
                                        )
                                    });
                                }
                            }
                        } else {
                            resolved.pop();
                            if let Ok(canon) = fs::canonicalize(&resolved) {
                                resolved = canon;
                                existing = true;
                            }
                        }
                    }
                    Component::Normal(seg) => {
                        resolved.push(seg);
                        if existing {
                            match fs::canonicalize(&resolved) {
                                Ok(canon) => resolved = canon,
                                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                                    existing = false;
                                }
                                Err(err) => {
                                    return Err(err).with_context(|| {
                                        format!(
                                            "failed to canonicalize directory {}",
                                            resolved.display()
                                        )
                                    });
                                }
                            }
                        }
                    }
                }
            }
            Ok(resolved)
        }
        Err(e) => Err(e)
            .with_context(|| format!("failed to canonicalize parent directory {}", dir.display())),
    }
}

fn split_canonical_parent_and_name(path: &Path) -> Result<(PathBuf, Option<std::ffi::OsString>)> {
    match path.file_name() {
        Some(name) => {
            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let canon_parent = canonicalize_dir_allowing_missing(parent)?;
            Ok((canon_parent, Some(name.to_os_string())))
        }
        None => {
            let canon = canonicalize_dir_allowing_missing(path)?;
            Ok((canon, None))
        }
    }
}

/// Returns `true` if `a` and `b` refer to the same target file path, catching lexical aliases
/// (such as `./audit.enc` vs `audit.enc` or `sub/../audit.enc` vs `audit.enc`), symlinked parent
/// directories, and (on Unix) existing hard-linked files sharing `(dev, ino)`.
pub fn paths_refer_to_same_target(a: &Path, b: &Path) -> Result<bool> {
    if a == b {
        return Ok(true);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(ma), Ok(mb)) = (fs::symlink_metadata(a), fs::symlink_metadata(b))
            && ma.dev() == mb.dev()
            && ma.ino() == mb.ino()
        {
            return Ok(true);
        }
    }

    let (parent_a, name_a) = split_canonical_parent_and_name(a)?;
    let (parent_b, name_b) = split_canonical_parent_and_name(b)?;
    if parent_a != parent_b {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            if !parent_a
                .to_string_lossy()
                .eq_ignore_ascii_case(&parent_b.to_string_lossy())
            {
                return Ok(false);
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            return Ok(false);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        Ok(match (name_a, name_b) {
            (Some(na), Some(nb)) => na
                .to_string_lossy()
                .eq_ignore_ascii_case(&nb.to_string_lossy()),
            (None, None) => true,
            _ => false,
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Ok(name_a == name_b)
    }
}

fn validate_private_write_target(path: &Path, label: &str) -> Result<()> {
    if path.file_name().is_none() {
        bail!(
            "refusing to write {label} to path without a regular file name: {}",
            path.display()
        );
    }

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to write {label} to symlink: {}", path.display());
            }
            if !meta.file_type().is_file() {
                bail!(
                    "refusing to write {label} to non-regular file: {}",
                    path.display()
                );
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| format!("failed to stat {label} at {}", path.display()));
        }
    }

    Ok(())
}

struct StagedPrivateFile {
    tmp_path: PathBuf,
    committed: bool,
}

impl StagedPrivateFile {
    fn commit(mut self, target: &Path, label: &str) -> Result<()> {
        #[cfg(unix)]
        let parent_dir = {
            let parent = match target.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            match fs::File::open(parent) {
                Ok(dir) => Some(dir),
                Err(err)
                    if err.kind() == io::ErrorKind::PermissionDenied
                        || err.kind() == io::ErrorKind::NotFound
                        || err.raw_os_error() == Some(libc::EACCES)
                        || err.raw_os_error() == Some(libc::ENOENT) =>
                {
                    None
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to open parent directory {} before committing {label}",
                            parent.display()
                        )
                    });
                }
            }
        };

        fs::rename(&self.tmp_path, target).with_context(|| {
            format!(
                "failed to atomically move {label} from {} to {}",
                self.tmp_path.display(),
                target.display()
            )
        })?;
        self.committed = true;

        #[cfg(unix)]
        if let Some(dir) = parent_dir {
            let _ = dir.sync_all();
        }

        Ok(())
    }
}

impl Drop for StagedPrivateFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

fn stage_private_temp_file(path: &Path, data: &[u8], label: &str) -> Result<StagedPrivateFile> {
    validate_private_write_target(path, label)?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory {} for {label}",
                parent.display()
            )
        })?;
    }

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("noldor-private");
    let mut rand_suffix = [0u8; 16];
    SystemRandom::new()
        .fill(&mut rand_suffix)
        .map_err(|_| anyhow!("OS CSPRNG failed for {label} temp file suffix"))?;
    let tmp_path = parent.join(format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        hex::encode(rand_suffix)
    ));

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }

    let mut file = opts.open(&tmp_path).with_context(|| {
        format!(
            "failed to create temporary {label} file at {}",
            tmp_path.display()
        )
    })?;
    let staged = StagedPrivateFile {
        tmp_path,
        committed: false,
    };

    file.write_all(data).with_context(|| {
        format!(
            "failed to write temporary {label} file at {}",
            staged.tmp_path.display()
        )
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        // Enforce 0o600 via fchmod on the open fd BEFORE fsync/close (no post-close path TOCTOU).
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| {
                format!(
                    "failed to fchmod 0600 temporary {label} file at {}",
                    staged.tmp_path.display()
                )
            })?;
    }

    file.sync_all().with_context(|| {
        format!(
            "failed to fsync temporary {label} file at {}",
            staged.tmp_path.display()
        )
    })?;
    drop(file);

    Ok(staged)
}

/// Atomically writes `data` to `path` with restrictive `0o600` permissions on Unix.
///
/// Refuses symlinks and non-regular files at `path`, stages into a CSPRNG-suffixed temporary file
/// in the same directory created with `O_CREAT | O_EXCL | O_NOFOLLOW`, enforces `0o600` via
/// fd-based `fchmod` before `sync_all`, and atomically renames into place.
pub fn write_private_file_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let staged = stage_private_temp_file(path, data, "private file")?;
    staged.commit(path, "private file")
}

/// Opens `path` without following symlinks (`O_NOFOLLOW` on Unix), verifies via `fstat` that the
/// opened descriptor is a regular file (rejecting symlinks, directories, FIFOs, sockets, and
/// devices), and reads at most `max_bytes` bytes.
pub fn read_bounded_regular_file_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let lmeta = fs::symlink_metadata(path)
        .with_context(|| format!("failed to stat file at {}", path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!("refusing to read symlink: {}", path.display());
    }
    if !lmeta.file_type().is_file() {
        bail!("path is not a regular file: {}", path.display());
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }

    let file = opts
        .open(path)
        .with_context(|| format!("failed to open file at {}", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat file at {}", path.display()))?;
    if !meta.is_file() {
        bail!("path is not a regular file: {}", path.display());
    }

    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read file at {}", path.display()))?;
    if bytes.len() > max_bytes {
        bail!(
            "file at {} exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        );
    }
    Ok(bytes)
}

#[cfg(unix)]
fn read_private_key_bytes(key_path: &Path) -> Result<Zeroizing<Vec<u8>>> {
    use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};

    let lmeta = fs::symlink_metadata(key_path)
        .with_context(|| format!("failed to stat audit key file at {}", key_path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!(
            "refusing to read audit key from symlink: {}",
            key_path.display()
        );
    }

    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(key_path)
        .with_context(|| format!("failed to open audit key file at {}", key_path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat audit key file at {}", key_path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "audit key path is not a regular file: {}",
            key_path.display()
        );
    }
    let mode = meta.mode() & 0o777;
    if mode & 0o077 != 0 {
        bail!(
            "audit key file at {} has overly permissive mode {:04o} (expected no group or world access)",
            key_path.display(),
            mode
        );
    }

    let mut limited = file.take((MAX_AUDIT_KEY_FILE_BYTES as u64).saturating_add(1));
    let mut bytes = Zeroizing::new(Vec::new());
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read audit key file at {}", key_path.display()))?;
    if bytes.len() > MAX_AUDIT_KEY_FILE_BYTES {
        bail!(
            "audit key file at {} exceeds maximum size ({MAX_AUDIT_KEY_FILE_BYTES} bytes)",
            key_path.display()
        );
    }
    Ok(bytes)
}

#[cfg(not(unix))]
fn read_private_key_bytes(key_path: &Path) -> Result<Zeroizing<Vec<u8>>> {
    let lmeta = fs::symlink_metadata(key_path)
        .with_context(|| format!("failed to stat audit key file at {}", key_path.display()))?;
    if lmeta.file_type().is_symlink() {
        bail!(
            "refusing to read audit key from symlink: {}",
            key_path.display()
        );
    }
    let file = fs::File::open(key_path)
        .with_context(|| format!("failed to open audit key file at {}", key_path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to fstat audit key file at {}", key_path.display()))?;
    if !meta.is_file() {
        bail!(
            "audit key path is not a regular file: {}",
            key_path.display()
        );
    }
    let mut limited = file.take((MAX_AUDIT_KEY_FILE_BYTES as u64).saturating_add(1));
    let mut bytes = Zeroizing::new(Vec::new());
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read audit key file at {}", key_path.display()))?;
    if bytes.len() > MAX_AUDIT_KEY_FILE_BYTES {
        bail!(
            "audit key file at {} exceeds maximum size ({MAX_AUDIT_KEY_FILE_BYTES} bytes)",
            key_path.display()
        );
    }
    Ok(bytes)
}

// ============================================================================
// 7. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TestTempDir(std::path::PathBuf);

    impl TestTempDir {
        fn new(prefix: &str) -> Self {
            let mut rnd = [0u8; 8];
            SystemRandom::new()
                .fill(&mut rnd)
                .expect("OS CSPRNG for test temp dir");
            let path = std::env::temp_dir().join(format!(
                "noldor-summary-{prefix}-{}-{}",
                std::process::id(),
                hex::encode(rnd)
            ));
            fs::create_dir_all(&path).expect("create test temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_turn_entry(
        turn_index: u64,
        req_bytes: &[u8],
        resp_bytes: &[u8],
    ) -> LocalAuditTurnEntry {
        let req_zstd = zstd::encode_all(req_bytes, 3).expect("zstd encode req");
        let resp_zstd = zstd::encode_all(resp_bytes, 3).expect("zstd encode resp");
        let leaf = TurnLeafRecord {
            turn_index,
            request_line: "POST /v1/responses HTTP/1.1".to_string(),
            request_body_sha384: hex::encode(sha384_bytes(req_bytes)),
            response_body_sha384: hex::encode(sha384_bytes(resp_bytes)),
            canonical_model: "gpt-5.4".to_string(),
            reasoning_effort: "high".to_string(),
            tool_calls_digest_sha384: hex::encode(sha384_bytes(b"")),
        };
        LocalAuditTurnEntry {
            leaf,
            request_body_encoding: "identity".to_string(),
            request_body_zstd_b64: base64_encode(&req_zstd),
            response_body_zstd_b64: base64_encode(&resp_zstd),
        }
    }

    fn make_sample_summary(
        turns_count: usize,
        merkle_root: [u8; 48],
        initial_prompt: Option<&str>,
        final_output: Option<&str>,
    ) -> NoldorSummaryReceipt {
        let prompt_str = initial_prompt.unwrap_or("Write a Rust SHA-384 Merkle tree.");
        let output_str = final_output.unwrap_or("Here is the verified SHA-384 Merkle tree.");
        let host = "api.openai.com";
        let pure_single_user_turn = turns_count == 1;
        let assurance_tier = classify_assurance_tier(
            turns_count,
            false,
            true,
            pure_single_user_turn,
            true,
            true,
            true,
            false,
            host,
            None,
        );
        NoldorSummaryReceipt {
            protocol: SUMMARY_RECEIPT_PROTOCOL.to_string(),
            noldor_version: crate::VERSION.to_string(),
            assurance_tier,
            host: host.to_string(),
            conn_id: 7,
            timestamp_start_utc: "2026-12-09T04:00:00Z".to_string(),
            timestamp_end_utc: "2026-12-09T04:00:05Z".to_string(),
            tls_version: "TLSv1.3".to_string(),
            cipher_suite: "TLS_AES_256_GCM_SHA384".to_string(),
            key_exchange_group: "X25519MLKEM768".to_string(),
            base_ot: "Hybrid-ML-KEM-1024+ChouOrlandi".to_string(),
            signature_scheme: "ML-DSA-87+SLH-DSA-SHA2-256f".to_string(),
            server_cert_leaf_sha384: hex::encode(sha384_bytes(b"server-leaf-cert")),
            turns_count,
            models_used: vec!["gpt-5.4".to_string()],
            min_reasoning_effort: Some("high".to_string()),
            policy_verified: true,
            strict_anti_forcing_ok: true,
            pure_single_user_turn,
            all_turns_completed_2xx: true,
            had_session_abort_or_error: false,
            chain_verified: true,
            anti_body_tamper_ok: true,
            commit_before_decrypt: true,
            verifier_require_commit_before_decrypt: true,
            zero_retention: true,
            task_id: Some("task-zero-retention-01".to_string()),
            account_nullifier_sha384: Some(hex::encode(sha384_bytes(b"nullifier-01"))),
            nullifier_source: Some("zk-jwt-sub".to_string()),
            initial_prompt_sha384: hex::encode(sha384_bytes(prompt_str.as_bytes())),
            initial_prompt_text: initial_prompt.map(str::to_owned),
            final_output_sha384: hex::encode(sha384_bytes(output_str.as_bytes())),
            final_output_text: final_output.map(str::to_owned),
            transcript_merkle_root_sha384: hex::encode(merkle_root),
            repo_commit_sha: None,
            tee_attestation: None,
        }
    }

    #[test]
    fn test_is_valid_repo_commit_or_digest() {
        let sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let sha1_upper = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678";
        let sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let oci_sha256 = format!("sha256:{sha256}");
        let oci_sha384 = format!("sha384:{}", "ab".repeat(48));

        assert!(is_valid_repo_commit_or_digest(sha1));
        assert!(is_valid_repo_commit_or_digest(sha1_upper));
        assert!(is_valid_repo_commit_or_digest(sha256));
        assert!(is_valid_repo_commit_or_digest(&oci_sha256));
        assert!(is_valid_repo_commit_or_digest(&oci_sha384));

        // Arbitrary strings, short hashes, whitespace, wrong prefixes/lengths, non-hex MUST fail.
        let bad_cases = vec![
            "".to_string(),
            "   ".to_string(),
            "fake".to_string(),
            "x".to_string(),
            "deadbeef".to_string(),
            "abc1234".to_string(),
            "sha256:abcdef".to_string(),
            format!(" {sha1}"),
            format!("{sha1} "),
            format!("{sha1}\n"),
            sha1[..39].to_string(),
            format!("{sha1}a"),
            format!("{}g", &sha1[..39]),
            sha256[..63].to_string(),
            format!("{sha256}0"),
            format!("sha256:{}", &sha256[..63]),
            format!("sha256:{sha256}0"),
            format!("SHA256:{sha256}"),
            format!("sha384:{sha256}"),
            format!("sha384:{}", "ab".repeat(47)),
            format!("sha384:{}z", "a".repeat(95)),
        ];
        for bad in &bad_cases {
            assert!(
                !is_valid_repo_commit_or_digest(bad),
                "expected invalid repo commit / digest to be rejected: {bad:?}"
            );
        }
    }

    #[test]
    fn test_classify_assurance_tier_all_three_tiers() {
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let valid_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let valid_oci_sha256 = format!("sha256:{valid_sha256}");
        let valid_oci_sha384 = format!("sha384:{}", "cd".repeat(48));

        // PureInference: 1 turn, zero tools, strict anti-forcing OK, pure single user turn,
        // all turns 2xx, chain verified, anti-body-tamper OK, no abort/error, known LLM host.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::PureInference
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.anthropic.com",
                Some(valid_sha1)
            ),
            AssuranceTier::PureInference
        );

        // Any failed PureInference precondition with a valid commit downgrades to PinnedSandbox.
        assert_eq!(
            classify_assurance_tier(
                3,
                true,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::PinnedSandbox
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                true,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_oci_sha256.as_str())
            ),
            AssuranceTier::PinnedSandbox
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_oci_sha384.as_str())
            ),
            AssuranceTier::PinnedSandbox
        );
        // Output forcing (`strict_anti_forcing_ok=false`), non-2xx turns, or session abort/error
        // CANNOT claim PinnedSandbox even with a valid commit digest.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                false,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_oci_sha384.as_str())
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                false,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                true,
                true,
                true,
                true,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        // Unknown host CANNOT be PureInference OR PinnedSandbox, even with 1 turn, no tools, & valid commit.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "evil.example.com",
                Some(valid_sha256)
            ),
            AssuranceTier::ApiProvenance
        );
        // Non-2xx, non-single-user turn, or session abort/error CANNOT be PureInference.
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                false,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                true,
                true,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );

        // ApiProvenance: fallback when no valid commit, 0 turns, or integrity checks fail.
        assert_eq!(
            classify_assurance_tier(
                2,
                false,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.openai.com",
                None
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                true,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some("deadbeef")
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                false,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some("   ")
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                0,
                false,
                true,
                true,
                true,
                true,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                false,
                true,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );
        assert_eq!(
            classify_assurance_tier(
                1,
                false,
                true,
                true,
                true,
                true,
                false,
                false,
                "api.openai.com",
                Some(valid_sha1)
            ),
            AssuranceTier::ApiProvenance
        );

        // Ordering, Display, as_str, and kebab-case serde round-trip.
        assert!(AssuranceTier::ApiProvenance < AssuranceTier::PinnedSandbox);
        assert!(AssuranceTier::PinnedSandbox < AssuranceTier::PureInference);
        assert_eq!(AssuranceTier::ApiProvenance.as_str(), "api-provenance");
        assert_eq!(AssuranceTier::PinnedSandbox.as_str(), "pinned-sandbox");
        assert_eq!(AssuranceTier::PureInference.as_str(), "pure-inference");
        assert_eq!(format!("{}", AssuranceTier::PureInference), "pure-inference");
        assert_eq!(
            serde_json::to_string(&AssuranceTier::PinnedSandbox).unwrap(),
            "\"pinned-sandbox\""
        );
        assert_eq!(
            serde_json::from_str::<AssuranceTier>("\"api-provenance\"").unwrap(),
            AssuranceTier::ApiProvenance
        );
    }

    #[test]
    fn test_merkle_tree_sizes_0_through_13_and_proofs() {
        // Empty tree uses dedicated empty domain hash.
        assert_eq!(
            compute_merkle_root_sha384(&[]),
            sha384_bytes(b"noldor/empty-merkle/v1")
        );
        assert!(compute_merkle_proof(&[], 0).is_err());

        // Exhaustively verify EVERY size 1..=13 (covering odd, even, powers of 2, and non-powers of 2)
        // and EVERY leaf index 0..size.
        for size in 1..=13usize {
            let leaves: Vec<[u8; 48]> = (0..size)
                .map(|i| {
                    let entry = make_turn_entry(
                        (i + 1) as u64,
                        format!("{{\"prompt\":\"req-{size}-{i}\"}}").as_bytes(),
                        format!("{{\"output\":\"resp-{size}-{i}\"}}").as_bytes(),
                    );
                    compute_turn_leaf_sha384(&entry.leaf)
                })
                .collect();

            let root = compute_merkle_root_sha384(&leaves);
            if size == 1 {
                assert_eq!(root, leaves[0], "single-leaf tree root must equal leaf[0]");
            }
            assert!(
                compute_merkle_proof(&leaves, size).is_err(),
                "out-of-bounds leaf index must fail for size={size}"
            );

            for (idx, leaf) in leaves.iter().enumerate() {
                let proof = compute_merkle_proof(&leaves, idx)
                    .unwrap_or_else(|e| panic!("proof failed for size={size}, idx={idx}: {e}"));
                assert_eq!(proof.leaf_index, idx);
                assert_eq!(proof.total_leaves, size);
                assert!(
                    verify_merkle_proof(leaf, &proof, &root),
                    "Merkle proof failed verification for size={size}, idx={idx}"
                );
            }
        }

        // CVE-2012-2459 guard: [A, B, C] MUST NOT collide with [A, B, C, C].
        let l0 = sha384_bytes(b"leaf-a");
        let l1 = sha384_bytes(b"leaf-b");
        let l2 = sha384_bytes(b"leaf-c");
        assert_ne!(
            compute_merkle_root_sha384(&[l0, l1, l2]),
            compute_merkle_root_sha384(&[l0, l1, l2, l2]),
            "odd-node promotion must prevent trailing-leaf duplication collisions"
        );
    }

    #[test]
    fn test_merkle_proof_rejects_tampering() {
        let leaves: Vec<[u8; 48]> = (0..7usize)
            .map(|i| {
                let entry = make_turn_entry(
                    (i + 1) as u64,
                    format!("req-{i}").as_bytes(),
                    format!("resp-{i}").as_bytes(),
                );
                compute_turn_leaf_sha384(&entry.leaf)
            })
            .collect();
        let root = compute_merkle_root_sha384(&leaves);
        let proof = compute_merkle_proof(&leaves, 3).expect("proof for idx 3 of 7");
        assert!(verify_merkle_proof(&leaves[3], &proof, &root));

        // 1. Tampered leaf
        let mut bad_leaf = leaves[3];
        bad_leaf[0] ^= 0x01;
        assert!(!verify_merkle_proof(&bad_leaf, &proof, &root));

        // 2. Tampered sibling hash
        let mut bad_sibling = proof.clone();
        let mut sib_bytes = decode_sha384_hex(&bad_sibling.steps[0].sibling_sha384_hex).unwrap();
        sib_bytes[47] ^= 0x80;
        bad_sibling.steps[0].sibling_sha384_hex = hex::encode(sib_bytes);
        assert!(!verify_merkle_proof(&leaves[3], &bad_sibling, &root));

        // 3. Flipped sibling orientation
        let mut bad_orient = proof.clone();
        bad_orient.steps[0].sibling_is_left = !bad_orient.steps[0].sibling_is_left;
        assert!(!verify_merkle_proof(&leaves[3], &bad_orient, &root));

        // 4. Tampered root
        let mut bad_root = root;
        bad_root[12] ^= 0xff;
        assert!(!verify_merkle_proof(&leaves[3], &proof, &bad_root));

        // 5. Wrong leaf_index / total_leaves
        let mut bad_index = proof.clone();
        bad_index.leaf_index = 2;
        assert!(!verify_merkle_proof(&leaves[3], &bad_index, &root));

        let mut bad_total_short = proof.clone();
        bad_total_short.total_leaves = 4;
        assert!(!verify_merkle_proof(&leaves[3], &bad_total_short, &root));

        let mut bad_total_tall = proof.clone();
        bad_total_tall.total_leaves = 9;
        assert!(!verify_merkle_proof(&leaves[3], &bad_total_tall, &root));

        // Promoted rightmost leaf (idx 6 of 7) MUST reject total_leaves=8 (where idx 6 is not promoted).
        let proof_last = compute_merkle_proof(&leaves, 6).expect("proof for idx 6 of 7");
        assert!(verify_merkle_proof(&leaves[6], &proof_last, &root));
        let mut bad_total_last = proof_last;
        bad_total_last.total_leaves = 8;
        assert!(!verify_merkle_proof(&leaves[6], &bad_total_last, &root));

        // 6. Extra trailing step / truncated steps
        let mut extra_step = proof.clone();
        extra_step.steps.push(MerkleProofStep {
            sibling_sha384_hex: hex::encode([0u8; 48]),
            sibling_is_left: false,
        });
        assert!(!verify_merkle_proof(&leaves[3], &extra_step, &root));

        let mut short_steps = proof.clone();
        short_steps.steps.pop();
        assert!(!verify_merkle_proof(&leaves[3], &short_steps, &root));

        // 7. Non-canonical uppercase hex in sibling step
        let mut upper_step = proof.clone();
        upper_step.steps[0].sibling_sha384_hex =
            upper_step.steps[0].sibling_sha384_hex.to_ascii_uppercase();
        assert!(!verify_merkle_proof(&leaves[3], &upper_step, &root));
    }

    #[test]
    fn test_signed_summary_receipt_sign_verify_and_tamper_checks() {
        let kp1 = PqDualKeypair::generate().expect("generate keypair 1");
        let kp2 = PqDualKeypair::generate().expect("generate keypair 2");
        let vk1 = kp1.verifying_key();
        let vk2 = kp2.verifying_key();

        let entry = make_turn_entry(1, b"{\"input\":\"hello\"}", b"{\"output\":\"world\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);

        // 1. Valid sign + verify with embedded text + JSON round-trip.
        let payload = make_sample_summary(1, root, Some("hello prompt"), Some("world output"));
        let signed = SignedSummaryReceipt::sign(payload.clone(), &kp1).expect("sign summary");

        let verified = signed.verify(Some(&vk1)).expect("verify pinned vk");
        assert_eq!(verified.verifier_fingerprint_sha384, vk1.fingerprint_sha384_hex());
        assert_eq!(verified.merkle_root_sha384, root);
        assert_eq!(verified.merkle_root_sha384_hex(), hex::encode(root));

        let json = serde_json::to_vec(&signed).expect("serialize SignedSummaryReceipt");
        let parsed: SignedSummaryReceipt =
            serde_json::from_slice(&json).expect("deserialize SignedSummaryReceipt");
        assert_eq!(parsed.verify(None).expect("verify unpinned"), verified);

        // 2. Domain separation: signature MUST NOT verify against raw JSON (single-turn domain).
        let raw_json = serde_json::to_vec(&signed.payload).unwrap();
        assert_eq!(raw_json[0], b'{');
        assert!(
            vk1.verify(
                &raw_json,
                &PqDualSignature {
                    mldsa87_sig_hex: signed.mldsa87_sig_hex.clone(),
                    slhdsa_sha2_256f_sig_hex: signed.slhdsa_sha2_256f_sig_hex.clone(),
                },
            )
            .is_err(),
            "summary signature must NOT verify against raw JSON payload"
        );

        // 3. Wrong pinned verifier pubkey MUST fail.
        assert!(signed.verify(Some(&vk2)).is_err());

        // 4. Tampered payload field MUST fail.
        let mut tampered_field = signed.clone();
        tampered_field.payload.turns_count = 2;
        assert!(tampered_field.verify(Some(&vk1)).is_err());

        let mut tampered_tier = signed.clone();
        tampered_tier.payload.assurance_tier = AssuranceTier::ApiProvenance;
        assert!(tampered_tier.verify(Some(&vk1)).is_err());

        // 5. Tampered ML-DSA-87 or SLH-DSA signature MUST fail.
        let mut tampered_mldsa = signed.clone();
        let mut bytes = hex::decode(&tampered_mldsa.mldsa87_sig_hex).unwrap();
        bytes[0] ^= 0x01;
        tampered_mldsa.mldsa87_sig_hex = hex::encode(bytes);
        assert!(tampered_mldsa.verify(Some(&vk1)).is_err());

        let mut tampered_slh = signed.clone();
        let mut slh_bytes = hex::decode(&tampered_slh.slhdsa_sha2_256f_sig_hex).unwrap();
        slh_bytes[0] ^= 0x01;
        tampered_slh.slhdsa_sha2_256f_sig_hex = hex::encode(slh_bytes);
        assert!(tampered_slh.verify(Some(&vk1)).is_err());

        // 6. Wrong protocol (even validly re-signed!) MUST fail.
        let mut wrong_proto = payload.clone();
        wrong_proto.protocol = "noldor-cnsa2-v1".to_string();
        let signed_wrong_proto = SignedSummaryReceipt::sign(wrong_proto, &kp1).unwrap();
        assert!(signed_wrong_proto.verify(Some(&vk1)).is_err());

        // 7. Mismatched initial_prompt_text vs initial_prompt_sha384 (even validly re-signed!) MUST fail.
        let mut bad_prompt = payload.clone();
        bad_prompt.initial_prompt_text = Some("different prompt".to_string());
        let signed_bad_prompt = SignedSummaryReceipt::sign(bad_prompt, &kp1).unwrap();
        assert!(signed_bad_prompt.verify(Some(&vk1)).is_err());

        // 8. Mismatched final_output_text vs final_output_sha384 (even validly re-signed!) MUST fail.
        let mut bad_output = payload.clone();
        bad_output.final_output_text = Some("different output".to_string());
        let signed_bad_output = SignedSummaryReceipt::sign(bad_output, &kp1).unwrap();
        assert!(signed_bad_output.verify(Some(&vk1)).is_err());

        // 9. Malformed transcript_merkle_root_sha384 (even validly re-signed!) MUST fail.
        let mut bad_root_hex = payload;
        bad_root_hex.transcript_merkle_root_sha384 = "not-a-valid-sha384".to_string();
        let signed_bad_root = SignedSummaryReceipt::sign(bad_root_hex, &kp1).unwrap();
        assert!(signed_bad_root.verify(Some(&vk1)).is_err());

        // 10. Zero-retention hash-only receipt (text fields omitted / None) verifies cleanly.
        let hash_only_payload = make_sample_summary(1, root, None, None);
        let signed_hash_only = SignedSummaryReceipt::sign(hash_only_payload, &kp1).unwrap();
        assert_eq!(signed_hash_only.verify(Some(&vk1)).unwrap(), verified);
    }

    #[test]
    fn test_encrypted_audit_archive_roundtrip_tamper_and_private_files() {
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.anthropic.com".to_string(),
            conn_id: 42,
            turns: vec![
                make_turn_entry(1, b"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", b"{\"content\":\"hello\"}"),
                make_turn_entry(2, b"{\"messages\":[{\"role\":\"user\",\"content\":\"next\"}]}", b"{\"content\":\"done\"}"),
            ],
        };

        let key = generate_audit_key().expect("generate key");
        let wrong_key = generate_audit_key().expect("generate wrong key");
        assert_ne!(&*key, &*wrong_key);

        let ct1 = encrypt_audit_archive(&archive, &key).expect("encrypt 1");
        let ct2 = encrypt_audit_archive(&archive, &key).expect("encrypt 2");
        assert_eq!(&ct1[..8], AUDIT_ENC_MAGIC);
        assert_ne!(ct1, ct2, "fresh random AES-GCM nonces must produce distinct ciphertexts");

        let decrypted = decrypt_audit_archive(&ct1, &key).expect("decrypt valid");
        assert_eq!(decrypted, archive);

        // Wrong key MUST fail.
        assert!(decrypt_audit_archive(&ct1, &wrong_key).is_err());

        // Tampered magic MUST fail.
        let mut bad_magic = ct1.clone();
        bad_magic[0] ^= 0x01;
        assert!(decrypt_audit_archive(&bad_magic, &key).is_err());

        // Tampered nonce MUST fail.
        let mut bad_nonce = ct1.clone();
        bad_nonce[8] ^= 0x01;
        assert!(decrypt_audit_archive(&bad_nonce, &key).is_err());

        // Tampered ciphertext / GCM tag MUST fail.
        let mut bad_ct = ct1.clone();
        let last = bad_ct.len() - 1;
        bad_ct[last] ^= 0x01;
        assert!(decrypt_audit_archive(&bad_ct, &key).is_err());

        // Truncated ciphertext MUST fail.
        assert!(decrypt_audit_archive(&ct1[..20], &key).is_err());

        // Disk write/read round-trip with 0o600 enforcement on Unix.
        let dir = TestTempDir::new("audit-files");
        let enc_path = dir.path().join("audit.enc");
        let key_path = dir.path().join("audit.key");

        write_encrypted_audit_files(&archive, &enc_path, &key_path)
            .expect("write encrypted audit files");

        let loaded_key = read_audit_key_file(&key_path).expect("read audit key file");
        let loaded_ct = fs::read(&enc_path).expect("read audit.enc");
        let loaded_archive = decrypt_audit_archive(&loaded_ct, &loaded_key)
            .expect("decrypt audit.enc with audit.key");
        assert_eq!(loaded_archive, archive);

        // Distinct path guard.
        assert!(write_encrypted_audit_files(&archive, &enc_path, &enc_path).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let enc_mode = fs::metadata(&enc_path).unwrap().permissions().mode() & 0o777;
            let key_mode = fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(enc_mode, 0o600, "audit.enc MUST be 0o600");
            assert_eq!(key_mode, 0o600, "audit.key MUST be 0o600");

            // Symlink refusal on both read and write.
            let link_path = dir.path().join("audit-key.link");
            std::os::unix::fs::symlink(&key_path, &link_path).expect("create symlink");
            assert!(read_audit_key_file(&link_path).is_err());
            assert!(write_encrypted_audit_files(&archive, &enc_path, &link_path).is_err());

            // Overly permissive key file (0o644) MUST be rejected.
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(read_audit_key_file(&key_path).is_err());
        }
    }

    #[test]
    fn test_reveal_turns_and_verify_selective_all_and_forgeries() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();
        let other_vk = PqDualKeypair::generate().unwrap().verifying_key();

        // Include a binary (non-UTF-8) turn body to verify bit-exact base64 verification & utf8=None.
        let binary_req: &[u8] = &[0x1f, 0x8b, 0x08, 0x00, 0xff, 0xfe, 0x01, 0x02];
        let turns = vec![
            make_turn_entry(1, b"{\"turn\":1,\"msg\":\"alpha\"}", b"{\"reply\":\"one\"}"),
            make_turn_entry(2, binary_req, b"{\"reply\":\"two\"}"),
            make_turn_entry(3, b"{\"turn\":3,\"msg\":\"gamma\"}", b"{\"reply\":\"three\"}"),
            make_turn_entry(4, b"{\"turn\":4,\"msg\":\"delta\"}", b"{\"reply\":\"four\"}"),
            make_turn_entry(5, b"{\"turn\":5,\"msg\":\"epsilon\"}", b"{\"reply\":\"five\"}"),
        ];
        let leaves: Vec<[u8; 48]> = turns
            .iter()
            .map(|e| compute_turn_leaf_sha384(&e.leaf))
            .collect();
        let root = compute_merkle_root_sha384(&leaves);

        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 7,
            turns,
        };
        let summary = SignedSummaryReceipt::sign(
            make_sample_summary(5, root, None, None),
            &kp,
        )
        .expect("sign summary");

        // 1. Selective reveal of turns 2 (binary) and 5 (odd promoted rightmost leaf).
        let selective = reveal_turns_from_archive(&summary, &archive, &[2, 5])
            .expect("reveal turns 2 and 5");
        assert_eq!(selective.protocol, REVEAL_BUNDLE_PROTOCOL);
        assert_eq!(selective.revealed_turns.len(), 2);
        assert_eq!(selective.revealed_turns[0].leaf.turn_index, 2);
        assert_eq!(selective.revealed_turns[0].merkle_proof.leaf_index, 1);
        assert!(selective.revealed_turns[0].request_body_utf8.is_none());
        assert_eq!(
            selective.revealed_turns[0].response_body_utf8.as_deref(),
            Some("{\"reply\":\"two\"}")
        );
        assert_eq!(selective.revealed_turns[1].leaf.turn_index, 5);
        assert_eq!(selective.revealed_turns[1].merkle_proof.leaf_index, 4);
        assert_eq!(
            verify_revealed_turns(&summary, &selective, Some(&vk)).expect("verify selective"),
            2
        );

        // 2. Reveal ALL turns when `turn_indices` is empty.
        let all = reveal_turns_from_archive(&summary, &archive, &[]).expect("reveal all");
        assert_eq!(all.revealed_turns.len(), 5);
        assert_eq!(
            verify_revealed_turns(&summary, &all, Some(&vk)).expect("verify all"),
            5
        );

        // 3. Missing requested turn_index fails in reveal_turns_from_archive.
        assert!(reveal_turns_from_archive(&summary, &archive, &[99]).is_err());

        // 4. Tampered revealed request_body_b64 MUST be rejected.
        let mut bad_req = selective.clone();
        bad_req.revealed_turns[1].request_body_b64 = base64_encode(b"forged request");
        bad_req.revealed_turns[1].request_body_utf8 = Some("forged request".to_string());
        assert!(verify_revealed_turns(&summary, &bad_req, Some(&vk)).is_err());

        // 5. Tampered revealed response_body_b64 MUST be rejected.
        let mut bad_resp = selective.clone();
        bad_resp.revealed_turns[1].response_body_b64 = base64_encode(b"forged response");
        bad_resp.revealed_turns[1].response_body_utf8 = Some("forged response".to_string());
        assert!(verify_revealed_turns(&summary, &bad_resp, Some(&vk)).is_err());

        // 6. Spoofed request_body_utf8 / response_body_utf8 (mismatching valid b64) MUST be rejected!
        let mut spoofed_req_utf8 = selective.clone();
        spoofed_req_utf8.revealed_turns[1].request_body_utf8 = Some("spoofed preview".to_string());
        assert!(verify_revealed_turns(&summary, &spoofed_req_utf8, Some(&vk)).is_err());

        let mut spoofed_resp_utf8 = selective.clone();
        spoofed_resp_utf8.revealed_turns[0].response_body_utf8 = Some("spoofed reply".to_string());
        assert!(verify_revealed_turns(&summary, &spoofed_resp_utf8, Some(&vk)).is_err());

        // 7. Forged Merkle proof step MUST be rejected.
        let mut forged_proof = selective.clone();
        let mut sib = decode_sha384_hex(
            &forged_proof.revealed_turns[0].merkle_proof.steps[0].sibling_sha384_hex,
        )
        .unwrap();
        sib[0] ^= 0x42;
        forged_proof.revealed_turns[0].merkle_proof.steps[0].sibling_sha384_hex =
            hex::encode(sib);
        assert!(verify_revealed_turns(&summary, &forged_proof, Some(&vk)).is_err());

        // 8. Forged total_leaves (mismatching signed summary.payload.turns_count) MUST be rejected.
        let mut forged_total = selective.clone();
        forged_total.revealed_turns[0].merkle_proof.total_leaves = 6;
        assert!(verify_revealed_turns(&summary, &forged_total, Some(&vk)).is_err());

        // 9. Duplicate leaf_index in bundle MUST be rejected.
        let mut dup_leaf = selective.clone();
        let dup_turn = dup_leaf.revealed_turns[0].clone();
        dup_leaf.revealed_turns.push(dup_turn);
        assert!(verify_revealed_turns(&summary, &dup_leaf, Some(&vk)).is_err());

        // 9. Empty revealed_turns MUST be rejected.
        let mut empty_bundle = selective.clone();
        empty_bundle.revealed_turns.clear();
        assert!(verify_revealed_turns(&summary, &empty_bundle, Some(&vk)).is_err());

        // 10. Wrong bundle protocol / root / pinned verifier pubkey MUST be rejected.
        let mut wrong_proto = selective.clone();
        wrong_proto.protocol = "noldor-reveal-v2".to_string();
        assert!(verify_revealed_turns(&summary, &wrong_proto, Some(&vk)).is_err());

        let mut wrong_root = selective.clone();
        wrong_root.summary_merkle_root_sha384 = hex::encode([0xaa; 48]);
        assert!(verify_revealed_turns(&summary, &wrong_root, Some(&vk)).is_err());

        assert!(verify_revealed_turns(&summary, &selective, Some(&other_vk)).is_err());

        // 11. Tampered archive body fails inside reveal_turns_from_archive.
        let mut bad_archive = archive;
        bad_archive.turns[0].request_body_zstd_b64 =
            base64_encode(&zstd::encode_all(b"tampered".as_slice(), 3).unwrap());
        assert!(reveal_turns_from_archive(&summary, &bad_archive, &[1]).is_err());
    }

    #[test]
    fn test_verify_fails_closed_on_integrity_and_tier_invariants() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let base = make_sample_summary(1, root, None, None);

        // Baseline valid PureInference receipt passes both verify_signature_and_digests_only and verify.
        let signed_ok = SignedSummaryReceipt::sign(base.clone(), &kp).unwrap();
        assert!(signed_ok.verify_signature_and_digests_only(Some(&vk)).is_ok());
        assert!(signed_ok.verify(Some(&vk)).is_ok());

        // 1. turns_count == 0 (even validly re-signed with ApiProvenance) MUST fail verify(),
        //    while verify_signature_and_digests_only() still passes.
        let mut zero_turns = base.clone();
        zero_turns.turns_count = 0;
        zero_turns.assurance_tier = AssuranceTier::ApiProvenance;
        let signed_zero = SignedSummaryReceipt::sign(zero_turns, &kp).unwrap();
        assert!(signed_zero.verify_signature_and_digests_only(Some(&vk)).is_ok());
        assert!(signed_zero.verify(Some(&vk)).is_err());

        // 2. anti_body_tamper_ok == false MUST fail verify().
        let mut bad_tamper = base.clone();
        bad_tamper.anti_body_tamper_ok = false;
        bad_tamper.assurance_tier = AssuranceTier::ApiProvenance;
        let signed_bad_tamper = SignedSummaryReceipt::sign(bad_tamper, &kp).unwrap();
        assert!(signed_bad_tamper.verify(Some(&vk)).is_err());

        // 3. chain_verified == false MUST fail verify().
        let mut bad_chain = base.clone();
        bad_chain.chain_verified = false;
        bad_chain.assurance_tier = AssuranceTier::ApiProvenance;
        let signed_bad_chain = SignedSummaryReceipt::sign(bad_chain, &kp).unwrap();
        assert!(signed_bad_chain.verify(Some(&vk)).is_err());

        // 4. Spoofed PureInference invariants (all validly re-signed) MUST fail verify():
        //    a) unknown host
        let mut unknown_host = base.clone();
        unknown_host.host = "evil.example.com".to_string();
        assert!(
            SignedSummaryReceipt::sign(unknown_host, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    b) pure_single_user_turn == false
        let mut not_single_user = base.clone();
        not_single_user.pure_single_user_turn = false;
        assert!(
            SignedSummaryReceipt::sign(not_single_user, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    c) all_turns_completed_2xx == false
        let mut non_2xx = base.clone();
        non_2xx.all_turns_completed_2xx = false;
        assert!(
            SignedSummaryReceipt::sign(non_2xx, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    d) turns_count != 1
        let mut multi_turn_pure = base.clone();
        multi_turn_pure.turns_count = 2;
        assert!(
            SignedSummaryReceipt::sign(multi_turn_pure, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    e) strict_anti_forcing_ok == false
        let mut no_anti_forcing = base.clone();
        no_anti_forcing.strict_anti_forcing_ok = false;
        assert!(
            SignedSummaryReceipt::sign(no_anti_forcing, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        //    f) had_session_abort_or_error == true
        let mut had_abort = base.clone();
        had_abort.had_session_abort_or_error = true;
        assert!(
            SignedSummaryReceipt::sign(had_abort, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // 5. Spoofed PinnedSandbox with non-hex / short / missing repo_commit_sha MUST fail verify().
        for bad_commit in [None, Some("fake"), Some("deadbeef"), Some("sha256:short")] {
            let mut bad_pinned = base.clone();
            bad_pinned.turns_count = 2;
            bad_pinned.pure_single_user_turn = false;
            bad_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
            bad_pinned.repo_commit_sha = bad_commit.map(str::to_owned);
            assert!(
                SignedSummaryReceipt::sign(bad_pinned, &kp)
                    .unwrap()
                    .verify(Some(&vk))
                    .is_err(),
                "PinnedSandbox with repo_commit_sha={bad_commit:?} MUST fail verify()"
            );
        }

        // Valid PinnedSandbox with 40-hex SHA-1 and OCI sha256 digest MUST pass verify().
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
        let valid_oci = format!("sha256:{}", "ef".repeat(32));
        for good_commit in [valid_sha1, valid_oci.as_str()] {
            let mut good_pinned = base.clone();
            good_pinned.turns_count = 2;
            good_pinned.pure_single_user_turn = false;
            good_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
            good_pinned.repo_commit_sha = Some(good_commit.to_string());
            assert!(
                SignedSummaryReceipt::sign(good_pinned, &kp)
                    .unwrap()
                    .verify(Some(&vk))
                    .is_ok()
            );
        }

        // 6. Malformed server_cert_leaf_sha384, account_nullifier_sha384, or tee_attestation
        //    MUST fail even verify_signature_and_digests_only().
        let mut bad_cert = base.clone();
        bad_cert.server_cert_leaf_sha384 = "not-sha384".to_string();
        assert!(
            SignedSummaryReceipt::sign(bad_cert, &kp)
                .unwrap()
                .verify_signature_and_digests_only(Some(&vk))
                .is_err()
        );

        let mut bad_nullifier = base.clone();
        bad_nullifier.account_nullifier_sha384 = Some("BAD-HEX".to_string());
        assert!(
            SignedSummaryReceipt::sign(bad_nullifier, &kp)
                .unwrap()
                .verify_signature_and_digests_only(Some(&vk))
                .is_err()
        );

        let mut bad_tee = base;
        bad_tee.tee_attestation = Some(crate::tee::TeeAttestationBundle::IntelTdx {
            quote_b64: "not-valid-base64!!!".to_string(),
            collateral_json: None,
            measurement_hex: "00".repeat(48),
            binding_sha384_hex: "11".repeat(48),
        });
        assert!(
            SignedSummaryReceipt::sign(bad_tee, &kp)
                .unwrap()
                .verify_signature_and_digests_only(Some(&vk))
                .is_err()
        );
    }

    #[test]
    fn test_decrypt_audit_archive_rejects_oversized_ciphertext() {
        let key = generate_audit_key().expect("generate key");
        let oversized = vec![0u8; MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES + 1];
        let err = decrypt_audit_archive(&oversized, &key)
            .expect_err("ciphertext exceeding MAX_AUDIT_ARCHIVE_CIPHERTEXT_BYTES MUST fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("too large") || msg.contains("maximum"),
            "unexpected error for oversized ciphertext: {msg}"
        );
    }

    #[test]
    fn test_write_encrypted_audit_files_lexical_aliases_and_no_clobber_on_symlink() {
        let archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: 11,
            turns: vec![make_turn_entry(
                1,
                b"{\"input\":\"hello\"}",
                b"{\"output\":\"world\"}",
            )],
        };

        let dir = TestTempDir::new("aliases-and-no-clobber");
        let sub_dir = dir.path().join("sub");
        fs::create_dir_all(&sub_dir).expect("create sub dir");

        // Relative lexical alias (`./a.enc` vs `a.enc`) MUST be detected and rejected.
        assert!(
            paths_refer_to_same_target(
                Path::new("./noldor-nonexistent-alias-a.enc"),
                Path::new("noldor-nonexistent-alias-a.enc"),
            )
            .unwrap()
        );
        assert!(
            write_encrypted_audit_files(
                &archive,
                Path::new("./noldor-nonexistent-alias-a.enc"),
                Path::new("noldor-nonexistent-alias-a.enc"),
            )
            .is_err()
        );

        // Temp-dir lexical aliases (`dir/./a.enc` vs `dir/a.enc`, `dir/sub/../a.enc` vs `dir/a.enc`,
        // and `dir/missing/../a.enc` vs `dir/a.enc`) MUST all be detected and rejected.
        let plain = dir.path().join("a.enc");
        let dot_alias = dir.path().join(".").join("a.enc");
        let sub_parent_alias = dir.path().join("sub").join("..").join("a.enc");
        let missing_parent_alias = dir.path().join("missing-sub").join("..").join("a.enc");
        let distinct_key = dir.path().join("a.key");

        assert!(paths_refer_to_same_target(&dot_alias, &plain).unwrap());
        assert!(paths_refer_to_same_target(&sub_parent_alias, &plain).unwrap());
        assert!(paths_refer_to_same_target(&missing_parent_alias, &plain).unwrap());
        assert!(!paths_refer_to_same_target(&plain, &distinct_key).unwrap());

        assert!(write_encrypted_audit_files(&archive, &dot_alias, &plain).is_err());
        assert!(write_encrypted_audit_files(&archive, &sub_parent_alias, &plain).is_err());
        assert!(write_encrypted_audit_files(&archive, &missing_parent_alias, &plain).is_err());

        // Pre-existing `enc_path` MUST NOT be clobbered when `key_path` is a directory or symlink.
        let sentinel = b"PRE-EXISTING-ENCRYPTED-ARCHIVE-SENTINEL";
        write_private_file_atomic(&plain, sentinel).expect("write initial sentinel");
        assert_eq!(
            read_bounded_regular_file_nofollow(&plain, sentinel.len()).unwrap(),
            sentinel
        );
        // Bounded reader MUST reject file exceeding max_bytes by even 1 byte.
        assert!(read_bounded_regular_file_nofollow(&plain, sentinel.len() - 1).is_err());
        // Bounded reader MUST reject directories.
        assert!(read_bounded_regular_file_nofollow(&sub_dir, 1024).is_err());

        // Directory as key_path MUST fail without clobbering `plain`.
        assert!(write_encrypted_audit_files(&archive, &plain, &sub_dir).is_err());
        assert_eq!(
            fs::read(&plain).unwrap(),
            sentinel,
            "existing enc_path MUST NOT be clobbered when key_path is a directory"
        );

        #[cfg(unix)]
        {
            let target_file = dir.path().join("real-target.key");
            write_private_file_atomic(&target_file, b"untouched-target").unwrap();
            let symlink_key = dir.path().join("symlink.key");
            std::os::unix::fs::symlink(&target_file, &symlink_key).expect("create symlink");

            // Symlink as key_path MUST fail without clobbering pre-existing `plain` or symlink target.
            assert!(write_encrypted_audit_files(&archive, &plain, &symlink_key).is_err());
            assert_eq!(
                fs::read(&plain).unwrap(),
                sentinel,
                "existing enc_path MUST NOT be clobbered when key_path is a symlink"
            );
            assert_eq!(
                fs::read(&target_file).unwrap(),
                b"untouched-target",
                "symlink target MUST NOT be modified"
            );
            // Bounded nofollow reader MUST reject symlinks.
            assert!(read_bounded_regular_file_nofollow(&symlink_key, 1024).is_err());
        }

        // Verify no stray `.tmp-` staging files were left behind on error.
        for entry in fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".tmp-"),
                "stray temporary file left behind after failed audit write: {name}"
            );
        }
    }

    #[test]
    fn test_reveal_turns_from_archive_rejects_mismatched_conn_id_or_host() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let entry = make_turn_entry(1, b"{\"prompt\":\"alpha\"}", b"{\"reply\":\"beta\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let summary =
            SignedSummaryReceipt::sign(make_sample_summary(1, root, None, None), &kp).unwrap();

        let base_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: summary.payload.conn_id,
            turns: vec![entry],
        };

        // Matching conn_id & host (case-insensitive) succeeds.
        let mut upper_host_archive = base_archive.clone();
        upper_host_archive.host = "API.OPENAI.COM".to_string();
        let revealed = reveal_turns_from_archive(&summary, &upper_host_archive, &[1])
            .expect("case-insensitive host match should succeed");
        assert_eq!(verify_revealed_turns(&summary, &revealed, Some(&vk)).unwrap(), 1);

        // Mismatched conn_id MUST fail.
        let mut bad_conn = base_archive.clone();
        bad_conn.conn_id = summary.payload.conn_id + 1;
        let err = reveal_turns_from_archive(&summary, &bad_conn, &[1])
            .expect_err("mismatched archive.conn_id MUST fail");
        assert!(format!("{err:#}").contains("conn_id"));

        // Mismatched host MUST fail.
        let mut bad_host = base_archive;
        bad_host.host = "api.anthropic.com".to_string();
        let err = reveal_turns_from_archive(&summary, &bad_host, &[1])
            .expect_err("mismatched archive.host MUST fail");
        assert!(format!("{err:#}").contains("host"));

        // verify_revealed_turns MUST reject bundles with more turns than summary.payload.turns_count
        // BEFORE allocating seen_leaf_indices.
        let mut overfull = revealed;
        let dup = overfull.revealed_turns[0].clone();
        overfull.revealed_turns.push(dup);
        let err = verify_revealed_turns(&summary, &overfull, Some(&vk))
            .expect_err("overfull revealed_turns MUST fail");
        assert!(format!("{err:#}").contains("exceeding summary receipt turns_count"));
    }

    #[test]
    fn test_m5_verify_archive_merkle_root_leaf_only_and_rejections() {
        let kp = PqDualKeypair::generate().expect("generate keypair");

        let e1 = make_turn_entry(1, b"{\"msg\":\"one\"}", b"{\"out\":\"1\"}");
        let e2 = make_turn_entry(2, b"{\"msg\":\"two\"}", b"{\"out\":\"2\"}");
        let leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&e2.leaf),
        ];
        let root = compute_merkle_root_sha384(&leaves);
        let summary =
            SignedSummaryReceipt::sign(make_sample_summary(2, root, None, None), &kp).unwrap();

        // Corrupt compressed body payloads intentionally to prove verify_archive_merkle_root
        // NEVER decompresses request or response bodies.
        let mut leaf_only_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "API.OPENAI.COM".to_string(),
            conn_id: summary.payload.conn_id,
            turns: vec![e1.clone(), e2.clone()],
        };
        leaf_only_archive.turns[0].request_body_zstd_b64 = "!!!not-base64-or-zstd!!!".to_string();
        leaf_only_archive.turns[1].response_body_zstd_b64 = "!!!not-base64-or-zstd!!!".to_string();

        verify_archive_merkle_root(&summary, &leaf_only_archive)
            .expect("leaf-only Merkle root check must succeed without decompressing bodies");

        // Wrong summary protocol rejected.
        let mut bad_proto = summary.clone();
        bad_proto.payload.protocol = "noldor-other-v1".to_string();
        assert!(verify_archive_merkle_root(&bad_proto, &leaf_only_archive).is_err());

        // Wrong archive version rejected.
        let mut bad_ver = leaf_only_archive.clone();
        bad_ver.version = LOCAL_AUDIT_ARCHIVE_VERSION + 1;
        assert!(verify_archive_merkle_root(&summary, &bad_ver).is_err());

        // Mismatched conn_id rejected.
        let mut bad_conn = leaf_only_archive.clone();
        bad_conn.conn_id += 1;
        assert!(verify_archive_merkle_root(&summary, &bad_conn).is_err());

        // Mismatched host rejected.
        let mut bad_host = leaf_only_archive.clone();
        bad_host.host = "api.anthropic.com".to_string();
        assert!(verify_archive_merkle_root(&summary, &bad_host).is_err());

        // Empty archive rejected.
        let mut empty_archive = leaf_only_archive.clone();
        empty_archive.turns.clear();
        assert!(verify_archive_merkle_root(&summary, &empty_archive).is_err());

        // Turn count mismatch rejected.
        let mut short_archive = leaf_only_archive.clone();
        short_archive.turns.pop();
        assert!(verify_archive_merkle_root(&summary, &short_archive).is_err());

        // Duplicate turn_index rejected (even if Merkle root matches those duplicate leaves!).
        let mut dup_e2 = e2;
        dup_e2.leaf.turn_index = e1.leaf.turn_index;
        let dup_leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&dup_e2.leaf),
        ];
        let dup_root = compute_merkle_root_sha384(&dup_leaves);
        let dup_summary =
            SignedSummaryReceipt::sign(make_sample_summary(2, dup_root, None, None), &kp).unwrap();
        let dup_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: dup_summary.payload.conn_id,
            turns: vec![e1, dup_e2],
        };
        let err = verify_archive_merkle_root(&dup_summary, &dup_archive)
            .expect_err("duplicate turn_index MUST be rejected");
        assert!(format!("{err:#}").contains("duplicate turn_index"));

        // Tampered leaf / mismatched Merkle root rejected.
        let mut bad_leaf_archive = leaf_only_archive;
        bad_leaf_archive.turns[0].leaf.canonical_model = "tampered-model".to_string();
        assert!(verify_archive_merkle_root(&summary, &bad_leaf_archive).is_err());
    }

    #[test]
    fn test_l15_pinned_sandbox_nullifier_binding_and_case_insensitive_paths() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let entry = make_turn_entry(1, b"{\"input\":\"hi\"}", b"{\"output\":\"ok\"}");
        let root = compute_merkle_root_sha384(&[compute_turn_leaf_sha384(&entry.leaf)]);
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";

        let mut base_pinned = make_sample_summary(2, root, None, None);
        base_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
        base_pinned.repo_commit_sha = Some(valid_sha1.to_string());
        assert!(
            SignedSummaryReceipt::sign(base_pinned.clone(), &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_ok()
        );

        // PinnedSandbox MUST fail verify() if non-2xx, aborted, or anti-forcing failed.
        let mut non_2xx_pinned = base_pinned.clone();
        non_2xx_pinned.all_turns_completed_2xx = false;
        assert!(
            SignedSummaryReceipt::sign(non_2xx_pinned, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        let mut aborted_pinned = base_pinned.clone();
        aborted_pinned.had_session_abort_or_error = true;
        assert!(
            SignedSummaryReceipt::sign(aborted_pinned, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        let mut forced_pinned = base_pinned.clone();
        forced_pinned.strict_anti_forcing_ok = false;
        assert!(
            SignedSummaryReceipt::sign(forced_pinned, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // account_nullifier_sha384 requires BOTH task_id and nullifier_source in verify().
        let mut missing_task_id = base_pinned.clone();
        missing_task_id.task_id = None;
        assert!(
            SignedSummaryReceipt::sign(missing_task_id, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        let mut missing_source = base_pinned.clone();
        missing_source.nullifier_source = None;
        assert!(
            SignedSummaryReceipt::sign(missing_source, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_err()
        );

        // Receipt with account_nullifier_sha384=None and task_id/nullifier_source=None passes.
        let mut no_nullifier = base_pinned;
        no_nullifier.account_nullifier_sha384 = None;
        no_nullifier.task_id = None;
        no_nullifier.nullifier_source = None;
        assert!(
            SignedSummaryReceipt::sign(no_nullifier, &kp)
                .unwrap()
                .verify(Some(&vk))
                .is_ok()
        );

        // Case-insensitive collision detection on macOS/Windows prevents audit.enc vs AUDIT.ENC clobber.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let dir = TestTempDir::new("l15-case-collision");
            let lower = dir.path().join("audit.enc");
            let upper = dir.path().join("AUDIT.ENC");
            assert!(paths_refer_to_same_target(&lower, &upper).unwrap());
            let archive = LocalAuditArchive {
                version: LOCAL_AUDIT_ARCHIVE_VERSION,
                host: "api.openai.com".to_string(),
                conn_id: 7,
                turns: vec![entry],
            };
            assert!(
                write_encrypted_audit_files(&archive, &lower, &upper).is_err(),
                "audit.enc vs AUDIT.ENC must be rejected on macOS/Windows"
            );
        }
    }

    #[test]
    fn test_r2_m3_pinned_sandbox_requires_known_llm_host_and_reveal_dedup() {
        let kp = PqDualKeypair::generate().expect("generate keypair");
        let vk = kp.verifying_key();

        let e1 = make_turn_entry(1, b"{\"input\":\"a\"}", b"{\"output\":\"b\"}");
        let e2 = make_turn_entry(2, b"{\"input\":\"c\"}", b"{\"output\":\"d\"}");
        let leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&e2.leaf),
        ];
        let root = compute_merkle_root_sha384(&leaves);
        let valid_sha1 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";

        // 1. Unknown host + valid commit MUST downgrade to ApiProvenance in classify_assurance_tier.
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                true,
                true,
                true,
                false,
                "attacker-proxy.example.com",
                Some(valid_sha1),
            ),
            AssuranceTier::ApiProvenance
        );
        // Known LLM host + valid commit earns PinnedSandbox.
        assert_eq!(
            classify_assurance_tier(
                2,
                true,
                true,
                false,
                true,
                true,
                true,
                false,
                "api.anthropic.com",
                Some(valid_sha1),
            ),
            AssuranceTier::PinnedSandbox
        );

        // 2. SignedSummaryReceipt::verify MUST reject PinnedSandbox claiming an unknown host!
        let mut spoofed_pinned = make_sample_summary(2, root, None, None);
        spoofed_pinned.host = "attacker-proxy.example.com".to_string();
        spoofed_pinned.assurance_tier = AssuranceTier::PinnedSandbox;
        spoofed_pinned.repo_commit_sha = Some(valid_sha1.to_string());
        let err = SignedSummaryReceipt::sign(spoofed_pinned, &kp)
            .unwrap()
            .verify(Some(&vk))
            .expect_err("PinnedSandbox with unknown host MUST fail verify()");
        assert!(format!("{err:#}").contains("PinnedSandbox"));

        // 3. reveal_turns_from_archive delegates to verify_archive_merkle_root and rejects
        //    duplicate turn_index even when Merkle root matches those duplicate leaves.
        let mut dup_e2 = e2;
        dup_e2.leaf.turn_index = e1.leaf.turn_index;
        let dup_leaves = vec![
            compute_turn_leaf_sha384(&e1.leaf),
            compute_turn_leaf_sha384(&dup_e2.leaf),
        ];
        let dup_root = compute_merkle_root_sha384(&dup_leaves);
        let dup_summary =
            SignedSummaryReceipt::sign(make_sample_summary(2, dup_root, None, None), &kp).unwrap();
        let dup_archive = LocalAuditArchive {
            version: LOCAL_AUDIT_ARCHIVE_VERSION,
            host: "api.openai.com".to_string(),
            conn_id: dup_summary.payload.conn_id,
            turns: vec![e1, dup_e2],
        };
        let dup_err = reveal_turns_from_archive(&dup_summary, &dup_archive, &[1])
            .expect_err("reveal_turns_from_archive MUST reject duplicate turn_index");
        assert!(format!("{dup_err:#}").contains("duplicate turn_index"));

        // 4. StagedPrivateFile::commit atomically replaces files cleanly (parent FD opened pre-rename).
        let dir = TestTempDir::new("r2-commit-preopen");
        let p = dir.path().join("private.dat");
        write_private_file_atomic(&p, b"v1").expect("write v1");
        assert_eq!(fs::read(&p).unwrap(), b"v1");
        write_private_file_atomic(&p, b"v2-atomic").expect("write v2");
        assert_eq!(fs::read(&p).unwrap(), b"v2-atomic");
    }
}
