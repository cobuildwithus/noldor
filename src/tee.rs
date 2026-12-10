//! Cloud-agnostic Hardware TEE Attestation scaffolding for `noldor` (`v0.2.0`).
//!
//! Supports confidential-compute attestation metadata and cryptographic key-binding across:
//! - **Intel TDX** (`MRTD` 48-byte SHA-384 measurement + DCAP quote + optional PCCS collateral)
//! - **AMD SEV-SNP** (`MEASUREMENT` 48-byte SHA-384 launch digest + attestation report + optional VCEK cert chain)
//! - **AWS Nitro Enclaves** (`PCR0` 48-byte SHA-384 enclave image measurement + COSE_Sign1 document)
//!
//! # Security Model (Fail-Closed)
//!
//! - Standard bare-metal / $5 VPS / local Verifiers use [`NoopTeeAttester`], which returns
//!   `Ok(None)` and adds zero overhead or wire changes to the PQ transport handshake.
//! - Clients that do NOT pin a [`TeePolicyPin`] accept standard unattested Verifiers as before.
//! - Clients that DO enforce a [`TeePolicyPin`] call [`verify_tee_attestation_pin`], which
//!   **ALWAYS fails closed** when:
//!   1. No attestation bundle was presented (`TEE_ATTESTATION_MISSING`),
//!   2. The bundle is malformed or fails backend / measurement / key-binding validation, OR
//!   3. No hardware root-of-trust quote verification backend is enabled in this build
//!      (`TEE_CRYPTO_VERIFY_UNSUPPORTED`).
//!
//! Structural metadata matching NEVER substitutes for cryptographic hardware root-of-trust
//! signature verification over the quote / report / COSE_Sign1 document.

use std::fmt;
use std::str::FromStr;

use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha384};
use subtle::ConstantTimeEq as _;

/// Domain separation tag for the deterministic SHA-384 TEE key-binding digest embedded into
/// hardware attestation `REPORTDATA` / `user_data` fields.
pub const TEE_KEY_BINDING_DOMAIN: &[u8] = b"noldor/tee-key-binding/v1\0";

/// Maximum permitted decoded byte length for a raw hardware attestation payload (`256 KiB`).
pub const MAX_TEE_PAYLOAD_BYTES: usize = 256 * 1024;

/// Maximum encoded RFC 4648 standard Base64 character length corresponding to [`MAX_TEE_PAYLOAD_BYTES`].
const MAX_TEE_PAYLOAD_B64_LEN: usize = MAX_TEE_PAYLOAD_BYTES.div_ceil(3) * 4;

/// Maximum permitted byte length for optional auxiliary collateral / certificate-chain fields (`512 KiB`).
pub const MAX_TEE_AUX_BYTES: usize = 512 * 1024;

/// Default maximum permitted attestation quote age in seconds (`5 minutes`).
pub const DEFAULT_MAX_ATTESTATION_AGE_SECS: u64 = 300;

/// Expected byte length of a SHA-384 digest / TEE enclave measurement (`48` bytes = `96` hex chars).
const SHA384_DIGEST_BYTES: usize = 48;

/// Expected hex string length of a SHA-384 digest / TEE enclave measurement (`96` hex chars).
const SHA384_HEX_LEN: usize = SHA384_DIGEST_BYTES * 2;

fn default_max_attestation_age_secs() -> u64 {
    DEFAULT_MAX_ATTESTATION_AGE_SECS
}

/// Supported vendor-neutral hardware TEE attestation backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum TeeBackend {
    /// Intel Trust Domain Extensions (TDX) DCAP quote (`MRTD`, 48-byte SHA-384).
    IntelTdx,
    /// AMD SEV-SNP confidential VM attestation report (`MEASUREMENT`, 48-byte SHA-384).
    AmdSevSnp,
    /// AWS Nitro Enclaves COSE_Sign1 attestation document (`PCR0`, 48-byte SHA-384).
    AwsNitro,
}

impl TeeBackend {
    /// Canonical lowercase kebab-case identifier for this TEE backend.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::IntelTdx => "intel-tdx",
            Self::AmdSevSnp => "amd-sev-snp",
            Self::AwsNitro => "aws-nitro",
        }
    }
}

impl fmt::Display for TeeBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TeeBackend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "intel-tdx" => Ok(Self::IntelTdx),
            "amd-sev-snp" => Ok(Self::AmdSevSnp),
            "aws-nitro" => Ok(Self::AwsNitro),
            other => bail!(
                "unsupported TEE backend {other:?} (expected one of: intel-tdx, amd-sev-snp, aws-nitro)"
            ),
        }
    }
}

/// Vendor-neutral hardware TEE attestation bundle carried optionally on the Verifier handshake
/// or receipts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "kebab-case")]
pub enum TeeAttestationBundle {
    /// Intel TDX DCAP quote bundle.
    IntelTdx {
        /// Standard RFC 4648 Base64-encoded TDX DCAP quote (`<= 256 KiB` decoded).
        quote_b64: String,
        /// Optional PCCS/DCAP quote verification collateral serialized as JSON.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        collateral_json: Option<String>,
        /// 96-char hex SHA-384 `MRTD` measurement.
        measurement_hex: String,
        /// 96-char hex SHA-384 key-binding digest embedded into `REPORTDATA[0..48]`.
        binding_sha384_hex: String,
    },
    /// AMD SEV-SNP attestation report bundle.
    AmdSevSnp {
        /// Standard RFC 4648 Base64-encoded SEV-SNP attestation report (`<= 256 KiB` decoded).
        report_b64: String,
        /// Optional PEM-encoded VCEK/ASK/ARK certificate chain.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cert_chain_pem: Option<String>,
        /// 96-char hex SHA-384 launch `MEASUREMENT`.
        measurement_hex: String,
        /// 96-char hex SHA-384 key-binding digest embedded into `REPORT_DATA[0..48]`.
        binding_sha384_hex: String,
    },
    /// AWS Nitro Enclaves attestation document bundle.
    AwsNitro {
        /// Standard RFC 4648 Base64-encoded COSE_Sign1 Nitro attestation document (`<= 256 KiB` decoded).
        cose_sign1_b64: String,
        /// 96-char hex SHA-384 `PCR0` enclave image measurement.
        pcr0_hex: String,
        /// 96-char hex SHA-384 key-binding digest embedded into `user_data`.
        binding_sha384_hex: String,
    },
}

impl TeeAttestationBundle {
    /// Returns the [`TeeBackend`] variant of this bundle.
    pub fn backend(&self) -> TeeBackend {
        match self {
            Self::IntelTdx { .. } => TeeBackend::IntelTdx,
            Self::AmdSevSnp { .. } => TeeBackend::AmdSevSnp,
            Self::AwsNitro { .. } => TeeBackend::AwsNitro,
        }
    }

    /// Returns the enclave SHA-384 measurement hex string (`measurement_hex` or `pcr0_hex`).
    pub fn measurement_hex(&self) -> &str {
        match self {
            Self::IntelTdx {
                measurement_hex, ..
            }
            | Self::AmdSevSnp {
                measurement_hex, ..
            } => measurement_hex.as_str(),
            Self::AwsNitro { pcr0_hex, .. } => pcr0_hex.as_str(),
        }
    }

    /// Returns the 96-char SHA-384 key-binding digest hex string claimed by this bundle.
    pub fn binding_sha384_hex(&self) -> &str {
        match self {
            Self::IntelTdx {
                binding_sha384_hex, ..
            }
            | Self::AmdSevSnp {
                binding_sha384_hex, ..
            }
            | Self::AwsNitro {
                binding_sha384_hex, ..
            } => binding_sha384_hex.as_str(),
        }
    }

    /// Returns the raw Base64 attestation payload (`quote_b64`, `report_b64`, or `cose_sign1_b64`).
    pub fn payload_b64(&self) -> &str {
        match self {
            Self::IntelTdx { quote_b64, .. } => quote_b64.as_str(),
            Self::AmdSevSnp { report_b64, .. } => report_b64.as_str(),
            Self::AwsNitro { cose_sign1_b64, .. } => cose_sign1_b64.as_str(),
        }
    }

    /// Performs strict structural well-formedness checks on this bundle:
    /// - Non-empty strict RFC 4648 standard Base64 payload decoding to `1..=256 KiB`
    /// - Bounded, non-empty optional collateral / cert-chain fields (`<= 512 KiB`) when present
    /// - Strict 96-char hex SHA-384 `measurement_hex` / `pcr0_hex`
    /// - Strict 96-char hex SHA-384 `binding_sha384_hex`
    ///
    /// Note: this check validates syntax and bounds ONLY; it does NOT verify hardware signatures.
    pub fn validate_well_formed(&self) -> Result<()> {
        let (payload_field, payload_b64, measurement_field) = match self {
            Self::IntelTdx {
                quote_b64,
                collateral_json,
                ..
            } => {
                if let Some(collateral) = collateral_json {
                    validate_optional_aux_field(collateral, "collateral_json")?;
                }
                ("quote_b64", quote_b64.as_str(), "measurement_hex")
            }
            Self::AmdSevSnp {
                report_b64,
                cert_chain_pem,
                ..
            } => {
                if let Some(pem) = cert_chain_pem {
                    validate_optional_aux_field(pem, "cert_chain_pem")?;
                }
                ("report_b64", report_b64.as_str(), "measurement_hex")
            }
            Self::AwsNitro { cose_sign1_b64, .. } => ("cose_sign1_b64", cose_sign1_b64.as_str(), "pcr0_hex"),
        };

        let decoded = decode_strict_base64_bounded(payload_b64, payload_field)?;
        if decoded.is_empty() {
            bail!("TEE attestation {payload_field} must decode to at least 1 byte");
        }
        let _ = decode_sha384_hex(self.measurement_hex(), measurement_field)?;
        let _ = decode_sha384_hex(self.binding_sha384_hex(), "binding_sha384_hex")?;
        Ok(())
    }
}

/// Client-side hardware TEE attestation pin policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeePolicyPin {
    /// Optional expected hardware TEE backend (`None` permits any supported backend whose
    /// measurement matches `expected_measurement_hex`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<TeeBackend>,
    /// Canonical lowercase 96-char hex SHA-384 expected enclave measurement.
    pub expected_measurement_hex: String,
    /// Maximum tolerated attestation age in seconds.
    #[serde(default = "default_max_attestation_age_secs")]
    pub max_attestation_age_secs: u64,
}

impl TeePolicyPin {
    /// Validates a strict 96-char hex SHA-384 enclave measurement and constructs a [`TeePolicyPin`]
    /// with canonical lowercase `expected_measurement_hex` and [`DEFAULT_MAX_ATTESTATION_AGE_SECS`].
    pub fn parse_measurement(
        expected_measurement_hex: &str,
        backend: Option<TeeBackend>,
    ) -> Result<Self> {
        let bytes = decode_sha384_hex(expected_measurement_hex, "expected_measurement_hex")?;
        Ok(Self {
            backend,
            expected_measurement_hex: hex::encode(bytes),
            max_attestation_age_secs: DEFAULT_MAX_ATTESTATION_AGE_SECS,
        })
    }
}

/// Computes the deterministic 48-byte SHA-384 TEE key-binding digest:
///
/// `SHA-384(TEE_KEY_BINDING_DOMAIN || u64_be(len(vk_fp_lower)) || vk_fp_lower || u64_be(len(nullifier_epoch)) || nullifier_epoch || u64_be(len(policy_hash_lower)) || policy_hash_lower || nonce_tag [|| nonce])`
///
/// where `nonce_tag` is `0x00` when `nonce` is `None`, or `0x01` followed by the 32-byte `nonce`
/// when `Some`.
///
/// This digest cryptographically binds a Verifier's dual post-quantum signing key fingerprint,
/// anti-Sybil nullifier epoch, active policy hash, and optional per-session 32-byte nonce into the
/// enclave hardware's `REPORTDATA` / `user_data` field without delimiter ambiguity.
pub fn compute_tee_key_binding_sha384(
    vk_fingerprint_sha384_hex: &str,
    nullifier_epoch: &str,
    policy_hash_sha384_hex: &str,
    nonce: Option<&[u8; 32]>,
) -> [u8; 48] {
    let vk_fp_lower = vk_fingerprint_sha384_hex.to_ascii_lowercase();
    let policy_hash_lower = policy_hash_sha384_hex.to_ascii_lowercase();

    let mut hasher = Sha384::new();
    hasher.update(TEE_KEY_BINDING_DOMAIN);
    hasher.update((vk_fp_lower.len() as u64).to_be_bytes());
    hasher.update(vk_fp_lower.as_bytes());
    hasher.update((nullifier_epoch.len() as u64).to_be_bytes());
    hasher.update(nullifier_epoch.as_bytes());
    hasher.update((policy_hash_lower.len() as u64).to_be_bytes());
    hasher.update(policy_hash_lower.as_bytes());
    match nonce {
        None => hasher.update([0u8]),
        Some(n) => {
            hasher.update([1u8]);
            hasher.update(n);
        }
    }

    let digest = hasher.finalize();
    let mut out = [0u8; 48];
    out.copy_from_slice(&digest);
    out
}

/// Returns the canonical lowercase 96-char hex encoding of [`compute_tee_key_binding_sha384`].
pub fn compute_tee_key_binding_hex(
    vk_fingerprint_sha384_hex: &str,
    nullifier_epoch: &str,
    policy_hash_sha384_hex: &str,
    nonce: Option<&[u8; 32]>,
) -> String {
    hex::encode(compute_tee_key_binding_sha384(
        vk_fingerprint_sha384_hex,
        nullifier_epoch,
        policy_hash_sha384_hex,
        nonce,
    ))
}

/// Pluggable hardware TEE attestation provider implemented by confidential-compute Verifiers.
pub trait TeeAttester: Send + Sync {
    /// Returns the active [`TeeBackend`], or `None` when running without hardware TEE attestation.
    fn backend(&self) -> Option<TeeBackend>;

    /// Produces an optional hardware [`TeeAttestationBundle`] binding `binding_sha384` (and an
    /// optional 32-byte freshness nonce) into hardware `REPORTDATA` / `user_data`.
    fn attest(
        &self,
        binding_sha384: &[u8; 48],
        nonce: Option<&[u8; 32]>,
    ) -> Result<Option<TeeAttestationBundle>>;
}

/// No-op [`TeeAttester`] used on standard bare-metal / $5 VPS / local Verifiers where no
/// hardware confidential-compute enclave is attached.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopTeeAttester;

impl TeeAttester for NoopTeeAttester {
    fn backend(&self) -> Option<TeeBackend> {
        None
    }

    fn attest(
        &self,
        _binding_sha384: &[u8; 48],
        _nonce: Option<&[u8; 32]>,
    ) -> Result<Option<TeeAttestationBundle>> {
        Ok(None)
    }
}

/// Validates structural well-formedness, optional backend pin, enclave measurement pin, and
/// cryptographic key-binding digest equality (using constant-time [`subtle::ConstantTimeEq`]).
///
/// Exported for cleanly testing structural/pin/binding matching in isolation. Callers enforcing
/// hardware TEE security MUST call [`verify_tee_attestation_pin`], NOT this helper alone.
pub fn validate_tee_bundle_metadata(
    bundle: &TeeAttestationBundle,
    pin: &TeePolicyPin,
    expected_binding_sha384_hex: &str,
) -> Result<()> {
    bundle.validate_well_formed()?;

    let expected_measurement =
        decode_sha384_hex(&pin.expected_measurement_hex, "pin.expected_measurement_hex")?;
    let expected_binding =
        decode_sha384_hex(expected_binding_sha384_hex, "expected_binding_sha384_hex")?;

    if let Some(expected_backend) = pin.backend
        && bundle.backend() != expected_backend
    {
        bail!(
            "TEE_BACKEND_MISMATCH: expected TEE backend {}, got {}",
            expected_backend,
            bundle.backend()
        );
    }

    let actual_measurement = decode_sha384_hex(bundle.measurement_hex(), "bundle.measurement_hex")?;
    if !bool::from(actual_measurement.ct_eq(&expected_measurement)) {
        bail!(
            "TEE_MEASUREMENT_MISMATCH: expected measurement {}, got {}",
            hex::encode(expected_measurement),
            hex::encode(actual_measurement)
        );
    }

    let actual_binding = decode_sha384_hex(bundle.binding_sha384_hex(), "bundle.binding_sha384_hex")?;
    if !bool::from(actual_binding.ct_eq(&expected_binding)) {
        bail!(
            "TEE_BINDING_MISMATCH: expected key-binding SHA-384 {}, got {}",
            hex::encode(expected_binding),
            hex::encode(actual_binding)
        );
    }

    Ok(())
}

/// Fail-closed hardware TEE attestation pin verifier.
///
/// Enforces:
/// 1. Presence of a [`TeeAttestationBundle`] (`TEE_ATTESTATION_MISSING` if `None`),
/// 2. Structural well-formedness, backend match, and constant-time SHA-384 measurement &
///    key-binding equality via [`validate_tee_bundle_metadata`], AND
/// 3. Cryptographic hardware root-of-trust quote/report/COSE verification — which **always fails
///    closed** with `TEE_CRYPTO_VERIFY_UNSUPPORTED` because this build has no hardware TEE quote
///    verifier backend enabled.
///
/// **NEVER** accepts an unverified quote solely because JSON metadata fields matched.
pub fn verify_tee_attestation_pin(
    bundle: Option<&TeeAttestationBundle>,
    pin: &TeePolicyPin,
    expected_binding_sha384_hex: &str,
) -> Result<()> {
    let Some(bundle) = bundle else {
        bail!(
            "TEE_ATTESTATION_MISSING: verifier did not provide a hardware TEE attestation bundle matching pinned measurement {}",
            pin.expected_measurement_hex
        );
    };

    validate_tee_bundle_metadata(bundle, pin, expected_binding_sha384_hex)?;

    bail!(
        "TEE_CRYPTO_VERIFY_UNSUPPORTED: this build has no hardware TEE quote verifier backend enabled for {}; structural fields matched but cryptographic quote signature was NOT verified",
        bundle.backend()
    )
}

fn validate_optional_aux_field(value: &str, field_name: &str) -> Result<()> {
    if value.len() > MAX_TEE_AUX_BYTES {
        bail!(
            "TEE attestation {field_name} length {} exceeds maximum of {MAX_TEE_AUX_BYTES} bytes",
            value.len()
        );
    }
    if value.trim().is_empty() {
        bail!("TEE attestation {field_name} must not be empty when present");
    }
    Ok(())
}

fn decode_sha384_hex(s: &str, field_name: &str) -> Result<[u8; SHA384_DIGEST_BYTES]> {
    if s.len() != SHA384_HEX_LEN {
        bail!(
            "invalid {field_name}: expected {SHA384_HEX_LEN} hex chars ({SHA384_DIGEST_BYTES} bytes), got {} chars",
            s.len()
        );
    }
    if !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid {field_name}: must contain only ASCII hex digits [0-9a-fA-F]");
    }
    let decoded = hex::decode(s).map_err(|e| anyhow!("invalid {field_name} hex: {e}"))?;
    let arr: [u8; SHA384_DIGEST_BYTES] = decoded.try_into().map_err(|_| {
        anyhow!("invalid {field_name}: expected {SHA384_DIGEST_BYTES} decoded bytes")
    })?;
    Ok(arr)
}

#[inline]
fn decode_std_b64_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Strictly decodes an RFC 4648 §4 standard Base64 payload (no whitespace, canonical zero padding
/// bits, length bounded to [`MAX_TEE_PAYLOAD_BYTES`]).
fn decode_strict_base64_bounded(input: &str, field_name: &str) -> Result<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        bail!("TEE attestation {field_name} must be non-empty");
    }
    if bytes.len() > MAX_TEE_PAYLOAD_B64_LEN {
        bail!(
            "TEE attestation {field_name} base64 length {} exceeds maximum for {MAX_TEE_PAYLOAD_BYTES}-byte payload",
            bytes.len()
        );
    }
    if bytes.len() % 4 != 0 {
        bail!(
            "TEE attestation {field_name} has invalid base64 length {} (must be a multiple of 4)",
            bytes.len()
        );
    }

    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let chunks = bytes.chunks_exact(4);
    let total_chunks = chunks.len();
    for (idx, chunk) in chunks.enumerate() {
        let is_last = idx + 1 == total_chunks;
        let a = decode_std_b64_char(chunk[0]).ok_or_else(|| {
            anyhow!(
                "TEE attestation {field_name} contains invalid base64 byte 0x{:02x}",
                chunk[0]
            )
        })?;
        let b = decode_std_b64_char(chunk[1]).ok_or_else(|| {
            anyhow!(
                "TEE attestation {field_name} contains invalid base64 byte 0x{:02x}",
                chunk[1]
            )
        })?;

        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                bail!("TEE attestation {field_name} contains invalid base64 padding");
            }
            if (b & 0x0f) != 0 {
                bail!("TEE attestation {field_name} contains non-canonical base64 padding bits");
            }
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            if !is_last {
                bail!("TEE attestation {field_name} contains invalid base64 padding");
            }
            let c = decode_std_b64_char(chunk[2]).ok_or_else(|| {
                anyhow!(
                    "TEE attestation {field_name} contains invalid base64 byte 0x{:02x}",
                    chunk[2]
                )
            })?;
            if (c & 0x03) != 0 {
                bail!("TEE attestation {field_name} contains non-canonical base64 padding bits");
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = decode_std_b64_char(chunk[2]).ok_or_else(|| {
                anyhow!(
                    "TEE attestation {field_name} contains invalid base64 byte 0x{:02x}",
                    chunk[2]
                )
            })?;
            let d = decode_std_b64_char(chunk[3]).ok_or_else(|| {
                anyhow!(
                    "TEE attestation {field_name} contains invalid base64 byte 0x{:02x}",
                    chunk[3]
                )
            })?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }

    if out.len() > MAX_TEE_PAYLOAD_BYTES {
        bail!(
            "TEE attestation {field_name} decoded length {} exceeds maximum of {MAX_TEE_PAYLOAD_BYTES} bytes",
            out.len()
        );
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_std_b64(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::with_capacity(input.len().div_ceil(3) * 4);
        let mut i = 0usize;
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
        match input.len() - i {
            1 => {
                let n = (input[i] as u32) << 16;
                out.push(TABLE[((n >> 18) & 0x3f) as usize]);
                out.push(TABLE[((n >> 12) & 0x3f) as usize]);
                out.push(b'=');
                out.push(b'=');
            }
            2 => {
                let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
                out.push(TABLE[((n >> 18) & 0x3f) as usize]);
                out.push(TABLE[((n >> 12) & 0x3f) as usize]);
                out.push(TABLE[((n >> 6) & 0x3f) as usize]);
                out.push(b'=');
            }
            _ => {}
        }
        String::from_utf8(out).expect("base64 output is ASCII")
    }

    fn sample_hex(byte: u8) -> String {
        hex::encode([byte; 48])
    }

    #[test]
    fn tee_backend_display_as_str_from_str_and_serde_kebab_case() {
        let cases = [
            (TeeBackend::IntelTdx, "intel-tdx"),
            (TeeBackend::AmdSevSnp, "amd-sev-snp"),
            (TeeBackend::AwsNitro, "aws-nitro"),
        ];
        for (backend, expected) in cases {
            assert_eq!(backend.as_str(), expected);
            assert_eq!(backend.to_string(), expected);
            assert_eq!(TeeBackend::from_str(expected).unwrap(), backend);
            assert_eq!(
                TeeBackend::from_str(&expected.to_uppercase()).unwrap(),
                backend
            );
            let json = serde_json::to_string(&backend).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let back: TeeBackend = serde_json::from_str(&json).unwrap();
            assert_eq!(back, backend);
        }
        assert!(TeeBackend::from_str("sgx").is_err());
    }

    #[test]
    fn key_binding_determinism_case_normalization_domain_separation_and_nonce_sensitivity() {
        let vk_fp = sample_hex(0xab);
        let policy_hash = sample_hex(0xcd);
        let epoch = "2026-q4-epoch-1";

        let d1 = compute_tee_key_binding_sha384(&vk_fp, epoch, &policy_hash, None);
        let d2 = compute_tee_key_binding_sha384(
            &vk_fp.to_uppercase(),
            epoch,
            &policy_hash.to_uppercase(),
            None,
        );
        assert_eq!(d1, d2, "key binding must normalize hex case deterministically");
        assert_eq!(
            compute_tee_key_binding_hex(&vk_fp, epoch, &policy_hash, None),
            hex::encode(d1)
        );
        assert_eq!(
            compute_tee_key_binding_hex(&vk_fp, epoch, &policy_hash, None).len(),
            96
        );

        // Verify exact byte-for-byte length-prefixed, presence-tagged formula.
        let mut expected_hasher = Sha384::new();
        expected_hasher.update(TEE_KEY_BINDING_DOMAIN);
        expected_hasher.update((vk_fp.len() as u64).to_be_bytes());
        expected_hasher.update(vk_fp.as_bytes());
        expected_hasher.update((epoch.len() as u64).to_be_bytes());
        expected_hasher.update(epoch.as_bytes());
        expected_hasher.update((policy_hash.len() as u64).to_be_bytes());
        expected_hasher.update(policy_hash.as_bytes());
        expected_hasher.update([0u8]);
        assert_eq!(d1.as_slice(), expected_hasher.finalize().as_slice());

        // Nonce sensitivity: None vs Some([0; 32]) vs Some([1; 32]) must all differ.
        let nonce_zero = [0u8; 32];
        let nonce_one = [1u8; 32];
        let d_zero = compute_tee_key_binding_sha384(&vk_fp, epoch, &policy_hash, Some(&nonce_zero));
        let d_one = compute_tee_key_binding_sha384(&vk_fp, epoch, &policy_hash, Some(&nonce_one));
        assert_ne!(d1, d_zero);
        assert_ne!(d1, d_one);
        assert_ne!(d_zero, d_one);

        // Verify exact formula with Some(nonce) presence tag (0x01 || nonce).
        let mut expected_nonce_hasher = Sha384::new();
        expected_nonce_hasher.update(TEE_KEY_BINDING_DOMAIN);
        expected_nonce_hasher.update((vk_fp.len() as u64).to_be_bytes());
        expected_nonce_hasher.update(vk_fp.as_bytes());
        expected_nonce_hasher.update((epoch.len() as u64).to_be_bytes());
        expected_nonce_hasher.update(epoch.as_bytes());
        expected_nonce_hasher.update((policy_hash.len() as u64).to_be_bytes());
        expected_nonce_hasher.update(policy_hash.as_bytes());
        expected_nonce_hasher.update([1u8]);
        expected_nonce_hasher.update(nonce_one);
        assert_eq!(d_one.as_slice(), expected_nonce_hasher.finalize().as_slice());

        // Domain / boundary separation: changing any input changes digest.
        let d_other_vk = compute_tee_key_binding_sha384(&sample_hex(0xac), epoch, &policy_hash, None);
        let d_other_epoch = compute_tee_key_binding_sha384(&vk_fp, "2026-q4-epoch-2", &policy_hash, None);
        let d_other_policy = compute_tee_key_binding_sha384(&vk_fp, epoch, &sample_hex(0xce), None);
        assert_ne!(d1, d_other_vk);
        assert_ne!(d1, d_other_epoch);
        assert_ne!(d1, d_other_policy);

        // Shifting characters between vk and epoch must NOT collide because of length framing.
        let shift_a = compute_tee_key_binding_sha384("ab", "cd", "ef", None);
        let shift_b = compute_tee_key_binding_sha384("a", "bcd", "ef", None);
        assert_ne!(shift_a, shift_b);
    }

    #[test]
    fn key_binding_length_prefix_and_nonce_tag_prevent_nul_delimiter_collisions() {
        let vk_fp = sample_hex(0xab);

        // Shifting embedded `\0` bytes across (nullifier_epoch, policy_hash) previously collided
        // under raw `\0`-delimited concatenation and MUST now produce strictly different digests.
        let d_epoch_nul = compute_tee_key_binding_sha384(&vk_fp, "a\0b", "c", None);
        let d_policy_nul = compute_tee_key_binding_sha384(&vk_fp, "a", "b\0c", None);
        assert_ne!(d_epoch_nul, d_policy_nul);

        let d_epoch_trailing_nul = compute_tee_key_binding_sha384(&vk_fp, "epoch\0", "policy", None);
        let d_policy_leading_nul = compute_tee_key_binding_sha384(&vk_fp, "epoch", "\0policy", None);
        assert_ne!(d_epoch_trailing_nul, d_policy_leading_nul);

        // Colliding Some(nonce) against None by smuggling `\0` + nonce bytes into `policy_hash`
        // previously produced identical SHA-384 digests and MUST now be strictly distinct.
        let all_zero_nonce = [0u8; 32];
        let d_some_zero =
            compute_tee_key_binding_sha384(&vk_fp, "ep", "pol", Some(&all_zero_nonce));
        let smuggled_zero_policy = format!("pol{}", "\0".repeat(32));
        let d_none_smuggled_zero =
            compute_tee_key_binding_sha384(&vk_fp, "ep", &smuggled_zero_policy, None);
        assert_ne!(d_some_zero, d_none_smuggled_zero);

        let mut trailing_nul_nonce = [b'x'; 32];
        trailing_nul_nonce[31] = 0;
        let d_some_trailing_nul =
            compute_tee_key_binding_sha384(&vk_fp, "ep", "pol", Some(&trailing_nul_nonce));
        let smuggled_mixed_policy = format!("pol\0{}", "x".repeat(31));
        let d_none_smuggled_mixed =
            compute_tee_key_binding_sha384(&vk_fp, "ep", &smuggled_mixed_policy, None);
        assert_ne!(d_some_trailing_nul, d_none_smuggled_mixed);
    }

    #[test]
    fn tee_policy_pin_parse_measurement_validates_strict_96_char_hex() {
        let upper = sample_hex(0x5a).to_uppercase();
        let pin = TeePolicyPin::parse_measurement(&upper, Some(TeeBackend::IntelTdx)).unwrap();
        assert_eq!(pin.backend, Some(TeeBackend::IntelTdx));
        assert_eq!(pin.expected_measurement_hex, sample_hex(0x5a));
        assert_eq!(pin.max_attestation_age_secs, DEFAULT_MAX_ATTESTATION_AGE_SECS);

        // Reject too short, too long, 0x-prefixed, whitespace-padded, or non-hex inputs.
        assert!(TeePolicyPin::parse_measurement("", None).is_err());
        assert!(TeePolicyPin::parse_measurement(&sample_hex(0x5a)[..94], None).is_err());
        assert!(TeePolicyPin::parse_measurement(&format!("{}aa", sample_hex(0x5a)), None).is_err());
        assert!(TeePolicyPin::parse_measurement(&format!("0x{}", sample_hex(0x5a)), None).is_err());
        assert!(TeePolicyPin::parse_measurement(&format!(" {}", &sample_hex(0x5a)[..95]), None).is_err());
        assert!(TeePolicyPin::parse_measurement(&"g".repeat(96), None).is_err());
    }

    #[test]
    fn tee_attestation_bundle_validation_and_serde_round_trip() {
        let meas = sample_hex(0x11);
        let bind = sample_hex(0x22);
        let payload_b64 = encode_std_b64(b"synthetic-tdx-quote-payload");

        let tdx = TeeAttestationBundle::IntelTdx {
            quote_b64: payload_b64.clone(),
            collateral_json: None,
            measurement_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert_eq!(tdx.backend(), TeeBackend::IntelTdx);
        assert_eq!(tdx.measurement_hex(), meas);
        assert_eq!(tdx.binding_sha384_hex(), bind);
        tdx.validate_well_formed().unwrap();

        let tdx_json = serde_json::to_string(&tdx).unwrap();
        assert!(tdx_json.contains("\"backend\":\"intel-tdx\""));
        assert!(!tdx_json.contains("collateral_json"));
        let tdx_back: TeeAttestationBundle = serde_json::from_str(&tdx_json).unwrap();
        assert_eq!(tdx_back, tdx);

        let sev = TeeAttestationBundle::AmdSevSnp {
            report_b64: encode_std_b64(&[0x42u8; 1184]),
            cert_chain_pem: Some("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----".into()),
            measurement_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert_eq!(sev.backend(), TeeBackend::AmdSevSnp);
        sev.validate_well_formed().unwrap();
        let sev_json = serde_json::to_string(&sev).unwrap();
        assert!(sev_json.contains("\"backend\":\"amd-sev-snp\""));
        assert_eq!(serde_json::from_str::<TeeAttestationBundle>(&sev_json).unwrap(), sev);

        let nitro = TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: encode_std_b64(&[0x99u8; 64]),
            pcr0_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert_eq!(nitro.backend(), TeeBackend::AwsNitro);
        assert_eq!(nitro.measurement_hex(), meas);
        nitro.validate_well_formed().unwrap();
        let nitro_json = serde_json::to_string(&nitro).unwrap();
        assert!(nitro_json.contains("\"backend\":\"aws-nitro\""));
        assert_eq!(serde_json::from_str::<TeeAttestationBundle>(&nitro_json).unwrap(), nitro);

        // Exact 256 KiB payload MUST succeed; 256 KiB + 1 byte MUST fail.
        let exact_max = TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: encode_std_b64(&vec![0x07u8; MAX_TEE_PAYLOAD_BYTES]),
            pcr0_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        exact_max.validate_well_formed().unwrap();

        let over_max = TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: encode_std_b64(&vec![0x07u8; MAX_TEE_PAYLOAD_BYTES + 1]),
            pcr0_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert!(over_max.validate_well_formed().is_err());

        // Empty payload, invalid base64, non-canonical base64 padding, bad hex lengths, empty aux fields MUST fail.
        let empty_payload = TeeAttestationBundle::IntelTdx {
            quote_b64: String::new(),
            collateral_json: None,
            measurement_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert!(empty_payload.validate_well_formed().is_err());

        let invalid_b64 = TeeAttestationBundle::IntelTdx {
            quote_b64: "not-valid-base64!!!".into(),
            collateral_json: None,
            measurement_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert!(invalid_b64.validate_well_formed().is_err());

        // Non-canonical trailing padding bits ('AB==' has low 4 bits of 'B' = 1 != 0).
        let non_canonical_b64 = TeeAttestationBundle::IntelTdx {
            quote_b64: "AB==".into(),
            collateral_json: None,
            measurement_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert!(non_canonical_b64.validate_well_formed().is_err());

        let bad_meas = TeeAttestationBundle::AmdSevSnp {
            report_b64: payload_b64.clone(),
            cert_chain_pem: None,
            measurement_hex: "deadbeef".into(),
            binding_sha384_hex: bind.clone(),
        };
        assert!(bad_meas.validate_well_formed().is_err());

        let bad_binding = TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: payload_b64.clone(),
            pcr0_hex: meas.clone(),
            binding_sha384_hex: "z".repeat(96),
        };
        assert!(bad_binding.validate_well_formed().is_err());

        let empty_collateral = TeeAttestationBundle::IntelTdx {
            quote_b64: payload_b64.clone(),
            collateral_json: Some("   ".into()),
            measurement_hex: meas.clone(),
            binding_sha384_hex: bind.clone(),
        };
        assert!(empty_collateral.validate_well_formed().is_err());

        // Oversized whitespace-only aux field MUST fail immediately on length bound (O(1))
        // before scanning for emptiness.
        let oversized_whitespace_collateral = TeeAttestationBundle::IntelTdx {
            quote_b64: payload_b64,
            collateral_json: Some(" ".repeat(MAX_TEE_AUX_BYTES + 1)),
            measurement_hex: meas,
            binding_sha384_hex: bind,
        };
        let err_oversized = oversized_whitespace_collateral
            .validate_well_formed()
            .unwrap_err()
            .to_string();
        assert!(
            err_oversized.contains("exceeds maximum"),
            "expected length-bound rejection before trim scan, got: {err_oversized}"
        );
    }

    #[test]
    fn noop_tee_attester_returns_none() {
        let attester = NoopTeeAttester;
        assert_eq!(attester.backend(), None);
        let binding = compute_tee_key_binding_sha384(&sample_hex(0x01), "epoch-1", &sample_hex(0x02), None);
        assert_eq!(attester.attest(&binding, None).unwrap(), None);
        assert_eq!(attester.attest(&binding, Some(&[0xaa; 32])).unwrap(), None);

        // Verify dyn-compatibility (`Arc<dyn TeeAttester>`).
        let dyn_attester: std::sync::Arc<dyn TeeAttester> = std::sync::Arc::new(NoopTeeAttester);
        assert_eq!(dyn_attester.backend(), None);
        assert_eq!(dyn_attester.attest(&binding, None).unwrap(), None);
    }

    #[test]
    fn verify_tee_attestation_pin_fails_closed_on_all_error_cases_and_never_fakes_crypto_verify() {
        let meas = sample_hex(0x33);
        let binding = compute_tee_key_binding_hex(
            &sample_hex(0x44),
            "default-epoch-v1",
            &sample_hex(0x55),
            Some(&[0x77; 32]),
        );
        let pin_tdx = TeePolicyPin::parse_measurement(&meas, Some(TeeBackend::IntelTdx)).unwrap();

        // 1. Missing bundle MUST fail closed with TEE_ATTESTATION_MISSING.
        let err_missing = verify_tee_attestation_pin(None, &pin_tdx, &binding)
            .unwrap_err()
            .to_string();
        assert!(
            err_missing.contains("TEE_ATTESTATION_MISSING"),
            "unexpected error: {err_missing}"
        );
        assert!(err_missing.contains(&meas));

        let matching_tdx = TeeAttestationBundle::IntelTdx {
            quote_b64: encode_std_b64(b"fake-unverified-tdx-quote"),
            collateral_json: Some(r#"{"version":4}"#.into()),
            measurement_hex: meas.to_uppercase(), // uppercase must match case-insensitively
            binding_sha384_hex: binding.to_uppercase(),
        };

        // 2. Metadata validation succeeds when backend, measurement, and binding match.
        validate_tee_bundle_metadata(&matching_tdx, &pin_tdx, &binding).unwrap();

        // 3. CRITICAL: verify_tee_attestation_pin MUST STILL FAIL CLOSED with TEE_CRYPTO_VERIFY_UNSUPPORTED
        //    and accurately state that no hardware TEE quote verifier backend is enabled (without
        //    referencing nonexistent Cargo features).
        let err_unverified = verify_tee_attestation_pin(Some(&matching_tdx), &pin_tdx, &binding)
            .unwrap_err()
            .to_string();
        assert!(
            err_unverified.contains("TEE_CRYPTO_VERIFY_UNSUPPORTED"),
            "MUST NEVER accept unverified hardware quote: {err_unverified}"
        );
        assert!(err_unverified.contains("intel-tdx"));
        assert!(err_unverified.contains("no hardware TEE quote verifier backend enabled"));
        assert!(err_unverified.contains("NOT verified"));
        for nonexistent_feat in ["tee-tdx", "tee-sev-snp", "tee-nitro"] {
            assert!(
                !err_unverified.contains(nonexistent_feat),
                "diagnostic must not reference nonexistent Cargo feature {nonexistent_feat:?}: {err_unverified}"
            );
        }

        // Verify the same fail-closed guarantee for AMD SEV-SNP and AWS Nitro as well.
        let pin_any = TeePolicyPin::parse_measurement(&meas, None).unwrap();
        let matching_sev = TeeAttestationBundle::AmdSevSnp {
            report_b64: encode_std_b64(b"fake-unverified-sev-snp-report"),
            cert_chain_pem: None,
            measurement_hex: meas.clone(),
            binding_sha384_hex: binding.clone(),
        };
        validate_tee_bundle_metadata(&matching_sev, &pin_any, &binding).unwrap();
        let err_sev = verify_tee_attestation_pin(Some(&matching_sev), &pin_any, &binding)
            .unwrap_err()
            .to_string();
        assert!(err_sev.contains("TEE_CRYPTO_VERIFY_UNSUPPORTED"));
        assert!(err_sev.contains("amd-sev-snp"));
        assert!(err_sev.contains("no hardware TEE quote verifier backend enabled"));
        assert!(!err_sev.contains("tee-sev-snp"));

        let matching_nitro = TeeAttestationBundle::AwsNitro {
            cose_sign1_b64: encode_std_b64(b"fake-unverified-nitro-cose"),
            pcr0_hex: meas.clone(),
            binding_sha384_hex: binding.clone(),
        };
        validate_tee_bundle_metadata(&matching_nitro, &pin_any, &binding).unwrap();
        let err_nitro = verify_tee_attestation_pin(Some(&matching_nitro), &pin_any, &binding)
            .unwrap_err()
            .to_string();
        assert!(err_nitro.contains("TEE_CRYPTO_VERIFY_UNSUPPORTED"));
        assert!(err_nitro.contains("aws-nitro"));
        assert!(err_nitro.contains("no hardware TEE quote verifier backend enabled"));
        assert!(!err_nitro.contains("tee-nitro"));

        // 4. Wrong backend MUST fail with TEE_BACKEND_MISMATCH.
        let err_backend = verify_tee_attestation_pin(Some(&matching_sev), &pin_tdx, &binding)
            .unwrap_err()
            .to_string();
        assert!(
            err_backend.contains("TEE_BACKEND_MISMATCH"),
            "unexpected error: {err_backend}"
        );

        // 5. Wrong measurement MUST fail with TEE_MEASUREMENT_MISMATCH.
        let wrong_meas_bundle = TeeAttestationBundle::IntelTdx {
            quote_b64: encode_std_b64(b"quote"),
            collateral_json: None,
            measurement_hex: sample_hex(0x99),
            binding_sha384_hex: binding.clone(),
        };
        let err_meas = verify_tee_attestation_pin(Some(&wrong_meas_bundle), &pin_tdx, &binding)
            .unwrap_err()
            .to_string();
        assert!(
            err_meas.contains("TEE_MEASUREMENT_MISMATCH"),
            "unexpected error: {err_meas}"
        );

        // 6. Wrong key binding MUST fail with TEE_BINDING_MISMATCH.
        let wrong_bind_bundle = TeeAttestationBundle::IntelTdx {
            quote_b64: encode_std_b64(b"quote"),
            collateral_json: None,
            measurement_hex: meas,
            binding_sha384_hex: sample_hex(0xee),
        };
        let err_bind = verify_tee_attestation_pin(Some(&wrong_bind_bundle), &pin_tdx, &binding)
            .unwrap_err()
            .to_string();
        assert!(
            err_bind.contains("TEE_BINDING_MISMATCH"),
            "unexpected error: {err_bind}"
        );
    }
}
