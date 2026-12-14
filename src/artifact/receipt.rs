//! A pinned verifier attests to the origin and transformation of an artifact.
//! Callers still check the task, public source and allowed policy for their use.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::pq::{MLDSA87_SIG_LEN, PqDualSignature, PqDualVerifyingKey, SLHDSA_SHA2_256F_SIG_LEN};
use crate::summary::validate_task_id;
use crate::tls13::sha384_bytes;

pub const PROTOCOL: &str = "noldor-artifact-v1";

// Preserve integer byte counts across JSON consumers using IEEE 754 doubles.
const MAX_BYTES: u64 = (1 << 53) - 1;

/// Field order is part of the signed canonical JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Payload {
    pub protocol: String,
    pub task_id: String,
    /// Stable, public source identifier. Never put temporary delivery URLs here.
    pub source: String,
    pub policy: String,
    pub input_sha384: String,
    pub input_bytes: u64,
    pub transform: String,
    pub output_sha384: String,
    pub output_bytes: u64,
    pub timestamp_utc: String,
}

impl Payload {
    pub fn signing_bytes(&self) -> Result<Vec<u8>> {
        ensure!(self.protocol == PROTOCOL, "unsupported artifact protocol");
        validate_task_id(&self.task_id)?;
        for (value, limit) in [
            (&self.source, 2048),
            (&self.policy, 128),
            (&self.transform, 128),
        ] {
            ensure!(
                (1..=limit).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_graphic()),
                "invalid artifact identifier"
            );
        }
        for digest in [&self.input_sha384, &self.output_sha384] {
            ensure!(
                digest.len() == 96
                    && digest
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "invalid artifact SHA-384"
            );
        }
        ensure!(
            (1..=MAX_BYTES).contains(&self.input_bytes)
                && (1..=MAX_BYTES).contains(&self.output_bytes),
            "invalid artifact byte count"
        );
        if self.transform == super::IDENTITY {
            ensure!(
                self.input_bytes == self.output_bytes && self.input_sha384 == self.output_sha384,
                "identity transform must preserve the original bytes"
            );
        }
        let ts = &self.timestamp_utc;
        ensure!(
            (20..=35).contains(&ts.len())
                && ts.as_bytes()[10] == b'T'
                && (ts.ends_with('Z') || ts.ends_with("+00:00"))
                && chrono::DateTime::parse_from_rfc3339(ts).is_ok(),
            "invalid artifact UTC timestamp"
        );
        let mut msg = PROTOCOL.as_bytes().to_vec();
        msg.push(0);
        serde_json::to_writer(&mut msg, self)?;
        Ok(msg)
    }
}

// Keep this envelope strict without changing legacy key deserialization.
#[derive(Serialize, Deserialize)]
#[serde(remote = "PqDualVerifyingKey", deny_unknown_fields)]
struct StrictKey {
    mldsa87_pk_hex: String,
    slhdsa_sha2_256f_pk_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedReceipt {
    pub payload: Payload,
    #[serde(with = "StrictKey")]
    pub verifier_pubkey: PqDualVerifyingKey,
    pub mldsa87_sig_hex: String,
    pub slhdsa_sha2_256f_sig_hex: String,
}

impl SignedReceipt {
    pub fn new(
        payload: Payload,
        verifier_pubkey: PqDualVerifyingKey,
        sig: PqDualSignature,
    ) -> Self {
        Self {
            payload,
            verifier_pubkey,
            mldsa87_sig_hex: sig.mldsa87_sig_hex,
            slhdsa_sha2_256f_sig_hex: sig.slhdsa_sha2_256f_sig_hex,
        }
    }

    pub fn verify(&self, pinned: &PqDualVerifyingKey, file: Option<&[u8]>) -> Result<()> {
        ensure!(
            &self.verifier_pubkey == pinned,
            "artifact verifier key mismatch"
        );
        ensure!(
            self.mldsa87_sig_hex.len() == 2 * MLDSA87_SIG_LEN
                && self.slhdsa_sha2_256f_sig_hex.len() == 2 * SLHDSA_SHA2_256F_SIG_LEN,
            "invalid artifact signature length"
        );
        pinned.verify(
            &self.payload.signing_bytes()?,
            &PqDualSignature {
                mldsa87_sig_hex: self.mldsa87_sig_hex.clone(),
                slhdsa_sha2_256f_sig_hex: self.slhdsa_sha2_256f_sig_hex.clone(),
            },
        )?;
        if let Some(bytes) = file {
            ensure!(
                bytes.len() as u64 == self.payload.output_bytes
                    && hex::encode(sha384_bytes(bytes)) == self.payload.output_sha384,
                "artifact output mismatch"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pq::PqDualKeypair;

    fn fixture() -> Payload {
        Payload {
            protocol: PROTOCOL.into(),
            task_id: "grid-17".into(),
            source: "urn:example:grid:alpine".into(),
            policy: "tiles-v1".into(),
            input_sha384: hex::encode(sha384_bytes(b"abcd")),
            input_bytes: 4,
            transform: "reverse-v1".into(),
            output_sha384: hex::encode(sha384_bytes(b"dcba")),
            output_bytes: 4,
            timestamp_utc: "2024-02-29T12:00:00.001Z".into(),
        }
    }

    #[test]
    fn canonical_signing_domain_and_field_order() {
        let p = fixture();
        let expected = format!(
            concat!(
                "noldor-artifact-v1\0",
                r#"{{"protocol":"noldor-artifact-v1","task_id":"grid-17","#,
                r#""source":"urn:example:grid:alpine","policy":"tiles-v1","#,
                r#""input_sha384":"{}","input_bytes":4,"transform":"reverse-v1","#,
                r#""output_sha384":"{}","output_bytes":4,"timestamp_utc":"2024-02-29T12:00:00.001Z"}}"#,
            ),
            p.input_sha384, p.output_sha384,
        );
        assert_eq!(p.signing_bytes().unwrap(), expected.as_bytes());
    }

    #[test]
    fn rejects_noncanonical_fields_before_signing() {
        let invalid: &[fn(&mut Payload)] = &[
            |p| p.protocol = "other".into(),
            |p| p.task_id.clear(),
            |p| p.source = "a".repeat(2049),
            |p| p.policy = "x\n".into(),
            |p| p.transform.clear(),
            |p| p.input_sha384 = "A".repeat(96),
            |p| p.output_sha384.truncate(95),
            |p| p.input_bytes = 0,
            |p| p.output_bytes = MAX_BYTES + 1,
            |p| p.timestamp_utc = "2023-02-29T12:00:00Z".into(),
            |p| p.timestamp_utc = "2024-02-29T10:00:00-02:00".into(),
        ];
        for change in invalid {
            let mut p = fixture();
            change(&mut p);
            assert!(p.signing_bytes().is_err());
        }
    }

    #[test]
    fn binds_key_both_signatures_public_origin_and_exact_output() -> Result<()> {
        let signer = PqDualKeypair::generate()?;
        let key = signer.verifying_key();
        let p = fixture();
        let sig = signer.sign(&p.signing_bytes()?)?;
        let signed = SignedReceipt::new(p, key.clone(), sig);
        let json = serde_json::to_value(&signed)?;
        let decoded: SignedReceipt = serde_json::from_value(json.clone())?;
        decoded.verify(&key, None)?;
        decoded.verify(&key, Some(b"dcba"))?;
        assert!(decoded.verify(&key, Some(b"abcd")).is_err());
        assert!(decoded.verify(&key, Some(b"dcb")).is_err());
        let mut other = key.clone();
        other.mldsa87_pk_hex.clear();
        assert!(decoded.verify(&other, None).is_err());
        for path in ["", "/payload", "/verifier_pubkey"] {
            let mut extra = json.clone();
            extra.pointer_mut(path).unwrap()["extra"] = true.into();
            assert!(serde_json::from_value::<SignedReceipt>(extra).is_err());
        }
        let mut changed = decoded.clone();
        changed.payload.source.push('x');
        assert!(changed.verify(&key, None).is_err());
        for first in [true, false] {
            let mut changed = decoded.clone();
            let sig = if first {
                &mut changed.mldsa87_sig_hex
            } else {
                &mut changed.slhdsa_sha2_256f_sig_hex
            };
            let replacement = if sig.starts_with('0') { "1" } else { "0" };
            sig.replace_range(..1, replacement);
            assert!(changed.verify(&key, None).is_err());
        }
        Ok(())
    }
}
