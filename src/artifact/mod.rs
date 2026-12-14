//! Public HTTPS artifacts. The verifier owns TLS. The relay supplies a
//! connection to the agreed public origin and receives the verified output.
//! Public artifacts have no API credentials and use no model-specific policy.

pub mod codec;
mod https;
pub(crate) mod link;
mod receipt;
mod youtube;

use anyhow::{Result, ensure};
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::{fmt, net::SocketAddr, path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;
use zeroize::Zeroizing;

use crate::{
    http::{check_no_sensitive_query_params, validate_request_target},
    pq::PqDualVerifyingKey,
    summary::validate_task_id,
    tls13::sha384_bytes,
};
pub use receipt::{PROTOCOL, Payload, SignedReceipt};

pub const GET: &str = "https-get-v1";
pub const IDENTITY: &str = "identity-v1";
pub const MP3: &str = "mp3-160k-v1";
pub const MAX_OUTPUT: usize = 24 << 20;

/// The worker is optional. Identity fetches only need a verifier.
pub struct Config {
    socket: Option<PathBuf>,
    slots: Arc<Semaphore>,
}

impl Config {
    pub fn new(socket: Option<PathBuf>) -> Self {
        Self {
            socket,
            slots: Arc::new(Semaphore::new(1)),
        }
    }
}

#[derive(Debug)]
pub struct Busy;
impl fmt::Display for Busy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("artifact service busy or origin rate limited")
    }
}
impl std::error::Error for Busy {}

#[derive(Debug)]
pub struct Unavailable;
impl fmt::Display for Unavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("public artifact unavailable or unsupported")
    }
}
impl std::error::Error for Unavailable {}

/// The exact source string is public in the signed receipt.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub task_id: String,
    pub source: String,
    pub policy: String,
    pub transform: String,
}

/// A small, deliberately restricted subset of HTTPS. Validate the literal
/// authority and preserve the exact path and query for the request line.
fn public_url(source: &str) -> Result<(&str, &str)> {
    let rest = source.strip_prefix("https://").ok_or(Unavailable)?;
    let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let path = if path.is_empty() { "/" } else { path };
    ensure!(
        (3..=253).contains(&host.len())
            && host.contains('.')
            && host
                .rsplit('.')
                .next()
                .is_some_and(|tld| tld.bytes().all(|b| b.is_ascii_lowercase()))
            && host.split('.').all(|label| (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')),
        Unavailable
    );
    validate_request_target(path).map_err(|_| Unavailable)?;
    Ok((host, path))
}

impl Request {
    fn validate(&self) -> Result<()> {
        validate_task_id(&self.task_id)?;
        ensure!(self.source.len() <= 2048, "public URL too long");
        match self.policy.as_str() {
            GET => {
                let (_, target) = public_url(&self.source)?;
                check_no_sensitive_query_params(target).map_err(|_| Unavailable)?;
            }
            youtube::POLICY => {
                youtube::video(&self.source)?;
            }
            _ => anyhow::bail!("unsupported source policy"),
        }
        ensure!(
            matches!(self.transform.as_str(), IDENTITY | MP3),
            "unsupported artifact transform"
        );
        Ok(())
    }

    fn stages(&self) -> usize {
        if self.policy == youtube::POLICY { 2 } else { 1 }
    }

    // This check runs independently on both sides before each connection.
    fn stage(&self, index: usize, host: &str) -> Result<(&'static [u8], u64)> {
        let max = if self.transform == IDENTITY {
            MAX_OUTPUT
        } else {
            codec::MAX_INPUT
        };
        match (self.policy.as_str(), index) {
            (GET, 0) if public_url(&self.source)?.0 == host => {}
            (youtube::POLICY, 0) if host == youtube::PLAYER => {
                return Ok((b"artifact-metadata-v1", 3 << 20));
            }
            (youtube::POLICY, 1) if youtube::media_host(host) => {}
            _ => return Err(Unavailable.into()),
        }
        Ok((b"artifact-entity-v1", (max + (1 << 20)) as u64))
    }

    /// Verify the output as well as the caller's task and intended operation.
    pub fn check(
        &self,
        receipt: &SignedReceipt,
        key: &PqDualVerifyingKey,
        output: &[u8],
    ) -> Result<()> {
        self.validate()?;
        let p = &receipt.payload;
        ensure!(
            p.task_id == self.task_id
                && p.source == self.source
                && p.policy == self.policy
                && p.transform == self.transform,
            "different artifact request"
        );
        receipt.verify(key, Some(output))
    }

    pub async fn fetch(
        &self,
        verifier: SocketAddr,
        key: &PqDualVerifyingKey,
    ) -> Result<(SignedReceipt, Zeroizing<Vec<u8>>)> {
        self.validate()?;
        let (receipt, output) = link::fetch(verifier, key, self).await?;
        self.check(&receipt, key, &output)?;
        Ok((receipt, output))
    }
}

async fn produce(
    config: &Config,
    request: &Request,
    streams: &mut link::Streams<'_>,
    signer: &link::Signer,
) -> Result<(SignedReceipt, Zeroizing<Vec<u8>>)> {
    request.validate()?;
    let worker = if request.transform == MP3 {
        Some(config.socket.as_deref().ok_or(Unavailable)?)
    } else {
        None
    };
    let limit = if worker.is_some() {
        codec::MAX_INPUT
    } else {
        MAX_OUTPUT
    };
    let (input, duration) = match request.policy.as_str() {
        GET => {
            let (host, path) = public_url(&request.source)?;
            let stream = streams.open(host).await?;
            (https::get(stream, host, path, None, limit).await?, None)
        }
        youtube::POLICY => {
            let (body, millis) = youtube::fetch(streams, &request.source, limit).await?;
            (body, Some(millis))
        }
        _ => return Err(Unavailable.into()),
    };
    let input_bytes = input.len() as u64;
    let input_sha384 = hex::encode(sha384_bytes(&input));
    let (output, output_sha384) = match worker {
        Some(socket) => {
            let mp3 = codec::convert(socket, &input).await?;
            drop(input);
            if let Some(ms) = duration {
                ensure!(
                    ms.abs_diff(codec::duration_ms(mp3.len())) <= 2000,
                    Unavailable
                );
            }
            let digest = hex::encode(sha384_bytes(&mp3));
            (mp3, digest)
        }
        None => (input, input_sha384.clone()),
    };
    let payload = Payload {
        protocol: PROTOCOL.into(),
        task_id: request.task_id.clone(),
        source: request.source.clone(),
        policy: request.policy.clone(),
        input_sha384,
        input_bytes,
        transform: request.transform.clone(),
        output_sha384,
        output_bytes: output.len() as u64,
        timestamp_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
    };
    let sig = signer.sign(payload.signing_bytes()?).await?;
    Ok((
        SignedReceipt::new(payload, signer.verifying_key(), sig),
        output,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fetch_is_scoped_to_the_exact_public_origin() -> Result<()> {
        let r = Request {
            task_id: "rivers".into(),
            source: "https://data.example.org/map?a=3".into(),
            policy: GET.into(),
            transform: IDENTITY.into(),
        };
        r.validate()?;
        assert_eq!(r.stages(), 1);
        assert_eq!(public_url(&r.source)?, ("data.example.org", "/map?a=3"));
        assert_eq!(public_url("https://data.example.org")?.1, "/");
        assert!(r.stage(0, "data.example.org").is_ok());
        assert!(r.stage(1, "data.example.org").is_err());
        assert!(r.stage(0, "elsewhere.example.org").is_err());
        let mut sensitive = r.clone();
        sensitive.source = "https://data.example.org/map?access_token=example".into();
        assert!(sensitive.validate().is_err());
        for url in [
            "http://data.example.org",
            "https://data.example.org:82/",
            "https://localhost/",
            "https://127.0.0.1/",
            "https://data.example.org/a#b",
            "https://invalid@data.example.org/",
            "https://.example.org/",
            "https://data.example.org/path\r\n",
            "https://-dash.example.org/",
        ] {
            assert!(public_url(url).is_err());
        }
        Ok(())
    }

    #[test]
    fn identity_proof_binds_exact_request_and_response() -> Result<()> {
        let request = Request {
            task_id: "atlas-3".into(),
            source: "https://data.example.org/atlas.json?year=2000".into(),
            policy: GET.into(),
            transform: IDENTITY.into(),
        };
        let body = b"[1,2]";
        let digest = hex::encode(sha384_bytes(body));
        let mut payload = Payload {
            protocol: PROTOCOL.into(),
            task_id: request.task_id.clone(),
            source: request.source.clone(),
            policy: request.policy.clone(),
            input_sha384: digest.clone(),
            input_bytes: body.len() as u64,
            transform: request.transform.clone(),
            output_sha384: digest,
            output_bytes: body.len() as u64,
            timestamp_utc: "2025-04-08T10:20:30.123Z".into(),
        };
        let signer = crate::pq::PqDualKeypair::generate()?;
        let key = signer.verifying_key();
        let signature = signer.sign(&payload.signing_bytes()?)?;
        let proof = SignedReceipt::new(payload.clone(), key.clone(), signature);
        request.check(&proof, &key, body)?;
        proof.verify(&key, None)?;
        assert!(request.check(&proof, &key, b"[1,3]").is_err());
        let mut other = request.clone();
        other.task_id.push('a');
        assert!(other.check(&proof, &key, body).is_err());
        let mut other = request;
        other.source.push('0');
        assert!(other.check(&proof, &key, body).is_err());
        payload.input_bytes += 1;
        assert!(payload.signing_bytes().is_err());
        payload.input_bytes -= 1;
        payload.input_sha384 = hex::encode(sha384_bytes(b"wrong"));
        assert!(payload.signing_bytes().is_err());
        Ok(())
    }
}
