//! Public HTTPS artifacts and numerical review scripts. The verifier owns TLS. The relay supplies a
//! connection to the agreed public origin and receives the verified output.
//! Public artifacts have no API credentials and use no model-specific policy.

pub mod codec;
pub(crate) mod https;
pub(crate) mod link;
mod receipt;
pub mod review;
mod youtube;

use anyhow::{Result, ensure};
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::{fmt, net::SocketAddr, path::PathBuf};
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

/// Each transform can be enabled independently. Identity needs no worker.
pub struct Config {
    socket: Option<PathBuf>,
    review_worker: Option<PathBuf>,
    slots: Semaphore,
    review_slots: Semaphore,
    lookup_slots: Semaphore,
}

impl Config {
    pub fn with_review_worker(mut self, worker: Option<PathBuf>) -> Self {
        self.review_worker = worker;
        self
    }

    pub fn new(socket: Option<PathBuf>) -> Self {
        Self {
            socket,
            review_worker: None,
            slots: Semaphore::new(1),
            // Numerical jobs fit in a few KiB and have their own worker queue.
            // A slow download or transcode should never block that queue.
            review_slots: Semaphore::new(4),
            // Review archive lookups return <= 8 KiB JSON from westmarch.org and
            // must not contend with heavy artifact transcodes or concurrent --jobs.
            lookup_slots: Semaphore::new(32),
        }
    }

    pub(crate) fn review_worker(&self) -> Option<&std::path::Path> {
        self.review_worker.as_deref()
    }

    pub(crate) fn review_slots(&self) -> &Semaphore {
        &self.review_slots
    }

    pub(crate) fn lookup_slots(&self) -> &Semaphore {
        &self.lookup_slots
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
        ensure!(self.source.len() <= 2048, "artifact source too long");
        match self.policy.as_str() {
            GET => {
                let (_, target) = public_url(&self.source)?;
                check_no_sensitive_query_params(target).map_err(|_| Unavailable)?;
            }
            youtube::POLICY => {
                youtube::video(&self.source)?;
            }
            review::SOURCE => {
                ensure!(self.transform == review::TRANSFORM, Unavailable);
                review::decode(&self.source)?;
                return Ok(());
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
        match self.policy.as_str() {
            review::SOURCE => 0,
            youtube::POLICY => 2,
            _ => 1,
        }
    }

    fn input_limit(&self) -> usize {
        match self.transform.as_str() {
            MP3 => codec::MAX_INPUT,
            _ => MAX_OUTPUT,
        }
    }

    // This check runs independently on both sides before each connection.
    fn stage(&self, index: usize, host: &str) -> Result<(&'static [u8], u64)> {
        match (self.policy.as_str(), index) {
            (GET, 0) if public_url(&self.source)?.0 == host => {}
            (youtube::POLICY, 0) if host == youtube::PLAYER => {
                return Ok((b"artifact-metadata-v1", 3 << 20));
            }
            (youtube::POLICY, 1) if youtube::media_host(host) => {}
            _ => return Err(Unavailable.into()),
        }
        Ok((
            b"artifact-entity-v1",
            (self.input_limit() + (1 << 20)) as u64,
        ))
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
        if self.policy == review::SOURCE {
            let script = review::decode(&self.source)?;
            ensure!(
                p.input_sha384 == hex::encode(sha384_bytes(&script))
                    && p.input_bytes == script.len() as u64,
                "different review script"
            );
        }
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
    // Fail before connecting to the origin if transcoding is unavailable.
    ensure!(
        request.transform != MP3 || config.socket.is_some(),
        Unavailable
    );
    let limit = request.input_limit();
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
        review::SOURCE => (review::decode(&request.source)?, None),
        _ => return Err(Unavailable.into()),
    };
    let input_bytes = input.len() as u64;
    let input_sha384 = hex::encode(sha384_bytes(&input));
    let output = match request.transform.as_str() {
        IDENTITY => input,
        MP3 => {
            let socket = config.socket.as_deref().ok_or(Unavailable)?;
            let mp3 = codec::convert(socket, &input).await?;
            drop(input);
            if let Some(ms) = duration {
                ensure!(
                    ms.abs_diff(codec::duration_ms(mp3.len())) <= 2000,
                    Unavailable
                );
            }
            mp3
        }
        review::TRANSFORM => {
            let socket = config.review_worker.as_deref().ok_or(Unavailable)?;
            review::calculate(socket, &input).await?
        }
        _ => return Err(Unavailable.into()),
    };
    let output_sha384 = if request.transform == IDENTITY {
        input_sha384.clone()
    } else {
        hex::encode(sha384_bytes(&output))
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
