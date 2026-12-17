//! Public HTTPS over a policy-approved connection. The verifier owns TLS
//! and builds the request. Only the response entity goes to the next step.

use std::sync::Arc;

use anyhow::{Result, ensure};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio_rustls::{
    TlsConnector,
    rustls::{ClientConfig, RootCertStore, crypto::ring, pki_types::ServerName, version::TLS13},
};
use zeroize::Zeroizing;

use super::{Busy, Unavailable};
use crate::http::{HttpResponseStreamTracker, validate_request_target};

pub(crate) async fn get<S: AsyncRead + AsyncWrite + Send + Unpin>(
    stream: S,
    host: &str,
    target: &str,
    content_type: Option<&str>,
    max_body: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let name = ServerName::try_from(host.to_owned()).map_err(|_| Unavailable)?;
    ensure!(matches!(name, ServerName::DnsName(_)), Unavailable);
    ensure!(target.len() <= 16 * 1024, Unavailable);
    validate_request_target(target).map_err(|_| Unavailable)?;

    #[allow(deprecated)]
    let provider = Arc::new(ring::default_provider());
    let roots = RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13])?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    let mut tls = TlsConnector::from(Arc::new(config))
        .connect(name, stream)
        .await
        .map_err(|_| Unavailable)?;
    ensure!(
        matches!(tls.get_ref().1.alpn_protocol(), None | Some(b"http/1.1")),
        Unavailable
    );

    let head = Zeroizing::new(format!(
        "GET {target} HTTP/1.1\r\nHost: {host}\r\nAccept-Encoding: identity\r\nConnection: close\r\nUser-Agent: noldor/{}\r\n\r\n",
        crate::VERSION,
    ));
    tls.write_all(head.as_bytes())
        .await
        .map_err(|_| Unavailable)?;
    tls.flush().await.map_err(|_| Unavailable)?;
    read_body(&mut tls, content_type, max_body).await
}

async fn read_body(
    input: &mut (impl AsyncRead + Unpin),
    expected_type: Option<&str>,
    max_body: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut response = HttpResponseStreamTracker::with_limits(
        "GET",
        max_body,
        max_body.saturating_add(256 * 1024),
    );
    let mut buf = Zeroizing::new(vec![0; 16 * 1024]);
    while !response.is_complete() {
        let n = input.read(&mut buf).await.map_err(|_| Unavailable)?;
        ensure!(n != 0, Unavailable);
        let had_headers = response.headers_complete();
        let parsed = response.feed(&buf[..n]);
        if response.status_code() == Some(429) {
            return Err(Busy.into());
        }
        // Parser diagnostics can contain signed locations or arbitrary header bytes.
        parsed.map_err(|_| Unavailable)?;
        if !had_headers && let Some(headers) = response.raw_response_headers() {
            ensure!(
                response.status_code() == Some(200) && !response.is_until_eof(),
                Unavailable
            );
            let mut typed = false;
            for (name, value) in headers {
                if name.eq_ignore_ascii_case("content-type") {
                    let mime = value.split(';').next().unwrap_or_default().trim();
                    ensure!(
                        !typed
                            && expected_type
                                .is_none_or(|expected| mime.eq_ignore_ascii_case(expected)),
                        Unavailable
                    );
                    typed = true;
                } else if name.eq_ignore_ascii_case("content-encoding") {
                    ensure!(value.eq_ignore_ascii_case("identity"), Unavailable);
                } else if name.eq_ignore_ascii_case("content-range") {
                    return Err(Unavailable.into());
                }
            }
            ensure!(typed || expected_type.is_none(), Unavailable);
        }
    }
    ensure!(
        response.completed_chunked_raw_trailers().is_none(),
        Unavailable
    );
    let body = response.into_framed_body().map_err(|_| Unavailable)?;
    ensure!(!body.is_empty(), Unavailable);
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn read(mut wire: &[u8], limit: usize) -> Result<Zeroizing<Vec<u8>>> {
        read_body(&mut wire, Some("audio/webm"), limit).await
    }

    #[tokio::test]
    async fn optional_media_type_allows_generic_downloads() {
        let mut wire = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n\xfa\xbb".as_slice();
        assert!(read(wire, 2).await.is_err());
        let body = read_body(&mut wire, None, 2).await.unwrap();
        assert_eq!(&*body, b"\xfa\xbb");
        for (mime, bytes) in [
            ("application/json; charset=utf-8", b"{}".as_slice()),
            ("application/octet-stream", b"\x02\xfe".as_slice()),
        ] {
            let mut wire =
                format!("HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: 2\r\n\r\n")
                    .into_bytes();
            wire.extend_from_slice(bytes);
            assert_eq!(
                &*read_body(&mut wire.as_slice(), None, 2).await.unwrap(),
                bytes
            );
            assert!(read(&wire, 2).await.is_err());
        }
    }

    #[tokio::test]
    async fn fixed_and_chunked_preserve_binary_and_enforce_limits() {
        let fixed = b"HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\nContent-Length: 5\r\n\r\n\0\xff\r\n\x80";
        let chunks = b"HTTP/1.1 103 Early Hints\r\n\r\nHTTP/1.1 200 OK\r\ncontent-type: Audio/WebM; codecs=opus\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n\0\xff\r\n3\r\n\r\n\x80\r\n0\r\n\r\n";
        for wire in [fixed.as_slice(), chunks.as_slice()] {
            assert_eq!(&*read(wire, 5).await.unwrap(), b"\0\xff\r\n\x80");
            assert!(read(wire, 4).await.is_err());
            assert!(read(&wire[..wire.len() - 1], 5).await.is_err());
        }
    }

    #[tokio::test]
    async fn rejects_wrong_representation_and_incomplete_responses() {
        for wire in [
            "HTTP/1.1 302 Found\r\nLocation: /elsewhere\r\nContent-Length: 0\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\n\r\nx",
            "HTTP/1.0 200 OK\r\nContent-Type: audio/webm\r\nContent-Length: 1\r\n\r\nx",
            "HTTP/1.1 206 Partial Content\r\nContent-Type: audio/webm\r\nContent-Length: 1\r\n\r\nx",
            "HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\nContent-Range: bytes 0-0/2\r\nContent-Length: 1\r\n\r\nx",
            "HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\nContent-Encoding: gzip\r\nContent-Length: 1\r\n\r\nx",
            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 1\r\n\r\nx",
            "HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\nContent-Type: audio/webm\r\nContent-Length: 1\r\n\r\nx",
            "HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\nContent-Length: 0\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: audio/webm\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nx\r\n0\r\nX-Extra: y\r\n\r\n",
        ] {
            assert!(read(wire.as_bytes(), 16).await.is_err());
        }
    }

    #[tokio::test]
    async fn rate_limit_is_reported_without_reading_body_or_exposing_input() {
        let wire = b"HTTP/1.1 429 Slow Down\r\nContent-Length: 1024\r\n\r\n";
        assert!(read(wire, 16).await.err().unwrap().is::<Busy>());
        let error = read(b"private-marker\r\n\r\n", 16).await.err().unwrap();
        assert!(!format!("{error:#}").contains("private-marker"));
    }
}
