//! The verifier owns HTTPS. Both peers enforce the artifact policy's ordered
//! origin and byte budget for every stream. The client copies TLS ciphertext.

use std::{net::SocketAddr, sync::Arc, time::Duration};

use anyhow::{Result, anyhow, bail, ensure};
use serde::{Serialize, de::DeserializeOwned};
use tlsn_mux::{Handle, Stream};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpStream,
    sync::Semaphore,
    time::timeout,
};
use tokio_util::compat::{Compat, FuturesAsyncReadCompatExt};
use zeroize::Zeroizing;

use super::{Busy, Config, MAX_OUTPUT, Request, SignedReceipt, Unavailable};
use crate::{
    agy_proxy::is_globally_routable_ip,
    pq::{PqDualKeypair, PqDualSignature, PqDualVerifyingKey, client_connect_pq_authenticated},
    protocol::{PQ_HANDSHAKE_TIMEOUT, connect_resolved_tcp, spawn_mux},
};

pub(crate) const CONTROL: &[u8] = b"artifact-v1";
const VERSION: u8 = 1;
const READY: u8 = 1;
const OPEN: u8 = 2;
const COMPLETE: u8 = 3;
const BUSY: u8 = 4;
const UNAVAILABLE: u8 = 5;
const FAILED: u8 = 6;
const ACK: u8 = 7;
pub(crate) const MAX_REQUEST: usize = 8 * 1024;
const MAX_RECEIPT: usize = 256 * 1024;
const MAX_TLS_REQUEST: u64 = 256 * 1024;
const DEADLINE: Duration = Duration::from_secs(180);
const STARTUP: Duration = Duration::from_secs(10);

fn bounded<T: AsyncRead + AsyncWrite + Unpin>(
    io: T,
    limit: u64,
) -> impl AsyncRead + AsyncWrite + Unpin {
    let (read, write) = io::split(io);
    io::join(read.take(limit), write)
}

async fn read_frame(
    input: &mut (impl AsyncRead + Unpin),
    max: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let len = input.read_u32().await? as usize;
    ensure!((1..=max).contains(&len), "invalid artifact frame size");
    let mut bytes = Zeroizing::new(vec![0; len]);
    input.read_exact(&mut bytes).await?;
    Ok(bytes)
}

async fn write_frame(
    output: &mut (impl AsyncWrite + Unpin),
    bytes: &[u8],
    max: usize,
) -> Result<()> {
    ensure!(
        (1..=max).contains(&bytes.len()),
        "invalid artifact frame size"
    );
    output.write_u32(u32::try_from(bytes.len())?).await?;
    output.write_all(bytes).await?;
    Ok(())
}

async fn read_json<T: DeserializeOwned>(io: &mut Compat<Stream>, max: usize) -> Result<T> {
    let bytes = read_frame(io, max).await?;
    serde_json::from_slice(&bytes).map_err(|_| anyhow!("invalid artifact metadata"))
}

async fn write_json(io: &mut Compat<Stream>, value: &impl Serialize, max: usize) -> Result<()> {
    let bytes = Zeroizing::new(serde_json::to_vec(value)?);
    write_frame(io, &bytes, max).await
}

pub(super) struct Signer {
    key: Arc<PqDualKeypair>,
    permits: Arc<Semaphore>,
}

impl Signer {
    pub(super) async fn sign(&self, msg: Vec<u8>) -> Result<PqDualSignature> {
        PqDualKeypair::sign_receipt_payload_offloaded(Arc::clone(&self.key), &self.permits, msg)
            .await
    }

    pub(super) fn verifying_key(&self) -> PqDualVerifyingKey {
        self.key.verifying_key()
    }
}

pub(super) struct Streams<'a> {
    mux: &'a Handle,
    request: &'a Request,
    control: Compat<Stream>,
    opened: usize,
}

impl Streams<'_> {
    pub(super) async fn open(
        &mut self,
        host: &str,
    ) -> Result<impl AsyncRead + AsyncWrite + Send + Unpin + 'static + use<>> {
        let (id, limit) = self.request.stage(self.opened, host)?;
        let stream = self.mux.new_stream(id)?.compat();
        self.control.write_u8(OPEN).await?;
        self.control.write_u8(u8::try_from(host.len())?).await?;
        self.control.write_all(host.as_bytes()).await?;
        self.control.flush().await?;
        self.opened += 1;
        Ok(bounded(stream, limit))
    }

    // Some(0) is a signed local calculation. None means no receipt was issued.
    async fn run(&mut self, config: &Config, signer: &Signer) -> Result<Option<u64>> {
        let request = self.request;
        let result = async {
            let slots = if request.policy == super::review::SOURCE {
                &config.review_slots
            } else {
                &config.slots
            };
            let slot = slots.try_acquire().map_err(|_| Busy)?;
            let (receipt, output) = super::produce(config, request, self, signer).await?;
            ensure!(
                self.opened == request.stages(),
                "incomplete artifact exchange"
            );
            Ok::<_, anyhow::Error>((slot, receipt, output))
        }
        .await;
        match result {
            Ok((_slot, receipt, output)) => {
                self.control.write_u8(COMPLETE).await?;
                write_json(&mut self.control, &receipt, MAX_RECEIPT).await?;
                write_frame(&mut self.control, &output, MAX_OUTPUT).await?;
                self.control.flush().await?;
                // Do not close the mux while the final response is still in flight.
                ensure!(
                    self.control.read_u8().await? == ACK,
                    "missing artifact acknowledgement"
                );
                Ok(Some(self.opened as u64))
            }
            Err(error) => {
                let code = if error.is::<Busy>() {
                    BUSY
                } else if error.is::<Unavailable>() {
                    UNAVAILABLE
                } else {
                    FAILED
                };
                self.control.write_u8(code).await?;
                self.control.flush().await?;
                Ok(None)
            }
        }
    }
}

pub(crate) async fn serve(
    version: u8,
    channel: Stream,
    mux: &Handle,
    config: &Config,
    key: Arc<PqDualKeypair>,
    permits: Arc<Semaphore>,
) -> Result<Option<u64>> {
    ensure!(version == VERSION, "unsupported artifact transport");
    timeout(DEADLINE, async {
        let mut control = channel.compat();
        control.write_u8(READY).await?;
        control.flush().await?;
        let request: Request = timeout(STARTUP, read_json(&mut control, MAX_REQUEST)).await??;
        let mut streams = Streams {
            mux,
            request: &request,
            control,
            opened: 0,
        };
        streams.run(config, &Signer { key, permits }).await
    })
    .await
    .map_err(|_| anyhow!("artifact link expired"))?
    .map_err(|_| anyhow!("artifact exchange interrupted"))
}

fn approved_addresses(addrs: &[SocketAddr]) -> bool {
    !addrs.is_empty()
        && addrs
            .iter()
            .all(|a| a.port() == 443 && is_globally_routable_ip(a.ip()))
}

async fn connect_public(host: &str) -> Result<TcpStream> {
    let addrs: Vec<_> = tokio::net::lookup_host((host, 443)).await?.collect();
    ensure!(approved_addresses(&addrs), "invalid public origin");
    // Dial the exact validated IP set without a second DNS lookup.
    let socket = connect_resolved_tcp(addrs.into_iter()).await?;
    socket.set_nodelay(true)?;
    Ok(socket)
}

async fn forward(
    channel: Stream,
    upstream: impl AsyncRead + AsyncWrite + Unpin,
    max: u64,
) -> Result<()> {
    let mut channel = bounded(channel.compat(), MAX_TLS_REQUEST);
    let mut upstream = bounded(upstream, max);
    let (sent, received) = io::copy_bidirectional(&mut channel, &mut upstream).await?;
    ensure!(
        sent < MAX_TLS_REQUEST && received < max,
        "public transfer limit reached"
    );
    Ok(())
}

async fn status(io: &mut Compat<Stream>) -> Result<u8> {
    match io.read_u8().await? {
        BUSY => Err(Busy.into()),
        UNAVAILABLE => Err(Unavailable.into()),
        FAILED => bail!("artifact verification rejected"),
        code => Ok(code),
    }
}

async fn exchange(mux: &Handle, request: &Request) -> Result<(SignedReceipt, Zeroizing<Vec<u8>>)> {
    let mut control = mux.new_stream(CONTROL)?.compat();
    control.write_u8(VERSION).await?;
    control.flush().await?;
    ensure!(
        timeout(STARTUP, status(&mut control)).await?? == READY,
        "artifact service unavailable"
    );
    write_json(&mut control, request, MAX_REQUEST).await?;
    control.flush().await?;
    let mut next = status(&mut control).await?;
    for index in 0..request.stages() {
        ensure!(next == OPEN, "missing artifact origin");
        let len = control.read_u8().await?;
        let mut origin = vec![0; usize::from(len)];
        control.read_exact(&mut origin).await?;
        let host = std::str::from_utf8(&origin)?;
        // Recheck the policy and byte budget locally before opening any socket.
        let (id, max) = request.stage(index, host)?;
        let channel = mux.new_stream(id)?;
        let socket = timeout(STARTUP, connect_public(host))
            .await
            .map_err(|_| Unavailable)?
            .map_err(|_| Unavailable)?;
        // HTTP/1.1 servers may hold the socket open past a complete response.
        // The authenticated verifier alone decides when a stage has finished.
        next = tokio::select! {
            biased;
            code = status(&mut control) => code?,
            result = forward(channel, socket, max) => {
                result.map_err(|_| Unavailable)?;
                status(&mut control).await?
            }
        };
    }
    ensure!(next == COMPLETE, "missing artifact receipt");
    let receipt = read_json(&mut control, MAX_RECEIPT).await?;
    let output = read_frame(&mut control, MAX_OUTPUT).await?;
    control.write_u8(ACK).await?;
    control.flush().await?;
    Ok((receipt, output))
}

pub(crate) async fn fetch(
    verifier: SocketAddr,
    key: &PqDualVerifyingKey,
    request: &Request,
) -> Result<(SignedReceipt, Zeroizing<Vec<u8>>)> {
    let result = timeout(DEADLINE, async {
        let socket = timeout(PQ_HANDSHAKE_TIMEOUT, TcpStream::connect(verifier)).await??;
        socket.set_nodelay(true)?;
        let pq = timeout(
            PQ_HANDSHAKE_TIMEOUT,
            client_connect_pq_authenticated(socket, Some(key)),
        )
        .await??;
        let (mux, driver) = spawn_mux(pq)?;
        let result = exchange(&mux, request).await;
        let _ = timeout(Duration::from_secs(5), driver.close()).await;
        result
    })
    .await
    .map_err(|_| anyhow!("artifact verification timed out"))?;
    result.map_err(|err| {
        if err.is::<Unavailable>() || err.is::<Busy>() {
            err
        } else {
            anyhow!("artifact verification failed")
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::{GET, IDENTITY};
    use crate::protocol::{RelayConfig, RelayDaemon, VerifierConfig, run_verifier_connection};
    use tokio::net::TcpListener;

    fn request() -> Request {
        Request {
            task_id: "sample".into(),
            source: "https://sample.invalid/fixture".into(),
            policy: GET.into(),
            transform: IDENTITY.into(),
        }
    }

    #[test]
    fn only_a_complete_set_of_public_https_addresses_is_accepted() {
        let public = SocketAddr::from(([1, 1, 1, 1], 443));
        assert!(approved_addresses(&[public]));
        assert!(!approved_addresses(&[]));
        for addr in [
            "127.0.0.1:443",
            "[::1]:443",
            "169.254.1.5:443",
            "1.1.1.1:80",
        ] {
            assert!(!approved_addresses(&[public, addr.parse().unwrap()]));
        }
    }

    #[tokio::test]
    async fn frames_reject_overflow_and_truncation() -> Result<()> {
        let mut bytes = Vec::new();
        assert!(write_frame(&mut bytes, &[1, 2], 1).await.is_err());
        assert!(bytes.is_empty());
        write_frame(&mut bytes, &[1, 2], 2).await?;
        assert_eq!(
            read_frame(&mut bytes.as_slice(), 2).await?.as_slice(),
            &[1, 2]
        );
        assert!(read_frame(&mut bytes.as_slice(), 1).await.is_err());
        assert!(read_frame(&mut &bytes[..5], 2).await.is_err());
        assert!(read_frame(&mut &[0; 4][..], MAX_OUTPUT).await.is_err());
        assert!(read_frame(&mut &[255; 4][..], MAX_OUTPUT).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn mux_copies_both_directions_and_limits_upstream_bytes() -> Result<()> {
        let (a, b) = io::duplex(8192);
        let (client, _client_driver) = spawn_mux(a)?;
        let (server, _server_driver) = spawn_mux(b)?;
        let limit = 512 * 1024;
        let (socket, mut origin) = io::duplex(limit as usize + 1);
        let mut peer = server.new_stream(b"sample")?.compat();
        let forwarding = forward(client.new_stream(b"sample")?, socket, limit);
        let send = async {
            let mut input = [0; 3];
            origin.read_exact(&mut input).await?;
            assert_eq!(input, [3, 8, 2]);
            origin.write_all(&vec![7; limit as usize + 1]).await?;
            origin.shutdown().await
        };
        let receive = async {
            peer.write_all(&[3, 8, 2]).await?;
            peer.shutdown().await?;
            let mut body = Vec::new();
            peer.read_to_end(&mut body).await?;
            assert_eq!(body, vec![7; limit as usize]);
            Ok::<_, io::Error>(())
        };
        let (copied, sent, received) =
            timeout(STARTUP, async { tokio::join!(forwarding, send, receive) }).await?;
        sent?;
        received?;
        assert!(copied.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn client_refuses_completion_before_opening_the_intended_origin() -> Result<()> {
        let (a, b) = io::duplex(8192);
        let (client, _client_driver) = spawn_mux(a)?;
        let (server, _server_driver) = spawn_mux(b)?;
        let mut control = server.new_stream(CONTROL)?.compat();
        let peer = async {
            assert_eq!(control.read_u8().await?, VERSION);
            control.write_u8(READY).await?;
            control.flush().await?;
            let _: Request = read_json(&mut control, MAX_REQUEST).await?;
            control.write_u8(COMPLETE).await?;
            control.flush().await?;
            Ok::<_, anyhow::Error>(())
        };
        let req = request();
        let (sent, result) = timeout(STARTUP, async {
            tokio::join!(peer, exchange(&client, &req))
        })
        .await?;
        sent?;
        assert_eq!(result.unwrap_err().to_string(), "missing artifact origin");
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn numerical_review_binds_script_and_output_over_the_real_link() -> Result<()> {
        use std::process::Stdio;
        use tokio::net::UnixListener;
        let path =
            std::path::PathBuf::from(format!("/tmp/review-{:032x}.sock", rand::random::<u128>()));
        let worker = UnixListener::bind(&path)?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let key = Arc::new(PqDualKeypair::generate()?);
        let pin = key.verifying_key();
        let service = Arc::new(Config::new(None).with_review_worker(Some(path.clone())));
        let _download = service.slots.acquire().await?;
        let config = VerifierConfig::production(false).with_artifact(Arc::clone(&service));
        let script = b"x=mean([3,5,10])\nprint(x,sqrt(81))";
        let mut req = Request {
            task_id: "paper-step".into(),
            source: format!("base64:{}", crate::base64::encode(script)),
            policy: super::super::review::SOURCE.into(),
            transform: super::super::review::TRANSFORM.into(),
        };
        let evaluate = async {
            let (mut conn, _) = worker.accept().await?;
            let mut input = Vec::new();
            conn.read_to_end(&mut input).await?;
            ensure!(input.as_slice() == script, "input differs");
            let mut child = tokio::process::Command::new("python3")
                .args(["-IS", "scripts/review_math.py"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            child.stdin.take().unwrap().write_all(&input).await?;
            let result = child.wait_with_output().await?;
            ensure!(result.status.success(), "worker rejected");
            conn.write_all(b"OK\n").await?;
            conn.write_all(&result.stdout).await?;
            conn.shutdown().await?;
            Ok::<_, anyhow::Error>(())
        };
        let server = async {
            let (sock, _) = listener.accept().await?;
            let stats = run_verifier_connection(sock, key, config).await?;
            assert_eq!((stats.summaries_signed, stats.connections_opened), (1, 0));
            Ok::<_, anyhow::Error>(())
        };
        let result = timeout(std::time::Duration::from_secs(30), async {
            tokio::try_join!(evaluate, server, req.fetch(addr, &pin))
        })
        .await;
        std::fs::remove_file(path)?;
        let (_, _, (proof, output)) = result??;
        assert_eq!(output.as_slice(), b"[6.0,9.0]");
        assert!(req.check(&proof, &pin, b"[6,9]").is_err());
        req.source = "base64:Mg==".into();
        assert!(req.check(&proof, &pin, &output).is_err());
        req.transform = IDENTITY.into();
        assert!(req.validate().is_err());
        Ok(())
    }

    #[tokio::test]
    async fn busy_artifact_service_does_not_affect_inference_links() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let key = Arc::new(PqDualKeypair::generate()?);
        let pin = key.verifying_key();
        let service = Arc::new(Config::new(None));
        let _held = service.slots.acquire().await?;
        let config = VerifierConfig::production(false).with_artifact(Arc::clone(&service));
        let server = async {
            for _ in 0..2 {
                let (sock, _) = listener.accept().await?;
                let stats = run_verifier_connection(sock, Arc::clone(&key), config.clone()).await?;
                assert_eq!(stats.turns_signed + stats.summaries_signed, 0);
            }
            Ok::<_, anyhow::Error>(())
        };
        let client = async {
            let error = fetch(addr, &pin, &request()).await.unwrap_err();
            assert!(error.is::<Busy>(), "{error}");
            let relay = RelayDaemon::connect(RelayConfig::production(
                addr,
                Some(pin),
                "example.invalid".into(),
                443,
                true,
                false,
                true,
            ))
            .await?;
            relay.shutdown_and_audit(None).await?;
            Ok::<_, anyhow::Error>(())
        };
        timeout(PQ_HANDSHAKE_TIMEOUT, async {
            tokio::try_join!(server, client)
        })
        .await??;
        Ok(())
    }
}
