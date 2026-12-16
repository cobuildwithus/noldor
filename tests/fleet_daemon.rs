//! Test the installed verifier entry point, including discovery, proxy accounting and shutdown.
use anyhow::Result;
use std::{fs, path::PathBuf};
use tokio::process::Command;

#[cfg(unix)]
use {
    anyhow::{Context, ensure},
    noldor::{
        pq::{PqDualVerifyingKey, client_connect_pq_authenticated},
        protocol::DAEMON_PROTOCOL_VERSION,
    },
    serde_json::Value,
    std::{process::Stdio, time::Duration},
    tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        net::TcpStream,
        time::{sleep, timeout},
    },
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Result<Self> {
        let path =
            std::env::temp_dir().join(format!("noldor-fleet-{:016x}", rand::random::<u64>()));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path)?;
        Ok(Self(path))
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_noldor"));
        cmd.current_dir(&self.0)
            .args([
                "verifier",
                "--listen",
                "127.0.0.1:0",
                "--ephemeral-key",
                "--pubkey-out",
                "pin.json",
            ])
            .env_remove("NOLDOR_NULLIFIER_POSTGRES_URL")
            .env_remove("NOLDOR_NULLIFIER_HMAC_KEY_HEX")
            .kill_on_drop(true);
        cmd
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn fleet_startup_rejections_preserve_public_key_pin() -> Result<()> {
    let dir = Fixture::new()?;
    let pin = dir.0.join("pin.json");
    fs::write(&pin, b"prior pin")?;
    let mut cases = vec![
        (vec!["--proxy-protocol"], "--trusted-proxy-cidr"),
        (
            vec!["--nullifier-db", "registry"],
            "shared nullifier HMAC key",
        ),
        (
            vec!["--trusted-proxy-cidr", "10.0.0.0/33"],
            "invalid --trusted-proxy-cidr",
        ),
    ];
    if !cfg!(feature = "postgres") {
        cases.push((
            vec!["--nullifier-postgres-url", "postgres://fixture"],
            "--features postgres",
        ));
    }
    for (args, error) in cases {
        let output = dir.command().args(args).output().await?;
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(error));
        assert_eq!(fs::read(&pin)?, b"prior pin");
    }
    let mut cmd = dir.command();
    cmd.args(["--nullifier-db", "registry"]).env(
        "NOLDOR_NULLIFIER_POSTGRES_URL",
        "postgres://example.invalid/db",
    );
    let output = cmd.output().await?;
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(err.contains("conflicts"));
    assert!(!err.contains("example.invalid"));
    assert_eq!(fs::read(&pin)?, b"prior pin");

    let existing = noldor::jwt_nullifier::TaskNullifierRegistry::open_or_create_bound(
        &dir.0.join("registry"),
        Some("domain:fixture"),
        Some("default-epoch-v1"),
    )?;
    drop(existing);
    let output = dir
        .command()
        .args(["--nullifier-db", "registry"])
        .env("NOLDOR_NULLIFIER_HMAC_KEY_HEX", "24".repeat(32))
        .output()
        .await?;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("mismatched fingerprint"));
    assert_eq!(fs::read(pin)?, b"prior pin");
    Ok(())
}

#[cfg(unix)]
async fn get_json(addr: &str, path: &str) -> Result<(u16, Value)> {
    let mut socket = TcpStream::connect(addr).await?;
    socket
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: fixture\r\n\r\n").as_bytes())
        .await?;
    let mut response = String::new();
    socket.read_to_string(&mut response).await?;
    let (head, body) = response
        .split_once("\r\n\r\n")
        .context("missing HTTP headers")?;
    let status = head
        .split_ascii_whitespace()
        .nth(1)
        .context("missing HTTP status")?
        .parse()?;
    Ok((status, serde_json::from_str(body)?))
}

#[cfg(unix)]
#[tokio::test]
async fn verifier_accepts_64_pinned_loopback_clients_and_reclaims_slots() -> Result<()> {
    timeout(Duration::from_secs(90), async {
        let dir = Fixture::new()?;
        let mut child = dir.command().stderr(Stdio::piped()).spawn()?;
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let addr = loop {
            let line = lines.next_line().await?.context("startup failed")?;
            if let Some((_, rest)) = line.split_once(" verifier listening on ") {
                break rest.split_ascii_whitespace().next().unwrap().to_owned();
            }
        };
        let key: PqDualVerifyingKey = serde_json::from_slice(&fs::read(dir.0.join("pin.json"))?)?;
        let drain = tokio::spawn(async move { while let Ok(Some(_)) = lines.next_line().await {} });
        let mut held = Vec::new();
        for _ in 0..64 {
            let socket = TcpStream::connect(&addr).await?;
            held.push(client_connect_pq_authenticated(socket, Some(&key)).await?);
        }
        let excess = TcpStream::connect(&addr).await?;
        assert!(
            client_connect_pq_authenticated(excess, Some(&key))
                .await
                .is_err()
        );
        drop(held.pop());
        timeout(Duration::from_secs(5), async {
            loop {
                sleep(Duration::from_millis(25)).await;
                let socket = TcpStream::connect(&addr).await?;
                if let Ok(new) = client_connect_pq_authenticated(socket, Some(&key)).await {
                    held.push(new);
                    break;
                }
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        drop(held);
        let pid = child.id().context("verifier already exited")?;
        // This unreaped child was spawned exclusively for this test.
        ensure!(unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) } == 0);
        ensure!(child.wait().await?.success(), "verifier drain failed");
        drain.await?;
        Ok(())
    })
    .await?
}

#[cfg(unix)]
#[tokio::test]
async fn fleet_daemon_serves_pinned_proxy_connections_and_drain_readiness() -> Result<()> {
    timeout(Duration::from_secs(30), async {
        let dir = Fixture::new()?;
        let mut cmd = dir.command();
        cmd.args([
            "--http-listen",
            "127.0.0.1:0",
            "--proxy-protocol",
            "--trusted-proxy-cidr",
            "127.0.0.0/8",
            "--nullifier-db",
            "registry",
            "--max-conns-per-ip",
            "1",
            "--max-pq-handshake-concurrency",
            "1",
            "--max-pq-sign-concurrency",
            "1",
            "--summary-only",
            "--require-commit-before-decrypt",
        ])
        .env("NOLDOR_NULLIFIER_HMAC_KEY_HEX", "17".repeat(32))
        .stderr(Stdio::piped());
        let mut child = cmd.spawn()?;
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let mut http = None;
        let relay = loop {
            let line = lines
                .next_line()
                .await?
                .context("verifier exited during startup")?;
            if let Some(addr) = line.strip_prefix("verifier HTTP sidecar listening on ") {
                http = Some(addr.to_owned());
            }
            if let Some((_, rest)) = line.split_once(" verifier listening on ") {
                break rest.split_ascii_whitespace().next().unwrap().to_owned();
            }
        };
        let http = http.context("missing HTTP sidecar address")?;
        let (status, key_json) = get_json(&http, "/pubkey").await?;
        assert_eq!(status, 200);
        assert_eq!(key_json.as_object().unwrap().len(), 2);
        let key: PqDualVerifyingKey = serde_json::from_value(key_json)?;
        assert_eq!(
            key,
            serde_json::from_slice(&fs::read(dir.0.join("pin.json"))?)?
        );
        let (_, info) = get_json(&http, "/info").await?;
        assert_eq!(info["protocol_version"], DAEMON_PROTOCOL_VERSION);
        assert_eq!(info["fingerprint_sha384"], key.fingerprint_sha384_hex());
        assert_eq!(info["zero_retention"], true);
        assert_eq!(info["require_commit_before_decrypt"], true);
        let epoch = info["nullifier_epoch"]
            .as_str()
            .context("missing nullifier epoch")?;
        let epoch_key = noldor::jwt_nullifier::derive_nullifier_epoch_key(&[0x17; 32], epoch);
        assert_eq!(
            info["nullifier_domain_id"],
            noldor::jwt_nullifier::compute_nullifier_domain_id_sha384_hex(&epoch_key, epoch)
        );
        assert_eq!(get_json(&http, "/readyz").await?.0, 200);

        // Incomplete HTTP requests hold all slots. An excess connection closes before
        // any of the five-second read deadlines, while the independent verifier accepts.
        let mut held = Vec::new();
        for _ in 0..32 {
            let mut socket = TcpStream::connect(&http).await?;
            socket.write_all(b"GET /healthz HTTP/1.1\r\n").await?;
            held.push(socket);
        }
        let mut excess = TcpStream::connect(&http).await?;
        assert_eq!(
            timeout(Duration::from_secs(2), excess.read(&mut [0; 1])).await??,
            0
        );

        let header =
            b"\r\n\r\n\0\r\nQUIT\n\x21\x11\x00\x0c\x7f\x00\x00\x01\x7f\x00\x00\x01\x01\x02\x03\x04";
        let mut raw = TcpStream::connect(&relay).await?;
        raw.write_all(header).await?;
        let open = client_connect_pq_authenticated(raw, Some(&key)).await?;
        drop(held);
        timeout(Duration::from_secs(3), async {
            while !matches!(get_json(&http, "/readyz").await, Ok((200, _))) {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await?;
        let mut duplicate = TcpStream::connect(&relay).await?;
        duplicate.write_all(header).await?;
        assert!(
            client_connect_pq_authenticated(duplicate, Some(&key))
                .await
                .is_err()
        );

        // The Child is unreaped and came from our own spawn above.
        let pid = child.id().context("verifier already exited")?;
        ensure!(
            unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) } == 0,
            "signal owned verifier"
        );
        loop {
            if get_json(&http, "/readyz").await?.0 == 503 {
                break;
            }
            sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(get_json(&http, "/healthz").await?.0, 200);
        drop(open);
        ensure!(child.wait().await?.success(), "verifier drain failed");
        Ok(())
    })
    .await?
}
