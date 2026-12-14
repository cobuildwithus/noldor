//! The verifier sends only authenticated WebM bytes to an isolated local worker.
//! Each half of the socket carries one big-endian length, its bytes and EOF.

pub(crate) const MAX_INPUT: usize = 48 * 1024 * 1024;
pub(crate) const MAX_OUTPUT: usize = 24 * 1024 * 1024;

// MPEG-1 Layer III at 48 kHz and 160 kb/s has 1,152 samples per 480-byte frame.
const FRAME: usize = 480;

pub(crate) fn duration_ms(output_len: usize) -> u64 {
    (output_len / FRAME) as u64 * 24
}

#[cfg(unix)]
pub use unix::{convert, serve};

#[cfg(not(unix))]
pub async fn convert(_: &std::path::Path, _: &[u8]) -> anyhow::Result<zeroize::Zeroizing<Vec<u8>>> {
    anyhow::bail!("audio conversion requires a Unix worker")
}

#[cfg(not(unix))]
pub async fn serve(_: &std::path::Path) -> anyhow::Result<()> {
    anyhow::bail!("audio conversion requires a Unix worker")
}

#[cfg(unix)]
mod unix {
    use super::*;
    use anyhow::{Context, Result, ensure};
    use std::{os::unix::fs::PermissionsExt, path::Path, process::Stdio, time::Duration};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{UnixListener, UnixStream},
        process::Command,
        time::timeout,
    };
    use zeroize::Zeroizing;

    const FFMPEG: &str = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "/opt/homebrew/bin/ffmpeg"
    } else if cfg!(target_os = "macos") {
        "/usr/local/bin/ffmpeg"
    } else {
        "/usr/bin/ffmpeg"
    };

    async fn send(socket: &mut UnixStream, bytes: &[u8]) -> Result<()> {
        socket.write_u32(bytes.len().try_into()?).await?;
        socket.write_all(bytes).await?;
        socket.shutdown().await?;
        Ok(())
    }

    async fn receive(socket: &mut UnixStream, limit: usize) -> Result<Zeroizing<Vec<u8>>> {
        let len = socket.read_u32().await? as usize;
        ensure!((1..=limit).contains(&len), "invalid audio size");
        let mut bytes = Zeroizing::new(vec![0; len]);
        socket.read_exact(&mut bytes).await?;
        ensure!(socket.read(&mut [0]).await? == 0, "trailing audio bytes");
        Ok(bytes)
    }

    fn validate_mp3(bytes: &[u8]) -> Result<()> {
        ensure!(
            (1..=MAX_OUTPUT).contains(&bytes.len())
                && bytes.len().is_multiple_of(FRAME)
                && bytes
                    .chunks_exact(FRAME)
                    .all(|frame| frame.starts_with(&[0xff, 0xfb, 0xa4]) && frame[3] < 0x80),
            "invalid MP3 profile"
        );
        Ok(())
    }

    pub async fn convert(socket: &Path, input: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
        ensure!((1..=MAX_INPUT).contains(&input.len()), "invalid WebM size");
        timeout(Duration::from_secs(125), async {
            let mut stream = UnixStream::connect(socket).await?;
            send(&mut stream, input).await?;
            let output = receive(&mut stream, MAX_OUTPUT).await?;
            validate_mp3(&output)?;
            Ok(output)
        })
        .await
        .context("audio worker timed out")?
    }

    async fn transcode(input: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
        ensure!(input.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]), "invalid WebM");
        // Map every stream. The Opus allowlist and MP3 muxer reject extra tracks.
        // Never trim to a duration or file size. A limit violation rejects the entire job.
        let mut child = Command::new(FFMPEG)
            .env_clear()
            .args(["-nostdin", "-xerror", "-filter_threads", "1"])
            .args(["-protocol_whitelist", "pipe", "-codec_whitelist", "opus"])
            .args(["-threads", "1"])
            .args(["-fflags", "+bitexact", "-flags:a", "+bitexact"])
            .args(["-f", "matroska", "-i", "pipe:0", "-map", "0"])
            .args(["-map_metadata", "-1", "-map_chapters", "-1"])
            .args(["-ac", "2", "-ar", "48000"])
            .args(["-c:a", "libmp3lame", "-b:a", "160k"])
            .args(["-threads", "1"])
            .args(["-fflags", "+bitexact", "-flags:a", "+bitexact"])
            .args(["-id3v2_version", "0", "-write_xing", "0"])
            .args(["-f", "mp3", "pipe:1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut stdin = child.stdin.take().context("missing encoder input")?;
        let stdout = child.stdout.take().context("missing encoder output")?;
        let write = async move {
            stdin.write_all(input).await?;
            drop(stdin);
            Ok::<_, anyhow::Error>(())
        };
        let read = async move {
            let mut bytes = Zeroizing::new(Vec::with_capacity(MAX_OUTPUT + 1));
            stdout
                .take(MAX_OUTPUT as u64 + 1)
                .read_to_end(&mut bytes)
                .await?;
            validate_mp3(&bytes)?;
            Ok::<_, anyhow::Error>(bytes)
        };
        let (_, output) = tokio::try_join!(write, read)?;
        ensure!(child.wait().await?.success(), "audio conversion failed");
        Ok(output)
    }

    async fn job(mut stream: UnixStream) -> Result<()> {
        let input = receive(&mut stream, MAX_INPUT).await?;
        let output = transcode(&input).await?;
        send(&mut stream, &output).await
    }

    /// Run in a separate service with its own private runtime directory and resource limits.
    pub async fn serve(socket: &Path) -> Result<()> {
        let listener = UnixListener::bind(socket)?;
        std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o660))?;
        loop {
            let (stream, _) = listener.accept().await?;
            // Serial execution bounds memory. Failed jobs end with EOF and no output.
            if !matches!(
                timeout(Duration::from_secs(120), job(stream)).await,
                Ok(Ok(()))
            ) {
                tracing::warn!("audio worker rejected a conversion");
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn exact_mp3_frames() {
            let mut frames = [0; 2 * FRAME];
            for frame in frames.chunks_exact_mut(FRAME) {
                frame[..4].copy_from_slice(&[0xff, 0xfb, 0xa4, 0x64]);
            }
            validate_mp3(&frames).unwrap();
            assert_eq!(duration_ms(frames.len()), 48);
            assert!(validate_mp3(&[]).is_err());
            assert!(validate_mp3(&frames[..FRAME + 1]).is_err());
            frames[FRAME + 2] = 0x94;
            assert!(validate_mp3(&frames).is_err());
        }

        #[tokio::test]
        async fn requires_one_complete_bounded_message() -> Result<()> {
            for (len, body) in [(0, &[][..]), (4, &[0; 4]), (3, &[0; 2]), (1, &[0; 2])] {
                let (mut tx, mut rx) = UnixStream::pair()?;
                tx.write_u32(len).await?;
                tx.write_all(body).await?;
                tx.shutdown().await?;
                assert!(receive(&mut rx, 3).await.is_err());
            }
            Ok(())
        }

        #[tokio::test]
        async fn generated_opus_converts_only_as_one_complete_stream() -> Result<()> {
            if !Path::new(FFMPEG).is_file() {
                return Ok(());
            }
            for tracks in 1..=2 {
                let mut source = Command::new(FFMPEG);
                source
                    .env_clear()
                    .args(["-f", "lavfi", "-i", "sine=d=0.24"]);
                for _ in 0..tracks {
                    source.args(["-map", "0:a"]);
                }
                let webm = source
                    .args(["-c:a", "libopus", "-f", "webm", "pipe:1"])
                    .output()
                    .await?;
                ensure!(webm.status.success(), "synthetic WebM generation");
                let (mut tx, rx) = UnixStream::pair()?;
                send(&mut tx, &webm.stdout).await?;
                let (status, converted) = tokio::join!(job(rx), receive(&mut tx, MAX_OUTPUT));
                if tracks == 1 {
                    status?;
                    let audio = converted?;
                    assert!((240..=288).contains(&duration_ms(audio.len())));
                    assert!(audio == transcode(&webm.stdout).await?);
                } else {
                    assert!(status.is_err() && converted.is_err());
                }
            }
            Ok(())
        }
    }
}
