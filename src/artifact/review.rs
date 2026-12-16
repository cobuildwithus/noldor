//! Numerical review scripts are public inputs. The verifier sends the exact
//! decoded bytes to a dedicated, unprivileged evaluator, never a client tool.
use super::Unavailable;
use anyhow::{Result, ensure};
use std::path::Path;
use zeroize::Zeroizing;

pub const SOURCE: &str = "inline-script-v1";
pub const TRANSFORM: &str = "python-math-v1";
const LIMIT: usize = 1500;
const MAX_RESULT: usize = 1024;

pub(super) fn decode(source: &str) -> Result<Zeroizing<Vec<u8>>> {
    let encoded = source.strip_prefix("base64:").ok_or(Unavailable)?;
    let input = Zeroizing::new(crate::base64::decode(encoded).map_err(|_| Unavailable)?);
    ensure!(
        (1..=LIMIT).contains(&input.len())
            && crate::base64::encode(&input) == encoded
            && input.iter().all(|b| matches!(b, b'\n' | 32..=126)),
        Unavailable
    );
    Ok(input)
}

#[cfg(unix)]
pub(super) async fn calculate(socket: &Path, input: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixStream;
    use tokio::time::{Duration, timeout};
    timeout(Duration::from_secs(5), async {
        let mut stream = UnixStream::connect(socket).await?;
        stream.write_all(input).await?;
        stream.shutdown().await?;
        let mut output = Zeroizing::new(Vec::new());
        stream
            .take(MAX_RESULT as u64 + 1)
            .read_to_end(&mut output)
            .await?;
        ensure!(output.len() <= MAX_RESULT, Unavailable);
        let values: Vec<f64> = serde_json::from_slice(&output).map_err(|_| Unavailable)?;
        ensure!(
            (1..=32).contains(&values.len()) && values.iter().all(|v| v.is_finite()),
            Unavailable
        );
        Ok(output)
    })
    .await
    .map_err(|_| Unavailable)?
}

#[cfg(not(unix))]
pub(super) async fn calculate(_: &Path, _: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
    Err(Unavailable.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn script_source_is_canonical_and_bounded() {
        for bad in [
            "",
            "base64:",
            "base64:YQ",
            "base64: YQ==",
            "base64:AA==",
            "base64:/w==",
        ] {
            assert!(decode(bad).is_err());
        }
        assert_eq!(decode("base64:Mg==").unwrap().as_slice(), b"2");
        assert!(
            decode(&format!(
                "base64:{}",
                crate::base64::encode(&vec![b'x'; LIMIT + 1])
            ))
            .is_err()
        );
    }
}
