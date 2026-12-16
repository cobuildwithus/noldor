//! Text-only turns sent over a single provider CLI's streaming stdin.
use super::{MAX_CHILD_STDOUT_BYTES, RunProvider};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use zeroize::{Zeroize, Zeroizing};

pub(super) fn validate(provider: RunProvider, first: &str, rest: &[String]) -> Result<()> {
    if rest.is_empty() {
        return Ok(());
    }
    ensure!(
        provider != RunProvider::Codex,
        "--follow-up supports Claude Code and AGY. Use the Codex app-server for Codex turns."
    );
    ensure!(
        rest.len() < noldor::summary::MAX_SUMMARY_TURNS,
        "too many follow-ups"
    );
    for text in std::iter::once(first).chain(rest.iter().map(String::as_str)) {
        if provider == RunProvider::Agy {
            noldor::sandbox::AgyPromptTooLong::check(text.len())?;
        }
        ensure!(
            !text.trim().is_empty() && !text.contains('\0'),
            "expected a nonempty text prompt for every turn"
        );
    }
    Ok(())
}

pub(super) fn configure(cmd: &mut tokio::process::Command, provider: RunProvider) {
    if provider == RunProvider::Claude {
        cmd.args(["-p", "--verbose"]);
    }
    cmd.args([
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
    ]);
}

async fn send<W: AsyncWrite + Unpin>(
    writer: &mut W,
    provider: RunProvider,
    text: &str,
) -> Result<()> {
    let message = match provider {
        RunProvider::Claude => json!({"type":"user", "message":{"role":"user", "content":text}}),
        RunProvider::Agy => json!({"event":"user", "message":{"content":text}}),
        RunProvider::Codex => bail!("unsupported streaming provider"),
    };
    let mut line = Zeroizing::new(serde_json::to_vec(&message)?);
    line.push(b'\n');
    writer.write_all(&line).await?;
    writer.flush().await?;
    Ok(())
}

fn result(provider: RunProvider, event: &Value) -> Result<Option<(&str, &str)>> {
    let (id, text) = match provider {
        RunProvider::Claude => match event["type"].as_str() {
            Some("result") => {
                ensure!(
                    event["subtype"] == "success" && event["is_error"] == false,
                    "Claude turn failed"
                );
                (&event["session_id"], &event["result"])
            }
            None | Some("error" | "control_request") => bail!("unexpected Claude stream event"),
            _ => return Ok(None),
        },
        RunProvider::Agy => match event["event"].as_str() {
            Some("result") => {
                let r = &event["result"];
                ensure!(r["status"] == "SUCCESS", "AGY turn failed");
                (&r["conversation_id"], &r["response"])
            }
            None | Some("error") => bail!("unexpected AGY stream event"),
            _ => return Ok(None),
        },
        RunProvider::Codex => bail!("unsupported streaming provider"),
    };
    let nonempty = |s: &&str| !s.trim().is_empty();
    Ok(Some((
        id.as_str()
            .filter(nonempty)
            .context("missing provider session ID")?,
        text.as_str()
            .filter(nonempty)
            .context("missing provider answer")?,
    )))
}

// Keep stdin open until the last result. Pipelining user events can merge prompts.
// Cap the entire stream, including metadata, before allocating or decoding lines.
pub(super) async fn drive<R: AsyncRead + Unpin, W: AsyncWrite + Unpin>(
    provider: RunProvider,
    reader: R,
    writer: W,
    first: String,
    rest: Vec<String>,
) -> Result<Zeroizing<Vec<String>>> {
    let mut input = Some(writer);
    let mut reader = BufReader::new(reader.take(MAX_CHILD_STDOUT_BYTES + 1));
    let mut answers = Zeroizing::new(Vec::new());
    let mut session = None;
    let mut line = Zeroizing::new(Vec::new());
    let rest = Zeroizing::new(rest);
    send(input.as_mut().unwrap(), provider, &Zeroizing::new(first)).await?;
    let mut bytes = 0;
    loop {
        line.zeroize();
        let n = reader.read_until(b'\n', &mut line).await?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        ensure!(
            bytes <= MAX_CHILD_STDOUT_BYTES,
            "provider stream exceeded the output limit"
        );
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let value: Value = serde_json::from_slice(&line).context("invalid provider event")?;
        let Some((id, answer)) = result(provider, &value)? else {
            continue;
        };
        ensure!(input.is_some(), "unexpected extra provider result");
        let current = session.get_or_insert_with(|| id.to_owned());
        ensure!(current == id, "provider changed conversations");
        answers.push(answer.to_owned());
        if let Some(next) = rest.get(answers.len() - 1) {
            send(input.as_mut().unwrap(), provider, next).await?;
        } else {
            drop(input.take());
        }
    }
    ensure!(
        answers.len() == rest.len() + 1,
        "provider closed before all results arrived"
    );
    Ok(answers)
}

/// The displayed CLI strings are untrusted until they match signed, primary
/// inference responses. AGY may append a terminal newline to its result.
pub(super) fn matches_response(body: &[u8], answer: &str) -> bool {
    let text = Zeroizing::new(noldor::protocol::extract_assistant_text_from_response(body));
    !text.trim().is_empty() && text.trim() == answer.trim()
}

/// Check each archived response against its leaf before comparing answers.
/// The caller has already authenticated this summary with the pinned verifier.
pub(super) fn check_archive(
    summary: &noldor::summary::SignedSummaryReceipt,
    paths: &(
        u64,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ),
    answers: &[String],
) -> Result<()> {
    use noldor::summary::{
        decrypt_audit_archive, read_verified_generation_bundle, verify_archive_merkle_root,
    };
    let p = &summary.payload;
    ensure!(
        p.chain_verified
            && p.all_turns_completed_2xx
            && !p.had_session_abort_or_error
            && p.turns_count == answers.len(),
        "incomplete follow-up proof"
    );
    let (_, summary_path, archive_path, key_path) = paths;
    let files = read_verified_generation_bundle(summary_path, archive_path, key_path)?;
    let mut key = Zeroizing::new([0u8; 32]);
    hex::decode_to_slice(std::str::from_utf8(&files.key_bytes)?.trim(), &mut key[..])?;
    let archive = decrypt_audit_archive(&files.enc_bytes, &key)?;
    verify_archive_merkle_root(summary, &archive)?;
    for (turn, answer) in archive.turns.iter().zip(answers) {
        let body = Zeroizing::new(super::decode_leaf_body(&turn.response_body_zstd_b64));
        ensure!(
            hex::encode(noldor::tls13::sha384_bytes(&body)) == turn.leaf.response_body_sha384
                && matches_response(&body, answer),
            "answer differs from signed response"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Cmd};
    use RunProvider::{Agy, Claude, Codex};
    use clap::Parser;
    use tokio::io::{duplex, sink};
    use tokio::time::{Duration, timeout};

    fn success(provider: RunProvider, id: &str, text: &str) -> String {
        let value = match provider {
            Claude => {
                json!({"type":"result","subtype":"success","is_error":false,"session_id":id,"result":text})
            }
            Agy => {
                json!({"event":"result","result":{"status":"SUCCESS","conversation_id":id,"response":text}})
            }
            Codex => unreachable!(),
        };
        format!("{value}\n")
    }

    #[test]
    fn parse_follow_ups_in_order_and_reject_incompatible_options() {
        let args = [
            "noldor",
            "run",
            "--provider",
            "agy",
            "--out-dir",
            "proofs",
            "--prompt-file",
            "task.txt",
            "--follow-up",
            "mint",
            "--follow-up",
            "sage",
        ];
        let Cmd::Run(run) = Cli::try_parse_from(args).unwrap().cmd else {
            panic!()
        };
        assert_eq!(run.follow_ups, ["mint", "sage"]);
        for flag in [
            "--allow-tools",
            "--unsafe-extra-args",
            "--extra-arg=--version",
        ] {
            assert!(Cli::try_parse_from(args.into_iter().chain([flag])).is_err());
        }
        assert!(validate(Codex, "seed", &[]).is_ok());
        assert!(validate(Codex, "seed", &run.follow_ups).is_err());
        assert!(validate(Claude, "\n", &run.follow_ups).is_err());
        assert!(validate(Agy, "seed", &["  ".into()]).is_err());
    }

    #[tokio::test]
    async fn sends_only_one_user_message_at_a_time_and_closes_stdin() {
        for provider in [Claude, Agy] {
            let (rx, mut output) = duplex(1024);
            let (tx, input) = duplex(1024);
            let first = "choose \"one\"\n雪";
            let driver = drive(provider, rx, tx, first.into(), vec!["twice".into()]);
            let mock = async {
                let mut lines = BufReader::new(input).lines();
                for (prompt, answer) in [(first, "ice"), ("twice", "ice ice")] {
                    let line = lines.next_line().await.unwrap().unwrap();
                    let message: Value = serde_json::from_str(&line).unwrap();
                    assert_eq!(message["message"]["content"], prompt);
                    let fragment = if provider == Claude {
                        assert_eq!(message["type"], "user");
                        assert_eq!(message["message"]["role"], "user");
                        json!({"type":"assistant"})
                    } else {
                        assert_eq!(message["event"], "user");
                        json!({"event":"message"})
                    };
                    output
                        .write_all(format!("{fragment}\n").as_bytes())
                        .await
                        .unwrap();
                    assert!(
                        timeout(Duration::from_millis(10), lines.next_line())
                            .await
                            .is_err()
                    );
                    output
                        .write_all(success(provider, "one", answer).as_bytes())
                        .await
                        .unwrap();
                }
                assert!(lines.next_line().await.unwrap().is_none());
                output.shutdown().await.unwrap();
            };
            let (answers, ()) =
                timeout(Duration::from_secs(3), async { tokio::join!(driver, mock) })
                    .await
                    .unwrap();
            assert_eq!(answers.unwrap().as_slice(), ["ice", "ice ice"]);
        }
    }

    #[tokio::test]
    async fn malformed_failed_or_split_runs_never_return_partial_answers() {
        for provider in [Claude, Agy] {
            let first = success(provider, "one", "ice");
            let last = success(provider, "one", "fog");
            let failure = if provider == Claude {
                json!({"type":"result","subtype":"success","is_error":true,"session_id":"one","result":"fog"})
            } else {
                json!({"event":"result","result":{"status":"ERROR","conversation_id":"one","response":"fog"}})
            };
            for tail in [
                String::new(),
                "bad event\n".into(),
                failure.to_string(),
                success(provider, "two", "fog"),
                success(provider, "", "fog"),
                success(provider, "one", " "),
                format!("{last}{last}"),
            ] {
                let events = format!("{first}{tail}");
                let result = drive(
                    provider,
                    events.as_bytes(),
                    sink(),
                    "a".into(),
                    vec!["b".into()],
                )
                .await;
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn compares_answer_text_instead_of_stream_metadata() {
        let body =
            br#"{"type":"message","role":"assistant","content":[{"type":"text","text":"silver"}]}"#;
        assert!(matches_response(body, "silver\n"));
        assert!(!matches_response(body, "sil"));
        assert!(!matches_response(body, "assistant"));
        assert!(!matches_response(b"{}", ""));
    }
}
