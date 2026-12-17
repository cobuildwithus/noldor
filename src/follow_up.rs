//! Text-only turns sent over a single provider CLI's streaming stdin.
use std::future::Future;

use super::{MAX_CHILD_STDOUT_BYTES, RunProvider};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use zeroize::{Zeroize, Zeroizing};

/// One executed verified review tool saved to `review-tools.json` alongside `summary.receipt.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct ExecutedReviewTool {
    pub(super) call: Value,
    pub(super) output: String,
}

pub(super) struct CodexAppServerConfig {
    pub(super) model: Option<String>,
    pub(super) effort: Option<String>,
    pub(super) workdir: String,
}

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

async fn write_json_line<W: AsyncWrite + Unpin>(writer: &mut W, value: &Value) -> Result<()> {
    let mut line = Zeroizing::new(serde_json::to_vec(value)?);
    line.push(b'\n');
    writer.write_all(&line).await?;
    writer.flush().await?;
    Ok(())
}

/// Drives an interactive multi-turn `paper-review-v3:` session over a single provider CLI
/// (`stream-json` for Claude/AGY, `app-server --stdio` for Codex). Whenever the model outputs
/// a valid [`noldor::review_tools::ReviewToolCall`], invokes `exec_tool` (backed by the Noldor
/// Verifier) and feeds the certified result back on stdin until the model produces its final
/// report.
pub(super) async fn drive_review_tools<R, W, F, Fut>(
    provider: RunProvider,
    reader: R,
    mut writer: W,
    first_prompt: String,
    codex_cfg: Option<CodexAppServerConfig>,
    mut exec_tool: F,
) -> Result<(Zeroizing<Vec<String>>, Vec<ExecutedReviewTool>)>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
    F: FnMut(u64) -> Fut,
    Fut: Future<Output = Result<noldor::protocol::ReviewToolExecResult>>,
{
    let mut reader = BufReader::new(reader.take(MAX_CHILD_STDOUT_BYTES + 1));
    let mut answers = Zeroizing::new(Vec::new());
    let mut executed = Vec::new();
    let mut line = Zeroizing::new(Vec::new());
    let mut bytes = 0u64;
    let mut call_seq = 1u64;
    let mut finished = false;

    if provider == RunProvider::Codex {
        let cfg = codex_cfg.context("missing Codex app-server config")?;
        write_json_line(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "noldor", "version": noldor::VERSION}},
            }),
        )
        .await?;
        let init_resp = read_codex_rpc_response(&mut reader, &mut line, &mut bytes, 1).await?;
        ensure!(
            init_resp.get("error").is_none(),
            "Codex app-server initialize failed"
        );
        write_json_line(
            &mut writer,
            &json!({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
        )
        .await?;

        let mut thread_params = serde_json::Map::new();
        if let Some(m) = cfg.model {
            thread_params.insert("model".into(), Value::String(m));
        }
        thread_params.insert("sandbox".into(), Value::String("read-only".into()));
        thread_params.insert("approvalPolicy".into(), Value::String("never".into()));
        thread_params.insert("ephemeral".into(), Value::Bool(true));
        thread_params.insert("cwd".into(), Value::String(cfg.workdir));
        write_json_line(
            &mut writer,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "thread/start",
                "params": Value::Object(thread_params),
            }),
        )
        .await?;
        let thread_resp = read_codex_rpc_response(&mut reader, &mut line, &mut bytes, 2).await?;
        ensure!(
            thread_resp.get("error").is_none(),
            "Codex app-server thread/start failed"
        );
        let thread_id = thread_resp["result"]["thread"]["id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .context("missing Codex thread ID")?
            .to_owned();

        let mut rpc_id = 3u64;
        let mut next_prompt = Zeroizing::new(first_prompt);
        loop {
            let mut turn_params = serde_json::Map::new();
            turn_params.insert("threadId".into(), Value::String(thread_id.clone()));
            if let Some(ref eff) = cfg.effort {
                turn_params.insert("effort".into(), Value::String(eff.clone()));
            }
            turn_params.insert(
                "input".into(),
                json!([{"type": "text", "text": next_prompt.as_str()}]),
            );
            write_json_line(
                &mut writer,
                &json!({
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "method": "turn/start",
                    "params": Value::Object(turn_params),
                }),
            )
            .await?;

            let mut expected_turn_id: Option<String> = None;
            let mut turn_answer = String::new();
            loop {
                let value = read_next_json_line(&mut reader, &mut line, &mut bytes)
                    .await?
                    .context("Codex app-server closed before turn completed")?;
                if value.get("id").and_then(Value::as_u64) == Some(rpc_id)
                    && value.get("method").is_none()
                {
                    ensure!(value.get("error").is_none(), "Codex turn/start failed");
                    if let Some(tid) = value
                        .pointer("/result/turn/id")
                        .or_else(|| value.pointer("/result/id"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                    {
                        expected_turn_id = Some(tid.to_owned());
                    }
                    continue;
                }
                // Reject any unexpected server-to-client RPC request (e.g. approval / user input)
                // immediately so the turn can never hang waiting for interactive client input.
                if let Some(server_req_id) = value.get("id")
                    && value.get("method").and_then(Value::as_str).is_some()
                {
                    write_json_line(
                        &mut writer,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": server_req_id,
                            "error": {
                                "code": -32601,
                                "message": "server requests are disabled in tool-free review mode"
                            }
                        }),
                    )
                    .await?;
                    continue;
                }
                let notif_thread_ok = value
                    .pointer("/params/threadId")
                    .and_then(Value::as_str)
                    .is_none_or(|t| t == thread_id);
                if !notif_thread_ok {
                    continue;
                }
                match value.get("method").and_then(Value::as_str) {
                    Some("item/completed") => {
                        let notif_turn_ok = match (
                            expected_turn_id.as_deref(),
                            value.pointer("/params/turnId").and_then(Value::as_str),
                        ) {
                            (Some(exp), Some(got)) => exp == got,
                            _ => true,
                        };
                        let item = &value["params"]["item"];
                        if notif_turn_ok
                            && item.get("type").and_then(Value::as_str) == Some("agentMessage")
                            && let Some(text) = item.get("text").and_then(Value::as_str)
                        {
                            // Match the Verifier's Responses text projection by concatenating all
                            // completed assistant message items in order instead of keeping only
                            // the last item.
                            turn_answer.push_str(text);
                        }
                    }
                    Some("turn/completed") => {
                        let notif_turn_ok = match (
                            expected_turn_id.as_deref(),
                            value
                                .pointer("/params/turn/id")
                                .or_else(|| value.pointer("/params/turnId"))
                                .and_then(Value::as_str),
                        ) {
                            (Some(exp), Some(got)) => exp == got,
                            _ => true,
                        };
                        if !notif_turn_ok {
                            continue;
                        }
                        let status = value["params"]["turn"]["status"].as_str();
                        ensure!(status == Some("completed"), "Codex turn did not complete");
                        break;
                    }
                    _ => {}
                }
            }
            ensure!(
                !turn_answer.trim().is_empty(),
                "missing Codex assistant answer"
            );
            let answer = turn_answer;
            answers.push(answer.clone());
            rpc_id += 1;

            if noldor::review_tools::ReviewToolCall::parse(&answer).is_some() {
                ensure!(
                    !finished,
                    "review_tool_limit_exceeded: model requested another tool after finish=true"
                );
                let tool_res = exec_tool(call_seq).await?;
                call_seq += 1;
                let call_val: Value = serde_json::from_str(&tool_res.call_json)?;
                executed.push(ExecutedReviewTool {
                    call: call_val,
                    output: tool_res.output.clone(),
                });
                next_prompt = Zeroizing::new(tool_res.followup_prompt());
                finished = tool_res.finish;
            } else {
                drop(writer);
                break;
            }
        }
        return Ok((answers, executed));
    }

    // Claude Code and AGY streaming stdin/stdout JSON.
    let mut input = Some(writer);
    let mut session = None;
    send(
        input.as_mut().unwrap(),
        provider,
        &Zeroizing::new(first_prompt),
    )
    .await?;
    loop {
        let Some(value) = read_next_json_line(&mut reader, &mut line, &mut bytes).await? else {
            break;
        };
        let Some((id, answer)) = result(provider, &value)? else {
            continue;
        };
        ensure!(input.is_some(), "unexpected extra provider result");
        let current = session.get_or_insert_with(|| id.to_owned());
        ensure!(current == id, "provider changed conversations");
        let answer_owned = answer.to_owned();
        answers.push(answer_owned.clone());
        if noldor::review_tools::ReviewToolCall::parse(&answer_owned).is_some() {
            ensure!(
                !finished,
                "review_tool_limit_exceeded: model requested another tool after finish=true"
            );
            let tool_res = exec_tool(call_seq).await?;
            call_seq += 1;
            let call_val: Value = serde_json::from_str(&tool_res.call_json)?;
            executed.push(ExecutedReviewTool {
                call: call_val,
                output: tool_res.output.clone(),
            });
            let next_prompt = Zeroizing::new(tool_res.followup_prompt());
            finished = tool_res.finish;
            send(input.as_mut().unwrap(), provider, &next_prompt).await?;
        } else {
            drop(input.take());
        }
    }
    ensure!(
        !answers.is_empty() && input.is_none(),
        "provider closed before final review answer arrived"
    );
    Ok((answers, executed))
}

async fn read_next_json_line<R: AsyncRead + Unpin>(
    reader: &mut BufReader<tokio::io::Take<R>>,
    line: &mut Zeroizing<Vec<u8>>,
    bytes: &mut u64,
) -> Result<Option<Value>> {
    loop {
        line.zeroize();
        let n = reader.read_until(b'\n', line).await?;
        if n == 0 {
            return Ok(None);
        }
        *bytes += n as u64;
        ensure!(
            *bytes <= MAX_CHILD_STDOUT_BYTES,
            "provider stream exceeded the output limit"
        );
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let value: Value = serde_json::from_slice(line).context("invalid provider event")?;
        return Ok(Some(value));
    }
}

async fn read_codex_rpc_response<R: AsyncRead + Unpin>(
    reader: &mut BufReader<tokio::io::Take<R>>,
    line: &mut Zeroizing<Vec<u8>>,
    bytes: &mut u64,
    expected_id: u64,
) -> Result<Value> {
    loop {
        let value = read_next_json_line(reader, line, bytes)
            .await?
            .context("Codex app-server closed before replying")?;
        if value.get("id").and_then(Value::as_u64) == Some(expected_id) {
            return Ok(value);
        }
    }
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
    summary: &noldor::summary::VerifiedRevealSummary<'_>,
    paths: &(
        u64,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ),
    answers: &[String],
) -> Result<()> {
    use noldor::summary::read_verified_generation_bundle;
    let p = summary.payload();
    ensure!(
        p.chain_verified
            && p.all_turns_completed_2xx
            && !p.had_session_abort_or_error
            && p.turns_count == answers.len() + p.gemini_continuations.unwrap_or_default(),
        "incomplete follow-up proof"
    );
    let (_, summary_path, archive_path, key_path) = paths;
    let files = read_verified_generation_bundle(summary_path, archive_path, key_path)?;
    let archive = files.decrypt_archive()?;
    let mut expected = answers.iter();
    summary.verify_archive_with_outputs(&archive, |body| {
        ensure!(
            expected.next().is_some_and(|answer| matches_response(body, answer)),
            "answer differs from signed response"
        );
        Ok(())
    })?;
    ensure!(expected.next().is_none(), "missing follow-up output");
    Ok(())
}

/// Verifies that the terminal `paper-review-v3:` summary archive's authenticated
/// responses match the trailing CLI answers (always binding the published final
/// report `answers.last()` to the signed terminal response, including across
/// upstream transport reconnects).
pub(super) fn check_review_archive(
    summary: &noldor::summary::VerifiedRevealSummary<'_>,
    paths: &(
        u64,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ),
    answers: &[String],
) -> Result<()> {
    use noldor::summary::read_verified_generation_bundle;
    let p = summary.payload();
    ensure!(
        p.chain_verified
            && p.all_turns_completed_2xx
            && !p.had_session_abort_or_error
            && p.turns_count >= 1
            && !answers.is_empty(),
        "incomplete review proof"
    );
    let logical_terminal_turns = p
        .turns_count
        .checked_sub(p.gemini_continuations.unwrap_or_default())
        .filter(|&n| n >= 1 && n <= answers.len())
        .context("review summary turn count disagrees with CLI answers")?;
    let expected_slice = &answers[answers.len() - logical_terminal_turns..];
    let (_, summary_path, archive_path, key_path) = paths;
    let files = read_verified_generation_bundle(summary_path, archive_path, key_path)?;
    let archive = files.decrypt_archive()?;
    let mut expected = expected_slice.iter();
    summary.verify_archive_with_outputs(&archive, |body| {
        ensure!(
            expected
                .next()
                .is_some_and(|answer| matches_response(body, answer)),
            "review answer differs from signed provider response"
        );
        Ok(())
    })?;
    ensure!(
        expected.next().is_none(),
        "missing authenticated review output"
    );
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

    #[tokio::test]
    async fn drive_review_tools_handles_claude_agy_and_codex_app_server() {
        let calc_req = r#"{"tool":"calculate","script":"print(2+2)"}"#;
        let final_report = r#"{"checkId":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","findings":[]}"#;

        // 1. Claude & AGY streaming multi-turn loop
        for provider in [Claude, Agy] {
            let (in_w, in_r) = duplex(16 * 1024);
            let (out_w, out_r) = duplex(16 * 1024);
            let driver = drive_review_tools(
                provider,
                out_r,
                in_w,
                "PAPER_PROMPT".into(),
                None,
                |seq| async move {
                    assert_eq!(seq, 1);
                    Ok(noldor::protocol::ReviewToolExecResult {
                        call_json: r#"{"script":"print(2+2)","tool":"calculate"}"#.into(),
                        output: "[4]".into(),
                        finish: false,
                    })
                },
            );
            let mock = async move {
                let mut reader = BufReader::new(in_r);
                let mut out_w = out_w;
                let mut line = String::new();
                reader.read_line(&mut line).await.unwrap();
                assert!(line.contains("PAPER_PROMPT"));
                out_w
                    .write_all(success(provider, "sess-1", calc_req).as_bytes())
                    .await
                    .unwrap();
                out_w.flush().await.unwrap();

                line.clear();
                reader.read_line(&mut line).await.unwrap();
                assert!(line.contains("[4]"));
                out_w
                    .write_all(success(provider, "sess-1", final_report).as_bytes())
                    .await
                    .unwrap();
                out_w.flush().await.unwrap();
                out_w.shutdown().await.unwrap();
            };
            let (res, ()) = timeout(Duration::from_secs(3), async { tokio::join!(driver, mock) })
                .await
                .unwrap();
            let (answers, tools) = res.unwrap();
            assert_eq!(answers.as_slice(), [calc_req, final_report]);
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].output, "[4]");
        }

        // 2. Codex app-server JSON-RPC multi-turn loop
        let (in_w, in_r) = duplex(16 * 1024);
        let (out_w, out_r) = duplex(16 * 1024);
        let driver = drive_review_tools(
            Codex,
            out_r,
            in_w,
            "PAPER_PROMPT".into(),
            Some(CodexAppServerConfig {
                model: Some("gpt-6.3-astra".into()),
                effort: Some("high".into()),
                workdir: "/workspace".into(),
            }),
            |seq| async move {
                assert_eq!(seq, 1);
                Ok(noldor::protocol::ReviewToolExecResult {
                    call_json: r#"{"script":"print(2+2)","tool":"calculate"}"#.into(),
                    output: "[4]".into(),
                    finish: false,
                })
            },
        );
        let mock = async move {
            let mut reader = BufReader::new(in_r);
            let mut out_w = out_w;
            let mut line = String::new();
            // initialize
            reader.read_line(&mut line).await.unwrap();
            let init: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(init["method"], "initialize");
            out_w
                .write_all(b"{\"id\":1,\"result\":{\"userAgent\":\"codex\"}}\n")
                .await
                .unwrap();
            // initialized
            line.clear();
            reader.read_line(&mut line).await.unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(&line).unwrap()["method"],
                "initialized"
            );
            // thread/start
            line.clear();
            reader.read_line(&mut line).await.unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(&line).unwrap()["method"],
                "thread/start"
            );
            out_w
                .write_all(b"{\"id\":2,\"result\":{\"thread\":{\"id\":\"thr-1\"}}}\n")
                .await
                .unwrap();
            // turn 1
            line.clear();
            reader.read_line(&mut line).await.unwrap();
            let t1: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(t1["method"], "turn/start");
            assert_eq!(t1["params"]["input"][0]["text"], "PAPER_PROMPT");
            out_w
                .write_all(b"{\"id\":3,\"result\":{\"turn\":{\"id\":\"t1\"}}}\n")
                .await
                .unwrap();
            out_w
                .write_all(
                    format!(
                        "{}\n{}\n",
                        json!({"method":"item/completed","params":{"item":{"type":"agentMessage","text":calc_req}}}),
                        json!({"method":"turn/completed","params":{"turn":{"status":"completed"}}})
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            // turn 2
            line.clear();
            reader.read_line(&mut line).await.unwrap();
            let t2: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(t2["method"], "turn/start");
            assert!(t2["params"]["input"][0]["text"]
                .as_str()
                .unwrap()
                .contains("[4]"));
            out_w
                .write_all(b"{\"id\":4,\"result\":{\"turn\":{\"id\":\"t2\"}}}\n")
                .await
                .unwrap();
            out_w
                .write_all(
                    format!(
                        "{}\n{}\n",
                        json!({"method":"item/completed","params":{"item":{"type":"agentMessage","text":final_report}}}),
                        json!({"method":"turn/completed","params":{"turn":{"status":"completed"}}})
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            out_w.shutdown().await.unwrap();
        };
        let (res, ()) = timeout(Duration::from_secs(3), async { tokio::join!(driver, mock) })
            .await
            .unwrap();
        let (answers, tools) = res.unwrap();
        assert_eq!(answers.as_slice(), [calc_req, final_report]);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].output, "[4]");
    }
}
