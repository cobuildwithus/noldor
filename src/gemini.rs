//! One Gemini long decode can span several authenticated HTTP exchanges.
//! Keep only digests in live state. Each exchange still gets its own audit
//! leaf and a checkpoint can never close a session successfully.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha384};

use crate::tls13::sha384_bytes;

pub(crate) const MODEL: &str = "gemini-4-neon";
pub(crate) const STREAM: &str = "/v1internal:streamGenerateContent?alt=sse";

#[derive(Default, Copy, Clone)]
pub(crate) enum Segment {
    #[default]
    Disabled,
    Thinking,
    Output,
    Checkpoint([u8; 48]),
}

impl Segment {
    /// Only a thought-only single candidate may pause. In particular, never
    /// drop a partial answer or a tool call when selecting the final output.
    pub(crate) fn observe(&mut self, candidate: &Value, single: bool) -> Result<bool> {
        if matches!(self, Self::Disabled) {
            return Ok(false);
        }
        ensure!(
            !matches!(self, Self::Checkpoint(_)),
            "candidate after Gemini checkpoint"
        );
        if !single || candidate.get("content").is_some_and(|c| !thinking_only(c)) {
            *self = Self::Output;
        }
        // Some streams emit rolling tokens during decoding, including on
        // the final answer. Only CONTINUATION permits another request.
        if candidate.get("finishReason").and_then(Value::as_str) != Some("CONTINUATION") {
            return Ok(false);
        }
        let token = candidate.get("continuationToken");
        ensure!(
            matches!(self, Self::Thinking) && candidate.get("finish_reason").is_none(),
            "invalid Gemini checkpoint"
        );
        let Some(token) = token
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty() && s.trim() == *s)
        else {
            bail!("missing Gemini continuation token");
        };
        *self = Self::Checkpoint(sha384_bytes(token.as_bytes()));
        Ok(true)
    }

    pub(crate) fn token(self) -> Option<[u8; 48]> {
        match self {
            Self::Checkpoint(digest) => Some(digest),
            _ => None,
        }
    }
}

fn thinking_only(content: &Value) -> bool {
    let Some(fields) = content.as_object() else {
        return false;
    };
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "role" | "parts"))
    {
        return false;
    }
    let Some(parts) = fields.get("parts") else {
        return true;
    };
    parts.as_array().is_some_and(|parts| {
        parts.iter().all(|part| {
            let Some(fields) = part.as_object() else {
                return false;
            };
            fields.iter().all(|(key, value)| match key.as_str() {
                "text" => value.as_str().is_some_and(|text| {
                    text.is_empty() || part.get("thought") == Some(&Value::Bool(true))
                }),
                "thought" => value.is_boolean(),
                "thoughtSignature" => value.is_string(),
                _ => false,
            })
        })
    })
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Decode {
    pending: Option<Checkpoint>,
    count: usize,
}

#[derive(Debug, Clone)]
struct Checkpoint {
    request: [u8; 48],
    token: [u8; 48],
}

fn request_digest(value: &Value) -> Result<[u8; 48]> {
    let mut request = value.clone();
    let Some(inner) = request.get_mut("request").and_then(Value::as_object_mut) else {
        bail!("missing Gemini request");
    };
    inner.remove("continuationToken");
    let mut digest = Sha384::new();
    serde_json::to_writer(&mut digest, &request)?;
    Ok(digest.finalize().into())
}

impl Decode {
    pub(crate) fn pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn count(&self) -> Option<usize> {
        (self.count > 0).then_some(self.count)
    }

    /// Check before forwarding, then retire the checkpoint only after a
    /// verified response. Repeated requests must match the full envelope.
    pub(crate) fn check(&self, request: Option<&Value>) -> Result<()> {
        let token = request.and_then(|r| r.pointer("/request/continuationToken"));
        let Some(expected) = &self.pending else {
            ensure!(
                token.is_none_or(Value::is_null),
                "unbound Gemini continuation"
            );
            return Ok(());
        };
        ensure!(
            token
                .and_then(Value::as_str)
                .is_some_and(|s| sha384_bytes(s.as_bytes()) == expected.token)
                && request_digest(request.context("missing Gemini request")?)? == expected.request,
            "Gemini continuation mismatch"
        );
        Ok(())
    }

    pub(crate) fn replay(
        &mut self,
        host: &str,
        line: &str,
        request: &Value,
        response: &[u8],
    ) -> Result<()> {
        use crate::policy::{
            LiveResponseInspection, ResponseBodyFraming,
            extract_request_model_and_effort_from_value,
        };
        let mut fields = line.split_ascii_whitespace();
        if fields.next() != Some("POST") || fields.next() != Some(STREAM) {
            ensure!(!self.pending(), "Gemini resume changed endpoints");
            return Ok(());
        }
        let req = extract_request_model_and_effort_from_value(Some(host), Some(STREAM), request)?;
        let (inspection, token) =
            LiveResponseInspection::http(Some(&req), response, ResponseBodyFraming::Sse, true);
        let info = inspection.into_info(req.expected_response_family);
        ensure!(
            !info.has_error_or_incomplete
                && req.canonical_model.as_deref() == Some(MODEL)
                && info.canonical_model.as_deref() == Some(MODEL),
            "invalid Gemini segment"
        );
        self.record(Some(request), token)
    }

    pub(crate) fn record(
        &mut self,
        request: Option<&Value>,
        token: Option<[u8; 48]>,
    ) -> Result<()> {
        self.check(request)?;
        let next = match token {
            None => None,
            Some(token) => Some(Checkpoint {
                request: match &self.pending {
                    Some(previous) => previous.request,
                    None => request_digest(request.context("missing Gemini request")?)?,
                },
                token,
            }),
        };
        self.count += usize::from(self.pending());
        self.pending = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{LiveResponseInspection, ModelPolicy, ReasoningEffort};
    use crate::response_stream::ResponseBodyFraming;
    use serde_json::json;

    const HOST: &str = "daily-cloudcode-pa.googleapis.com";

    fn input() -> Value {
        json!({"model":MODEL, "project":"ocean", "request":{
            "contents":[{"role":"user","parts":[{"text":"Count the squares."}]}],
            "generationConfig":{"thinkingConfig":{"thinkingLevel":100}},
            "tools":[{"functionDeclarations":[{"name":"area"}]}]
        }})
    }

    fn policy() -> ModelPolicy {
        ModelPolicy {
            allowed_models: vec![MODEL.into()],
            min_reasoning_effort: Some(ReasoningEffort::XHigh),
            ..Default::default()
        }
    }

    fn inspect(candidates: &[Value], grant: bool) -> Result<Option<[u8; 48]>> {
        let policy = policy();
        let request =
            policy.validate_request_json(Some(HOST), Some(STREAM), &input(), true, false)?;
        let mut body = String::new();
        for c in candidates {
            let event = json!({"response":{"modelVersion":MODEL,"candidates":[c]}});
            body.push_str(&format!("data: {event}\n\n"));
        }
        let (inspection, token) = LiveResponseInspection::http(
            Some(&request),
            body.as_bytes(),
            ResponseBodyFraming::Sse,
            grant,
        );
        inspection.validate(&policy, "HTTP/1.1 200 OK", None)?;
        Ok(token)
    }

    fn pause(token: &str) -> Value {
        json!({"index":0,"finishReason":"CONTINUATION","continuationToken":token})
    }

    #[test]
    fn gemini_checkpoint_is_scoped_to_live_thought_only_segments() -> Result<()> {
        let thinking =
            json!({"content":{"role":"model","parts":[{"thought":true,"text":"nearly"}]}});
        let end = json!({"finishReason":"STOP","continuationToken":"lily","content":{"parts":[{"text":"5"}]}});
        let token = pause("orchid");
        let repeat = json!({"content":{"parts":[{"text":""}]},"continuationToken":"orchid"});
        assert_eq!(
            inspect(&[thinking, repeat.clone(), repeat, token.clone()], true)?,
            Some(sha384_bytes(b"orchid"))
        );
        assert_eq!(inspect(std::slice::from_ref(&end), true)?, None);
        assert!(inspect(std::slice::from_ref(&token), false).is_err());
        for bad in [
            vec![pause("")],
            vec![pause("  ")],
            vec![json!({"finishReason":"CONTINUATION"})],
            vec![json!({"finishReason":"MAX_TOKENS"})],
            vec![json!({"finishReason":"SAFETY"})],
            vec![
                json!({"finishReason":"CONTINUATION","continuationToken":"r","finish_reason":"STOP"}),
            ],
            vec![json!({"index":1,"finishReason":"CONTINUATION","continuationToken":"rose"})],
            vec![
                json!({"content":{"parts":[{"text":"partial"}]}}),
                token.clone(),
            ],
            vec![
                json!({"content":{"parts":[{"functionCall":{"name":"area"}}]}}),
                token.clone(),
            ],
            vec![
                json!({"content":{"parts":[{"thought":true,"text":42}]}}),
                token.clone(),
            ],
            vec![
                json!({"content":{"functionCall":{"name":"area"}}}),
                token.clone(),
            ],
            vec![end.clone(), token.clone()],
            vec![token.clone(), end],
            vec![token.clone(), token],
        ] {
            assert!(inspect(&bad, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn gemini_checkpoint_binds_each_resume_to_latest_token_and_original_request() -> Result<()> {
        let mut state = Decode::default();
        let base = input();
        let mut next = base.clone();
        next["request"]["continuationToken"] = json!("linen");
        assert!(
            policy()
                .validate_request_json(Some(HOST), Some(STREAM), &next, true, false)
                .is_err()
        );
        policy().validate_request_json(Some(HOST), Some(STREAM), &next, false, false)?;
        assert!(state.check(Some(&next)).is_err());
        state.record(Some(&base), Some(sha384_bytes(b"linen")))?;
        assert!(state.pending());
        assert!(state.check(Some(&base)).is_err());
        for path in [
            "/project",
            "/model",
            "/request/contents/0/parts/0/text",
            "/request/generationConfig/thinkingConfig/thinkingLevel",
            "/request/tools",
            "/request/continuationToken",
        ] {
            let mut changed = next.clone();
            *changed.pointer_mut(path).unwrap() = json!("satin");
            assert!(state.check(Some(&changed)).is_err());
        }
        state.record(Some(&next), Some(sha384_bytes(b"denim")))?;
        assert!(state.check(Some(&next)).is_err());
        next["request"]["continuationToken"] = json!("denim");
        state.record(Some(&next), None)?;
        assert!(!state.pending());
        assert_eq!(state.count(), Some(2));
        assert!(state.check(Some(&next)).is_err());
        Ok(())
    }
}
