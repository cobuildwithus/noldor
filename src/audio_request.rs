//! Optional commitments for a Codex audio request, a recording handoff or a
//! handoff with a WebSocket follow-up. The relying party pins the contexts and checks the
//! expected prompts, intermediate answer, signer, audio digest, task and output.

use crate::policy::{
    CODEX_POST as ENDPOINT, CODEX_WS as WS_ENDPOINT, parse_json_value_no_duplicate_keys,
};
use crate::tls13::sha384_bytes;
use ::base64::{
    Engine,
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha384};
use zeroize::Zeroizing;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioRequest {
    pub context_sha384: String,
    pub audio_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff: Option<AudioHandoff>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioHandoff {
    pub first_output_sha384: String,
    pub audio_prompt_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up: Option<AudioFollowUp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioFollowUp {
    pub context_sha384: String,
    pub audio_output_sha384: String,
    pub prompt_sha384: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<AudioContinuation>,
}

/// The preceding answer and the question asked after it. The last answer
/// remains in the summary's final_output_sha384.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioContinuation {
    pub output_sha384: String,
    pub prompt_sha384: String,
}

/// Ordered file commitments for a single, task-scoped WebSocket generation.
/// Field order is part of the signed canonical JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptInputs {
    pub context_sha384: String,
    pub attachments: Vec<PromptAttachment>,
    pub single_use: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptAttachment {
    pub media_type: String,
    pub sha384: String,
    pub bytes: u64,
}

pub fn is_prompt(task: Option<&str>) -> bool {
    task.and_then(|s| s.strip_prefix("prompt-v1:")).is_some_and(|id| {
        id.len() == 64 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

pub(crate) fn prompt_parts(user: &Value) -> Option<(&[Value], &str)> {
    if user["role"] != "user" || user["type"] != "message" || !user_message_fields(user) {
        return None;
    }
    let (text, parts) = user.get("content")?.as_array()?.split_last()?;
    if !(1..=2).contains(&parts.len()) || text["type"] != "input_text" || text.as_object()?.len() != 2 {
        return None;
    }
    for part in parts {
        if part["type"] != "input_audio" || part.as_object()?.len() != 2
            || part["audio_url"].as_str()?.strip_prefix("data:audio/mpeg;base64,")?.is_empty()
        {
            return None;
        }
    }
    let question = text["text"].as_str()?;
    (!question.trim().is_empty()).then_some((parts, question))
}

pub(crate) fn prompt_commitment(body: &Value) -> Option<(PromptInputs, &str)> {
    if body["type"] != "response.create" || body.get("generate").is_some()
        || ["conversation", "request", "messages", "prompt", "contents"].iter().any(|k| body.get(k).is_some())
    {
        return None;
    }
    let (user, prefix) = body.get("input")?.as_array()?.split_last()?;
    for item in prefix {
        if item["role"] != "developer" || !matches!(item["type"].as_str(), Some("message" | "additional_tools")) {
            return None;
        }
    }
    let (parts, question) = prompt_parts(user)?;
    let mut attachments = Vec::with_capacity(parts.len());
    for part in parts {
        let encoded = part["audio_url"].as_str()?.strip_prefix("data:audio/mpeg;base64,")?;
        let (sha384, bytes) = audio_details(encoded)?;
        attachments.push(PromptAttachment { media_type: "audio/mpeg".into(), sha384, bytes });
    }
    let context_sha384 = template_digest(body, prefix, user, Template::WebSocket)?;
    Some((PromptInputs { context_sha384, attachments, single_use: true }, question))
}

pub(crate) fn prompt_reveal(line: &str, request: &Value, inputs: &PromptInputs, question: &str) -> bool {
    line == WS_ENDPOINT && prompt_commitment(request)
        .is_some_and(|(actual, text)| &actual == inputs && digest(text) == question)
}

fn digest(text: &str) -> String {
    hex::encode(sha384_bytes(text.as_bytes()))
}

pub fn is_isolated(task: Option<&str>) -> bool {
    task.is_some_and(|id| id.starts_with("audio-v1:"))
}

pub fn is_handoff(task: Option<&str>) -> bool {
    task.is_some_and(|id| id.starts_with("audio-v2:"))
}

/// Tasks that require a recording-specific proof in the signed summary.
pub fn is_recording(task: Option<&str>) -> bool {
    is_isolated(task) || is_handoff(task) || requires_audio_websocket(task)
}

/// These tasks must use one WebSocket for the entire model exchange.
pub fn requires_audio_websocket(task: Option<&str>) -> bool {
    is_follow_up(task) || is_prompt(task)
}

pub fn is_follow_up(task: Option<&str>) -> bool {
    task.is_some_and(|id| id.starts_with("audio-v3:")) || has_continuation(task)
}

pub(crate) fn has_continuation(task: Option<&str>) -> bool {
    task.is_some_and(|id| id.starts_with("audio-v4:"))
}

fn uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

// Preserve every field and its position. Normalize only typed, ephemeral
// identifiers in the Codex transport metadata, never arbitrary message text.
fn normalize_metadata(metadata: &mut Value) -> Option<()> {
    for (name, value) in metadata.as_object_mut()? {
        match name.as_str() {
            "installation_id"
            | "session_id"
            | "thread_id"
            | "turn_id"
            | "root_turn_id"
            | "context_window_id"
            | "x-codex-installation-id"
                if uuid(value.as_str()?) =>
            {
                *value = Value::Null;
            }
            "window_id" | "x-codex-window-id"
                if value.as_str()?.strip_suffix(":0").is_some_and(uuid) =>
            {
                *value = Value::Null;
            }
            "turn_started_at_unix_ms" if value.is_u64() => *value = Value::Null,
            _ => {}
        }
    }
    Some(())
}

pub(crate) const MESSAGE_META: &str = "internal_chat_message_metadata_passthrough";

fn message_stamp(meta: &Value) -> bool {
    meta["turn_id"].as_str().is_some_and(uuid) && meta["create_time"].is_number()
}

// New Codex clients describe the source of each content block. Accept only
// user-origin blocks in their original order, with no other metadata.
fn user_provenance(meta: &Value, user: &Value) -> bool {
    let kinds: &[&str] = match user["content"].as_array().map(Vec::len) {
        Some(1) => &["user.text"],
        Some(2) => &["user.audio", "user.text"],
        Some(3) => &["user.audio", "user.audio", "user.text"],
        _ => return false,
    };
    meta.as_object().is_some_and(|m| m.len() == 4)
        && message_stamp(meta)
        && meta["content_item_kinds"].as_array().is_some_and(|v| v == kinds)
        && meta["content_item_metadata"].as_array().is_some_and(|items| {
            items.len() == kinds.len() && items.iter().all(|entry| {
                entry.as_object().is_some_and(|m| m.len() == 1)
                    && entry["provenance"].as_object().is_some_and(|m| m.len() == 1)
                    && entry["provenance"]["type"] == "user"
            })
        })
}

fn user_message_fields(user: &Value) -> bool {
    user.as_object().is_some_and(|m| m.iter().all(|(k, v)| match k.as_str() {
        "id" | "role" | "type" | "content" => true,
        MESSAGE_META => user_provenance(v, user),
        _ => false,
    }))
}

pub(crate) fn encoded_audio(user: &Value) -> Option<&str> {
    if user.get("type")? != "message" || user.get("role")? != "user" {
        return None;
    }
    let [audio, text] = user.get("content")?.as_array()?.as_slice() else {
        return None;
    };
    if audio.get("type")? != "input_audio"
        || audio.as_object()?.len() != 2
        || text.get("type")? != "input_text"
        || text.as_object()?.len() != 2
        || text.get("text")?.as_str()?.trim().is_empty()
    {
        return None;
    }
    audio
        .get("audio_url")?
        .as_str()?
        .strip_prefix("data:audio/mpeg;base64,")
}

pub(crate) fn isolated_input(body: &Value) -> Option<(&Value, &[Value], &str)> {
    let (user, prefix) = body.get("input")?.as_array()?.split_last()?;
    let audio = encoded_audio(user)?;
    prefix
        .iter()
        .all(|item| item["role"] == "developer")
        .then_some((user, prefix, audio))
}

pub(crate) fn commitment(
    task: Option<&str>,
    host: &str,
    line: &str,
    request: Option<&Value>,
) -> Option<AudioRequest> {
    isolated_commitment(task, host, line, request?, Template::Http)
}

fn isolated_commitment(
    task: Option<&str>,
    host: &str,
    line: &str,
    body: &Value,
    template: Template,
) -> Option<AudioRequest> {
    if !is_isolated(task) || host != "chatgpt.com" || line != ENDPOINT {
        return None;
    }
    let (user, prefix, encoded) = isolated_input(body)?;
    Some(AudioRequest {
        context_sha384: template_digest(body, prefix, user, template)?,
        audio_sha384: audio_digest(encoded)?,
        handoff: None,
    })
}

// Decode complete quartets directly into a reusable, zeroized buffer. Only
// the final block may have padding. Both engines reject nonzero trailing bits.
const AUDIO_BLOCK: usize = 16 * 1024;

fn audio_digest(encoded: &str) -> Option<String> {
    Some(audio_details(encoded)?.0)
}

fn audio_details(encoded: &str) -> Option<(String, u64)> {
    if encoded.is_empty() || !encoded.len().is_multiple_of(4) {
        return None;
    }
    let mut bytes = Zeroizing::new(vec![0_u8; AUDIO_BLOCK / 4 * 3]);
    let mut hash = Sha384::new();
    let mut size = 0u64;
    let mut blocks = encoded.as_bytes().chunks(AUDIO_BLOCK).peekable();
    while let Some(block) = blocks.next() {
        let engine = if blocks.peek().is_some() {
            &STANDARD_NO_PAD
        } else {
            &STANDARD
        };
        let len = engine.decode_slice(block, &mut bytes).ok()?;
        hash.update(&bytes[..len]);
        size += len as u64;
    }
    Some((hex::encode(hash.finalize()), size))
}

// Both handoff requests must project to the same audio template. The user
// blocks have strictly checked shapes and their text is committed separately.
// Only copy the envelope, never the base64 input.
enum Template {
    LegacyIsolated,
    Http,
    WebSocket,
}

fn template_digest(body: &Value, prefix: &[Value], user: &Value, template: Template) -> Option<String> {
    let mut context = Value::Object(
        body.as_object()?
            .iter()
            .filter(|(k, _)| *k != "input")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    );
    let mut items = prefix.to_vec();
    let mut last: serde_json::Map<String, Value> = user
        .as_object()?
        .iter()
        .filter(|(k, _)| *k != "content")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    // A handoff compares text and audio turns. Keep a presence marker
    // only after validating every user block. Codex also stamps developer
    // messages on each run. Preserve their content and provenance verbatim.
    if !matches!(template, Template::LegacyIsolated)
        && let Some(meta) = last.get_mut(MESSAGE_META)
    {
        if !user_provenance(meta, user) {
            return None;
        }
        *meta = Value::Null;
        for item in &mut items {
            if item["role"] == "developer" && item["type"] == "message"
                && let Some(m) = item.get_mut(MESSAGE_META)
            {
                if !message_stamp(m) {
                    return None;
                }
                m["turn_id"] = Value::Null;
                m["create_time"] = Value::Null;
            }
        }
    }
    // The text-only opening must match a single clip. Ordered prompts retain each slot.
    let files = user["content"].as_array()?.len().checked_sub(1)?.max(1);
    let mut markers = vec![serde_json::json!({"type":"input_audio"}); files];
    markers.push(serde_json::json!({"type":"input_text"}));
    last.insert("content".into(), Value::Array(markers));
    items.push(Value::Object(last));
    for item in &mut items {
        if let Some(id) = item.get_mut("id") {
            let raw = id.as_str()?;
            let suffix = raw
                .strip_prefix("msg_")
                .or_else(|| raw.strip_prefix("at_"))?;
            if !uuid(suffix) {
                return None;
            }
            *id = Value::Null;
        }
    }
    context["input"] = Value::Array(items);
    if matches!(template, Template::WebSocket) {
        // The continuity checker separately binds this ID to the authenticated
        // preceding response (or the empty transport warm-up for turn one).
        if let Some(id) = context.get_mut("previous_response_id") {
            if id.as_str()?.is_empty() {
                return None;
            }
            *id = Value::Null;
        }
        if let Some(ms) = context.pointer_mut("/client_metadata/x-codex-ws-stream-request-start-ms") {
            if !ms.is_u64() && !ms.as_str()?.as_bytes().iter().all(u8::is_ascii_digit) {
                return None;
            }
            *ms = Value::Null;
        }
    }
    if let Some(key) = context.get_mut("prompt_cache_key") {
        if !uuid(key.as_str()?) {
            return None;
        }
        *key = Value::Null;
    }
    if let Some(meta) = context.get_mut("client_metadata") {
        normalize_metadata(meta)?;
        if let Some(turn) = meta.get_mut("x-codex-turn-metadata") {
            *turn = parse_json_value_no_duplicate_keys(turn.as_str()?.as_bytes()).ok()?;
            normalize_metadata(turn)?;
        }
    }
    context.sort_all_objects();
    let encoded = Zeroizing::new(serde_json::to_vec(&context).ok()?);
    Some(hex::encode(sha384_bytes(&encoded)))
}

pub(crate) fn opening_text(user: &Value) -> Option<&str> {
    let [block] = user.get("content")?.as_array()?.as_slice() else {
        return None;
    };
    let text = block.get("text")?.as_str()?;
    (user["role"] == "user"
        && user["type"] == "message"
        && user_message_fields(user)
        && block["type"] == "input_text"
        && block.as_object()?.len() == 2
        && !text.trim().is_empty())
    .then_some(text)
}

fn opening(items: &[Value]) -> Option<(&[Value], &Value, &str)> {
    let (user, prefix) = items.split_last()?;
    let text = opening_text(user)?;
    prefix
        .iter()
        .all(|item| item["role"] == "developer")
        .then_some((prefix, user, text))
}

// Only a single visible, unannotated reply may intervene. No system updates,
// additional user messages, tool items or opaque reasoning are accepted here.
fn reply_text(reply: &Value) -> Option<&str> {
    let [block] = reply.get("content")?.as_array()?.as_slice() else {
        return None;
    };
    let text = block.get("text")?.as_str()?;
    let id = reply.get("id")?.as_str()?.strip_prefix("msg_")?;
    // Codex labels its own replayed text "unknown". Only the signed first
    // answer digest can authenticate that text, never this transport stamp.
    let fields = match reply.get(MESSAGE_META) {
        None => 6,
        Some(meta) if meta.as_object()?.len() == 3 && message_stamp(meta)
            && meta["content_item_kinds"].as_array()?.as_slice() == ["unknown"] => 7,
        _ => return None,
    };
    (reply["type"] == "message"
        && reply["role"] == "assistant"
        && reply["status"] == "completed"
        && reply["phase"] == "final_answer"
        && reply.as_object()?.len() == fields
        && (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        && block["type"] == "output_text"
        && block.as_object()?.len() == 4
        && block.get("annotations")?.as_array()?.is_empty()
        && block.get("logprobs")?.as_array()?.is_empty()
        && !text.trim().is_empty())
    .then_some(text)
}

pub(crate) fn is_handoff_input(body: &Value) -> bool {
    let Some(items) = body.get("input").and_then(Value::as_array) else {
        return false;
    };
    opening(items).is_some()
        || matches!(items.as_slice(), [start @ .., reply, audio]
        if opening(start).is_some() && reply_text(reply).is_some() && encoded_audio(audio).is_some())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Opening {
    context: String,
    prompt: String,
    answer: String,
}

impl Opening {
    fn from_request(body: &Value, items: &[Value], answer: &str) -> Option<Self> {
        let (prefix, user, text) = opening(items)?;
        Some(Self {
            context: template_digest(body, prefix, user, Template::Http)?,
            prompt: digest(text),
            answer: answer.to_owned(),
        })
    }

    fn finish(&self, body: &Value) -> Option<AudioRequest> {
        let [start @ .., reply, user] = body.get("input")?.as_array()?.as_slice() else {
            return None;
        };
        let encoded = encoded_audio(user)?;
        let replay = Self::from_request(body, start, &digest(reply_text(reply)?))?;
        let (prefix, _, _) = opening(start)?;
        if &replay != self || template_digest(body, prefix, user, Template::Http)? != self.context {
            return None;
        }
        Some(AudioRequest {
            context_sha384: self.context.clone(),
            audio_sha384: audio_digest(encoded)?,
            handoff: Some(AudioHandoff {
                first_output_sha384: self.answer.clone(),
                audio_prompt_sha384: digest(user["content"][1]["text"].as_str()?),
                follow_up: None,
            }),
        })
    }
}

// The opening carries the developer prefix. Continuations must be
// one-item deltas. Never accept a repeated transcript, even on reconnect.
fn ws_input(index: usize, body: &Value) -> Option<(&[Value], &Value, &str)> {
    if body["type"] != "response.create" || body.get("generate").is_some() {
        return None;
    }
    let items = body.get("input")?.as_array()?;
    if index == 0 {
        return opening(items);
    }
    let [user] = items.as_slice() else { return None };
    if body.get("previous_response_id")?.as_str()?.is_empty() {
        return None;
    }
    let text = match index {
        1 => {
            encoded_audio(user)?;
            user["content"][1]["text"].as_str()?
        }
        2 | 3 => opening_text(user)?,
        _ => return None,
    };
    Some((&[], user, text))
}

/// Check a sanitized turn locally before forwarding any bytes. Only the
/// standalone relay uses this gate. The verifier checks the sequence again.
#[derive(Default)]
pub struct FollowUpGuard {
    next: usize,
    warmed: bool,
    continuation: bool,
    prompt: bool,
}

impl FollowUpGuard {
    pub fn for_task(task: Option<&str>) -> Self {
        Self { continuation: has_continuation(task), prompt: is_prompt(task), ..Self::default() }
    }

    pub fn accept(&mut self, bytes: &[u8]) -> bool {
        let Ok(request) = parse_json_value_no_duplicate_keys(bytes) else {
            return false;
        };
        if self.next == 0 && !self.warmed && crate::policy::is_codex_ws_warmup_request(&request) {
            self.warmed = true;
            return true;
        }
        if self.prompt {
            if self.next != 0 || prompt_commitment(&request).is_none() {
                return false;
            }
            self.next += 1;
            return true;
        }
        if (self.next == 3 && !self.continuation) || ws_input(self.next, &request).is_none() {
            return false;
        }
        self.next += 1;
        true
    }
}

#[derive(Clone, Debug)]
enum WsProgress {
    Requested { context: String, answer: String },
    Heard { context: String, audio: String, handoff: AudioHandoff },
}

// Keep only digests between turns. Both the verifier and the local relay
// compute this state from their independently authenticated requests.
#[derive(Clone, Debug, Default)]
pub(crate) struct AudioSession {
    legacy: bool,
    opening: Option<Opening>,
    ws: Option<WsProgress>,
    evidence: Option<AudioRequest>,
    prompt: Option<PromptInputs>,
}

impl AudioSession {
    pub(crate) fn legacy() -> Self {
        Self { legacy: true, ..Self::default() }
    }

    fn record_ws(&mut self, index: usize, body: &Value, answer: &str, continuation: bool) -> Option<()> {
        let prior = self.ws.take();
        let (prefix, user, prompt) = ws_input(index, body)?;
        let template = template_digest(body, prefix, user, Template::WebSocket)?;
        match (index, prior) {
            (0, None) => {
                self.ws = Some(WsProgress::Requested { context: template, answer: answer.to_owned() });
            }
            (1, Some(WsProgress::Requested { context, answer: first_output_sha384 })) => {
                self.ws = Some(WsProgress::Heard {
                    context,
                    audio: audio_digest(encoded_audio(user)?)?,
                    handoff: AudioHandoff {
                        first_output_sha384,
                        audio_prompt_sha384: digest(prompt),
                        follow_up: Some(AudioFollowUp {
                            context_sha384: template,
                            audio_output_sha384: answer.to_owned(),
                            prompt_sha384: String::new(),
                            continuation: None,
                        }),
                    },
                });
            }
            (2 | 3, Some(WsProgress::Heard { context, audio, mut handoff })) => {
                let follow = handoff.follow_up.as_mut()?;
                if follow.context_sha384 != template {
                    return None;
                }
                match (index, &mut follow.continuation) {
                    (2, None) => {
                        follow.prompt_sha384 = digest(prompt);
                        if continuation {
                            follow.continuation = Some(AudioContinuation {
                                output_sha384: answer.to_owned(),
                                prompt_sha384: String::new(),
                            });
                            self.ws = Some(WsProgress::Heard { context, audio, handoff });
                            return Some(());
                        }
                    }
                    (3, Some(next)) if continuation => next.prompt_sha384 = digest(prompt),
                    _ => return None,
                }
                self.evidence = Some(AudioRequest {
                    context_sha384: context,
                    audio_sha384: audio,
                    handoff: Some(handoff),
                });
            }
            _ => return None,
        }
        Some(())
    }

    pub(crate) fn record(
        &mut self,
        index: usize,
        task: Option<&str>,
        host: &str,
        line: &str,
        body: Option<&Value>,
        answer: &str,
    ) {
        self.evidence = None;
        self.prompt = None;
        if self.legacy {
            if is_isolated(task) {
                if index == 0 {
                    self.evidence = body.and_then(|b| {
                        isolated_commitment(task, host, line, b, Template::LegacyIsolated)
                    });
                }
                return;
            }
            // v6 handoffs and ordered prompts rejected typed user and reply items.
            if body.and_then(|b| b["input"].as_array()).is_some_and(|items| {
                items.iter().any(|i| i["role"] != "developer" && i.get(MESSAGE_META).is_some())
            }) {
                self.opening = None;
                self.ws = None;
                return;
            }
        }
        if is_prompt(task) {
            if index == 0 && host == "chatgpt.com" && line == WS_ENDPOINT {
                self.prompt = body.and_then(prompt_commitment).map(|p| p.0);
            }
            return;
        }
        let prior = self.opening.take();
        if is_follow_up(task) {
            if let Some(body) = body.filter(|_| host == "chatgpt.com" && line == WS_ENDPOINT) {
                self.record_ws(index, body, answer, has_continuation(task));
            } else {
                self.ws = None;
            }
            return;
        }
        self.ws = None;
        if !is_handoff(task) {
            if index == 0 {
                self.evidence = commitment(task, host, line, body);
            }
            return;
        }
        let Some(body) = body.filter(|_| host == "chatgpt.com" && line == ENDPOINT) else {
            return;
        };
        match index {
            0 => {
                self.opening = body["input"]
                    .as_array()
                    .and_then(|items| Opening::from_request(body, items, answer))
            }
            1 => self.evidence = prior.and_then(|first| first.finish(body)),
            _ => {}
        }
    }

    pub(crate) fn prompt_inputs(&self, fresh: bool) -> Option<&PromptInputs> {
        self.prompt.as_ref().filter(|_| fresh)
    }

    pub(crate) fn evidence(&self, fresh: bool) -> Option<&AudioRequest> {
        self.evidence.as_ref().filter(|_| fresh)
    }
}

impl AudioRequest {
    pub(crate) fn matches_isolated_turn(
        &self,
        task: Option<&str>,
        host: &str,
        line: &str,
        body: &Value,
        question: &str,
    ) -> bool {
        // Before 0.4.25 an isolated turn signed the entire metadata object.
        // Permit that exact digest on replay only, never for new commitments.
        body["input"].as_array().and_then(|items| items.last())
            .and_then(|item| item["content"][1]["text"].as_str())
            .is_some_and(|text| digest(text) == question)
            && [Template::Http, Template::LegacyIsolated].into_iter().any(|template| {
                isolated_commitment(task, host, line, body, template).as_ref() == Some(self)
            })
    }

    // A selective reveal can contain either turn or both, in any order.
    pub(crate) fn matches_handoff_turn(
        &self,
        index: usize,
        line: &str,
        body: &Value,
        initial: &str,
        answer: &str,
        output: &str,
    ) -> bool {
        let Some(handoff) = &self.handoff else {
            return false;
        };
        if let Some(last) = &handoff.follow_up {
            let Some((prefix, user, text)) = ws_input(index, body) else {
                return false;
            };
            let context = if index == 0 { &self.context_sha384 } else { &last.context_sha384 };
            if line != WS_ENDPOINT
                || template_digest(body, prefix, user, Template::WebSocket).as_ref() != Some(context)
            {
                return false;
            }
            return match index {
                0 => digest(text) == initial && answer == handoff.first_output_sha384,
                1 => digest(text) == handoff.audio_prompt_sha384 && answer == last.audio_output_sha384
                    && encoded_audio(user).and_then(audio_digest).as_ref() == Some(&self.audio_sha384),
                2 => digest(text) == last.prompt_sha384
                    && answer == last.continuation.as_ref().map_or(output, |next| next.output_sha384.as_str()),
                3 => last.continuation.as_ref().is_some_and(|next| digest(text) == next.prompt_sha384)
                    && answer == output,
                _ => false,
            };
        }
        if line != ENDPOINT {
            return false;
        }
        let first = Opening {
            context: self.context_sha384.clone(),
            prompt: initial.to_owned(),
            answer: handoff.first_output_sha384.clone(),
        };
        match index {
            0 => {
                body["input"]
                    .as_array()
                    .and_then(|items| Opening::from_request(body, items, answer))
                    .as_ref()
                    == Some(&first)
            }
            1 => answer == output && first.finish(body).as_ref() == Some(self),
            _ => false,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::base64;
    use serde_json::json;

    const ENDPOINT: &str = "POST /backend-api/codex/responses HTTP/1.1";

    fn proof(r: &Value) -> Option<AudioRequest> {
        commitment(Some("audio-v1:demo"), "chatgpt.com", ENDPOINT, Some(r))
    }

    pub(crate) fn example() -> Value {
        json!({
            "input": [
                {"type":"message","role":"developer","content":[{"type":"input_text","text":"Use short labels."}]},
                {"type":"message","role":"user","content":[
                    {"type":"input_audio","audio_url":format!("data:audio/mpeg;base64,{}", base64::encode(b"fixture"))},
                    {"type":"input_text","text":"Classify this sample."}
                ]}
            ]
        })
    }

    pub(crate) fn ordered_prompt() -> Value {
        let mut req = example();
        req["type"] = json!("response.create");
        let content = req["input"][1]["content"].as_array_mut().unwrap();
        content.insert(1, json!({"type":"input_audio","audio_url":"data:audio/mpeg;base64,YmVsbA=="}));
        req
    }

    #[test]
    fn ordered_prompt_checks_the_origin_of_both_clips() {
        let mut req = ordered_prompt();
        let user = &mut req["input"][1];
        user[MESSAGE_META] = json!({
            "turn_id":"14000000-0000-0000-0000-000000000110",
            "create_time":12.5,
            "content_item_kinds":["user.audio","user.audio","user.text"],
            "content_item_metadata":vec![json!({"provenance":{"type":"user"}}); 3],
        });
        let (inputs, _) = prompt_commitment(&req).unwrap();
        assert_eq!(inputs.attachments.len(), 2);
        req["input"][1][MESSAGE_META]["content_item_metadata"][1]["provenance"]["type"] = json!("tool");
        assert!(prompt_commitment(&req).is_none());
    }

    #[test]
    fn prompt_binds_only_one_ordered_turn() {
        let task = format!("prompt-v1:{}", "a".repeat(64));
        assert!(is_prompt(Some(&task)));
        assert!(!is_prompt(Some(&task.to_uppercase())));
        assert!(!is_prompt(Some(&task[1..])));
        let mut req = ordered_prompt();
        let (original, text) = prompt_commitment(&req).unwrap();
        assert_eq!(text, "Classify this sample.");
        assert_eq!(original.attachments[0].bytes, 7);
        assert_eq!(original.attachments[1].bytes, 4);
        assert_eq!(original.attachments[1].sha384, digest("bell"));
        let mut session = AudioSession::default();
        session.record(0, Some(&task), "chatgpt.com", WS_ENDPOINT, Some(&req), "");
        assert_eq!(session.prompt_inputs(true), Some(&original));
        assert!(session.evidence(true).is_none());
        assert!(session.prompt_inputs(false).is_none());
        session.record(1, Some(&task), "chatgpt.com", WS_ENDPOINT, Some(&req), "");
        assert!(session.prompt_inputs(true).is_none());
        let mut guard = FollowUpGuard::for_task(Some(&task));
        let warmup = br#"{"type":"response.create","generate":false,"input":[]}"#;
        assert!(guard.accept(warmup));
        assert!(!guard.accept(warmup));
        assert!(guard.accept(req.to_string().as_bytes()));
        assert!(!guard.accept(req.to_string().as_bytes()));
        req["input"][1]["content"].as_array_mut().unwrap().swap(0, 1);
        let swapped = prompt_commitment(&req).unwrap().0;
        assert_eq!(original.context_sha384, swapped.context_sha384);
        assert_ne!(original.attachments, swapped.attachments);
        req["input"][1]["content"].as_array_mut().unwrap().remove(0);
        assert_ne!(original.context_sha384, prompt_commitment(&req).unwrap().0.context_sha384);
        for bad in ["", "data:audio/mpeg;base64,QQ!=", "data:audio/wav;base64,QQ=="] {
            req["input"][1]["content"][0]["audio_url"] = json!(bad);
            assert!(prompt_commitment(&req).is_none());
        }
        for extra in ["conversation", "request", "generate", "messages"] {
            let mut bad = ordered_prompt();
            bad[extra] = json!({});
            assert!(prompt_commitment(&bad).is_none());
        }
        let mut bad = ordered_prompt();
        bad["input"][0]["role"] = json!("assistant");
        assert!(prompt_commitment(&bad).is_none());
        let mut bad = ordered_prompt();
        let parts = bad["input"][1]["content"].as_array_mut().unwrap();
        parts.insert(0, parts[0].clone());
        assert!(prompt_commitment(&bad).is_none());
    }

    pub(crate) fn pair() -> (Value, Value) {
        let mut first = example();
        first["input"][1]["content"] = json!([{"type":"input_text","text":"Choose a pattern."}]);
        let mut second = first.clone();
        second["input"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","type":"message","id":"msg_demo","phase":"final_answer",
                "status":"completed","content":[{"type":"output_text","text":"Stripe",
                "annotations":[],"logprobs":[]}]}),
            example()["input"][1].clone(),
        ]);
        (first, second)
    }

    pub(crate) fn follow_up_turns() -> [Value; 3] {
        let (mut first, _) = pair();
        first["type"] = json!("response.create");
        let audio = json!({"type":"response.create","previous_response_id":"resp_1",
            "input":[example()["input"][1]]});
        let last = json!({"type":"response.create","previous_response_id":"resp_2",
            "input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Which octave?"}]}]});
        [first, audio, last]
    }

    pub(crate) fn continuation_turns() -> [Value; 4] {
        let [first, audio, third] = follow_up_turns();
        let fourth = json!({"type":"response.create","previous_response_id":"resp_3",
            "input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Mark the changes."}]}]});
        [first, audio, third, fourth]
    }

    #[test]
    fn codex_audio_metadata_preserves_content_origin_and_call_detection() {
        let mut turns = continuation_turns();
        for (index, turn) in turns.iter_mut().enumerate() {
            let user = turn["input"].as_array_mut().unwrap().last_mut().unwrap();
            let kinds = if index == 1 { vec!["user.audio", "user.text"] } else { vec!["user.text"] };
            user[MESSAGE_META] = json!({
                "turn_id":format!("14000000-0000-0000-0000-{index:012}"),
                "create_time":100.5 + index as f64,
                "content_item_kinds":kinds,
                "content_item_metadata":vec![json!({"provenance":{"type":"user"}}); kinds.len()],
            });
        }
        let task = Some("audio-v4:origins");
        let mut session = AudioSession::default();
        let mut gate = FollowUpGuard::for_task(task);
        for (index, turn) in turns.iter().enumerate() {
            assert!(gate.accept(&serde_json::to_vec(turn).unwrap()));
            session.record(index, task, "chatgpt.com", WS_ENDPOINT, Some(turn), &digest("tone"));
        }
        assert!(session.evidence(true).is_some());
        let clip = &turns[1]["input"][0];
        assert!(prompt_parts(clip).is_some());
        assert!(opening_text(clip).is_none());
        for (path, change) in [
            ("/turn_id", json!("not-an-id")),
            ("/create_time", json!({})),
            ("/content_item_kinds/0", json!("user.text")),
            ("/content_item_metadata/1/provenance/type", json!("tool")),
            ("/content_item_metadata/0", json!({"provenance":{"type":"user","extra":true}})),
            ("/content_item_metadata", json!([])),
        ] {
            let mut changed = clip.clone();
            *changed[MESSAGE_META].pointer_mut(path).unwrap() = change;
            assert!(prompt_parts(&changed).is_none(), "{path}");
        }
        let mut added = clip.clone();
        added[MESSAGE_META]["tool_calls"] = json!([]);
        assert!(prompt_parts(&added).is_none());
    }

    #[test]
    fn continuation_requires_four_ordered_turns_and_the_same_template() {
        let task = Some("audio-v4:fixture");
        let turns = continuation_turns();
        let mut gate = FollowUpGuard::for_task(task);
        let send = |g: &mut FollowUpGuard, req: &Value| g.accept(&serde_json::to_vec(req).unwrap());
        for req in &turns[..3] {
            assert!(send(&mut gate, req));
        }
        assert!(!send(&mut gate, &turns[1]));
        assert!(send(&mut gate, &turns[3]));
        assert!(!send(&mut gate, &turns[3]));

        let record = |requests: &[Value]| {
            let mut state = AudioSession::default();
            for (i, req) in requests.iter().enumerate() {
                state.record(i, task, "chatgpt.com", WS_ENDPOINT, Some(req), &digest(&format!("cue {i}")));
            }
            state.evidence(true).cloned()
        };
        assert!(record(&turns[..3]).is_none());
        let signed = record(&turns).unwrap();
        let follow = signed.handoff.unwrap().follow_up.unwrap();
        assert_eq!(follow.audio_output_sha384, digest("cue 1"));
        let last = follow.continuation.unwrap();
        assert_eq!(last.output_sha384, digest("cue 2"));
        assert_eq!(last.prompt_sha384, digest("Mark the changes."));
        let mut extra = turns.to_vec();
        extra.push(turns[3].clone());
        assert!(record(&extra).is_none());
        let mut changed = turns.clone();
        changed[3]["instructions"] = json!("Different template");
        assert!(record(&changed).is_none());
        changed[3] = turns[1].clone();
        assert!(record(&changed).is_none());
    }

    #[test]
    fn websocket_follow_up_accepts_one_audio_delta_and_no_replay() {
        let turns = follow_up_turns();
        let mut gate = FollowUpGuard::default();
        let send = |g: &mut FollowUpGuard, req: &Value| g.accept(&serde_json::to_vec(req).unwrap());
        let warmup = json!({"type":"response.create","generate":false,"input":[]});
        assert!(send(&mut gate, &warmup));
        assert!(!send(&mut gate, &warmup));
        assert!(!send(&mut gate, &turns[1]));
        assert!(send(&mut gate, &turns[0]));
        assert!(!send(&mut gate, &turns[2]));
        assert!(send(&mut gate, &turns[1]));
        assert!(!send(&mut gate, &turns[1]));
        assert!(send(&mut gate, &turns[2]));
        assert!(!send(&mut gate, &turns[2]));

        let record = |chain: &[Value]| {
            let mut state = AudioSession::default();
            for (i, req) in chain.iter().enumerate() {
                state.record(i, Some("audio-v3:sample"), "chatgpt.com", WS_ENDPOINT, Some(req),
                    &digest(&format!("result {i}")));
            }
            assert!(state.evidence(false).is_none());
            state.evidence(true).cloned()
        };
        assert!(record(&turns[..2]).is_none());
        let signed = record(&turns).unwrap();
        let follow = signed.handoff.as_ref().unwrap().follow_up.as_ref().unwrap();
        assert_eq!(follow.audio_output_sha384, digest("result 1"));
        assert_eq!(follow.prompt_sha384, digest("Which octave?"));
        assert_eq!(signed.audio_sha384, digest("fixture"));
        for i in [1, 2] {
            let mut changed = turns.clone();
            changed[i].as_object_mut().unwrap().remove("previous_response_id");
            assert!(record(&changed).is_none());
            changed = turns.clone();
            changed[i]["instructions"] = json!("Change the key.");
            assert!(record(&changed).is_none());
            changed = turns.clone();
            changed[i]["input"].as_array_mut().unwrap().push(turns[1]["input"][0].clone());
            assert!(record(&changed).is_none());
        }
        let mut extra = turns.to_vec();
        extra.push(turns[2].clone());
        assert!(record(&extra).is_none());
        let mut replay = turns.clone();
        replay[2] = turns[1].clone();
        assert!(record(&replay).is_none());
        let mut edited = turns;
        edited[0]["input"][0]["content"][0]["text"] = json!("Another catalog.");
        assert_ne!(record(&edited).unwrap().context_sha384, signed.context_sha384);
    }

    #[test]
    fn handoff_commits_only_a_fresh_complete_pair_with_the_same_template() {
        let (first, second) = pair();
        let task = Some("audio-v2:demo");
        let record = |s: &mut AudioSession, n, body: &Value| {
            s.record(
                n,
                task,
                "chatgpt.com",
                ENDPOINT,
                Some(body),
                &digest("Stripe"),
            );
        };
        let mut session = AudioSession::default();
        record(&mut session, 0, &first);
        assert!(session.evidence(true).is_none());
        record(&mut session, 1, &second);
        let signed = session.evidence(true).unwrap().clone();
        assert_eq!(
            signed.context_sha384,
            proof(&example()).unwrap().context_sha384
        );
        assert_eq!(signed.audio_sha384, digest("fixture"));
        let handoff = signed.handoff.as_ref().unwrap();
        assert_eq!(handoff.first_output_sha384, digest("Stripe"));
        assert_eq!(
            handoff.audio_prompt_sha384,
            digest(second["input"][3]["content"][1]["text"].as_str().unwrap())
        );
        assert!(session.evidence(false).is_none());
        record(&mut session, 2, &second);
        assert!(session.evidence(true).is_none());

        let check = |a: &Value, b: &Value| {
            let mut s = AudioSession::default();
            record(&mut s, 0, a);
            record(&mut s, 1, b);
            s.evidence(true).cloned()
        };
        assert!(check(&second, &first).is_none());

        let mut stamped = second.clone();
        stamped["input"][2][MESSAGE_META] = json!({
            "turn_id": "cccccccc-aaaa-4fff-9ddd-afbafcdaecbf",
            "create_time": 42.75,
            "content_item_kinds": ["unknown"],
        });
        assert_eq!(check(&first, &stamped).as_ref(), Some(&signed));
        for (field, value) in [
            ("turn_id", json!("invalid")),
            ("create_time", json!(null)),
            ("content_item_kinds", json!(["user.text"])),
            ("content_item_kinds", json!(["unknown", "unknown"])),
            ("content_item_metadata", json!([])),
        ] {
            let mut altered = stamped.clone();
            altered["input"][2][MESSAGE_META][field] = value;
            assert!(check(&first, &altered).is_none());
        }
        stamped["input"][2]["content"][0]["text"] = json!("Alternate sample");
        assert!(check(&first, &stamped).is_none());
        for i in 0..=4 {
            let mut changed = second.clone();
            changed["input"]
                .as_array_mut()
                .unwrap()
                .insert(i, first["input"][1].clone());
            assert!(check(&first, &changed).is_none());
        }
        for (path, value) in [
            ("/input/0/content/0/text", json!("Different instructions")),
            ("/input/1/content/0/text", json!("Different opening")),
            ("/input/2/content/0/text", json!("Stripe ")),
            ("/input/2/content/0/annotations", json!([{}])),
            ("/input/2/phase", json!("commentary")),
            ("/input/3/content/0/audio_url", json!("invalid")),
        ] {
            let mut changed = second.clone();
            *changed.pointer_mut(path).unwrap() = value;
            assert!(check(&first, &changed).is_none(), "{path}");
        }
        let mut changed = second.clone();
        changed["input"][3]["content"][1]["text"] = json!("Try again");
        assert_ne!(check(&first, &changed).unwrap(), signed);
        changed["input"][2]["tools"] = json!([]);
        assert!(check(&first, &changed).is_none());
        let mut changed = first.clone();
        changed["instructions"] = json!("Another setting");
        assert!(check(&changed, &second).is_none());
        let mut partial = AudioSession::default();
        partial.record(
            0,
            task,
            "chatgpt.com",
            "WS / HTTP/1.1",
            Some(&first),
            &digest("Stripe"),
        );
        record(&mut partial, 1, &second);
        assert!(partial.evidence(true).is_none());
    }

    #[test]
    fn streamed_audio_digest_matches_canonical_encoding_across_block_edges() {
        let quantum = AUDIO_BLOCK / 4 * 3;
        for len in [
            1,
            2,
            3,
            257,
            quantum - 2,
            quantum - 1,
            quantum,
            quantum + 1,
            2 * quantum - 1,
            2 * quantum,
            2 * quantum + 2,
            1_000_003,
        ] {
            let source: Vec<_> = (0..len).map(|n| (n % 256) as u8).collect();
            let encoded = base64::encode(&source);
            assert_eq!(
                audio_digest(&encoded),
                Some(hex::encode(sha384_bytes(&source)))
            );
        }
    }

    #[test]
    fn streamed_audio_preserves_strict_alphabet_padding_and_trailing_bits() {
        for invalid in [
            "", "YQ", "YQ=", "YQ===", "YQ==\n", "YQ==    ", "Y Q=", "YR==", "YWJ=", "YQ==YWJj",
            "-_8=", "éé", "====",
        ] {
            assert_eq!(audio_digest(invalid), None);
        }
        let prefix = "QUJD".repeat(AUDIO_BLOCK / 4 - 1);
        for tail in ["YQ==QUJD", "YWI=QUJD", "QUJDYR==", "QUJD-S8=", "QUJDQQ  "] {
            assert_eq!(audio_digest(&format!("{prefix}{tail}")), None);
        }
    }

    #[test]
    fn binds_every_message_and_setting() {
        let original = example();
        let expected = proof(&original).unwrap();
        assert_eq!(expected.audio_sha384, hex::encode(sha384_bytes(b"fixture")));
        assert_eq!(expected.context_sha384, hex::encode(sha384_bytes(
            br#"{"input":[{"content":[{"text":"Use short labels.","type":"input_text"}],"role":"developer","type":"message"},{"content":[{"type":"input_audio"},{"type":"input_text"}],"role":"user","type":"message"}]}"#
        )));
        for role in ["developer", "user", "assistant", "system"] {
            for pos in 0..=2 {
                let mut changed = original.clone();
                changed["input"]
                    .as_array_mut()
                    .unwrap()
                    .insert(pos, json!({"role":role,"type":"message","content":"extra"}));
                assert_ne!(proof(&changed).as_ref(), Some(&expected));
            }
        }
        for key in [
            "instructions",
            "tools",
            "previous_response_id",
            "messages",
            "extra_body",
            "metadata",
            "request",
        ] {
            let mut changed = original.clone();
            changed[key] = json!("extra");
            assert_ne!(proof(&changed).as_ref(), Some(&expected));
        }
        for pos in 0..=2 {
            let mut changed = original.clone();
            changed["input"][1]["content"]
                .as_array_mut()
                .unwrap()
                .insert(pos, json!({"type":"input_text","text":"extra"}));
            assert!(proof(&changed).is_none());
        }
        let mut changed = original.clone();
        changed["input"][1]["content"][0]["audio_url"] = json!(format!(
            "data:audio/mpeg;base64,{}",
            base64::encode(b"second")
        ));
        assert_ne!(proof(&changed).unwrap().audio_sha384, expected.audio_sha384);
        changed["input"][1]["content"][0]["description"] = json!("extra");
        assert!(proof(&changed).is_none());
        assert!(commitment(Some("legacy"), "chatgpt.com", ENDPOINT, Some(&original)).is_none());
        assert!(
            commitment(
                Some("audio-v1:demo"),
                "chatgpt.com",
                "WS / HTTP/1.1",
                Some(&original)
            )
            .is_none()
        );
    }

    #[test]
    fn typed_context_is_stable_and_replays_existing_isolated_receipts() {
        let mut body = example();
        let stamp = |body: &mut Value, n: u8| {
            let id = format!("00000000-0000-4000-8000-{n:012}");
            body["input"][0][MESSAGE_META] = json!({
                "turn_id":id, "create_time":n,
                "content_item_kinds":["fixture.setting"],
                "content_item_metadata":[{"provenance":{"type":"fixture"}}],
            });
            body["input"][1][MESSAGE_META] = json!({
                "turn_id":id, "create_time":n,
                "content_item_kinds":["user.audio","user.text"],
                "content_item_metadata":vec![json!({"provenance":{"type":"user"}}); 2],
            });
        };
        stamp(&mut body, 1);
        let task = Some("audio-v1:fixture");
        let legacy = isolated_commitment(task, "chatgpt.com", ENDPOINT, &body, Template::LegacyIsolated).unwrap();
        let current = proof(&body).unwrap();
        let question = digest(body["input"][1]["content"][1]["text"].as_str().unwrap());
        let verifies = |audio: &AudioRequest, req: &Value| {
            audio.matches_isolated_turn(task, "chatgpt.com", ENDPOINT, req, &question)
        };
        assert_ne!(current, legacy);
        let mut session = AudioSession::legacy();
        session.record(0, task, "chatgpt.com", ENDPOINT, Some(&body), "answer");
        assert_eq!(session.evidence(true), Some(&legacy));
        session.record(1, task, "chatgpt.com", ENDPOINT, Some(&body), "answer");
        assert!(session.evidence(true).is_none());
        assert!(verifies(&legacy, &body));
        stamp(&mut body, 2);
        assert_eq!(proof(&body).unwrap(), current);
        assert!(verifies(&current, &body));
        assert!(!verifies(&legacy, &body));
        for (key, value) in [
            ("turn_id", json!("x")),
            ("create_time", json!("tomorrow")),
            ("content_item_kinds", json!(["other"])),
            ("content_item_metadata", json!([])),
            ("extra", json!(false)),
        ] {
            let mut changed = body.clone();
            changed["input"][0][MESSAGE_META][key] = value;
            assert!(!verifies(&current, &changed));
        }
        body["input"][0]["content"][0]["text"] = json!("A fresh instruction.");
        assert!(!verifies(&current, &body));
    }

    #[test]
    fn metadata_normalization_is_narrow() {
        let mut body = example();
        let make = |n: u8| format!("00000000-0000-4000-8000-{n:012}");
        let configure = |body: &mut Value, n| {
            body["input"][0]["id"] = json!(format!("msg_{}", make(n)));
            body["prompt_cache_key"] = json!(make(n));
            body["client_metadata"] = json!({"session_id":make(n),"x-codex-turn-metadata":
                json!({"turn_started_at_unix_ms":n,"window_id":format!("{}:0",make(n))}).to_string()});
        };
        configure(&mut body, 1);
        let expected = proof(&body).unwrap();
        configure(&mut body, 2);
        assert_eq!(proof(&body).unwrap(), expected);
        body["client_metadata"]["instructions"] = json!("other");
        assert_ne!(proof(&body).unwrap(), expected);
        body["client_metadata"]["x-codex-turn-metadata"] = json!(r#"{"a":1,"a":2}"#);
        assert!(proof(&body).is_none());
    }
}
