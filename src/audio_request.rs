//! Optional commitments for a single Codex audio request. The relying party
//! must independently pin a reviewed context digest and verify the exact
//! initial prompt, signer, audio digest, task and output.

use crate::base64;
use crate::policy::parse_json_value_no_duplicate_keys;
use crate::tls13::sha384_bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zeroize::Zeroizing;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioRequest {
    pub context_sha384: String,
    pub audio_sha384: String,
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
    if !task?.starts_with("audio-v1:")
        || host != "chatgpt.com"
        || line != "POST /backend-api/codex/responses HTTP/1.1"
    {
        return None;
    }
    let body = request?;
    let (user, prefix, encoded) = isolated_input(body)?;
    let bytes = Zeroizing::new(base64::decode(encoded).ok()?);
    if bytes.is_empty() || Zeroizing::new(base64::encode(&bytes)).as_str() != encoded {
        return None;
    }
    let audio_sha384 = hex::encode(sha384_bytes(&bytes));
    drop(bytes);

    // Copy the small envelope only. Text is already bound by initial_prompt_sha384.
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
    last.insert(
        "content".into(),
        Value::Array(vec![
            serde_json::json!({"type":"input_audio"}),
            serde_json::json!({"type":"input_text"}),
        ]),
    );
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
    Some(AudioRequest {
        context_sha384: hex::encode(sha384_bytes(&encoded)),
        audio_sha384,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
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
