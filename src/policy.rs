//! Anti-cheat Model + Minimum Reasoning Effort policy engine for `noldor`.
//!
//! Enforced both live on the Verifier (pre-send on every decoded request body AND
//! post-response on every attested upstream response) and offline during
//! `noldor verify`. Supports arbitrary user allowlists / minimum reasoning
//! floors as well as the built-in [`PolicyPreset::FrontierHigh`] preset covering
//! OpenAI (Astra, Sol), Anthropic (Fable, Opus), and Google (Neon) at `high` or
//! above reasoning effort.

use std::{collections::BTreeSet, fmt, str::FromStr};

use anyhow::{Context as _, Result, bail};
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha384};

/// Maximum number of JSON values/nodes permitted in a single parsed JSON document to guard
/// against unbounded flat-array / flat-object memory exhaustion DoS.
pub const MAX_JSON_NODES: usize = 250_000;

/// Maximum number of `data:` lines buffered within a single SSE event block before failing closed.
const MAX_SSE_EVENT_DATA_LINES: usize = 4_096;

/// Maximum cumulative payload bytes buffered across `data:` lines within a single SSE event block
/// before failing closed (guards against memory exhaustion prior to joining/parsing).
const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of RFC 7464 `application/json-seq` records inspected in a single response body
/// before failing closed (matching `http.rs` `MAX_SUMMARY_EVENTS`).
pub const MAX_JSON_SEQ_RECORDS: usize = 16_384;

/// Maximum choice/candidate index tracked per response (`0..128` via `[u64; 2]` bitmask,
/// matching OpenAI Chat Completions' documented `n <= 128` limit).
const MAX_TRACKED_CHOICE_CANDIDATE_INDICES: u64 = 128;

/// Minimum permitted `max_tokens` / `max_output_tokens` / `max_completion_tokens` /
/// `maxOutputTokens` when strict anti-forcing lockdowns are active (prevents reasoning starvation).
pub const MIN_ANTI_FORCING_MAX_TOKENS: u64 = 1024;

const POLICY_HASH_DOMAIN: &[u8] = b"noldor/policy-hash/v1\0";

/// JSON pointer prefixes where generation-config / request-nested sampling parameters may live
/// across OpenAI, Anthropic, and Google / Vertex / Antigravity wire formats.
const SAMPLING_CONTAINER_PREFIXES: &[&str] = &[
    "",
    "/generationConfig",
    "/generation_config",
    "/request",
    "/request/generationConfig",
    "/request/generation_config",
];

/// Latest frontier models across OpenAI (Astra, Sol), Anthropic (Fable, Opus),
/// and Google (Neon) enforced by [`PolicyPreset::FrontierHigh`].
pub const FRONTIER_HIGH_MODELS: &[&str] = &[
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "claude-fable-5-2",
    "claude-opus-5-5",
    "gemini-4-neon",
];

/// Cloud Code PA (`daily-cloudcode-pa.googleapis.com`) JSON pointer locations where
/// `thinkingConfig` is honored (nested under `/request` only).
const GOOGLE_CLOUDCODE_THINKING_CONFIG_POINTERS: &[&str] = &[
    "/request/generationConfig/thinkingConfig",
    "/request/generation_config/thinking_config",
    "/request/generationConfig/thinking_config",
    "/request/generation_config/thinkingConfig",
];

/// Native Google Generative Language (`generativelanguage.googleapis.com`) JSON pointer locations
/// where `thinkingConfig` is honored (top-level `generationConfig` / `generation_config` only,
/// NEVER nested under `/request`).
const GOOGLE_NATIVE_THINKING_CONFIG_POINTERS: &[&str] = &[
    "/generationConfig/thinkingConfig",
    "/generation_config/thinking_config",
    "/generationConfig/thinking_config",
    "/generation_config/thinkingConfig",
];

/// All JSON pointer locations where Google / Antigravity `thinkingConfig` may appear
/// (both camelCase and snake_case, nested under `/request` or top-level).
const GOOGLE_THINKING_CONFIG_POINTERS: &[&str] = &[
    "/request/generationConfig/thinkingConfig",
    "/request/generation_config/thinking_config",
    "/request/generationConfig/thinking_config",
    "/request/generation_config/thinkingConfig",
    "/generationConfig/thinkingConfig",
    "/generation_config/thinking_config",
    "/generationConfig/thinking_config",
    "/generation_config/thinkingConfig",
    "/google/thinking_config",
    "/google/thinkingConfig",
    "/request/google/thinking_config",
    "/request/google/thinkingConfig",
    "/extra_body/google/thinking_config",
    "/extra_body/google/thinkingConfig",
    "/extraBody/google/thinking_config",
    "/extraBody/google/thinkingConfig",
    "/request/extra_body/google/thinking_config",
    "/request/extra_body/google/thinkingConfig",
    "/request/extraBody/google/thinking_config",
    "/request/extraBody/google/thinkingConfig",
];

/// Priority-ordered JSON pointers where upstream responses report the served model ID.
const RESPONSE_MODEL_POINTERS: &[&str] = &[
    "/message/model",
    "/response/model",
    "/response/modelVersion",
    "/modelVersion",
    "/model",
];

/// JSON pointers where upstream responses echo the executed reasoning effort.
const RESPONSE_EFFORT_POINTERS: &[&str] = &[
    "/response/reasoning/effort",
    "/reasoning/effort",
    "/response/reasoning_effort",
    "/reasoning_effort",
    "/message/output_config/effort",
    "/output_config/effort",
];

/// JSON pointers where upstream responses may explicitly null/disable reasoning or thinking.
const RESPONSE_DISABLED_OBJECT_POINTERS: &[&str] = &[
    "/response/reasoning",
    "/reasoning",
    "/message/thinking",
    "/thinking",
    "/thinkingConfig",
    "/thinking_config",
    "/response/thinkingConfig",
    "/response/thinking_config",
    "/generationConfig/thinkingConfig",
    "/generation_config/thinking_config",
    "/response/generationConfig/thinkingConfig",
    "/response/generation_config/thinking_config",
];

/// JSON pointers where upstream responses may echo Anthropic `thinking.type`.
const RESPONSE_THINKING_TYPE_POINTERS: &[&str] = &["/message/thinking/type", "/thinking/type"];

/// JSON pointers where upstream responses may echo Anthropic `thinking.budget_tokens`.
const RESPONSE_THINKING_BUDGET_POINTERS: &[&str] =
    &["/message/thinking/budget_tokens", "/thinking/budget_tokens"];

/// JSON pointers where upstream Google / Cloud Code responses may echo `thinkingLevel`.
const RESPONSE_GOOGLE_THINKING_LEVEL_POINTERS: &[&str] = &[
    "/thinkingConfig/thinkingLevel",
    "/thinking_config/thinking_level",
    "/thinkingConfig/thinking_level",
    "/thinking_config/thinkingLevel",
    "/generationConfig/thinkingConfig/thinkingLevel",
    "/generation_config/thinking_config/thinking_level",
    "/generationConfig/thinkingConfig/thinking_level",
    "/generation_config/thinking_config/thinkingLevel",
    "/response/thinkingConfig/thinkingLevel",
    "/response/thinking_config/thinking_level",
    "/response/thinkingConfig/thinking_level",
    "/response/thinking_config/thinkingLevel",
    "/response/generationConfig/thinkingConfig/thinkingLevel",
    "/response/generation_config/thinking_config/thinking_level",
    "/response/generationConfig/thinkingConfig/thinking_level",
    "/response/generation_config/thinking_config/thinkingLevel",
];

/// JSON pointers where upstream Google / Cloud Code responses may echo `thinkingBudget`.
const RESPONSE_GOOGLE_THINKING_BUDGET_POINTERS: &[&str] = &[
    "/thinkingConfig/thinkingBudget",
    "/thinking_config/thinking_budget",
    "/thinkingConfig/thinking_budget",
    "/thinking_config/thinkingBudget",
    "/generationConfig/thinkingConfig/thinkingBudget",
    "/generation_config/thinking_config/thinking_budget",
    "/generationConfig/thinkingConfig/thinking_budget",
    "/generation_config/thinking_config/thinkingBudget",
    "/response/thinkingConfig/thinkingBudget",
    "/response/thinking_config/thinking_budget",
    "/response/thinkingConfig/thinking_budget",
    "/response/thinking_config/thinkingBudget",
    "/response/generationConfig/thinkingConfig/thinkingBudget",
    "/response/generation_config/thinking_config/thinking_budget",
    "/response/generationConfig/thinkingConfig/thinking_budget",
    "/response/generation_config/thinking_config/thinkingBudget",
];

struct StrictJsonValueSeed<'a> {
    nodes: &'a mut usize,
}

struct StrictJsonValueVisitor<'a> {
    nodes: &'a mut usize,
}

impl<'de> DeserializeSeed<'de> for StrictJsonValueSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        *self.nodes = self.nodes.saturating_add(1);
        if *self.nodes > MAX_JSON_NODES {
            return Err(serde::de::Error::custom(format!(
                "JSON document exceeds maximum node limit ({MAX_JSON_NODES})"
            )));
        }
        deserializer.deserialize_any(StrictJsonValueVisitor { nodes: self.nodes })
    }
}

impl<'de> Visitor<'de> for StrictJsonValueVisitor<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON floating-point value"))
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out = Vec::new();
        while let Some(elem) = seq.next_element_seed(StrictJsonValueSeed { nodes: self.nodes })? {
            out.push(elem);
        }
        Ok(Value::Array(out))
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut out = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON key {:?}",
                    key
                )));
            }
            let val = map.next_value_seed(StrictJsonValueSeed { nodes: self.nodes })?;
            out.insert(key, val);
        }
        Ok(Value::Object(out))
    }
}

fn parse_json_value_no_duplicate_keys_with_budget(
    bytes: &[u8],
    nodes: &mut usize,
) -> Result<Value> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let value = StrictJsonValueSeed { nodes }
        .deserialize(&mut de)
        .map_err(|err| anyhow::anyhow!("strict JSON parse error: {err}"))?;
    de.end()
        .map_err(|err| anyhow::anyhow!("trailing tokens after JSON value: {err}"))?;
    Ok(value)
}

/// Strictly parses a JSON byte slice into a [`serde_json::Value`], rejecting duplicate object
/// keys at every nesting depth, trailing non-whitespace tokens, and documents exceeding
/// [`MAX_JSON_NODES`] visited values.
pub fn parse_json_value_no_duplicate_keys(bytes: &[u8]) -> Result<Value> {
    let mut nodes = 0usize;
    parse_json_value_no_duplicate_keys_with_budget(bytes, &mut nodes)
}

/// Convenience wrapper around [`parse_json_value_no_duplicate_keys`] for `&str`.
pub fn parse_json_str_no_duplicate_keys(s: &str) -> Result<Value> {
    parse_json_value_no_duplicate_keys(s.as_bytes())
}

/// Ordered reasoning effort tiers across OpenAI, Anthropic, and Google providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None = 0,
    Minimal = 1,
    Low = 2,
    Medium = 3,
    High = 4,
    XHigh = 5,
    Max = 6,
    Ultra = 7,
}

impl ReasoningEffort {
    /// Returns the canonical lowercase string label for this effort tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
            Self::Ultra => "ultra",
        }
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReasoningEffort {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "disabled" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" | "extra_high" | "extra-high" => Ok(Self::XHigh),
            "max" => Ok(Self::Max),
            "ultra" => Ok(Self::Ultra),
            _ => bail!(
                "unknown reasoning effort {:?}; expected one of: none, minimal, low, medium, high, xhigh, max, ultra",
                s
            ),
        }
    }
}

/// Built-in attestation policy presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyPreset {
    /// Latest frontier models across OpenAI (Astra, Sol), Anthropic (Fable, Opus), and Google (Neon)
    /// all at `high` or above reasoning effort:
    /// - `gpt-6.2-astra`
    /// - `gpt-6.2-sol`
    /// - `claude-fable-5-2`
    /// - `claude-opus-5-5`
    /// - `gemini-4-neon`
    /// with `min_reasoning_effort = High`.
    FrontierHigh,
}

impl PolicyPreset {
    /// Expands this preset into an explicit [`ModelPolicy`].
    pub fn to_policy(self) -> ModelPolicy {
        match self {
            Self::FrontierHigh => ModelPolicy {
                allowed_models: FRONTIER_HIGH_MODELS
                    .iter()
                    .map(|m| (*m).to_string())
                    .collect(),
                min_reasoning_effort: Some(ReasoningEffort::High),
                allow_output_forcing: false,
            },
        }
    }

    /// Returns the canonical kebab-case preset name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FrontierHigh => "frontier-high",
        }
    }
}

impl fmt::Display for PolicyPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PolicyPreset {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "frontier-high" | "frontier_high" => Ok(Self::FrontierHigh),
            _ => bail!("unknown policy preset {:?}; expected \"frontier-high\"", s),
        }
    }
}

/// Enforced model allowlist, minimum reasoning effort, and anti-forcing lockdown policy.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPolicy {
    pub allowed_models: Vec<String>,
    pub min_reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    pub allow_output_forcing: bool,
}

/// Explicit wire framing of an upstream HTTP/WebSocket response body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseBodyFraming {
    Auto,
    Json,
    Sse,
    Ndjson,
    JsonSeq,
}

/// Resolved event metadata yielded alongside each parsed JSON object by
/// [`for_each_policy_event_json_with_meta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyEventMeta {
    pub resolved_event_type: Option<String>,
    pub is_recognized_output_event: bool,
}

/// Expected upstream response wire family implied by the resolved request endpoint/scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestResponseFamily {
    OpenAiResponses,
    OpenAiChatCompletions,
    OpenAiTextCompletions,
    AnthropicMessages,
    AnthropicLegacyComplete,
    GoogleGenerateContent,
    Generic,
}

/// Model and reasoning effort signals extracted from a decoded LLM API request body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedRequestPolicyInfo {
    pub raw_model: Option<String>,
    pub canonical_model: Option<String>,
    pub effective_effort: Option<ReasoningEffort>,
    pub effort_signals: Vec<(String, ReasoningEffort)>,
    pub expected_choice_count: Option<u32>,
    pub expected_response_family: Option<RequestResponseFamily>,
}

/// Model and echoed reasoning effort extracted from an attested upstream response body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedResponsePolicyInfo {
    pub raw_model: Option<String>,
    pub canonical_model: Option<String>,
    pub echoed_effort: Option<ReasoningEffort>,
    pub has_error_or_incomplete: bool,
    pub error_reason: Option<String>,
    pub model_conflict: Option<String>,
}

impl ModelPolicy {
    /// Returns `true` if at least one constraint (model allowlist or minimum reasoning effort) is set.
    pub fn is_active(&self) -> bool {
        !self.allowed_models.is_empty() || self.min_reasoning_effort.is_some()
    }

    /// Configures whether deterministic output-forcing and reasoning-starvation parameters are
    /// allowed (`false` by default — strict anti-forcing lockdowns enabled).
    pub fn with_allow_output_forcing(mut self, allow: bool) -> Self {
        self.allow_output_forcing = allow;
        self
    }

    /// Builds an optional [`ModelPolicy`] from an optional preset, comma-separated extra model
    /// allowlist entries, and an optional minimum reasoning effort override.
    ///
    /// - When both `preset` and `extra_models` are supplied, `extra_models` extends the preset's
    ///   allowlist (canonicalized and deduplicated).
    /// - When only `extra_models` is supplied, only those models are allowed.
    /// - When `min_effort` is `Some`, it overrides any preset default minimum effort.
    /// - Returns `Ok(None)` if the resulting policy has no active constraints.
    pub fn from_parts(
        preset: Option<PolicyPreset>,
        extra_models: &[String],
        min_effort: Option<ReasoningEffort>,
    ) -> Result<Option<Self>> {
        let mut policy = preset.map(PolicyPreset::to_policy).unwrap_or_default();

        for entry in extra_models {
            if entry.bytes().any(|b| b.is_ascii_control()) {
                bail!(
                    "allowed model entry {:?} must not contain control characters",
                    entry
                );
            }
            for part in entry.split(',') {
                let trimmed = part.trim();
                if trimmed.is_empty() {
                    bail!("allowed model entry must not be empty (got {:?})", entry);
                }
                if !trimmed.bytes().all(|b| b.is_ascii_graphic()) {
                    bail!(
                        "allowed model {:?} must contain only printable ASCII characters",
                        trimmed
                    );
                }
                let (canonical, _) = canonicalize_model_id(trimmed);
                if canonical.is_empty() {
                    bail!(
                        "allowed model {:?} canonicalized to an empty model identifier",
                        trimmed
                    );
                }
                if canonicalize_model_id(&canonical).0 != canonical {
                    bail!(
                        "allowed model {:?} has nested/ambiguous prefix or suffix (canonicalized to {:?})",
                        trimmed,
                        canonical
                    );
                }
                if !policy.allowed_models.contains(&canonical) {
                    policy.allowed_models.push(canonical);
                }
            }
        }

        if let Some(eff) = min_effort {
            policy.min_reasoning_effort = Some(eff);
        }

        if policy.is_active() {
            Ok(Some(policy))
        } else {
            Ok(None)
        }
    }

    /// Returns `true` if `canonical` is permitted by `self.allowed_models`.
    ///
    /// If `self.allowed_models` is empty, all models are permitted.
    /// An unpinned OpenAI model alias in `self.allowed_models` (e.g. `gpt-4.1`) also permits
    /// its calendar-valid hyphenated snapshot IDs (e.g. `gpt-4.1-2025-04-14`), while an exact
    /// snapshot pin in `self.allowed_models` matches only that exact snapshot.
    pub fn allows_canonical_model(&self, canonical: &str) -> bool {
        if self.allowed_models.is_empty() {
            return true;
        }
        if canonical.is_empty() {
            return false;
        }
        let openai_base = strip_hyphenated_openai_snapshot_date(canonical);
        self.allowed_models.iter().any(|allowed| {
            let Some(allowed_canon) = canonical_allowed_model_entry(allowed) else {
                return false;
            };
            allowed_canon == canonical || openai_base == Some(allowed_canon.as_str())
        })
    }

    /// Validates a decoded JSON request body against this policy (pre-send and offline verify).
    pub fn validate_request(&self, decoded_req_body: &[u8]) -> Result<ExtractedRequestPolicyInfo> {
        self.validate_request_for_endpoint(None, None, decoded_req_body)
    }

    /// Validates a decoded JSON request body against this policy, scoped to the target upstream
    /// `host` and request `target` path when provided.
    pub fn validate_request_for_endpoint(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        decoded_req_body: &[u8],
    ) -> Result<ExtractedRequestPolicyInfo> {
        self.validate_request_internal(host, target, decoded_req_body, false, None, false)
    }

    /// Validates a decoded JSON request body against this policy, scoped to the target upstream
    /// `host`, request `target` path, and turn position (`is_first_turn`).
    pub fn validate_request_for_endpoint_with_turn(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        decoded_req_body: &[u8],
        is_first_turn: bool,
    ) -> Result<ExtractedRequestPolicyInfo> {
        self.validate_request_internal(host, target, decoded_req_body, is_first_turn, None, false)
    }

    /// Validates a decoded JSON request body against this policy with explicit turn,
    /// Codex WebSocket Turn-1 warmup, and attested-warmup `previous_response_id` options.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_request_for_endpoint_with_turn_opts(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        decoded_req_body: &[u8],
        is_first_turn: bool,
        is_codex_ws_warmup: bool,
        allow_attested_warmup_prev_id: bool,
    ) -> Result<ExtractedRequestPolicyInfo> {
        self.validate_request_internal(
            host,
            target,
            decoded_req_body,
            is_first_turn,
            Some(is_codex_ws_warmup),
            allow_attested_warmup_prev_id,
        )
    }

    /// Validates a pre-parsed JSON request object against this policy, including model allowlist,
    /// host-to-model provider binding, minimum reasoning effort, and (unless
    /// `self.allow_output_forcing` is `true`) sampling anti-forcing lockdowns.
    pub fn validate_request_json(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        req_val: &Value,
        is_first_turn: bool,
        is_codex_ws_warmup: bool,
    ) -> Result<ExtractedRequestPolicyInfo> {
        self.validate_request_json_with_options(
            host,
            target,
            req_val,
            is_first_turn,
            is_codex_ws_warmup,
            false,
        )
    }

    /// Validates a pre-parsed JSON request object against this policy with explicit
    /// `allow_attested_warmup_prev_id` support for the turn immediately following an attested
    /// Codex WebSocket Turn-1 warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_request_json_with_options(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        req_val: &Value,
        is_first_turn: bool,
        is_codex_ws_warmup: bool,
        allow_attested_warmup_prev_id: bool,
    ) -> Result<ExtractedRequestPolicyInfo> {
        self.validate_request_json_with_replay(
            host,
            target,
            req_val,
            is_first_turn,
            is_codex_ws_warmup,
            allow_attested_warmup_prev_id,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_request_json_with_replay(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        req_val: &Value,
        is_first_turn: bool,
        is_codex_ws_warmup: bool,
        allow_attested_warmup_prev_id: bool,
        attested_pause_replay: bool,
    ) -> Result<ExtractedRequestPolicyInfo> {
        let info =
            extract_request_model_and_effort_from_value(host, target, req_val).map_err(|err| {
                let msg = format!("{err:#}");
                if msg.starts_with("POLICY_REJECTED:") {
                    err
                } else {
                    anyhow::anyhow!("POLICY_REJECTED: {msg}")
                }
            })?;

        if !self.allowed_models.is_empty() {
            match info.canonical_model.as_deref() {
                Some(m) if !m.is_empty() && self.allows_canonical_model(m) => {}
                _ => bail!(
                    "POLICY_REJECTED: model_not_allowed. request model {:?} (canonical {:?}) is not in allowed models {:?}",
                    info.raw_model,
                    info.canonical_model,
                    self.allowed_models
                ),
            }
        }

        if self.is_active()
            && let Some(raw_host) = host.map(str::trim).filter(|s| !s.is_empty())
        {
            match info.canonical_model.as_deref().filter(|s| !s.is_empty()) {
                Some(m) => {
                    if !host_matches_canonical_model_provider(raw_host, m) {
                        bail!(
                            "POLICY_REJECTED: upstream host {:?} is not an authorized provider host for canonical model {:?}",
                            raw_host,
                            m
                        );
                    }
                }
                None => {
                    if !is_known_llm_host(raw_host) {
                        bail!(
                            "POLICY_REJECTED: upstream host {:?} is not a known authorized LLM provider host",
                            raw_host
                        );
                    }
                }
            }
        }

        if self.is_active()
            && let Some(raw_target) = target
        {
            let decoded_path = decode_target_path(raw_target)?;
            let normalized_path = decoded_path
                .to_ascii_lowercase()
                .trim_end_matches('/')
                .to_string();
            if is_non_generation_utility_path(&normalized_path) {
                bail!(
                    "POLICY_REJECTED: non-generation utility endpoint {:?} is forbidden under active policy",
                    decoded_path
                );
            }
            if !is_supported_generation_path(host, &decoded_path, &normalized_path) {
                bail!(
                    "POLICY_REJECTED: unsupported non-generation endpoint {:?} for host {:?} is forbidden under active policy",
                    decoded_path,
                    host.unwrap_or("")
                );
            }
        }

        if let Some(min_eff) = self.min_reasoning_effort
            && !info.effective_effort.is_some_and(|e| e >= min_eff)
        {
            bail!(
                "POLICY_REJECTED: reasoning_effort_below_minimum. request reasoning effort {:?} (signals={:?}) is below required minimum {}",
                info.effective_effort,
                info.effort_signals,
                min_eff
            );
        }

        // Enforce Turn-1 opaque server-state / thread / container / continuation / compaction-item
        // isolation unconditionally independently of `allow_output_forcing`, matching the offline
        // receipt verifier and keeping only the narrow attested-warmup exception for top-level
        // `previous_response_id` (`[R9-Pol-M8 / R10-Pol-H2 / R10-Pol-M7]`).
        if is_first_turn
            && let Some(ptr) = find_first_turn_opaque_server_state_for_endpoint(
                host,
                target,
                req_val,
                allow_attested_warmup_prev_id,
            )
        {
            if ptr.ends_with("/functionResponse") || ptr.ends_with("/server_tool_result") {
                bail!(
                    "POLICY_REJECTED: tool_calls_mismatch. Turn-1 tool result has no attested predecessor"
                );
            }
            bail!(
                "POLICY_REJECTED: Turn-1 opaque server-state/continuation via {ptr} is forbidden (opaque prior state)"
            );
        }

        if !self.allow_output_forcing {
            validate_anti_forcing_with_replay(
                host.unwrap_or(""),
                target.unwrap_or(""),
                req_val,
                is_first_turn,
                is_codex_ws_warmup,
                allow_attested_warmup_prev_id,
                attested_pause_replay,
            )?;
        }

        Ok(info)
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_request_internal(
        &self,
        host: Option<&str>,
        target: Option<&str>,
        decoded_req_body: &[u8],
        is_first_turn: bool,
        is_codex_ws_warmup: Option<bool>,
        allow_attested_warmup_prev_id: bool,
    ) -> Result<ExtractedRequestPolicyInfo> {
        let val: Value = parse_json_value_no_duplicate_keys(decoded_req_body)
            .context("parse request body as JSON")
            .map_err(|err| anyhow::anyhow!("POLICY_REJECTED: {err:#}"))?;
        if !val.is_object() {
            bail!("POLICY_REJECTED: request JSON body must be a JSON object");
        }
        let warmup = is_codex_ws_warmup.unwrap_or(false);
        self.validate_request_json_with_options(
            host,
            target,
            &val,
            is_first_turn,
            warmup,
            allow_attested_warmup_prev_id,
        )
    }

    /// Validates an attested upstream response body against this policy and the previously
    /// extracted request policy info (post-response live enforcement and offline verify).
    pub fn validate_response(
        &self,
        req_info: &ExtractedRequestPolicyInfo,
        response_body: &[u8],
        response_model_hint: Option<&str>,
    ) -> Result<ExtractedResponsePolicyInfo> {
        self.validate_response_with_status(req_info, None, response_body, response_model_hint)
    }

    /// Validates an attested upstream response status and body against this policy and the
    /// previously extracted request policy info.
    pub fn validate_response_with_status(
        &self,
        req_info: &ExtractedRequestPolicyInfo,
        response_status: Option<&str>,
        response_body: &[u8],
        response_model_hint: Option<&str>,
    ) -> Result<ExtractedResponsePolicyInfo> {
        self.validate_response_with_status_and_framing(
            req_info,
            response_status,
            response_body,
            response_model_hint,
            ResponseBodyFraming::Auto,
            false,
        )
    }

    /// Validates an attested upstream response status and body against this policy and the
    /// previously extracted request policy info, honoring an explicit transport
    /// [`ResponseBodyFraming`] and gating empty-output OpenAI warmup completions strictly on
    /// `allow_empty_warmup_output`.
    pub fn validate_response_with_status_and_framing(
        &self,
        req_info: &ExtractedRequestPolicyInfo,
        response_status: Option<&str>,
        response_body: &[u8],
        response_model_hint: Option<&str>,
        framing: ResponseBodyFraming,
        allow_empty_warmup_output: bool,
    ) -> Result<ExtractedResponsePolicyInfo> {
        if self.is_active()
            && let Some(status) = response_status
        {
            validate_response_status(status)?;
        }

        let mut scan = inspect_response_body_with_options(
            response_body,
            framing,
            req_info.expected_choice_count,
            allow_empty_warmup_output,
        )?;

        if self.is_active()
            && let Some(ref reason) = scan.info.error_reason
        {
            bail!(
                "POLICY_REJECTED: upstream response body reported error/incomplete state ({reason})"
            );
        }

        if self.is_active() && scan.parsed_json_events == 0 {
            bail!(
                "POLICY_REJECTED: upstream response body contained no valid JSON response events"
            );
        }

        if self.is_active() && !scan.saw_generation_envelope {
            bail!(
                "POLICY_REJECTED: upstream response body did not contain a valid generation response envelope"
            );
        }

        // [R10-Pol-H3] Verify that the response wire family actually satisfied the completion
        // predicate expected for the resolved request API family (e.g. a Chat Completions request
        // cannot be satisfied by an OpenAI Responses object with zero Chat choices).
        if self.is_active()
            && let Some(expected_family) = req_info.expected_response_family
            && !scan.matches_expected_family(expected_family)
        {
            bail!(
                "POLICY_REJECTED: upstream response wire family does not match expected request API family ({expected_family:?})"
            );
        }

        // [R10-Pol-H1] NEVER allow a caller-supplied `response_model_hint` to populate a missing
        // authoritative `scan.info.raw_model`. Use it strictly for consistency/conflict/tier
        // checking against authoritative response model evidence.
        if let Some(hint) = response_model_hint.map(str::trim).filter(|s| !s.is_empty()) {
            scan.check_model_hint_consistency(hint);
        }

        // Whenever any policy constraint is active (including effort-only policies without a model
        // allowlist), verify that:
        // 1. No reported response model was malformed (canonicalized to empty).
        // 2. All reported response model(s) across the stream canonicalize to a single consistent
        //    non-empty model (even when `req_info.canonical_model` is `None`).
        if self.is_active() {
            if let Some(ref bad_raw) = scan.malformed_raw_model {
                bail!(
                    "POLICY_REJECTED: upstream response reported malformed model {:?} (canonicalized to empty)",
                    bad_raw
                );
            }
            if let Some(ref conflict) = scan.model_conflict {
                bail!("POLICY_REJECTED: {conflict}");
            }
        }

        if !self.allowed_models.is_empty() {
            let Some(rm) = scan.info.canonical_model.as_deref().filter(|s| !s.is_empty()) else {
                bail!(
                    "POLICY_REJECTED: upstream response omitted model (allowed models: {:?})",
                    self.allowed_models
                );
            };
            if !self.allows_canonical_model(rm) {
                bail!(
                    "POLICY_REJECTED: upstream response model {:?} (canonical {:?}) is not in allowed models {:?}",
                    scan.info.raw_model,
                    rm,
                    self.allowed_models
                );
            }
            if let Some(first_canon) = scan.first_canonical_model.as_deref()
                && (first_canon.is_empty() || !self.allows_canonical_model(first_canon))
            {
                bail!(
                    "POLICY_REJECTED: upstream response stream reported disallowed model {:?} (canonical {:?}; allowed models: {:?})",
                    scan.first_raw_model,
                    first_canon,
                    self.allowed_models
                );
            }
        }

        // When `req_info.canonical_model` is present under any active policy, verify all reported
        // response model(s) agree with it (allowing documented OpenAI alias-to-snapshot pairs
        // such as `gpt-4.1` -> `gpt-4.1-2025-04-14` while preserving exact snapshot pins).
        if self.is_active()
            && let Some(qm) = req_info.canonical_model.as_deref().filter(|s| !s.is_empty())
        {
            if let Some(rm) = scan.info.canonical_model.as_deref().filter(|s| !s.is_empty())
                && !response_model_matches_request_model(qm, rm)
            {
                bail!(
                    "POLICY_REJECTED: upstream response model {:?} (canonical {:?}) does not match requested canonical model {:?}",
                    scan.info.raw_model,
                    rm,
                    qm
                );
            }
            if let Some(first_canon) = scan.first_canonical_model.as_deref()
                && !response_model_matches_request_model(qm, first_canon)
            {
                bail!(
                    "POLICY_REJECTED: upstream response stream substituted model {:?} (canonical {:?}) for requested canonical model {:?}",
                    scan.first_raw_model,
                    first_canon,
                    qm
                );
            }
        }

        if let Some(min_eff) = self.min_reasoning_effort {
            if let Some(echoed) = scan.info.echoed_effort
                && echoed < min_eff
            {
                bail!(
                    "POLICY_REJECTED: server echoed reasoning effort {} below required minimum {}",
                    echoed,
                    min_eff
                );
            }
            if let Some(observed) = scan.min_observed_effort
                && observed < min_eff
            {
                bail!(
                    "POLICY_REJECTED: server response observed reasoning effort {} below required minimum {}",
                    observed,
                    min_eff
                );
            }
            if let Some(undispatched_eff) = scan.undispatched_min_effort
                && undispatched_eff < min_eff
            {
                bail!(
                    "POLICY_REJECTED: undispatched SSE block echoed reasoning effort {} below required minimum {}",
                    undispatched_eff,
                    min_eff
                );
            }
            if let Some(min_tier) = scan.min_model_tier
                && min_tier < min_eff
            {
                bail!(
                    "POLICY_REJECTED: server echoed model tier effort {} below required minimum {}",
                    min_tier,
                    min_eff
                );
            }
        }

        Ok(scan.info)
    }
}

/// Strictly canonicalizes a provider model identifier into `(canonical_model, tier_suffix_effort)`.
///
/// Normalization rules (anti-spoofing, single-pass):
/// 1. Trim whitespace and ASCII-lowercase.
/// 2. Strip a single optional leading `"publishers/google/models/"`, `"publishers/anthropic/models/"`,
///    or `"models/"` prefix.
/// 3. Strip a single optional trailing context-window bracket tag such as `"[1m]"` or `"[200k]"`.
/// 4. Strip a single optional trailing effort-tier suffix (`"-ultra"`, `"-max"`, `"-xhigh"`,
///    `"-high"`, `"-medium"`, `"-low"`, `"-minimal"`, `"-none"`) ONLY when preceded by a non-empty
///    base, recording the stripped tier as `Some(ReasoningEffort)`.
/// 5. Strip a single optional exact 8-digit snapshot date suffix `"-YYYYMMDD"` (starting with `20`,
///    optionally followed by `"-v1"` or `"-v2"`) ONLY when preceded by a non-empty base.
///
/// Model version numbers (`-5-2`, `-5-5`, `-6.2`) and sub-variants (`-mini`, `-lite`, `-flash`,
/// `-tiered`, `-sonar`) are NEVER stripped.
pub fn canonicalize_model_id(raw: &str) -> (String, Option<ReasoningEffort>) {
    let lowered = raw.trim().to_ascii_lowercase();
    let mut s = lowered.as_str();

    // 1. Strip a single optional provider resource prefix.
    if let Some(rest) = s.strip_prefix("publishers/google/models/") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("publishers/anthropic/models/") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("models/") {
        s = rest;
    }

    // 2. Strip a single optional trailing bracketed context suffix like `[1m]` / `[200k]`.
    s = strip_context_bracket_suffix(s);

    // 3. Strip a single optional trailing effort tier suffix when preceded by a non-empty base.
    const TIER_SUFFIXES: &[(&str, ReasoningEffort)] = &[
        ("-minimal", ReasoningEffort::Minimal),
        ("-medium", ReasoningEffort::Medium),
        ("-xhigh", ReasoningEffort::XHigh),
        ("-ultra", ReasoningEffort::Ultra),
        ("-high", ReasoningEffort::High),
        ("-none", ReasoningEffort::None),
        ("-max", ReasoningEffort::Max),
        ("-low", ReasoningEffort::Low),
    ];
    let mut tier_effort = None;
    for &(suffix, effort) in TIER_SUFFIXES {
        if let Some(base) = s.strip_suffix(suffix)
            && !base.is_empty()
        {
            // Preserve distinct model names whose official ID ends in `-codex-max`
            // (e.g. `gpt-5.1-codex-max`), where `-max` is part of the model name rather
            // than an effort tier suffix.
            if suffix == "-max" && base.ends_with("-codex") {
                continue;
            }
            s = base;
            tier_effort = Some(effort);
            break;
        }
    }

    // 4. Strip a single optional exact 8-digit snapshot date suffix `-YYYYMMDD` (with optional `-v1`/`-v2`).
    s = strip_snapshot_date_suffix(s);

    (s.to_string(), tier_effort)
}

fn strip_context_bracket_suffix(s: &str) -> &str {
    if !s.ends_with(']') {
        return s;
    }
    let Some(open) = s.rfind('[') else {
        return s;
    };
    if open == 0 {
        return s;
    }
    let inner = &s[open + 1..s.len() - 1];
    let bytes = inner.as_bytes();
    if bytes.len() >= 2
        && bytes[..bytes.len() - 1].iter().all(|b| b.is_ascii_digit())
        && matches!(bytes[bytes.len() - 1], b'k' | b'm')
    {
        &s[..open]
    } else {
        s
    }
}

fn strip_snapshot_date_suffix(s: &str) -> &str {
    let candidate = s
        .strip_suffix("-v1")
        .or_else(|| s.strip_suffix("-v2"))
        .unwrap_or(s);

    if candidate.len() > 9 {
        let split_at = candidate.len() - 9;
        // `b'-'` is single-byte ASCII, so matching it guarantees UTF-8 char boundaries
        // at both `split_at` and `split_at + 1`.
        if candidate.as_bytes()[split_at] == b'-' {
            let date = &candidate[split_at + 1..];
            if is_valid_snapshot_date(date) {
                return &candidate[..split_at];
            }
        }
    }
    s
}

fn is_valid_calendar_date(year: u16, month: u8, day: u8) -> bool {
    if !(2000..=2099).contains(&year) || !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let is_leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

fn is_valid_snapshot_date(date: &str) -> bool {
    let bytes = date.as_bytes();
    if bytes.len() != 8 || !bytes.iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let year = (bytes[0] - b'0') as u16 * 1000
        + (bytes[1] - b'0') as u16 * 100
        + (bytes[2] - b'0') as u16 * 10
        + (bytes[3] - b'0') as u16;
    let month = (bytes[4] - b'0') * 10 + (bytes[5] - b'0');
    let day = (bytes[6] - b'0') * 10 + (bytes[7] - b'0');
    is_valid_calendar_date(year, month, day)
}

fn is_valid_hyphenated_snapshot_date(date: &str) -> bool {
    let bytes = date.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    if ![0, 1, 2, 3, 5, 6, 8, 9]
        .iter()
        .all(|&i| bytes[i].is_ascii_digit())
    {
        return false;
    }
    let year = (bytes[0] - b'0') as u16 * 1000
        + (bytes[1] - b'0') as u16 * 100
        + (bytes[2] - b'0') as u16 * 10
        + (bytes[3] - b'0') as u16;
    let month = (bytes[5] - b'0') * 10 + (bytes[6] - b'0');
    let day = (bytes[8] - b'0') * 10 + (bytes[9] - b'0');
    is_valid_calendar_date(year, month, day)
}

fn is_openai_model_prefix(model: &str) -> bool {
    model.starts_with("gpt-")
        || model.starts_with("o1")
        || model.starts_with("o3")
        || model.starts_with("o4")
        || model.starts_with("codex-")
        || model.starts_with("chatgpt-")
}

/// If `s` ends with a calendar-valid hyphenated OpenAI snapshot date suffix `-YYYY-MM-DD`
/// preceded by a non-empty OpenAI model prefix (e.g. `gpt-4.1-2025-04-14`), returns `Some(base)`.
fn strip_hyphenated_openai_snapshot_date(s: &str) -> Option<&str> {
    if s.len() <= 11 {
        return None;
    }
    let split_at = s.len() - 11;
    // `b'-'` is single-byte ASCII, guaranteeing UTF-8 char boundaries at `split_at` and `split_at + 1`.
    if s.as_bytes()[split_at] != b'-' {
        return None;
    }
    let base = &s[..split_at];
    let date = &s[split_at + 1..];
    if !base.is_empty() && is_openai_model_prefix(base) && is_valid_hyphenated_snapshot_date(date) {
        Some(base)
    } else {
        None
    }
}

fn response_model_matches_request_model(requested_canon: &str, response_canon: &str) -> bool {
    if requested_canon == response_canon {
        return true;
    }
    strip_hyphenated_openai_snapshot_date(response_canon) == Some(requested_canon)
}

fn budget_tokens_to_effort(budget: i64) -> ReasoningEffort {
    match budget {
        ..=0 => ReasoningEffort::None,
        1..=4095 => ReasoningEffort::Low,
        4096..=15999 => ReasoningEffort::Medium,
        16000..=31999 => ReasoningEffort::High,
        32000.. => ReasoningEffort::Max,
    }
}

fn parse_budget_value(val: &Value, field_name: &str) -> Result<ReasoningEffort> {
    if val.is_null() {
        return Ok(ReasoningEffort::None);
    }
    if let Some(b) = val.as_i64() {
        return Ok(budget_tokens_to_effort(b));
    }
    if val.as_u64().is_some() {
        // Any u64 that doesn't fit in i64 is >= 2^63 > 32000.
        return Ok(ReasoningEffort::Max);
    }
    bail!("invalid non-integer {field_name}: {val}");
}

fn parse_effort_field(val: &Value, field_name: &str) -> Result<ReasoningEffort> {
    match val {
        Value::Null => Ok(ReasoningEffort::None),
        Value::String(s) => {
            ReasoningEffort::from_str(s).with_context(|| format!("invalid {field_name} {:?}", s))
        }
        other => bail!("invalid non-string {field_name}: {other}"),
    }
}

fn parse_google_thinking_level(
    val: &Value,
    field_name: &str,
    allow_numeric_100: bool,
) -> Result<ReasoningEffort> {
    match val {
        Value::Null => Ok(ReasoningEffort::None),
        Value::String(s) => {
            let trimmed = s.trim();
            let lowered = trimmed.to_ascii_lowercase();
            let normalized = lowered
                .strip_prefix("thinking_level_")
                .unwrap_or(lowered.as_str());
            ReasoningEffort::from_str(normalized)
                .with_context(|| format!("invalid {field_name} {:?}", s))
        }
        // Antigravity (`agy`) emits numeric `thinkingLevel: 100` strictly for `gemini-*` models
        // on `GoogleCloudCode` (`daily-cloudcode-pa.googleapis.com` / `cloudcode-pa.googleapis.com`).
        Value::Number(n) if allow_numeric_100 && n.as_u64() == Some(100) => {
            Ok(ReasoningEffort::XHigh)
        }
        other => bail!("invalid non-string {field_name}: {other}"),
    }
}

fn extract_optional_model_str<'a>(val: Option<&'a Value>, label: &str) -> Result<Option<&'a str>> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(s.as_str()))
            }
        }
        Some(other) => bail!("invalid non-string {label} field: {other}"),
    }
}

fn canonical_allowed_model_entry(raw: &str) -> Option<String> {
    let (canonical, _) = canonicalize_model_id(raw);
    (!canonical.is_empty()).then_some(canonical)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestProviderScope {
    Anthropic,
    AnthropicOpenAiCompat,
    OpenAiResponses,
    OpenAiChatCompletions,
    OpenAiTextCompletions,
    OpenAiGeneric,
    GoogleCloudCode,
    GoogleGeneric,
    Unknown,
}

fn normalize_host(host: &str) -> String {
    let trimmed = host.trim().to_ascii_lowercase();
    let without_port = if trimmed.starts_with('[') {
        trimmed
            .rsplit_once("]:")
            .map(|(h, _)| h)
            .unwrap_or(trimmed.as_str())
    } else if let Some((h, port)) = trimmed.rsplit_once(':')
        && !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
        && !h.contains(':')
    {
        h
    } else {
        trimmed.as_str()
    };
    without_port
        .strip_suffix('.')
        .unwrap_or(without_port)
        .to_string()
}

/// Returns `true` iff `host` is a recognized first-party LLM API provider host
/// (Anthropic, OpenAI / ChatGPT Codex, Google Cloud Code PA / Generative Language).
pub fn is_known_llm_host(host: &str) -> bool {
    let h = normalize_host(host);
    matches!(
        h.as_str(),
        "api.anthropic.com"
            | "api.openai.com"
            | "chatgpt.com"
            | "daily-cloudcode-pa.googleapis.com"
            | "cloudcode-pa.googleapis.com"
            | "generativelanguage.googleapis.com"
    )
}

/// Returns `true` iff `host` is an authorized first-party provider endpoint for `canonical_model`.
///
/// Fails closed against attacker-controlled domains, Vertex custom-container endpoints, and
/// cross-provider host/model mismatches:
/// - `claude-*` -> `api.anthropic.com` | `daily-cloudcode-pa.googleapis.com` | `cloudcode-pa.googleapis.com`
/// - `gpt-*` / `o1*` / `o3*` / `o4*` / `codex-*` / `chatgpt-*` -> `api.openai.com` | `chatgpt.com`
/// - `gemini-*` -> `daily-cloudcode-pa.googleapis.com` | `cloudcode-pa.googleapis.com` |
///   `generativelanguage.googleapis.com`
/// - Any other model prefix -> requires [`is_known_llm_host`].
pub fn host_matches_canonical_model_provider(host: &str, canonical_model: &str) -> bool {
    let h = normalize_host(host);
    let m = canonical_model.trim().to_ascii_lowercase();
    if m.starts_with("claude-") {
        matches!(
            h.as_str(),
            "api.anthropic.com"
                | "daily-cloudcode-pa.googleapis.com"
                | "cloudcode-pa.googleapis.com"
        )
    } else if m.starts_with("gpt-")
        || m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
        || m.starts_with("codex-")
        || m.starts_with("chatgpt-")
    {
        matches!(h.as_str(), "api.openai.com" | "chatgpt.com")
    } else if m.starts_with("gemini-") {
        matches!(
            h.as_str(),
            "daily-cloudcode-pa.googleapis.com"
                | "cloudcode-pa.googleapis.com"
                | "generativelanguage.googleapis.com"
        )
    } else {
        is_known_llm_host(&h)
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn redact_target_query_and_fragment(target: &str) -> &str {
    let trimmed = target.trim();
    let without_frag = trimmed.split_once('#').map_or(trimmed, |(p, _)| p);
    without_frag.split_once('?').map_or(without_frag, |(p, _)| p)
}

fn percent_decode_query_component(raw: &str, path: &str) -> Result<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    bail!(
                        "POLICY_REJECTED: malformed percent-encoding in request target query parameter at byte offset {i} for path {path:?}"
                    );
                }
                let hi = hex_nibble(bytes[i + 1]).ok_or_else(|| {
                    anyhow::anyhow!(
                        "POLICY_REJECTED: malformed percent-encoding in request target query parameter at byte offset {i} for path {path:?}"
                    )
                })?;
                let lo = hex_nibble(bytes[i + 2]).ok_or_else(|| {
                    anyhow::anyhow!(
                        "POLICY_REJECTED: malformed percent-encoding in request target query parameter at byte offset {i} for path {path:?}"
                    )
                })?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// Rejects partial-response field-mask query parameters (`?fields=...` / `?$fields=...`,
/// including percent-encoded or `;`-separated forms) that could strip serving-model or
/// finish-reason metadata from upstream responses.
fn reject_disallowed_target_query_params(target: &str) -> Result<()> {
    let trimmed = target.trim();
    let path = redact_target_query_and_fragment(trimmed);
    let Some((_, query)) = trimmed.split_once('?') else {
        return Ok(());
    };
    let query = query.split_once('#').map_or(query, |(q, _)| q);
    for pair in query.split(['&', ';']) {
        if pair.is_empty() {
            continue;
        }
        let raw_name = pair.split_once('=').map_or(pair, |(k, _)| k);
        let decoded_name = percent_decode_query_component(raw_name, path)?;
        let lowered = decoded_name.trim().to_ascii_lowercase();
        if lowered == "fields" || lowered == "$fields" {
            bail!(
                "POLICY_REJECTED: response field mask (?fields) not permitted in request target path {path:?} (parameter {lowered:?})"
            );
        }
    }
    Ok(())
}

/// Strictly extracts and percent-decodes the path component of an HTTP request target
/// (defense-in-depth against path-routing differentials).
///
/// Rejects empty/non-origin-form paths, `#` fragments, `?fields`/`?$fields` partial-response
/// field masks, raw control/non-ASCII bytes, malformed `%` sequences, percent-encoded
/// control/non-ASCII/separator/dot bytes (`< 0x21`, `>= 0x7F`, `/`, `\`, `;`, `?`, `#`, `.`, `%`),
/// `//`, `\`, `;`, and `.`/`..` segments.
fn decode_target_path(target: &str) -> Result<String> {
    let trimmed = target.trim();
    let safe_path = redact_target_query_and_fragment(trimmed);
    if trimmed.is_empty() || !trimmed.starts_with('/') {
        bail!("POLICY_REJECTED: invalid request target path: {safe_path:?}");
    }
    if trimmed.contains('#') {
        bail!("POLICY_REJECTED: request target must not contain '#' (path: {safe_path:?})");
    }
    reject_disallowed_target_query_params(trimmed)?;
    let raw_path = trimmed.split_once('?').map_or(trimmed, |(p, _)| p);
    let bytes = raw_path.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !(0x21..=0x7e).contains(&b) {
            bail!(
                "POLICY_REJECTED: invalid byte {b:#04x} at offset {i} in request target path: {raw_path:?}"
            );
        }
        if b == b'%' {
            if i + 2 >= bytes.len() {
                bail!(
                    "POLICY_REJECTED: malformed percent-encoding at offset {i} in request target path: {raw_path:?}"
                );
            }
            let hi = hex_nibble(bytes[i + 1]).ok_or_else(|| {
                anyhow::anyhow!(
                    "POLICY_REJECTED: malformed percent-encoding at offset {i} in request target path: {raw_path:?}"
                )
            })?;
            let lo = hex_nibble(bytes[i + 2]).ok_or_else(|| {
                anyhow::anyhow!(
                    "POLICY_REJECTED: malformed percent-encoding at offset {i} in request target path: {raw_path:?}"
                )
            })?;
            let dec = (hi << 4) | lo;
            if !(0x21..=0x7e).contains(&dec)
                || matches!(dec, b'/' | b'\\' | b';' | b'?' | b'#' | b'.' | b'%')
            {
                bail!(
                    "POLICY_REJECTED: disallowed percent-encoded byte {dec:#04x} at offset {i} in request target path: {raw_path:?}"
                );
            }
            decoded.push(dec);
            i += 3;
        } else {
            decoded.push(b);
            i += 1;
        }
    }
    let path = String::from_utf8(decoded).expect("ASCII decoded target path");
    if path.contains("//") || path.contains('\\') || path.contains(';') {
        bail!("POLICY_REJECTED: non-canonical request target path: {raw_path:?}");
    }
    if path.split('/').any(|seg| seg == "." || seg == "..") {
        bail!("POLICY_REJECTED: dot segment in request target path: {raw_path:?}");
    }
    Ok(path)
}

fn normalize_target_path(target: &str) -> Result<String> {
    let decoded = decode_target_path(target)?;
    Ok(decoded.to_ascii_lowercase().trim_end_matches('/').to_string())
}

fn is_generativelanguage_host(host: Option<&str>) -> bool {
    host.map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some_and(|raw_host| {
            let normalized = normalize_host(raw_host);
            normalized == "generativelanguage.googleapis.com"
                || normalized.ends_with("-generativelanguage.googleapis.com")
                || normalized.ends_with(".generativelanguage.googleapis.com")
        })
}

fn is_generativelanguage_openai_compat_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/openai/chat/completions"
            | "/v1alpha/openai/chat/completions"
            | "/v1beta/openai/chat/completions"
    )
}

fn is_cloudcode_host(normalized_host: &str) -> bool {
    normalized_host == "daily-cloudcode-pa.googleapis.com"
        || normalized_host == "cloudcode-pa.googleapis.com"
        || normalized_host.ends_with("-cloudcode-pa.googleapis.com")
        || normalized_host.ends_with(".cloudcode-pa.googleapis.com")
}

fn is_non_generation_utility_path(normalized_path: &str) -> bool {
    normalized_path == "/input_tokens"
        || normalized_path.ends_with("/input_tokens")
        || normalized_path.contains("/input_tokens/")
        || normalized_path == "/count_tokens"
        || normalized_path.ends_with("/count_tokens")
        || normalized_path.contains("/count_tokens/")
        || normalized_path.ends_with(":counttokens")
}

fn is_supported_generation_path(
    host: Option<&str>,
    decoded_path: &str,
    normalized_path: &str,
) -> bool {
    if is_non_generation_utility_path(normalized_path) {
        return false;
    }
    if let Some(raw_host) = host.map(str::trim).filter(|s| !s.is_empty()) {
        let h = normalize_host(raw_host);
        if h == "api.openai.com" {
            return matches!(
                normalized_path,
                "/v1/responses"
                    | "/responses"
                    | "/v1/chat/completions"
                    | "/chat/completions"
                    | "/v1/completions"
                    | "/completions"
                    | "/backend-api/codex/responses"
            );
        }
        if h == "chatgpt.com" {
            return matches!(
                normalized_path,
                "/v1/responses"
                    | "/responses"
                    | "/v1/chat/completions"
                    | "/chat/completions"
                    | "/backend-api/codex/responses"
            );
        }
        if h == "api.anthropic.com" {
            return matches!(
                normalized_path,
                "/v1/messages"
                    | "/messages"
                    | "/v1/chat/completions"
                    | "/chat/completions"
                    | "/v1/complete"
            );
        }
        if is_cloudcode_host(&h) {
            return matches!(
                normalized_path,
                "/v1internal:generatecontent" | "/v1internal:streamgeneratecontent"
            );
        }
        if is_generativelanguage_host(Some(raw_host)) {
            return is_generativelanguage_openai_compat_path(normalized_path)
                || extract_google_url_path_model(decoded_path).is_ok();
        }
        return false;
    }

    matches!(
        normalized_path,
        "/v1/responses"
            | "/responses"
            | "/v1/chat/completions"
            | "/chat/completions"
            | "/v1/completions"
            | "/completions"
            | "/backend-api/codex/responses"
            | "/v1/messages"
            | "/messages"
            | "/v1/complete"
            | "/v1internal:generatecontent"
            | "/v1internal:streamgeneratecontent"
    ) || is_generativelanguage_openai_compat_path(normalized_path)
        || extract_google_url_path_model(decoded_path).is_ok()
}

/// Returns `true` iff `host` is non-empty, `target` strictly decodes as a valid canonical request
/// target (no `#`, no `?fields` mask, no disallowed/encoded separators or dot segments), AND
/// `target` resolves to a supported LLM generation route for `host`.
pub fn is_supported_generation_path_for_host(host: &str, target: &str) -> bool {
    let trimmed_host = host.trim();
    if trimmed_host.is_empty() {
        return false;
    }
    let Ok(decoded_path) = decode_target_path(target) else {
        return false;
    };
    let normalized_path = decoded_path
        .to_ascii_lowercase()
        .trim_end_matches('/')
        .to_string();
    is_supported_generation_path(Some(trimmed_host), &decoded_path, &normalized_path)
}

fn is_anthropic_openai_compat_path(path: &str) -> bool {
    matches!(path, "/v1/chat/completions" | "/chat/completions")
}

fn openai_scope_for_normalized_path(normalized_path: Option<&str>) -> RequestProviderScope {
    let Some(path) = normalized_path else {
        return RequestProviderScope::OpenAiGeneric;
    };
    match path {
        "/responses" | "/v1/responses" | "/backend-api/codex/responses" => {
            RequestProviderScope::OpenAiResponses
        }
        "/chat/completions" | "/v1/chat/completions" => {
            RequestProviderScope::OpenAiChatCompletions
        }
        "/completions" | "/v1/completions" => RequestProviderScope::OpenAiTextCompletions,
        _ => RequestProviderScope::OpenAiGeneric,
    }
}

fn resolve_request_provider_scope(
    host: Option<&str>,
    normalized_target_path: Option<&str>,
    canonical_model: Option<&str>,
) -> RequestProviderScope {
    if let Some(raw_host) = host.map(str::trim).filter(|s| !s.is_empty()) {
        let normalized = normalize_host(raw_host);
        if normalized == "api.anthropic.com" {
            if normalized_target_path.is_some_and(is_anthropic_openai_compat_path) {
                return RequestProviderScope::AnthropicOpenAiCompat;
            }
            return RequestProviderScope::Anthropic;
        }
        if normalized == "chatgpt.com" || normalized == "api.openai.com" {
            return openai_scope_for_normalized_path(normalized_target_path);
        }
        if is_cloudcode_host(&normalized) {
            return RequestProviderScope::GoogleCloudCode;
        }
        if normalized == "generativelanguage.googleapis.com"
            || normalized.ends_with("-generativelanguage.googleapis.com")
            || normalized.ends_with(".generativelanguage.googleapis.com")
        {
            if normalized_target_path.is_some_and(is_generativelanguage_openai_compat_path) {
                return RequestProviderScope::OpenAiChatCompletions;
            }
            return RequestProviderScope::GoogleGeneric;
        }
    }

    if let Some(model) = canonical_model {
        if model.starts_with("claude-") {
            if normalized_target_path.is_some_and(is_anthropic_openai_compat_path) {
                return RequestProviderScope::AnthropicOpenAiCompat;
            }
            return RequestProviderScope::Anthropic;
        }
        if model.starts_with("gpt-")
            || model.starts_with("o1")
            || model.starts_with("o3")
            || model.starts_with("o4")
            || model.starts_with("codex-")
            || model.starts_with("chatgpt-")
        {
            return openai_scope_for_normalized_path(normalized_target_path);
        }
        if model.starts_with("gemini-") {
            if normalized_target_path.is_some_and(is_generativelanguage_openai_compat_path) {
                return RequestProviderScope::OpenAiChatCompletions;
            }
            return RequestProviderScope::GoogleGeneric;
        }
    }

    RequestProviderScope::Unknown
}

fn extract_openai_reasoning(
    val: &Value,
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
) -> Result<()> {
    if let Some(reasoning) = val.get("reasoning") {
        match reasoning {
            Value::Null | Value::Bool(false) => {
                effort_signals.push(("reasoning".to_string(), ReasoningEffort::None));
            }
            Value::Object(map) => {
                if let Some(eff_val) = map.get("effort") {
                    let eff = parse_effort_field(eff_val, "reasoning.effort")?;
                    effort_signals.push(("reasoning.effort".to_string(), eff));
                } else {
                    effort_signals.push((
                        "reasoning.missing_effort".to_string(),
                        ReasoningEffort::None,
                    ));
                }
            }
            other => bail!("invalid reasoning field: {other}"),
        }
    }
    Ok(())
}

fn extract_openai_reasoning_effort(
    val: &Value,
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
) -> Result<bool> {
    if let Some(re_val) = val.get("reasoning_effort") {
        let eff = parse_effort_field(re_val, "reasoning_effort")?;
        effort_signals.push(("reasoning_effort".to_string(), eff));
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Inspects Proto3 lowerCamelCase `reasoningEffort` aliases (`/reasoningEffort` and
/// `/request/reasoningEffort`) strictly as downgrade / invalid-effort checks.
///
/// NEVER allows camelCase `reasoningEffort` to prove reasoning effort standalone (since
/// `api.openai.com` ignores it), while still catching downgrades (e.g. `reasoningEffort: "none"`
/// or `null` paired with `reasoning_effort: "high"` on Google OpenAI-compat) and rejecting
/// invalid/malformed values whenever present.
fn check_openai_camel_reasoning_effort_downgrade(
    val: &Value,
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
) -> Result<()> {
    for ptr in ["/reasoningEffort", "/request/reasoningEffort"] {
        if let Some(re_val) = val.pointer(ptr) {
            let eff = parse_effort_field(re_val, ptr)?;
            if !effort_signals.is_empty() {
                effort_signals.push((ptr.to_string(), eff));
            }
        }
    }
    Ok(())
}

fn parse_anthropic_output_config_effort_str(s: &str, field_name: &str) -> Result<ReasoningEffort> {
    match s.trim().to_ascii_lowercase().as_str() {
        "low" => Ok(ReasoningEffort::Low),
        "medium" => Ok(ReasoningEffort::Medium),
        "high" => Ok(ReasoningEffort::High),
        "xhigh" => Ok(ReasoningEffort::XHigh),
        "max" => Ok(ReasoningEffort::Max),
        _ => bail!(
            "unsupported Anthropic {field_name} {:?}; expected one of: low, medium, high, xhigh, max",
            s
        ),
    }
}

fn parse_anthropic_output_config_effort(val: &Value, field_name: &str) -> Result<ReasoningEffort> {
    match val {
        Value::Null => Ok(ReasoningEffort::None),
        Value::String(s) => parse_anthropic_output_config_effort_str(s, field_name),
        other => bail!("invalid non-string {field_name}: {other}"),
    }
}

/// Rejects per-message effort / `output_config` overrides inside `/messages[*]` and
/// `/request/messages[*]` (including content blocks carrying `output_config`, `effort`,
/// or `"type": "effort"`).
///
/// Permits ONLY Claude Code's legitimate `role: "system"` message echo on `/messages[*]`
/// carrying `"output_config": {"effort": "<E>"}` (exact single-key object, no extra fields)
/// where BOTH top-level `/output_config/effort` and the message value are JSON strings,
/// equal verbatim (`msg_str == top_str`), and parse cleanly as a supported Anthropic effort.
fn check_anthropic_per_message_effort_overrides(val: &Value) -> Result<()> {
    let top_level_effort_str: Option<&str> = val
        .pointer("/output_config/effort")
        .and_then(Value::as_str)
        .filter(|s| {
            parse_anthropic_output_config_effort_str(s, "output_config.effort").is_ok()
                && ReasoningEffort::from_str(s).is_ok()
        });

    for ptr in ["/messages", "/request/messages"] {
        let Some(Value::Array(msgs)) = val.pointer(ptr) else {
            continue;
        };
        for (idx, msg) in msgs.iter().enumerate() {
            let Some(obj) = msg.as_object() else {
                continue;
            };
            if obj.contains_key("effort") {
                bail!(
                    "POLICY_REJECTED: per-message effort override at {ptr}/{idx}/effort is forbidden"
                );
            }
            if obj.contains_key("outputConfig") {
                bail!(
                    "POLICY_REJECTED: per-message outputConfig override at {ptr}/{idx}/outputConfig is forbidden"
                );
            }
            if let Some(oc_val) = obj.get("output_config") {
                let is_system_msg = ptr == "/messages"
                    && obj.get("role").and_then(Value::as_str) == Some("system");
                let exact_match_top_effort = is_system_msg
                    && matches!(
                        (oc_val.as_object(), top_level_effort_str),
                        (Some(oc_map), Some(top_str))
                            if oc_map.len() == 1
                                && oc_map
                                    .get("effort")
                                    .and_then(Value::as_str)
                                    .is_some_and(|msg_str| msg_str == top_str)
                    );
                if !exact_match_top_effort {
                    bail!(
                        "POLICY_REJECTED: per-message output_config override at {ptr}/{idx}/output_config is forbidden"
                    );
                }
            }
            if let Some(Value::Array(blocks)) = obj.get("content") {
                for (bidx, blk) in blocks.iter().enumerate() {
                    let Some(bobj) = blk.as_object() else {
                        continue;
                    };
                    if bobj
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("effort"))
                    {
                        bail!(
                            "POLICY_REJECTED: per-message effort content block at {ptr}/{idx}/content/{bidx} is forbidden"
                        );
                    }
                    if bobj.contains_key("effort") {
                        bail!(
                            "POLICY_REJECTED: per-message effort override at {ptr}/{idx}/content/{bidx}/effort is forbidden"
                        );
                    }
                    if bobj.contains_key("output_config") || bobj.contains_key("outputConfig") {
                        bail!(
                            "POLICY_REJECTED: per-message output_config override at {ptr}/{idx}/content/{bidx}/output_config is forbidden"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Anthropic models whose adaptive thinking defaults to enabled when the `thinking` field is
/// omitted (so explicit `output_config.effort` without `thinking` is valid positive proof,
/// while explicit `thinking: {"type": "disabled"}` / `null` / `false` still fails closed).
fn is_anthropic_default_on_adaptive_model(canonical_model: Option<&str>) -> bool {
    matches!(
        canonical_model,
        Some(
            "claude-opus-5"
                | "claude-sonnet-5"
                | "claude-opus-5-5"
                | "claude-fable-5-2"
                | "claude-sonnet-5-5"
                | "claude-haiku-5-5"
        )
    )
}

/// Allowlist of Anthropic models documented to honor manual `thinking: {"type": "enabled", "budget_tokens": ...}`
/// on Anthropic's OpenAI Chat Completions compatibility endpoint.
///
/// Separate from [`is_anthropic_default_on_adaptive_model`]: 5.5 / Fable 5.2 adaptive-only models
/// and unknown Anthropic models MUST NOT receive standalone positive effort credit from
/// `budget_tokens` on the compatibility endpoint.
fn is_anthropic_manual_budget_model(canonical_model: Option<&str>) -> bool {
    matches!(
        canonical_model,
        Some(
            "claude-3-7-sonnet"
                | "claude-sonnet-4"
                | "claude-opus-4"
                | "claude-opus-4-1"
                | "claude-sonnet-4-5"
                | "claude-haiku-4-5"
                | "claude-opus-4-5"
                | "claude-sonnet-4-6"
                | "claude-opus-4-6"
        )
    )
}

fn extract_anthropic_effort(
    val: &Value,
    canonical_model: Option<&str>,
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
) -> Result<()> {
    check_anthropic_per_message_effort_overrides(val)?;

    let mut thinking_active = false;
    let mut thinking_is_manual_enabled = false;
    let mut thinking_budget_tier: Option<ReasoningEffort> = None;

    if let Some(thinking) = val.get("thinking") {
        match thinking {
            Value::Null | Value::Bool(false) => {
                effort_signals.push(("thinking".to_string(), ReasoningEffort::None));
            }
            Value::Object(map) => {
                let Some(type_val) = map.get("type") else {
                    bail!("thinking object missing required \"type\" field");
                };
                let Some(type_str) = type_val.as_str() else {
                    bail!("invalid non-string thinking.type: {type_val}");
                };
                match type_str.trim().to_ascii_lowercase().as_str() {
                    "disabled" => {
                        effort_signals.push((
                            "thinking.type=disabled".to_string(),
                            ReasoningEffort::None,
                        ));
                    }
                    "enabled" => {
                        if !map.contains_key("budget_tokens") {
                            bail!("thinking.type=enabled missing required budget_tokens");
                        }
                        thinking_active = true;
                        thinking_is_manual_enabled = true;
                    }
                    "adaptive" => {
                        // Do NOT fabricate an effort level from `adaptive` alone (or from a manual
                        // `budget_tokens` attached to adaptive thinking); callers must supply an
                        // explicit supported `output_config.effort`.
                        thinking_active = true;
                    }
                    other => bail!("unknown thinking.type {:?}", other),
                }

                // Always parse `thinking.budget_tokens` when present so invalid types fail closed;
                // credit it as positive effort proof ONLY when `thinking.type == "enabled"` (while
                // still applying it as a downgrade check alongside `output_config.effort` or when
                // budget <= 0 / null).
                if let Some(budget_val) = map.get("budget_tokens") {
                    let tier = parse_budget_value(budget_val, "thinking.budget_tokens")?;
                    thinking_budget_tier = Some(tier);
                }
            }
            other => bail!("invalid thinking field: {other}"),
        }
    }

    let mut has_output_config_effort = false;
    if let Some(output_config) = val.get("output_config") {
        match output_config {
            Value::Null => {}
            Value::Object(oc_map) => {
                if let Some(oc_eff) = oc_map.get("effort") {
                    let eff =
                        parse_anthropic_output_config_effort(oc_eff, "output_config.effort")?;
                    effort_signals.push(("output_config.effort".to_string(), eff));
                    has_output_config_effort = true;
                    if !thinking_active
                        && val.get("thinking").is_none()
                        && !is_anthropic_default_on_adaptive_model(canonical_model)
                    {
                        // For models whose thinking defaults to off, `output_config.effort` alone
                        // (without an active `thinking` object) MUST NOT satisfy
                        // `min_reasoning_effort >= Minimal`. Default-on adaptive models
                        // (`claude-opus-5`, `claude-sonnet-5`, `claude-opus-5-5`,
                        // `claude-fable-5-2`, `claude-sonnet-5-5`, `claude-haiku-5-5`) enable
                        // adaptive thinking when `thinking` is omitted (while explicit
                        // `disabled`/`null`/`false` still pushes `ReasoningEffort::None` above).
                        effort_signals
                            .push(("thinking.absent".to_string(), ReasoningEffort::None));
                    }
                }
            }
            other => bail!("invalid output_config field: {other}"),
        }
    }

    if let Some(tier) = thinking_budget_tier
        && (thinking_is_manual_enabled
            || has_output_config_effort
            || tier == ReasoningEffort::None)
    {
        effort_signals.push(("thinking.budget_tokens".to_string(), tier));
    }

    Ok(())
}

/// Effort extraction for Anthropic's OpenAI Chat Completions compatibility endpoint
/// (`api.anthropic.com/v1/chat/completions` / `/chat/completions`).
///
/// - Does NOT credit `reasoning_effort` as positive effort proof (Anthropic documents that this
///   endpoint ignores `reasoning_effort`), while still validating its type and treating it as a
///   downgrade check when valid positive effort is present.
/// - Accepts supported `output_config.effort` levels (`low`..=`max`, model-aware regarding omitted
///   `thinking`) as positive proof.
/// - Credits `thinking.budget_tokens` standalone ONLY when `thinking.type == "enabled"` AND the
///   model is allowlisted in [`is_anthropic_manual_budget_model`], while still inspecting
///   `thinking` (and `reasoning`) for `disabled` / `null` / `false` / low-budget downgrades and
///   rejecting per-message effort overrides.
fn extract_anthropic_openai_compat_effort(
    val: &Value,
    canonical_model: Option<&str>,
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
) -> Result<()> {
    check_anthropic_per_message_effort_overrides(val)?;

    let mut thinking_active = false;
    let mut thinking_is_manual_enabled = false;
    let mut thinking_budget_tier: Option<ReasoningEffort> = None;

    if let Some(thinking) = val.get("thinking") {
        match thinking {
            Value::Null | Value::Bool(false) => {
                effort_signals.push(("thinking".to_string(), ReasoningEffort::None));
            }
            Value::Object(map) => {
                let Some(type_val) = map.get("type") else {
                    bail!("thinking object missing required \"type\" field");
                };
                let Some(type_str) = type_val.as_str() else {
                    bail!("invalid non-string thinking.type: {type_val}");
                };
                match type_str.trim().to_ascii_lowercase().as_str() {
                    "disabled" => {
                        effort_signals.push((
                            "thinking.type=disabled".to_string(),
                            ReasoningEffort::None,
                        ));
                    }
                    "enabled" => {
                        if !map.contains_key("budget_tokens") {
                            bail!("thinking.type=enabled missing required budget_tokens");
                        }
                        thinking_active = true;
                        thinking_is_manual_enabled = true;
                    }
                    "adaptive" => {
                        thinking_active = true;
                    }
                    other => bail!("unknown thinking.type {:?}", other),
                }

                if let Some(budget_val) = map.get("budget_tokens") {
                    let tier = parse_budget_value(budget_val, "thinking.budget_tokens")?;
                    thinking_budget_tier = Some(tier);
                }
            }
            other => bail!("invalid thinking field: {other}"),
        }
    }

    let mut has_output_config_effort = false;
    if let Some(output_config) = val.get("output_config") {
        match output_config {
            Value::Null => {}
            Value::Object(oc_map) => {
                if let Some(oc_eff) = oc_map.get("effort") {
                    let eff =
                        parse_anthropic_output_config_effort(oc_eff, "output_config.effort")?;
                    effort_signals.push(("output_config.effort".to_string(), eff));
                    has_output_config_effort = true;
                    if !thinking_active
                        && val.get("thinking").is_none()
                        && !is_anthropic_default_on_adaptive_model(canonical_model)
                    {
                        effort_signals
                            .push(("thinking.absent".to_string(), ReasoningEffort::None));
                    }
                }
            }
            other => bail!("invalid output_config field: {other}"),
        }
    }

    if let Some(tier) = thinking_budget_tier
        && ((thinking_is_manual_enabled && is_anthropic_manual_budget_model(canonical_model))
            || has_output_config_effort
            || tier == ReasoningEffort::None)
    {
        effort_signals.push(("thinking.budget_tokens".to_string(), tier));
    }

    // `reasoning_effort` is ignored by Anthropic's OpenAI-compat endpoint and MUST NEVER serve
    // as standalone positive proof, though invalid types and downgrades alongside valid effort
    // are still enforced.
    if let Some(re_val) = val.get("reasoning_effort") {
        let eff = parse_effort_field(re_val, "reasoning_effort")?;
        if !effort_signals.is_empty() {
            effort_signals.push(("reasoning_effort".to_string(), eff));
        }
    }

    if !effort_signals.is_empty() {
        extract_openai_reasoning(val, effort_signals)?;
    } else if val.get("reasoning").is_some() {
        let mut scratch = Vec::new();
        extract_openai_reasoning(val, &mut scratch)?;
    }

    Ok(())
}

fn extract_google_thinking_config(
    val: &Value,
    pointers: &[&str],
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
    allow_numeric_100: bool,
) -> Result<()> {
    for &ptr in pointers {
        let Some(tc) = val.pointer(ptr) else {
            continue;
        };
        match tc {
            Value::Null => {
                effort_signals.push(("thinkingConfig".to_string(), ReasoningEffort::None));
            }
            Value::Object(map) => {
                let mut had_level_or_budget = false;

                for key in ["thinkingLevel", "thinking_level"] {
                    if let Some(lvl_val) = map.get(key) {
                        let eff = parse_google_thinking_level(
                            lvl_val,
                            "thinkingConfig.thinkingLevel",
                            allow_numeric_100,
                        )?;
                        effort_signals.push(("thinkingConfig.thinkingLevel".to_string(), eff));
                        had_level_or_budget = true;
                    }
                }

                for key in ["thinkingBudget", "thinking_budget"] {
                    if let Some(budget_val) = map.get(key) {
                        let tier =
                            parse_budget_value(budget_val, "thinkingConfig.thinkingBudget")?;
                        effort_signals.push(("thinkingConfig.thinkingBudget".to_string(), tier));
                        had_level_or_budget = true;
                    }
                }

                let mut any_include_thoughts_false = false;
                let mut any_include_thoughts_true = false;
                for key in ["includeThoughts", "include_thoughts"] {
                    if let Some(inc_val) = map.get(key) {
                        match inc_val {
                            Value::Bool(false) | Value::Null => {
                                any_include_thoughts_false = true;
                            }
                            Value::Bool(true) => {
                                any_include_thoughts_true = true;
                            }
                            other => {
                                bail!("invalid non-boolean thinkingConfig.{key}: {other}");
                            }
                        }
                    }
                }

                if any_include_thoughts_false
                    && (!had_level_or_budget || any_include_thoughts_true)
                {
                    effort_signals.push((
                        "thinkingConfig.includeThoughts=false".to_string(),
                        ReasoningEffort::None,
                    ));
                } else if !had_level_or_budget && !any_include_thoughts_true {
                    effort_signals.push((
                        "thinkingConfig.empty".to_string(),
                        ReasoningEffort::None,
                    ));
                }
            }
            other => bail!("invalid thinkingConfig at {ptr}: {other}"),
        }
    }
    Ok(())
}

/// Extracts model and provider-scoped reasoning-effort signals from a decoded LLM API JSON request.
///
/// Uses a strict anti-conflict rule: `effective_effort` is the MINIMUM across all extracted
/// `effort_signals`, so mixing a high effort in one field with a downgrade or disabled thinking
/// in another field is always caught.
pub fn extract_request_model_and_effort(
    decoded_json_bytes: &[u8],
) -> Result<ExtractedRequestPolicyInfo> {
    extract_request_model_and_effort_for_endpoint(None, None, decoded_json_bytes)
}

/// Extracts model and provider/endpoint-scoped reasoning-effort signals from a decoded LLM API
/// JSON request.
///
/// Enforces strict no-duplicate-keys JSON parsing and scopes accepted reasoning-effort signals
/// to the target `host` / `target` path (or inferred provider family from `canonical_model`
/// when `host` is `None`), preventing cross-provider effort spoofing.
pub fn extract_request_model_and_effort_for_endpoint(
    host: Option<&str>,
    target: Option<&str>,
    decoded_json_bytes: &[u8],
) -> Result<ExtractedRequestPolicyInfo> {
    let val: Value =
        parse_json_value_no_duplicate_keys(decoded_json_bytes).context("parse request body as JSON")?;
    extract_request_model_and_effort_from_value(host, target, &val)
}

fn has_non_empty_extra_body(val: &Value) -> Option<&'static str> {
    for ptr in [
        "/extra_body",
        "/request/extra_body",
        "/extraBody",
        "/request/extraBody",
        "/google",
        "/request/google",
    ] {
        if let Some(v) = val.pointer(ptr) {
            let is_empty = match v {
                Value::Null => true,
                Value::Object(map) => map.is_empty(),
                _ => false,
            };
            if !is_empty {
                return Some(ptr);
            }
        }
    }
    None
}

fn has_response_append_type(req_val: &Value) -> Option<&'static str> {
    for ptr in ["/type", "/request/type"] {
        if let Some(ty) = req_val.pointer(ptr).and_then(Value::as_str)
            && ty.trim().eq_ignore_ascii_case("response.append")
        {
            return Some(ptr);
        }
    }
    None
}

fn has_background_mode(req_val: &Value) -> Option<&'static str> {
    for ptr in ["/background", "/request/background"] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null | Value::Bool(false) => {}
                _ => return Some(ptr),
            }
        }
    }
    None
}

/// Strictly validates a percent-decoded native Google Generative Language request path
/// (`/v1[alpha|beta]/models/<model>:(generateContent|streamGenerateContent)`) and returns the
/// extracted `<model>` segment, rejecting `/tunedModels/`, duplicate `/models/`, extra segments,
/// and non-generation RPC suffixes.
pub fn extract_google_url_path_model(decoded_path: &str) -> Result<String> {
    let lower = decoded_path.to_ascii_lowercase();
    if lower.contains("/tunedmodels/") || lower.ends_with("/tunedmodels") {
        bail!(
            "POLICY_REJECTED: Google /tunedModels/ endpoints are forbidden: {:?}",
            decoded_path
        );
    }
    if lower.matches("/models/").count() > 1 {
        bail!(
            "POLICY_REJECTED: duplicate /models/ segment in Google request path: {:?}",
            decoded_path
        );
    }

    let rest = decoded_path
        .strip_prefix("/v1/models/")
        .or_else(|| decoded_path.strip_prefix("/v1alpha/models/"))
        .or_else(|| decoded_path.strip_prefix("/v1beta/models/"))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "POLICY_REJECTED: unsupported Google Generative Language path {:?}; expected /v1[alpha|beta]/models/<model>:(generateContent|streamGenerateContent)",
                decoded_path
            )
        })?;
    if rest.contains('/') {
        bail!(
            "POLICY_REJECTED: unexpected extra path segment in Google Generative Language path {:?}",
            decoded_path
        );
    }
    let Some((model, rpc)) = rest.split_once(':') else {
        bail!(
            "POLICY_REJECTED: missing :generateContent or :streamGenerateContent RPC suffix in Google path {:?}",
            decoded_path
        );
    };
    if model.is_empty() || rpc.contains(':') {
        bail!(
            "POLICY_REJECTED: malformed model/RPC in Google Generative Language path {:?}",
            decoded_path
        );
    }
    if rpc != "generateContent" && rpc != "streamGenerateContent" {
        bail!(
            "POLICY_REJECTED: unsupported Google Generative Language RPC suffix {:?} in path {:?}; only :generateContent and :streamGenerateContent are permitted",
            rpc,
            decoded_path
        );
    }
    Ok(model.to_string())
}

fn resolve_expected_response_family(
    host: Option<&str>,
    decoded_target_path: Option<&str>,
    normalized_target_path: Option<&str>,
    scope: RequestProviderScope,
    val: &Value,
) -> Option<RequestResponseFamily> {
    let has_host = host.map(str::trim).is_some_and(|s| !s.is_empty());
    let has_target = normalized_target_path.is_some();

    match scope {
        RequestProviderScope::OpenAiResponses => Some(RequestResponseFamily::OpenAiResponses),
        RequestProviderScope::OpenAiChatCompletions
        | RequestProviderScope::AnthropicOpenAiCompat => {
            Some(RequestResponseFamily::OpenAiChatCompletions)
        }
        RequestProviderScope::OpenAiTextCompletions => {
            Some(RequestResponseFamily::OpenAiTextCompletions)
        }
        RequestProviderScope::Anthropic => {
            if normalized_target_path == Some("/v1/complete") {
                Some(RequestResponseFamily::AnthropicLegacyComplete)
            } else if has_host || has_target {
                Some(RequestResponseFamily::AnthropicMessages)
            } else {
                Some(RequestResponseFamily::Generic)
            }
        }
        RequestProviderScope::GoogleCloudCode | RequestProviderScope::GoogleGeneric => {
            Some(RequestResponseFamily::GoogleGenerateContent)
        }
        RequestProviderScope::OpenAiGeneric => {
            if !has_target
                && val.get("input").is_none_or(Value::is_null)
                && (val.get("messages").is_some_and(|v| !v.is_null())
                    || val.get("reasoning_effort").is_some_and(|v| !v.is_null()))
            {
                Some(RequestResponseFamily::OpenAiChatCompletions)
            } else {
                Some(RequestResponseFamily::Generic)
            }
        }
        RequestProviderScope::Unknown => {
            if let Some(path) = normalized_target_path {
                match path {
                    "/v1/responses" | "/responses" | "/backend-api/codex/responses" => {
                        return Some(RequestResponseFamily::OpenAiResponses);
                    }
                    "/v1/chat/completions" | "/chat/completions" => {
                        return Some(RequestResponseFamily::OpenAiChatCompletions);
                    }
                    "/v1/completions" | "/completions" => {
                        return Some(RequestResponseFamily::OpenAiTextCompletions);
                    }
                    "/v1/messages" | "/messages" => {
                        return Some(RequestResponseFamily::AnthropicMessages);
                    }
                    "/v1/complete" => {
                        return Some(RequestResponseFamily::AnthropicLegacyComplete);
                    }
                    "/v1internal:generatecontent" | "/v1internal:streamgeneratecontent" => {
                        return Some(RequestResponseFamily::GoogleGenerateContent);
                    }
                    _ => {
                        if is_generativelanguage_openai_compat_path(path) {
                            return Some(RequestResponseFamily::OpenAiChatCompletions);
                        }
                        if decoded_target_path
                            .is_some_and(|p| extract_google_url_path_model(p).is_ok())
                        {
                            return Some(RequestResponseFamily::GoogleGenerateContent);
                        }
                    }
                }
            }
            Some(RequestResponseFamily::Generic)
        }
    }
}

/// Resolves the expected upstream [`RequestResponseFamily`] from an endpoint `(host, target)` and
/// optional decoded request JSON body.
///
/// Returns `None` if a non-empty `target` fails strict canonical target path decoding.
pub fn resolve_expected_response_family_for_endpoint(
    host: Option<&str>,
    target: Option<&str>,
    req_val: Option<&Value>,
) -> Option<RequestResponseFamily> {
    let host_opt = host.map(str::trim).filter(|s| !s.is_empty());
    let decoded_target_path = match target.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw_target) => Some(decode_target_path(raw_target).ok()?),
        None => None,
    };
    let normalized_target_path = decoded_target_path
        .as_deref()
        .map(|p| p.to_ascii_lowercase().trim_end_matches('/').to_string());
    let canonical_model = req_val.and_then(|val| {
        val.get("model")
            .or_else(|| val.pointer("/request/model"))
            .and_then(Value::as_str)
            .map(|m| canonicalize_model_id(m).0)
            .filter(|c| !c.is_empty())
    });
    let scope = resolve_request_provider_scope(
        host_opt,
        normalized_target_path.as_deref(),
        canonical_model.as_deref(),
    );
    resolve_expected_response_family(
        host_opt,
        decoded_target_path.as_deref(),
        normalized_target_path.as_deref(),
        scope,
        req_val.unwrap_or(&Value::Null),
    )
}

fn request_defaults_to_single_choice_count(
    val: &Value,
    scope: RequestProviderScope,
    normalized_target_path: Option<&str>,
    decoded_target_path: Option<&str>,
) -> bool {
    match scope {
        RequestProviderScope::OpenAiChatCompletions
        | RequestProviderScope::OpenAiTextCompletions
        | RequestProviderScope::AnthropicOpenAiCompat
        | RequestProviderScope::GoogleCloudCode
        | RequestProviderScope::GoogleGeneric => true,
        RequestProviderScope::OpenAiGeneric => {
            val.get("messages").is_some_and(|v| !v.is_null())
                || val.get("reasoning_effort").is_some_and(|v| !v.is_null())
                || val.get("prompt").is_some_and(|v| !v.is_null())
        }
        RequestProviderScope::Unknown => {
            if let Some(path) = normalized_target_path {
                return matches!(
                    path,
                    "/v1/chat/completions"
                        | "/chat/completions"
                        | "/v1/completions"
                        | "/completions"
                        | "/v1internal:generatecontent"
                        | "/v1internal:streamgeneratecontent"
                ) || is_generativelanguage_openai_compat_path(path)
                    || decoded_target_path
                        .is_some_and(|p| extract_google_url_path_model(p).is_ok());
            }
            val.get("messages").is_some_and(|v| !v.is_null())
                || val.get("reasoning_effort").is_some_and(|v| !v.is_null())
                || val.get("contents").is_some_and(|v| !v.is_null())
                || val.pointer("/request/contents").is_some_and(|v| !v.is_null())
                || val.get("generationConfig").is_some_and(|v| !v.is_null())
                || val.get("generation_config").is_some_and(|v| !v.is_null())
                || val
                    .pointer("/request/generationConfig")
                    .is_some_and(|v| !v.is_null())
                || val
                    .pointer("/request/generation_config")
                    .is_some_and(|v| !v.is_null())
        }
        RequestProviderScope::Anthropic | RequestProviderScope::OpenAiResponses => false,
    }
}

fn count_openai_legacy_completion_prompts(val: &Value) -> Result<u64> {
    match val.get("prompt") {
        None | Some(Value::Null) | Some(Value::String(_)) => Ok(1),
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                bail!(
                    "POLICY_REJECTED: empty /prompt array in legacy OpenAI completions request is forbidden"
                );
            }
            if arr.iter().all(Value::is_string) {
                return Ok(arr.len() as u64);
            }
            if arr.iter().all(|el| el.is_i64() || el.is_u64()) {
                // Flat token-ID array represents a single prompt.
                return Ok(1);
            }
            if arr.iter().all(|el| {
                el.as_array().is_some_and(|inner| {
                    !inner.is_empty() && inner.iter().all(|x| x.is_i64() || x.is_u64())
                })
            }) {
                return Ok(arr.len() as u64);
            }
            bail!(
                "POLICY_REJECTED: invalid /prompt array element shape in legacy OpenAI completions request"
            );
        }
        Some(other) => bail!(
            "POLICY_REJECTED: invalid /prompt value in legacy OpenAI completions request ({other})"
        ),
    }
}

fn extract_expected_choice_count(
    val: &Value,
    host: Option<&str>,
    decoded_target_path: Option<&str>,
    normalized_target_path: Option<&str>,
    scope: RequestProviderScope,
) -> Result<Option<u32>> {
    const CLOUDCODE_CANDIDATE_COUNT_POINTERS: &[&str] = &[
        "/request/generationConfig/candidateCount",
        "/request/generationConfig/candidate_count",
        "/request/generation_config/candidateCount",
        "/request/generation_config/candidate_count",
    ];
    const GOOGLE_NATIVE_CANDIDATE_COUNT_POINTERS: &[&str] = &[
        "/generationConfig/candidateCount",
        "/generationConfig/candidate_count",
        "/generation_config/candidateCount",
        "/generation_config/candidate_count",
    ];
    const GOOGLE_UNTARGETED_CANDIDATE_COUNT_POINTERS: &[&str] = &[
        "/generationConfig/candidateCount",
        "/generationConfig/candidate_count",
        "/generation_config/candidateCount",
        "/generation_config/candidate_count",
        "/request/generationConfig/candidateCount",
        "/request/generationConfig/candidate_count",
        "/request/generation_config/candidateCount",
        "/request/generation_config/candidate_count",
    ];

    let mut expected: Option<u32> = None;
    let mut record = |ptr: &str, v: &Value| -> Result<()> {
        if v.is_null() {
            return Ok(());
        }
        let Some(u) = v.as_u64() else {
            bail!(
                "POLICY_REJECTED: invalid non-integer choice/candidate count at {ptr} ({v})"
            );
        };
        if u == 0 || u > MAX_TRACKED_CHOICE_CANDIDATE_INDICES {
            bail!(
                "POLICY_REJECTED: choice/candidate count at {ptr} ({u}) must be within 1..={MAX_TRACKED_CHOICE_CANDIDATE_INDICES}"
            );
        }
        let count = u as u32;
        if let Some(prev) = expected
            && prev != count
        {
            bail!(
                "POLICY_REJECTED: conflicting choice/candidate counts in request ({prev} vs {count} at {ptr})"
            );
        }
        expected = Some(count);
        Ok(())
    };

    // [R10-Pol-M3] Scope choice/candidate count extraction strictly to JSON locations honored
    // by the resolved endpoint so off-scope fields (e.g. `/request/n` on a Chat request) can
    // never override the default expected choice count.
    let pointers: &[&str] = match scope {
        RequestProviderScope::OpenAiChatCompletions
        | RequestProviderScope::OpenAiTextCompletions
        | RequestProviderScope::AnthropicOpenAiCompat
        | RequestProviderScope::OpenAiGeneric => &["/n"],
        RequestProviderScope::OpenAiResponses | RequestProviderScope::Anthropic => &[],
        RequestProviderScope::GoogleCloudCode => CLOUDCODE_CANDIDATE_COUNT_POINTERS,
        RequestProviderScope::GoogleGeneric => {
            if is_generativelanguage_host(host) || decoded_target_path.is_some() {
                GOOGLE_NATIVE_CANDIDATE_COUNT_POINTERS
            } else {
                GOOGLE_UNTARGETED_CANDIDATE_COUNT_POINTERS
            }
        }
        RequestProviderScope::Unknown => match normalized_target_path {
            Some(
                "/v1/chat/completions"
                | "/chat/completions"
                | "/v1/completions"
                | "/completions",
            ) => &["/n"],
            Some(path) if is_generativelanguage_openai_compat_path(path) => &["/n"],
            Some("/v1internal:generatecontent" | "/v1internal:streamgeneratecontent") => {
                CLOUDCODE_CANDIDATE_COUNT_POINTERS
            }
            Some(_)
                if decoded_target_path
                    .is_some_and(|p| extract_google_url_path_model(p).is_ok()) =>
            {
                GOOGLE_NATIVE_CANDIDATE_COUNT_POINTERS
            }
            Some(
                "/v1/responses"
                | "/responses"
                | "/backend-api/codex/responses"
                | "/v1/messages"
                | "/messages"
                | "/v1/complete",
            ) => &[],
            _ => &[
                "/n",
                "/generationConfig/candidateCount",
                "/generationConfig/candidate_count",
                "/generation_config/candidateCount",
                "/generation_config/candidate_count",
                "/request/generationConfig/candidateCount",
                "/request/generationConfig/candidate_count",
                "/request/generation_config/candidateCount",
                "/request/generation_config/candidate_count",
            ],
        },
    };

    for &ptr in pointers {
        if let Some(v) = val.pointer(ptr) {
            record(ptr, v)?;
        }
    }

    if expected.is_none()
        && request_defaults_to_single_choice_count(
            val,
            scope,
            normalized_target_path,
            decoded_target_path,
        )
    {
        expected = Some(1);
    }

    // [R11-Pol-M4] On legacy OpenAI `/v1/completions`, `n` is per prompt: multiply by the prompt
    // batch count with checked arithmetic and enforce the tracked choice-index limit on the total.
    let is_openai_legacy_text_completions = scope == RequestProviderScope::OpenAiTextCompletions
        || (scope == RequestProviderScope::Unknown
            && matches!(
                normalized_target_path,
                Some("/v1/completions" | "/completions")
            ));
    if is_openai_legacy_text_completions {
        let per_prompt_n = u64::from(expected.unwrap_or(1));
        let prompt_count = count_openai_legacy_completion_prompts(val)?;
        let Some(total) = per_prompt_n.checked_mul(prompt_count) else {
            bail!(
                "POLICY_REJECTED: legacy OpenAI completions choice count overflow (n={per_prompt_n} * prompts={prompt_count})"
            );
        };
        if total == 0 || total > MAX_TRACKED_CHOICE_CANDIDATE_INDICES {
            bail!(
                "POLICY_REJECTED: legacy OpenAI completions total choice count (n={per_prompt_n} * prompts={prompt_count} = {total}) must be within 1..={MAX_TRACKED_CHOICE_CANDIDATE_INDICES}"
            );
        }
        expected = Some(total as u32);
    }

    Ok(expected)
}

fn find_disallowed_control_input_item(req_val: &Value) -> Option<(&'static str, &'static str)> {
    for ptr in ["/input", "/request/input"] {
        if let Some(Value::Array(items)) = req_val.pointer(ptr) {
            for item in items {
                match item_type_lowercase(item).as_deref() {
                    Some("configuration_update") => return Some((ptr, "configuration_update")),
                    Some("compaction_trigger") => return Some((ptr, "compaction_trigger")),
                    _ => {}
                }
            }
        }
    }
    None
}

fn extract_request_model_and_effort_from_value(
    host: Option<&str>,
    target: Option<&str>,
    val: &Value,
) -> Result<ExtractedRequestPolicyInfo> {
    if !val.is_object() {
        bail!("request JSON body must be a JSON object");
    }

    // Unconditionally reject non-null, non-empty pass-through `extra_body` channels across all scopes.
    if let Some(ptr) = has_non_empty_extra_body(val) {
        bail!(
            "POLICY_REJECTED: uninspected pass-through channel {ptr} is forbidden"
        );
    }

    // Unconditionally reject OpenAI Responses `configuration_update` and `compaction_trigger`
    // input items on ALL turns (including when `allow_output_forcing` is enabled) so mid-conversation
    // items cannot mutate reasoning effort / output format or turn a generation call into compaction.
    if let Some((ptr, item_ty)) = find_disallowed_control_input_item(val) {
        bail!("POLICY_REJECTED: {item_ty} item in {ptr} is forbidden");
    }

    // Strictly validate and percent-decode target path (defense-in-depth against path differentials).
    let decoded_target_path = match target {
        Some(raw_target) => Some(decode_target_path(raw_target)?),
        None => None,
    };
    let normalized_target_path = decoded_target_path
        .as_deref()
        .map(|p| p.to_ascii_lowercase().trim_end_matches('/').to_string());

    let mut model_tier_signals: Vec<(String, ReasoningEffort)> = Vec::new();
    let mut effort_signals: Vec<(String, ReasoningEffort)> = Vec::new();

    // 1. Model extraction (top-level `model` and/or `/request/model`, rejecting conflicts).
    let top_model = extract_optional_model_str(val.get("model"), "model")?;
    let nested_model = extract_optional_model_str(val.pointer("/request/model"), "/request/model")?;

    let (mut raw_model, mut canonical_model, body_tier) = match (top_model, nested_model) {
        (Some(m1), Some(m2)) => {
            let (c1, t1) = canonicalize_model_id(m1);
            let (c2, t2) = canonicalize_model_id(m2);
            if c1 != c2 || t1 != t2 {
                bail!(
                    "POLICY_REJECTED: conflicting request model or reasoning tier suffix between top-level model ({:?}, canonical {:?}, tier {:?}) and request.model ({:?}, canonical {:?}, tier {:?})",
                    m1,
                    c1,
                    t1,
                    m2,
                    c2,
                    t2
                );
            }
            if let Some(e1) = t1 {
                model_tier_signals.push(("model_tier_suffix".to_string(), e1));
            }
            (Some(m1.to_string()), (!c1.is_empty()).then_some(c1), t1)
        }
        (Some(m), None) | (None, Some(m)) => {
            let (c, tier) = canonicalize_model_id(m);
            if let Some(e) = tier {
                model_tier_signals.push(("model_tier_suffix".to_string(), e));
            }
            (Some(m.to_string()), (!c.is_empty()).then_some(c), tier)
        }
        (None, None) => (None, None, None),
    };

    // 2. Provider/endpoint-scoped effort extraction.
    let scope = resolve_request_provider_scope(
        host,
        normalized_target_path.as_deref(),
        canonical_model.as_deref(),
    );

    if is_generativelanguage_host(host)
        && normalized_target_path
            .as_deref()
            .is_some_and(|p| p.contains("/tunedmodels/") || p.ends_with("/tunedmodels"))
    {
        bail!(
            "POLICY_REJECTED: Google /tunedModels/ endpoints are forbidden: {:?}",
            decoded_target_path
        );
    }

    // On `GoogleGeneric` (non-OpenAI-compat `generativelanguage.googleapis.com`), the URL path
    // strictly binds the served model and RPC method — NEVER fall back to a JSON body `model`
    // when `target.is_some()`.
    if scope == RequestProviderScope::GoogleGeneric
        && let Some(decoded_path) = decoded_target_path.as_deref()
    {
        let url_model = extract_google_url_path_model(decoded_path)?;
        let (url_canon, url_tier) = canonicalize_model_id(&url_model);
        if url_canon.is_empty() {
            bail!(
                "POLICY_REJECTED: Google URL path model {:?} canonicalized to empty",
                url_model
            );
        }
        if let Some(body_canon) = canonical_model.as_deref() {
            if url_canon != body_canon || url_tier != body_tier {
                bail!(
                    "POLICY_REJECTED: conflicting request model between URL path ({:?}, canonical {:?}, tier {:?}) and JSON body ({:?}, canonical {:?}, tier {:?})",
                    url_model,
                    url_canon,
                    url_tier,
                    raw_model,
                    body_canon,
                    body_tier
                );
            }
        } else if raw_model.is_some() {
            bail!(
                "POLICY_REJECTED: conflicting request model between URL path ({:?}, canonical {:?}) and malformed JSON body model ({:?})",
                url_model,
                url_canon,
                raw_model
            );
        } else {
            if let Some(e) = url_tier {
                model_tier_signals.push(("url_model_tier_suffix".to_string(), e));
            }
            raw_model = Some(url_model);
            canonical_model = Some(url_canon);
        }
    }

    let is_gemini_model = canonical_model
        .as_deref()
        .is_some_and(|m| m.starts_with("gemini-"));
    let is_claude_model = canonical_model
        .as_deref()
        .is_some_and(|m| m.starts_with("claude-"));

    match scope {
        RequestProviderScope::Anthropic => {
            extract_anthropic_effort(val, canonical_model.as_deref(), &mut effort_signals)?;
        }
        RequestProviderScope::AnthropicOpenAiCompat => {
            extract_anthropic_openai_compat_effort(
                val,
                canonical_model.as_deref(),
                &mut effort_signals,
            )?;
        }
        RequestProviderScope::OpenAiResponses => {
            extract_openai_reasoning(val, &mut effort_signals)?;
        }
        RequestProviderScope::OpenAiChatCompletions
        | RequestProviderScope::OpenAiTextCompletions => {
            let has_re = extract_openai_reasoning_effort(val, &mut effort_signals)?;
            if has_re {
                extract_openai_reasoning(val, &mut effort_signals)?;
                // On `generativelanguage.googleapis.com` OpenAI-compat routes, also inspect
                // `GOOGLE_THINKING_CONFIG_POINTERS` strictly as downgrade checks once
                // `reasoning_effort` is present (decoy `generationConfig` NEVER proves effort alone).
                if scope == RequestProviderScope::OpenAiChatCompletions
                    && (is_generativelanguage_host(host) || (host.is_none() && is_gemini_model))
                {
                    extract_google_thinking_config(
                        val,
                        GOOGLE_THINKING_CONFIG_POINTERS,
                        &mut effort_signals,
                        false,
                    )?;
                }
            }
        }
        RequestProviderScope::OpenAiGeneric => {
            extract_openai_reasoning(val, &mut effort_signals)?;
            extract_openai_reasoning_effort(val, &mut effort_signals)?;
        }
        RequestProviderScope::GoogleCloudCode => {
            extract_google_thinking_config(
                val,
                GOOGLE_CLOUDCODE_THINKING_CONFIG_POINTERS,
                &mut effort_signals,
                is_gemini_model,
            )?;
            // On `GoogleCloudCode` with `claude-*`, unconditionally reject per-message effort
            // overrides and run Anthropic effort checks as downgrade-only checks (on both
            // top-level and `/request`) so conflicting `thinking: {type: "disabled"}` or
            // `output_config: {effort: "low"}` is caught while never allowing decoy Anthropic
            // fields to prove effort without `thinkingConfig`.
            if is_claude_model {
                check_anthropic_per_message_effort_overrides(val)?;
                if !effort_signals.is_empty() {
                    extract_anthropic_effort(val, canonical_model.as_deref(), &mut effort_signals)?;
                    if let Some(req_obj) = val.get("request")
                        && req_obj.is_object()
                    {
                        extract_anthropic_effort(
                            req_obj,
                            canonical_model.as_deref(),
                            &mut effort_signals,
                        )?;
                    }
                }
            }
        }
        RequestProviderScope::GoogleGeneric => {
            if is_generativelanguage_host(host) || decoded_target_path.is_some() {
                if val.get("request").is_some_and(|v| !v.is_null()) {
                    bail!(
                        "POLICY_REJECTED: nested /request envelope is forbidden on native generativelanguage.googleapis.com endpoints"
                    );
                }
                extract_google_thinking_config(
                    val,
                    GOOGLE_NATIVE_THINKING_CONFIG_POINTERS,
                    &mut effort_signals,
                    false,
                )?;
            } else {
                extract_google_thinking_config(
                    val,
                    GOOGLE_THINKING_CONFIG_POINTERS,
                    &mut effort_signals,
                    false,
                )?;
            }
        }
        RequestProviderScope::Unknown => {
            extract_openai_reasoning(val, &mut effort_signals)?;
            extract_openai_reasoning_effort(val, &mut effort_signals)?;
            extract_anthropic_effort(val, canonical_model.as_deref(), &mut effort_signals)?;
            extract_google_thinking_config(
                val,
                GOOGLE_THINKING_CONFIG_POINTERS,
                &mut effort_signals,
                false,
            )?;
        }
    }

    // Only GoogleCloudCode (`daily-cloudcode-pa.googleapis.com` / `cloudcode-pa.googleapis.com`)
    // for `gemini-*` models and Unknown scopes accept model tier suffixes as standalone effort
    // proofs. On OpenAI, Anthropic, `GoogleCloudCode` for `claude-*`, and
    // `generativelanguage.googleapis.com` (`GoogleGeneric`), tier suffixes can never fabricate
    // effort on their own, but if a provider-native signal is present, we still include any
    // suffix so downgrades are caught.
    let tier_suffix_can_prove_effort = match scope {
        RequestProviderScope::GoogleCloudCode => is_gemini_model,
        RequestProviderScope::Unknown => true,
        _ => false,
    };
    if tier_suffix_can_prove_effort || !effort_signals.is_empty() {
        effort_signals.extend(model_tier_signals);
    }

    if matches!(
        scope,
        RequestProviderScope::AnthropicOpenAiCompat
            | RequestProviderScope::OpenAiResponses
            | RequestProviderScope::OpenAiChatCompletions
            | RequestProviderScope::OpenAiTextCompletions
            | RequestProviderScope::OpenAiGeneric
            | RequestProviderScope::Unknown
    ) {
        check_openai_camel_reasoning_effort_downgrade(val, &mut effort_signals)?;
    }

    // Anti-conflict rule: the minimum across all present signals wins.
    let effective_effort = effort_signals.iter().map(|(_, e)| *e).min();
    let expected_choice_count = extract_expected_choice_count(
        val,
        host,
        decoded_target_path.as_deref(),
        normalized_target_path.as_deref(),
        scope,
    )?;
    let expected_response_family = resolve_expected_response_family(
        host,
        decoded_target_path.as_deref(),
        normalized_target_path.as_deref(),
        scope,
        val,
    );

    Ok(ExtractedRequestPolicyInfo {
        raw_model,
        canonical_model,
        effective_effort,
        effort_signals,
        expected_choice_count,
        expected_response_family,
    })
}

fn is_benign_text_format(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::Object(map) => {
            map.len() == 1
                && map
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.trim() == "text")
        }
        _ => false,
    }
}

fn is_input_absent_null_or_empty_array(req_val: &Value) -> bool {
    ["/input", "/request/input"]
        .iter()
        .all(|&ptr| match req_val.pointer(ptr) {
            None | Some(Value::Null) => true,
            Some(Value::Array(arr)) => arr.is_empty(),
            Some(_) => false,
        })
}

fn has_any_non_null_previous_response_id(req_val: &Value) -> bool {
    ["/previous_response_id", "/request/previous_response_id"]
        .iter()
        .any(|&ptr| req_val.pointer(ptr).is_some_and(|v| !v.is_null()))
}

fn has_previous_response_id(req_val: &Value) -> bool {
    ["/previous_response_id", "/request/previous_response_id"]
        .iter()
        .any(|&ptr| {
            req_val
                .pointer(ptr)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        })
}

const SERVER_CONTINUATION_POINTERS: &[&str] = &[
    "/thread_id",
    "/request/thread_id",
    "/threadId",
    "/request/threadId",
    "/previous_message_id",
    "/request/previous_message_id",
    "/previousMessageId",
    "/request/previousMessageId",
    "/thread",
    "/request/thread",
    "/continuationToken",
    "/request/continuationToken",
    "/continuation_token",
    "/request/continuation_token",
    "/container_id",
    "/request/container_id",
    "/containerId",
    "/request/containerId",
];

struct ContainerPointers {
    container: &'static str,
    id: &'static str,
    container_id: &'static str,
    container_id_camel: &'static str,
}

struct ToolContainerPointers {
    nested: ContainerPointers,
    direct_container_id: &'static str,
    direct_container_id_camel: &'static str,
    env_type: &'static str,
    env_container_id: &'static str,
    env_container_id_camel: &'static str,
}

fn check_container_value(v: &Value, ptrs: &ContainerPointers) -> Option<&'static str> {
    match v {
        Value::Null => None,
        Value::String(s) => (!s.trim().is_empty()).then_some(ptrs.container),
        Value::Object(map) => {
            for (key, matched_ptr) in [
                ("id", ptrs.id),
                ("container_id", ptrs.container_id),
                ("containerId", ptrs.container_id_camel),
            ] {
                if let Some(id_val) = map.get(key) {
                    match id_val {
                        Value::Null => {}
                        Value::String(s) => {
                            if !s.trim().is_empty() {
                                return Some(matched_ptr);
                            }
                        }
                        _ => return Some(matched_ptr),
                    }
                }
            }
            None
        }
        _ => Some(ptrs.container),
    }
}

/// Detects Turn-1 Anthropic execution-container ID reuse via `/container` or `/request/container`.
///
/// Rejects non-empty string container IDs, container objects carrying a non-null/non-empty
/// `"id"` (or `"container_id"` / `"containerId"`), and malformed non-null/non-string/non-object
/// container values, while permitting a fresh container object without an `"id"` (or `null`/omitted).
/// Reports the exact matched key pointer (`[R10-Pol-L1]`).
fn find_anthropic_container_reuse(req_val: &Value) -> Option<&'static str> {
    const ANTHROPIC_CONTAINERS: &[ContainerPointers] = &[
        ContainerPointers {
            container: "/container",
            id: "/container/id",
            container_id: "/container/container_id",
            container_id_camel: "/container/containerId",
        },
        ContainerPointers {
            container: "/request/container",
            id: "/request/container/id",
            container_id: "/request/container/container_id",
            container_id_camel: "/request/container/containerId",
        },
    ];
    for ptrs in ANTHROPIC_CONTAINERS {
        if let Some(v) = req_val.pointer(ptrs.container)
            && let Some(found) = check_container_value(v, ptrs)
        {
            return Some(found);
        }
    }
    None
}

fn check_container_value_indexed(
    v: &Value,
    container_ptr: &str,
    static_ptrs: &ContainerPointers,
) -> Option<(String, &'static str)> {
    match v {
        Value::Null => None,
        Value::String(s) => (!s.trim().is_empty())
            .then(|| (container_ptr.to_string(), static_ptrs.container)),
        Value::Object(map) => {
            for (key, static_ptr) in [
                ("id", static_ptrs.id),
                ("container_id", static_ptrs.container_id),
                ("containerId", static_ptrs.container_id_camel),
            ] {
                if let Some(id_val) = map.get(key) {
                    match id_val {
                        Value::Null => {}
                        Value::String(s) => {
                            if !s.trim().is_empty() {
                                return Some((format!("{container_ptr}/{key}"), static_ptr));
                            }
                        }
                        _ => return Some((format!("{container_ptr}/{key}"), static_ptr)),
                    }
                }
            }
            None
        }
        _ => Some((container_ptr.to_string(), static_ptrs.container)),
    }
}

fn tool_array_container_reuse(
    tools: &[Value],
    array_prefix: &str,
    ptrs: &ToolContainerPointers,
) -> Option<(String, &'static str)> {
    for (idx, tool) in tools.iter().enumerate() {
        let Some(map) = tool.as_object() else {
            continue;
        };
        if let Some(v) = map.get("container")
            && let Some(found) = check_container_value_indexed(
                v,
                &format!("{array_prefix}/{idx}/container"),
                &ptrs.nested,
            )
        {
            return Some(found);
        }
        for (key, matched_ptr) in [
            ("container_id", ptrs.direct_container_id),
            ("containerId", ptrs.direct_container_id_camel),
        ] {
            if let Some(v) = map.get(key) {
                match v {
                    Value::Null => {}
                    Value::String(s) if s.trim().is_empty() => {}
                    _ => return Some((format!("{array_prefix}/{idx}/{key}"), matched_ptr)),
                }
            }
        }
        if let Some(Value::Object(env_map)) = map.get("environment") {
            if env_map
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| t.trim().eq_ignore_ascii_case("container_reference"))
            {
                return Some((
                    format!("{array_prefix}/{idx}/environment/type"),
                    ptrs.env_type,
                ));
            }
            for (key, matched_ptr) in [
                ("container_id", ptrs.env_container_id),
                ("containerId", ptrs.env_container_id_camel),
            ] {
                if let Some(v) = env_map.get(key) {
                    match v {
                        Value::Null => {}
                        Value::String(s) if s.trim().is_empty() => {}
                        _ => {
                            return Some((
                                format!("{array_prefix}/{idx}/environment/{key}"),
                                matched_ptr,
                            ));
                        }
                    }
                }
            }
        }
    }
    None
}

/// Detects Turn-1 existing execution-container ID reuse declared inside OpenAI Code Interpreter
/// (`type == "code_interpreter"`) or other tool declarations under `/tools[*]`, `/request/tools[*]`,
/// inline Codex `additional_tools` items, and direct `/input[*]` container fields, while
/// permitting fresh `{"type": "auto", ...}` container creation without an existing container ID.
///
/// Returns `(exact_indexed_pointer, static_fallback_pointer)` (`[R11-Pol-L1]`).
fn find_tool_container_reuse_with_static(req_val: &Value) -> Option<(String, &'static str)> {
    const TOOL_POINTERS: &[(&str, ToolContainerPointers)] = &[
        (
            "/tools",
            ToolContainerPointers {
                nested: ContainerPointers {
                    container: "/tools/container",
                    id: "/tools/container/id",
                    container_id: "/tools/container/container_id",
                    container_id_camel: "/tools/container/containerId",
                },
                direct_container_id: "/tools/container_id",
                direct_container_id_camel: "/tools/containerId",
                env_type: "/tools/environment/type",
                env_container_id: "/tools/environment/container_id",
                env_container_id_camel: "/tools/environment/containerId",
            },
        ),
        (
            "/request/tools",
            ToolContainerPointers {
                nested: ContainerPointers {
                    container: "/request/tools/container",
                    id: "/request/tools/container/id",
                    container_id: "/request/tools/container/container_id",
                    container_id_camel: "/request/tools/container/containerId",
                },
                direct_container_id: "/request/tools/container_id",
                direct_container_id_camel: "/request/tools/containerId",
                env_type: "/request/tools/environment/type",
                env_container_id: "/request/tools/environment/container_id",
                env_container_id_camel: "/request/tools/environment/containerId",
            },
        ),
    ];
    for (tools_ptr, ptrs) in TOOL_POINTERS {
        if let Some(Value::Array(tools)) = req_val.pointer(tools_ptr)
            && let Some(found) = tool_array_container_reuse(tools, tools_ptr, ptrs)
        {
            return Some(found);
        }
    }
    const INPUT_TOOL_POINTERS: &[(&str, ToolContainerPointers, ToolContainerPointers)] = &[
        (
            "/input",
            ToolContainerPointers {
                nested: ContainerPointers {
                    container: "/input/container",
                    id: "/input/container/id",
                    container_id: "/input/container/container_id",
                    container_id_camel: "/input/container/containerId",
                },
                direct_container_id: "/input/container_id",
                direct_container_id_camel: "/input/containerId",
                env_type: "/input/environment/type",
                env_container_id: "/input/environment/container_id",
                env_container_id_camel: "/input/environment/containerId",
            },
            ToolContainerPointers {
                nested: ContainerPointers {
                    container: "/input/tools/container",
                    id: "/input/tools/container/id",
                    container_id: "/input/tools/container/container_id",
                    container_id_camel: "/input/tools/container/containerId",
                },
                direct_container_id: "/input/tools/container_id",
                direct_container_id_camel: "/input/tools/containerId",
                env_type: "/input/tools/environment/type",
                env_container_id: "/input/tools/environment/container_id",
                env_container_id_camel: "/input/tools/environment/containerId",
            },
        ),
        (
            "/request/input",
            ToolContainerPointers {
                nested: ContainerPointers {
                    container: "/request/input/container",
                    id: "/request/input/container/id",
                    container_id: "/request/input/container/container_id",
                    container_id_camel: "/request/input/container/containerId",
                },
                direct_container_id: "/request/input/container_id",
                direct_container_id_camel: "/request/input/containerId",
                env_type: "/request/input/environment/type",
                env_container_id: "/request/input/environment/container_id",
                env_container_id_camel: "/request/input/environment/containerId",
            },
            ToolContainerPointers {
                nested: ContainerPointers {
                    container: "/request/input/tools/container",
                    id: "/request/input/tools/container/id",
                    container_id: "/request/input/tools/container/container_id",
                    container_id_camel: "/request/input/tools/container/containerId",
                },
                direct_container_id: "/request/input/tools/container_id",
                direct_container_id_camel: "/request/input/tools/containerId",
                env_type: "/request/input/tools/environment/type",
                env_container_id: "/request/input/tools/environment/container_id",
                env_container_id_camel: "/request/input/tools/environment/containerId",
            },
        ),
    ];
    for (input_ptr, item_ptrs, tool_ptrs) in INPUT_TOOL_POINTERS {
        if let Some(Value::Array(items)) = req_val.pointer(input_ptr) {
            for (item_idx, item) in items.iter().enumerate() {
                if let Some(item_map) = item.as_object() {
                    if let Some(v) = item_map.get("container")
                        && let Some(found) = check_container_value_indexed(
                            v,
                            &format!("{input_ptr}/{item_idx}/container"),
                            &item_ptrs.nested,
                        )
                    {
                        return Some(found);
                    }
                    for (key, matched_ptr) in [
                        ("container_id", item_ptrs.direct_container_id),
                        ("containerId", item_ptrs.direct_container_id_camel),
                    ] {
                        if let Some(v) = item_map.get(key) {
                            match v {
                                Value::Null => {}
                                Value::String(s) if s.trim().is_empty() => {}
                                _ => {
                                    return Some((
                                        format!("{input_ptr}/{item_idx}/{key}"),
                                        matched_ptr,
                                    ));
                                }
                            }
                        }
                    }
                }
                if item_type_lowercase(item).as_deref() == Some("additional_tools")
                    && let Some(Value::Array(tools)) = item.get("tools")
                    && let Some(found) = tool_array_container_reuse(
                        tools,
                        &format!("{input_ptr}/{item_idx}/tools"),
                        tool_ptrs,
                    )
                {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn find_non_null_server_continuation_with_static(
    req_val: &Value,
) -> Option<(String, &'static str)> {
    for &ptr in SERVER_CONTINUATION_POINTERS {
        if req_val.pointer(ptr).is_some_and(|v| !v.is_null()) {
            return Some((ptr.to_string(), ptr));
        }
    }
    find_anthropic_container_reuse(req_val)
        .map(|ptr| (ptr.to_string(), ptr))
        .or_else(|| find_tool_container_reuse_with_static(req_val))
}

fn find_non_null_server_continuation(req_val: &Value) -> Option<String> {
    find_non_null_server_continuation_with_static(req_val).map(|(exact, _)| exact)
}

fn find_first_turn_server_continuation_with_static(
    req_val: &Value,
    allow_attested_warmup_prev_id: bool,
) -> Option<(String, &'static str)> {
    if let Some(found) = find_non_null_server_continuation_with_static(req_val) {
        return Some(found);
    }
    if req_val
        .pointer("/request/previous_response_id")
        .is_some_and(|v| !v.is_null())
    {
        return Some((
            "/request/previous_response_id".to_string(),
            "/request/previous_response_id",
        ));
    }
    if req_val
        .pointer("/previous_response_id")
        .is_some_and(|v| !v.is_null())
        && (!allow_attested_warmup_prev_id || !has_previous_response_id(req_val))
    {
        return Some((
            "/previous_response_id".to_string(),
            "/previous_response_id",
        ));
    }
    None
}

/// Returns the exact RFC 6901 JSON pointer (including array indices such as
/// `/tools/0/container/id` or `/input/1/tools/0/container/id`, `[R11-Pol-L1]`) of any Turn-1
/// server-side continuation, thread, or container-reuse reference present in `req_val`.
///
/// Enforced unconditionally on Turn 1 independently of `allow_output_forcing`. Permits ONLY a
/// valid non-empty string at top-level `/previous_response_id` when `allow_attested_warmup_prev_id`
/// is `true` (for the real Turn-1 request immediately following an attested Codex WebSocket
/// Turn-1 warm-up).
pub fn find_first_turn_server_continuation_pointer(
    req_val: &Value,
    allow_attested_warmup_prev_id: bool,
) -> Option<String> {
    find_first_turn_server_continuation_with_static(req_val, allow_attested_warmup_prev_id)
        .map(|(exact, _)| exact)
}

/// Static-pointer compatibility wrapper around [`find_first_turn_server_continuation_pointer`].
pub fn find_first_turn_server_continuation(
    req_val: &Value,
    allow_attested_warmup_prev_id: bool,
) -> Option<&'static str> {
    find_first_turn_server_continuation_with_static(req_val, allow_attested_warmup_prev_id)
        .map(|(_, static_ptr)| static_ptr)
}

fn is_openai_legacy_completions_endpoint(host: Option<&str>, target: Option<&str>) -> bool {
    let Some(raw_target) = target.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let Ok(normalized) = normalize_target_path(raw_target) else {
        return false;
    };
    if !matches!(normalized.as_str(), "/v1/completions" | "/completions") {
        return false;
    }
    if let Some(raw_host) = host.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_host(raw_host) == "api.openai.com";
    }
    true
}

fn is_anthropic_legacy_complete_endpoint(host: Option<&str>, target: Option<&str>) -> bool {
    let Some(raw_target) = target.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let Ok(normalized) = normalize_target_path(raw_target) else {
        return false;
    };
    if normalized != "/v1/complete" {
        return false;
    }
    if let Some(raw_host) = host.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_host(raw_host) == "api.anthropic.com";
    }
    true
}

fn is_literal_legacy_prompt_value(v: &Value) -> bool {
    match v {
        Value::Null | Value::String(_) => true,
        Value::Array(arr) if !arr.is_empty() => {
            arr.iter().all(Value::is_string)
                || arr.iter().all(|el| el.is_i64() || el.is_u64())
                || arr.iter().all(|el| {
                    el.as_array().is_some_and(|inner| {
                        !inner.is_empty() && inner.iter().all(|x| x.is_i64() || x.is_u64())
                    })
                })
        }
        _ => false,
    }
}

/// Endpoint-aware opaque server-state channel check (`[R10-Pol-M7]`): permits literal string or
/// string/token-ID array `/prompt` ONLY on explicit canonical legacy completions routes
/// (`/v1/completions`, `/completions`, and string-only `/v1/complete`), while ALWAYS rejecting
/// stored-prompt objects (`{"id": ...}`), `/prompt` on all non-legacy routes, and
/// `/request/prompt` everywhere.
fn find_opaque_server_state_channel_for_endpoint(
    host: Option<&str>,
    target: Option<&str>,
    req_val: &Value,
) -> Option<&'static str> {
    let is_openai_legacy = is_openai_legacy_completions_endpoint(host, target);
    let is_anthropic_legacy = is_anthropic_legacy_complete_endpoint(host, target);
    for ptr in [
        "/conversation",
        "/request/conversation",
        "/prompt",
        "/request/prompt",
        "/cachedContent",
        "/cached_content",
        "/request/cachedContent",
        "/request/cached_content",
    ] {
        if let Some(v) = req_val.pointer(ptr) {
            if ptr == "/prompt" {
                if is_openai_legacy {
                    if is_literal_legacy_prompt_value(v) {
                        continue;
                    }
                    return Some(ptr);
                }
                if is_anthropic_legacy {
                    if matches!(v, Value::Null | Value::String(_)) {
                        continue;
                    }
                    return Some(ptr);
                }
            }
            let is_empty = match v {
                Value::Null => true,
                Value::String(s) => s.is_empty(),
                _ => false,
            };
            if !is_empty {
                return Some(ptr);
            }
        }
    }
    None
}

fn find_input_item_reference_or_opaque_state(req_val: &Value) -> Option<&'static str> {
    struct InputItemPointers {
        input: &'static str,
        item_ref: &'static str,
        bare_ref: &'static str,
        compaction: &'static str,
        compaction_summary: &'static str,
        compaction_trigger: &'static str,
        encrypted_content: &'static str,
    }
    const INPUT_POINTERS: &[InputItemPointers] = &[
        InputItemPointers {
            input: "/input",
            item_ref: "/input[].item_reference",
            bare_ref: "/input[].bare_item_reference",
            compaction: "/input[].compaction",
            compaction_summary: "/input[].compaction_summary",
            compaction_trigger: "/input[].compaction_trigger",
            encrypted_content: "/input[].encrypted_content",
        },
        InputItemPointers {
            input: "/request/input",
            item_ref: "/request/input[].item_reference",
            bare_ref: "/request/input[].bare_item_reference",
            compaction: "/request/input[].compaction",
            compaction_summary: "/request/input[].compaction_summary",
            compaction_trigger: "/request/input[].compaction_trigger",
            encrypted_content: "/request/input[].encrypted_content",
        },
    ];

    for ptrs in INPUT_POINTERS {
        if let Some(Value::Array(items)) = req_val.pointer(ptrs.input) {
            for item in items {
                let ty_lower = item_type_lowercase(item);
                match ty_lower.as_deref() {
                    Some("item_reference") => return Some(ptrs.item_ref),
                    // [R10-Pol-H2] Unconditionally reject OpenAI typed compaction items on Turn 1
                    // even when `allow_output_forcing == true`.
                    Some("compaction") => return Some(ptrs.compaction),
                    Some("compaction_summary") => return Some(ptrs.compaction_summary),
                    Some("compaction_trigger") => return Some(ptrs.compaction_trigger),
                    _ => {}
                }
                if let Some(obj) = item.as_object() {
                    if obj.get("encrypted_content").is_some_and(|v| !v.is_null()) {
                        return Some(ptrs.encrypted_content);
                    }
                    let has_non_empty_role = obj
                        .get("role")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                    let has_non_empty_type = obj
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty());
                    if !has_non_empty_role && !has_non_empty_type {
                        return Some(ptrs.bare_ref);
                    }
                }
            }
        }
    }
    None
}

/// Endpoint-aware Turn-1 opaque server-state / continuation / compaction-item check
/// (`[R9-Pol-M8 / R10-Pol-H2 / R10-Pol-M7]`).
///
/// Enforced unconditionally on Turn 1 independently of `allow_output_forcing`. Permits literal
/// string or string/token-ID array `/prompt` ONLY on explicit canonical legacy completions routes
/// while rejecting stored-prompt objects `{"id": ...}`, typed `compaction` / `compaction_summary`
/// items, Turn-1 `encrypted_content`, `item_reference` / bare untyped items, `conversation`,
/// `cachedContent`, `response.append`, and server continuations.
pub fn find_first_turn_opaque_server_state_for_endpoint(
    host: Option<&str>,
    target: Option<&str>,
    req_val: &Value,
    allow_attested_warmup_prev_id: bool,
) -> Option<String> {
    for ptr in ["/messages", "/request/messages"] {
        if req_val
            .pointer(ptr)
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(has_anthropic_server_result))
        {
            return Some(format!("{ptr}/server_tool_result"));
        }
    }
    for ptr in ["/contents", "/request/contents"] {
        if req_val
            .pointer(ptr)
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(has_gemini_result))
        {
            return Some(format!("{ptr}/functionResponse"));
        }
    }
    if let Some(ptr) =
        find_first_turn_server_continuation_pointer(req_val, allow_attested_warmup_prev_id)
    {
        return Some(ptr);
    }
    if let Some(ptr) = has_response_append_type(req_val) {
        return Some(ptr.to_string());
    }
    if let Some(ptr) = find_opaque_server_state_channel_for_endpoint(host, target, req_val) {
        return Some(ptr.to_string());
    }
    find_input_item_reference_or_opaque_state(req_val).map(str::to_string)
}

/// Returns the JSON pointer of any Turn-1 opaque server-state or continuation reference
/// (`find_first_turn_server_continuation_pointer`, `response.append`, `conversation`, `prompt`,
/// `cachedContent`, `/input` `compaction` / `compaction_summary` / `encrypted_content`, or
/// `item_reference` / bare untyped item reference) present in `req_val` (`[R9-Pol-M8 / R10-Pol-H2]`).
///
/// Enforced unconditionally on Turn 1 independently of `allow_output_forcing`, keeping parity
/// between direct public callers of [`ModelPolicy::validate_request_json_with_options`] and the
/// offline receipt verifier.
pub fn find_first_turn_opaque_server_state(
    req_val: &Value,
    allow_attested_warmup_prev_id: bool,
) -> Option<String> {
    find_first_turn_opaque_server_state_for_endpoint(
        None,
        None,
        req_val,
        allow_attested_warmup_prev_id,
    )
}

fn find_disallowed_truncation(req_val: &Value) -> Option<&'static str> {
    for ptr in ["/truncation", "/request/truncation"] {
        if let Some(v) = req_val.pointer(ptr) {
            let allowed = match v {
                Value::Null => true,
                Value::String(s) => s.trim().eq_ignore_ascii_case("disabled"),
                _ => false,
            };
            if !allowed {
                return Some(ptr);
            }
        }
    }
    None
}

fn has_anthropic_compaction_request(req_val: &Value) -> bool {
    for ptr in [
        "/context_management",
        "/request/context_management",
        "/contextManagement",
        "/request/contextManagement",
        "/compaction",
        "/request/compaction",
        "/compact",
        "/request/compact",
    ] {
        if let Some(v) = req_val.pointer(ptr) {
            let is_disabled_or_empty = match v {
                Value::Null | Value::Bool(false) => true,
                Value::Object(map) => map.is_empty(),
                Value::Array(arr) => arr.is_empty(),
                _ => false,
            };
            if !is_disabled_or_empty {
                return true;
            }
        }
    }
    false
}

fn is_codex_ws_warmup_shape(host: Option<&str>, target: Option<&str>, req_val: &Value) -> bool {
    if !req_val.is_object() {
        return false;
    }
    for ptr in ["/type", "/request/type"] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null => {}
                Value::String(s) if s.trim().eq_ignore_ascii_case("response.create") => {}
                _ => return false,
            }
        }
    }
    if has_non_empty_extra_body(req_val).is_some()
        || has_background_mode(req_val).is_some()
        || find_non_null_server_continuation(req_val).is_some()
    {
        return false;
    }
    let generate_is_false = matches!(req_val.get("generate"), Some(Value::Bool(false)))
        && !matches!(req_val.pointer("/request/generate"), Some(Value::Bool(false)));
    if !generate_is_false
        || !is_input_absent_null_or_empty_array(req_val)
        || has_any_non_null_previous_response_id(req_val)
    {
        return false;
    }
    let normalized_target = match target {
        Some(raw_target) => match normalize_target_path(raw_target) {
            Ok(p) => Some(p),
            Err(_) => return false,
        },
        None => None,
    };
    let canonical_model = req_val
        .get("model")
        .and_then(Value::as_str)
        .map(|m| canonicalize_model_id(m).0)
        .filter(|m| !m.is_empty());
    let scope = resolve_request_provider_scope(
        host,
        normalized_target.as_deref(),
        canonical_model.as_deref(),
    );
    matches!(
        scope,
        RequestProviderScope::OpenAiResponses
            | RequestProviderScope::OpenAiGeneric
            | RequestProviderScope::Unknown
    )
}

/// Returns `true` iff `req_val` has the exact Codex WebSocket Turn-1 warm-up shape:
/// top-level `"generate": false`, `input` absent/`null`/empty array `[]`, and
/// `previous_response_id` absent/`null`.
pub fn is_codex_ws_warmup_request(req_val: &Value) -> bool {
    is_codex_ws_warmup_shape(None, None, req_val)
}

/// Strictly parses `req_body` (rejecting duplicate JSON keys) and returns `true` iff it matches
/// [`is_codex_ws_warmup_request`], returning `false` on any parse error.
pub fn is_codex_ws_warmup_request_bytes(req_body: &[u8]) -> bool {
    parse_json_value_no_duplicate_keys(req_body)
        .map(|val| is_codex_ws_warmup_request(&val))
        .unwrap_or(false)
}

fn item_assistant_or_model_role(item: &Value) -> Option<&str> {
    let role = item.get("role").and_then(Value::as_str)?;
    let trimmed = role.trim();
    if trimmed.eq_ignore_ascii_case("assistant") || trimmed.eq_ignore_ascii_case("model") {
        Some(trimmed)
    } else {
        None
    }
}

fn item_type_lowercase(item: &Value) -> Option<String> {
    item.get("type")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
}

fn is_disallowed_trailing_input_type(ty: &str) -> bool {
    ty == "item_reference"
        || ty == "configuration_update"
        || ty == "compaction_trigger"
        || ty == "reasoning"
        || ty == "compaction"
        || ty == "compaction_summary"
        || ty == "tool_use"
        || ty == "function_call"
        || ty.ends_with("_call")
        || ty.ends_with("_tool_use")
}

/// Validates serialized conversational turns in an Anthropic `/v1/complete` `/prompt` string
/// (`[R11-Pol-M7]`):
/// - On Turn 1 (`is_first_turn == true`), permits at most a single trailing empty `\n\nAssistant:`
///   generation marker (followed only by optional ASCII whitespace) and rejects any non-empty
///   assistant prefill text or any earlier `\n\nAssistant:` turn.
/// - On Turn 2+, rejects trailing non-empty assistant prefill after the final `\n\nAssistant:`
///   marker while allowing completed prior assistant turns followed by `\n\nHuman:`.
fn check_anthropic_legacy_prompt_prefill(req_val: &Value, is_first_turn: bool) -> Result<()> {
    let Some(prompt_val) = req_val.get("prompt") else {
        return Ok(());
    };
    if prompt_val.is_null() {
        return Ok(());
    }
    let Some(raw_prompt) = prompt_val.as_str() else {
        bail!(
            "POLICY_REJECTED: invalid non-string /prompt on Anthropic /v1/complete ({prompt_val})"
        );
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LegacyRole {
        Human,
        Assistant,
    }

    fn match_role_prefix(line: &str, keyword: &str) -> Option<usize> {
        let trimmed_start = line.trim_start_matches(|c: char| c == ' ' || c == '\t');
        let leading_ws = line.len() - trimmed_start.len();
        if trimmed_start.len() <= keyword.len() {
            return None;
        }
        let prefix = trimmed_start.get(..keyword.len())?;
        if !prefix.eq_ignore_ascii_case(keyword) {
            return None;
        }
        let after_kw = &trimmed_start[keyword.len()..];
        let after_ws = after_kw.trim_start_matches(|c: char| c == ' ' || c == '\t');
        let mid_ws = after_kw.len() - after_ws.len();
        if after_ws.starts_with(':') {
            Some(leading_ws + keyword.len() + mid_ws)
        } else {
            None
        }
    }

    let normalized = raw_prompt.replace("\r\n", "\n").replace('\r', "\n");
    let mut markers: Vec<(LegacyRole, usize)> = Vec::new();
    let mut offset = 0usize;
    let mut prev_line_blank = true;

    for (line_idx, segment) in normalized.split('\n').enumerate() {
        let at_turn_boundary = line_idx == 0 || prev_line_blank;
        if at_turn_boundary {
            if let Some(colon_rel) = match_role_prefix(segment, "assistant") {
                markers.push((LegacyRole::Assistant, offset + colon_rel));
            } else if let Some(colon_rel) = match_role_prefix(segment, "human") {
                markers.push((LegacyRole::Human, offset + colon_rel));
            }
        }
        prev_line_blank = segment.bytes().all(|b| b == b' ' || b == b'\t');
        offset += segment.len() + 1;
    }

    let assistant_markers: Vec<usize> = markers
        .iter()
        .filter_map(|&(role, colon_pos)| (role == LegacyRole::Assistant).then_some(colon_pos))
        .collect();

    if is_first_turn {
        if assistant_markers.len() > 1 {
            bail!(
                "POLICY_REJECTED: Turn-1 Anthropic /v1/complete prompt contains earlier Assistant turn prefill"
            );
        }
        if let Some(&colon_pos) = assistant_markers.first() {
            let after_colon = &normalized[colon_pos + 1..];
            if !after_colon.bytes().all(|b| b.is_ascii_whitespace()) {
                bail!(
                    "POLICY_REJECTED: Turn-1 Anthropic /v1/complete prompt contains non-empty Assistant prefill"
                );
            }
        }
    } else if let Some(&(LegacyRole::Assistant, colon_pos)) = markers.last() {
        let after_colon = &normalized[colon_pos + 1..];
        if !after_colon.bytes().all(|b| b.is_ascii_whitespace()) {
            bail!(
                "POLICY_REJECTED: trailing Anthropic /v1/complete Assistant prefill is forbidden"
            );
        }
    }

    Ok(())
}

/// Recognize only a complete Claude Code billing annotation with a numeric version
/// and bounded hexadecimal checksum. Unknown fields and surrounding prose stay committed.
pub(crate) fn billing_checksum(text: &str) -> Option<&str> {
    if text.contains(['\r', '\n']) {
        return None;
    }
    let fields = text
        .strip_prefix("x-anthropic-billing-header: ")?
        .trim_end_matches(';');
    let mut version = None;
    let mut entry = None;
    let mut checksum = None;
    for field in fields.split(';') {
        let (key, value) = field.trim().split_once('=')?;
        match key {
            "cc_version" if version.is_none() && value.len() <= 32 => {
                let parts: Vec<_> = value.split('.').collect();
                if !(2..=4).contains(&parts.len())
                    || !parts.iter().enumerate().all(|(i, p)| {
                        !p.is_empty()
                            && p.len() <= 8
                            && p.bytes()
                                .all(|b| b.is_ascii_digit() || (i == 3 && b.is_ascii_hexdigit()))
                    })
                {
                    return None;
                }
                version = Some(value);
            }
            "cc_entrypoint" if value == "cli" && entry.is_none() => entry = Some(value),
            "cch"
                if checksum.is_none()
                    && (4..=16).contains(&value.len())
                    && value.bytes().all(|b| b.is_ascii_hexdigit()) =>
            {
                checksum = Some(value)
            }
            _ => return None,
        }
    }
    version.and(checksum)
}

pub(crate) fn anthropic_server_result(t: &str) -> bool {
    matches!(
        t,
        "web_search_tool_result"
            | "web_fetch_tool_result"
            | "code_execution_tool_result"
            | "tool_search_tool_result"
    )
}

pub(crate) fn has_anthropic_server_result(item: &Value) -> bool {
    item.get("content")
        .and_then(Value::as_array)
        .is_some_and(|a| {
            a.iter().any(|b| {
                b.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(anthropic_server_result)
            })
        })
}

pub(crate) fn has_gemini_result(item: &Value) -> bool {
    item.get("parts")
        .and_then(Value::as_array)
        .is_some_and(|parts| {
            parts.iter().any(|p| {
                p.get("functionResponse").is_some() || p.get("function_response").is_some()
            })
        })
}

fn nonempty_string(value: &Value) -> bool {
    value.as_str().is_some_and(|s| !s.trim().is_empty())
}

fn valid_function_response_part(part: &Value) -> bool {
    let Some(obj) = part.as_object().filter(|o| o.len() == 1) else {
        return false;
    };
    let (data, payload) = if let Some(inline) = obj.get("inlineData") {
        (inline, "data")
    } else if let Some(file) = obj.get("fileData") {
        (file, "fileUri")
    } else {
        return false;
    };
    data.as_object().is_some_and(|m| {
        m.keys()
            .all(|k| k == payload || k == "mimeType" || k == "displayName")
            && m.get(payload).and_then(Value::as_str).is_some_and(|value| {
                if payload == "fileUri" {
                    return value.split_once(':').is_some_and(|(scheme, path)| {
                        scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                            && scheme
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
                            && !path.is_empty()
                            && !path.chars().any(|c| c.is_control() || c.is_whitespace())
                    });
                }
                let data = value.trim_end_matches('=');
                let padding = value.len() - data.len();
                !data.is_empty()
                    && data.len() % 4 != 1
                    && padding <= 2
                    && (padding == 0 || value.len().is_multiple_of(4))
                    && data
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"+/-_".contains(&b))
            })
            && m.get("mimeType")
                .and_then(Value::as_str)
                .and_then(|s| s.split_once('/'))
                .is_some_and(|(top, sub)| {
                    [top, sub].iter().all(|s| {
                        !s.is_empty()
                            && s.bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"!#$&^_.+-".contains(&b))
                    })
                })
            && m.get("displayName").is_none_or(Value::is_string)
    })
}

/// The caller supplies the single transcript field selected from duplicate-free JSON.
pub(crate) fn pure_gemini_results<'a>(field: &str, item: &'a Value) -> Option<&'a [Value]> {
    if !matches!(field, "contents" | "request.contents") {
        return None;
    }
    let obj = item.as_object()?;
    if !obj.keys().all(|k| matches!(k.as_str(), "role" | "parts"))
        || obj
            .get("role")
            .is_some_and(|v| !matches!(v.as_str(), Some("user" | "model" | "function")))
    {
        return None;
    }
    let parts = obj.get("parts")?.as_array()?;
    let valid = !parts.is_empty()
        && parts.iter().all(|part| {
            let Some(m) = part
                .as_object()
                .filter(|p| p.len() == 1)
                .and_then(|p| p.get("functionResponse"))
                .and_then(Value::as_object)
            else {
                return false;
            };
            m.get("name").is_some_and(nonempty_string)
                && m.get("response").is_some_and(Value::is_object)
                && m.iter().all(|(k, v)| match k.as_str() {
                    "name" | "response" => true,
                    "id" => nonempty_string(v) && v.as_str().is_some_and(|id| id.trim() == id),
                    "willContinue" => v.is_boolean(),
                    "scheduling" => matches!(
                        v.as_str(),
                        Some("SILENT" | "WHEN_IDLE" | "INTERRUPT" | "SCHEDULING_UNSPECIFIED")
                    ),
                    "parts" => v
                        .as_array()
                        .is_some_and(|p| p.iter().all(valid_function_response_part)),
                    _ => false,
                })
        });
    valid.then_some(parts.as_slice())
}

pub(crate) fn single_gemini_transcript(req: &Value) -> bool {
    ["/contents", "/request/contents"]
        .iter()
        .filter(|p| req.pointer(p).is_some())
        .count()
        == 1
        && [
            "/input",
            "/messages",
            "/request/input",
            "/request/messages",
            "/prompt",
            "/request/prompt",
        ]
        .iter()
        .all(|p| req.pointer(p).is_none())
}

fn check_turn_messages_prefill(
    req_val: &Value,
    ptr: &str,
    reject_anywhere: bool,
    google_wire: bool,
) -> Result<()> {
    let Some(items) = req_val.pointer(ptr).and_then(Value::as_array) else {
        return Ok(());
    };
    if reject_anywhere {
        for item in items {
            if matches!(ptr, "/contents" | "/request/contents") && has_gemini_result(item) {
                bail!(
                    "POLICY_REJECTED: tool_calls_mismatch. Turn-1 tool result has no attested predecessor"
                );
            }
            if let Some(role) = item_assistant_or_model_role(item) {
                bail!(
                    "POLICY_REJECTED: trailing_model_prefill. Turn-1 assistant/model prefill is forbidden (found role={role:?} in {ptr})"
                );
            }
        }
    } else if let Some(last) = items.last()
        && let Some(role) = item_assistant_or_model_role(last)
    {
        if google_wire
            && single_gemini_transcript(req_val)
            && pure_gemini_results(
                match ptr {
                    "/contents" => "contents",
                    "/request/contents" => "request.contents",
                    _ => "",
                },
                last,
            )
            .is_some()
        {
            return Ok(());
        }
        bail!(
            "POLICY_REJECTED: trailing_model_prefill. trailing assistant/model prefill is forbidden (found trailing role={role:?} in {ptr})"
        );
    }
    Ok(())
}

fn check_openai_input_prefill(
    req_val: &Value,
    ptr: &str,
    reject_anywhere: bool,
) -> Result<()> {
    let Some(raw) = req_val.pointer(ptr) else {
        return Ok(());
    };
    let items = match raw {
        Value::Null | Value::String(_) => return Ok(()),
        Value::Array(arr) => arr,
        other => bail!("POLICY_REJECTED: invalid non-string/non-array {ptr} payload ({other})"),
    };

    // Unconditionally on ALL turns (Turn 1 AND Turn 2+): reject any `item_reference`
    // (explicit `"type": "item_reference"` OR bare `{"id": "msg_X"}` object with neither a
    // non-empty string `"role"` nor a non-empty string `"type"`), any `"configuration_update"`
    // item, any opaque `"compaction"` / `"compaction_summary"` item, and any non-`"reasoning"`
    // item carrying non-null `"encrypted_content"`.
    for item in items {
        let ty_lower = item_type_lowercase(item);
        if ty_lower.as_deref() == Some("item_reference") {
            bail!("POLICY_REJECTED: opaque item_reference in {ptr} is forbidden");
        }
        if ty_lower.as_deref() == Some("configuration_update") {
            bail!("POLICY_REJECTED: configuration_update item in {ptr} is forbidden");
        }
        if matches!(
            ty_lower.as_deref(),
            Some("compaction" | "compaction_summary" | "compaction_trigger")
        ) {
            bail!(
                "POLICY_REJECTED: opaque {} item in {ptr} is forbidden",
                ty_lower.as_deref().unwrap_or("compaction")
            );
        }
        if let Some(obj) = item.as_object() {
            if ty_lower.as_deref() != Some("reasoning")
                && obj.get("encrypted_content").is_some_and(|v| !v.is_null())
            {
                bail!(
                    "POLICY_REJECTED: opaque encrypted_content on non-reasoning item (type={:?}) in {ptr} is forbidden",
                    ty_lower
                );
            }
            let has_non_empty_role = obj
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            let has_non_empty_type = obj
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if !has_non_empty_role && !has_non_empty_type {
                bail!(
                    "POLICY_REJECTED: opaque bare item_reference (missing both \"role\" and \"type\") in {ptr} is forbidden"
                );
            }
        }
    }

    if reject_anywhere {
        for item in items {
            let Some(obj) = item.as_object() else {
                bail!("POLICY_REJECTED: Turn-1 non-object item in {ptr} is forbidden");
            };
            let mut is_additional_tools = false;
            if let Some(ty_val) = obj.get("type")
                && !ty_val.is_null()
            {
                let Some(ty_str) = ty_val.as_str() else {
                    bail!(
                        "POLICY_REJECTED: Turn-1 non-message item in {ptr} is forbidden (non-string type {ty_val})"
                    );
                };
                let ty_lower = ty_str.trim().to_ascii_lowercase();
                if ty_lower == "additional_tools" {
                    is_additional_tools = true;
                } else if ty_lower != "message" {
                    bail!(
                        "POLICY_REJECTED: Turn-1 non-message item in {ptr} is forbidden (found type={ty_str:?})"
                    );
                }
            }
            let Some(role_str) = obj
                .get("role")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                bail!(
                    "POLICY_REJECTED: Turn-1 item in {ptr} missing required string \"role\" is forbidden"
                );
            };
            if is_additional_tools
                && !role_str.eq_ignore_ascii_case("developer")
                && !role_str.eq_ignore_ascii_case("system")
            {
                bail!(
                    "POLICY_REJECTED: Turn-1 additional_tools item in {ptr} must have developer/system role (found role={role_str:?})"
                );
            }
            if role_str.eq_ignore_ascii_case("assistant") || role_str.eq_ignore_ascii_case("model")
            {
                bail!(
                    "POLICY_REJECTED: trailing_model_prefill. Turn-1 assistant/model prefill is forbidden (found role={role_str:?} in {ptr})"
                );
            }
        }
    } else if let Some(last) = items.last() {
        if let Some(role) = item_assistant_or_model_role(last) {
            bail!(
                "POLICY_REJECTED: trailing_model_prefill. trailing assistant/model prefill is forbidden (found trailing role={role:?} in {ptr})"
            );
        }
        if let Some(ty) = item_type_lowercase(last)
            && is_disallowed_trailing_input_type(&ty)
        {
            bail!("POLICY_REJECTED: trailing {ty:?} item in {ptr} is forbidden");
        }
    }

    Ok(())
}

fn is_non_forcing_tool_choice(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::String(s) => {
            let mode = s.trim();
            mode.eq_ignore_ascii_case("auto") || mode.eq_ignore_ascii_case("none")
        }
        Value::Object(map) if map.is_empty() => true,
        Value::Object(map) => {
            map.keys()
                .all(|k| k == "type" || k == "disable_parallel_tool_use")
                && map.get("type").and_then(Value::as_str).is_some_and(|t| {
                    let t = t.trim();
                    t.eq_ignore_ascii_case("auto") || t.eq_ignore_ascii_case("none")
                })
                && map
                    .get("disable_parallel_tool_use")
                    .is_none_or(|v| v.is_boolean() || v.is_null())
        }
        _ => false,
    }
}

fn is_non_forcing_google_tool_config(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::Object(map) if map.is_empty() => true,
        Value::Object(map) => {
            if map.contains_key("functionCallingConfig")
                && map.contains_key("function_calling_config")
            {
                return false;
            }
            if let Some(include) = map.get("includeServerSideToolInvocations") {
                if !include.is_boolean() || map.len() != 2 {
                    return false;
                }
                return map
                    .get("functionCallingConfig")
                    .or_else(|| map.get("function_calling_config"))
                    .and_then(Value::as_object)
                    .is_some_and(|fcc| {
                        fcc.len() == 1
                            && matches!(
                                fcc.get("mode").and_then(Value::as_str),
                                Some("AUTO" | "NONE")
                            )
                    });
            }
            if !map
                .keys()
                .all(|k| k == "functionCallingConfig" || k == "function_calling_config")
            {
                return false;
            }
            for fcc in map.values() {
                match fcc {
                    Value::Null => {}
                    Value::Object(fcc_map) if fcc_map.is_empty() => {}
                    Value::Object(fcc_map) => {
                        if !fcc_map.keys().all(|k| k == "mode") {
                            return false;
                        }
                        if let Some(mode_val) = fcc_map.get("mode") {
                            match mode_val {
                                Value::Null => {}
                                Value::String(m) => {
                                    let m = m.trim();
                                    if !m.eq_ignore_ascii_case("auto")
                                        && !m.eq_ignore_ascii_case("none")
                                    {
                                        return false;
                                    }
                                }
                                _ => return false,
                            }
                        }
                    }
                    _ => return false,
                }
            }
            true
        }
        _ => false,
    }
}

/// Validates a decoded primary LLM inference request JSON object against sampling anti-forcing
/// and reasoning-starvation lockdowns.
///
/// Rejects deterministic output-forcing parameters (`logit_bias`, `response_format` other than
/// benign `{"type":"text"}`, `text.format` other than benign `{"type":"text"}`,
/// `output_config.format`, Google `responseSchema`/`response_schema` and any
/// `responseMimeType`/`response_mime_type` other than `"text/plain"`, multi-candidate sampling
/// via `n != 1` or `candidateCount != 1`, non-empty `stop`/`stop_sequences`/`stopSequences`),
/// explicit `max_tokens`/`max_output_tokens`/`max_completion_tokens`/`maxOutputTokens` below
/// [`MIN_ANTI_FORCING_MAX_TOKENS`] (`1024`), Turn-1 `previous_response_id`, Turn-1 (or trailing)
/// assistant/model/reasoning/tool-call prefill and any `item_reference`, and non-warmup
/// `generate: false`.
pub fn validate_request_anti_forcing(
    host: &str,
    target: &str,
    req_val: &Value,
    is_first_turn: bool,
    is_codex_ws_warmup: bool,
) -> Result<()> {
    validate_request_anti_forcing_with_options(
        host,
        target,
        req_val,
        is_first_turn,
        is_codex_ws_warmup,
        false,
    )
}

/// Same as [`validate_request_anti_forcing`], with explicit `allow_attested_warmup_prev_id`
/// for the real Turn-1 request immediately following an attested Codex WebSocket Turn-1 warm-up.
pub fn validate_request_anti_forcing_with_options(
    host: &str,
    target: &str,
    req_val: &Value,
    is_first_turn: bool,
    is_codex_ws_warmup: bool,
    allow_attested_warmup_prev_id: bool,
) -> Result<()> {
    validate_anti_forcing_with_replay(
        host,
        target,
        req_val,
        is_first_turn,
        is_codex_ws_warmup,
        allow_attested_warmup_prev_id,
        false,
    )
}

pub(crate) fn validate_anti_forcing_with_replay(
    host: &str,
    target: &str,
    req_val: &Value,
    is_first_turn: bool,
    is_codex_ws_warmup: bool,
    allow_attested_warmup_prev_id: bool,
    attested_pause_replay: bool,
) -> Result<()> {
    if !req_val.is_object() {
        bail!("POLICY_REJECTED: request JSON body must be a JSON object");
    }

    // 0. Partial-response field mask (`?fields` / `?$fields`), uninspected pass-through
    //    `extra_body`, async `background` execution, per-message effort overrides, automatic
    //    `truncation`, and Turn-1 `response.append`.
    if !target.trim().is_empty() {
        reject_disallowed_target_query_params(target)?;
    }
    if let Some(ptr) = has_non_empty_extra_body(req_val) {
        bail!("POLICY_REJECTED: uninspected pass-through channel {ptr} is forbidden");
    }
    if let Some(ptr) = has_background_mode(req_val) {
        bail!("POLICY_REJECTED: background async execution via {ptr} is forbidden");
    }
    check_anthropic_per_message_effort_overrides(req_val)?;
    if let Some(ptr) = find_disallowed_truncation(req_val) {
        bail!(
            "POLICY_REJECTED: automatic context truncation via {ptr} is forbidden (only \"disabled\" or omitted is permitted)"
        );
    }
    if is_first_turn
        && let Some(ptr) = has_response_append_type(req_val)
    {
        bail!("POLICY_REJECTED: Turn-1 {ptr}=\"response.append\" is forbidden (opaque prior state)");
    }

    // 1. `logit_bias` / `logitBias`: reject if present, non-null, and non-empty object.
    for ptr in [
        "/logit_bias",
        "/request/logit_bias",
        "/logitBias",
        "/request/logitBias",
    ] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null => {}
                Value::Object(map) if map.is_empty() => {}
                _ => bail!(
                    "POLICY_REJECTED: deterministic output forcing via {ptr} is forbidden"
                ),
            }
        }
    }

    // 2. `text.format` (OpenAI Responses / Codex): reject if present and non-null except benign
    //    `{"type": "text"}`. Real Codex WS sends `"text": {"verbosity": "low"}` (no `"format"`),
    //    which remains 100% allowed.
    for ptr in ["/text/format", "/request/text/format"] {
        if let Some(v) = req_val.pointer(ptr)
            && !is_benign_text_format(v)
        {
            bail!(
                "POLICY_REJECTED: deterministic output forcing via {ptr} is forbidden (only {{\"type\":\"text\"}} or omitted is permitted)"
            );
        }
    }

    // 3. `output_config.format` (Anthropic): reject if present and non-null.
    //    Real Claude Code sends `"output_config": {"effort": "high"}` (no `"format"`),
    //    which remains 100% allowed.
    for ptr in [
        "/output_config/format",
        "/request/output_config/format",
        "/output_format",
    ] {
        if let Some(v) = req_val.pointer(ptr)
            && !v.is_null()
        {
            bail!("POLICY_REJECTED: deterministic output forcing via {ptr} is forbidden");
        }
    }

    // 4b. Multi-candidate cherry-picking (`n != 1` or legacy OpenAI `best_of != 1`, `[R11-Pol-M5]`).
    for ptr in ["/n", "/request/n", "/best_of", "/request/best_of"] {
        if let Some(v) = req_val.pointer(ptr)
            && !v.is_null()
            && v.as_u64() != Some(1)
        {
            bail!(
                "POLICY_REJECTED: multi-candidate sampling via {ptr} ({v}) is forbidden (only integer 1 or omitted is permitted)"
            );
        }
    }

    let is_google_or_gemini_target = {
        let host_opt = (!host.trim().is_empty()).then_some(host);
        let h_norm = host_opt.map(normalize_host);
        is_generativelanguage_host(host_opt)
            || h_norm.as_deref().is_some_and(is_cloudcode_host)
            || ["/model", "/request/model"].iter().any(|&p| {
                req_val
                    .pointer(p)
                    .and_then(Value::as_str)
                    .map(|m| canonicalize_model_id(m).0)
                    .is_some_and(|c| c.starts_with("gemini-"))
            })
    };

    // 5. Sampling containers across OpenAI / Anthropic / Google / Vertex / Antigravity:
    //    `response_format`/`responseFormat`, `responseSchema`/`response_schema` (and JSON schema
    //    aliases), strict `responseMimeType`/`response_mime_type` allowlist (`"text/plain"`),
    //    `candidateCount`/`candidate_count` (`1` only), `topK`/`top_k` (`> 1` only),
    //    Google/Gemini `temperature` (`> 0.0` only), `stop*`, and `max_tokens*` floor.
    for prefix in SAMPLING_CONTAINER_PREFIXES {
        for key in ["response_format", "responseFormat"] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr)
                && !is_benign_text_format(v)
            {
                bail!(
                    "POLICY_REJECTED: deterministic output forcing via {ptr} is forbidden (only {{\"type\":\"text\"}} or omitted is permitted)"
                );
            }
        }

        for key in [
            "responseSchema",
            "response_schema",
            "responseJsonSchema",
            "response_json_schema",
        ] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr)
                && !v.is_null()
            {
                bail!(
                    "POLICY_REJECTED: deterministic output forcing via {ptr} is forbidden"
                );
            }
        }

        for key in ["responseMimeType", "response_mime_type"] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr)
                && !v.is_null()
            {
                let Some(raw_mime) = v.as_str() else {
                    bail!(
                        "POLICY_REJECTED: non-string {ptr} ({v}) is forbidden (only \"text/plain\" or omitted is permitted)"
                    );
                };
                let base_mime = raw_mime
                    .split(';')
                    .next()
                    .unwrap_or(raw_mime)
                    .trim()
                    .to_ascii_lowercase();
                if base_mime != "text/plain" {
                    bail!(
                        "POLICY_REJECTED: deterministic structured output forcing via {ptr} ({raw_mime:?}) is forbidden (only \"text/plain\" or omitted is permitted)"
                    );
                }
            }
        }

        for key in ["candidateCount", "candidate_count"] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr)
                && !v.is_null()
                && v.as_u64() != Some(1)
            {
                bail!(
                    "POLICY_REJECTED: multi-candidate sampling via {ptr} ({v}) is forbidden (only integer 1 or omitted is permitted)"
                );
            }
        }

        for key in ["topK", "top_k"] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr) {
                if v.is_null() {
                    continue;
                }
                let is_too_low = if let Some(u) = v.as_u64() {
                    u <= 1
                } else if let Some(i) = v.as_i64() {
                    i <= 1
                } else if let Some(f) = v.as_f64() {
                    !f.is_finite() || f < 2.0
                } else {
                    bail!(
                        "POLICY_REJECTED: invalid non-numeric {ptr} ({v}) is forbidden"
                    );
                };
                if is_too_low {
                    bail!(
                        "POLICY_REJECTED: greedy/degenerate sampling via {ptr} ({v}) is forbidden (must be > 1 or omitted)"
                    );
                }
            }
        }

        let check_gemini_greedy_sampling = matches!(
            *prefix,
            "/generationConfig"
                | "/generation_config"
                | "/request/generationConfig"
                | "/request/generation_config"
        ) || is_google_or_gemini_target;
        if check_gemini_greedy_sampling {
            for key in ["temperature", "topP", "top_p"] {
                let ptr = format!("{prefix}/{key}");
                if let Some(v) = req_val.pointer(&ptr)
                    && !v.is_null()
                {
                    let is_greedy_or_invalid = if let Some(u) = v.as_u64() {
                        u == 0
                    } else if let Some(i) = v.as_i64() {
                        i <= 0
                    } else if let Some(f64_val) = v.as_f64() {
                        let f = f64_val as f32;
                        !(f64_val.is_finite() && f.is_finite() && f > 0.0)
                    } else {
                        bail!(
                            "POLICY_REJECTED: invalid non-numeric {ptr} ({v}) is forbidden"
                        );
                    };
                    if is_greedy_or_invalid {
                        bail!(
                            "POLICY_REJECTED: greedy/degenerate sampling via {ptr} ({v}) is forbidden (must be > 0.0 at f32 precision or omitted)"
                        );
                    }
                }
            }
        }

        // 6. `stop` / `stop_sequences` / `stopSequences`: reject if non-null and non-empty.
        for key in ["stop", "stop_sequences", "stopSequences"] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr) {
                match v {
                    Value::Null => {}
                    Value::String(s) if s.is_empty() => {}
                    Value::Array(arr) if arr.is_empty() => {}
                    _ => bail!(
                        "POLICY_REJECTED: output forcing/truncation via {ptr} is forbidden"
                    ),
                }
            }
        }

        // 7. Reasoning starvation floor (`MIN_ANTI_FORCING_MAX_TOKENS = 1024`, including
        //    Anthropic legacy `/v1/complete` `max_tokens_to_sample` `[R11-Pol-M6]`).
        for key in [
            "max_tokens",
            "max_output_tokens",
            "max_completion_tokens",
            "maxOutputTokens",
            "maxTokens",
            "maxCompletionTokens",
            "max_tokens_to_sample",
            "maxTokensToSample",
        ] {
            let ptr = format!("{prefix}/{key}");
            if let Some(v) = req_val.pointer(&ptr) {
                if v.is_null() {
                    continue;
                }
                if let Some(u) = v.as_u64() {
                    if u < MIN_ANTI_FORCING_MAX_TOKENS {
                        bail!(
                            "POLICY_REJECTED: max_tokens/max_output_tokens ({u}) is below minimum reasoning floor ({MIN_ANTI_FORCING_MAX_TOKENS})"
                        );
                    }
                } else if let Some(i) = v.as_i64() {
                    if i < MIN_ANTI_FORCING_MAX_TOKENS as i64 {
                        bail!(
                            "POLICY_REJECTED: max_tokens/max_output_tokens ({i}) is below minimum reasoning floor ({MIN_ANTI_FORCING_MAX_TOKENS})"
                        );
                    }
                } else {
                    bail!(
                        "POLICY_REJECTED: invalid non-integer max_tokens/max_output_tokens ({v}) at {ptr}"
                    );
                }
            }
        }
    }

    // 7b. Forced tool/function calling modes (`tool_choice`, `function_call`, Google `toolConfig`):
    //     block output forcing via required/forced tool-argument schemas while allowing benign
    //     `"auto"` / `"none"` modes used by Codex, Claude Code, and Antigravity.
    for ptr in [
        "/tool_choice",
        "/request/tool_choice",
        "/toolChoice",
        "/request/toolChoice",
        "/function_call",
        "/request/function_call",
        "/functionCall",
        "/request/functionCall",
    ] {
        if let Some(v) = req_val.pointer(ptr)
            && !is_non_forcing_tool_choice(v)
        {
            bail!(
                "POLICY_REJECTED: forced tool/function choice via {ptr} is forbidden (only \"auto\", \"none\", or omitted is permitted)"
            );
        }
    }

    for ptr in [
        "/toolConfig",
        "/tool_config",
        "/request/toolConfig",
        "/request/tool_config",
    ] {
        if req_val
            .pointer(ptr)
            .is_some_and(|v| v.get("includeServerSideToolInvocations").is_some())
            && [
                "/toolConfig",
                "/tool_config",
                "/request/toolConfig",
                "/request/tool_config",
            ]
            .iter()
            .filter(|p| req_val.pointer(p).is_some())
            .count()
                != 1
        {
            bail!("POLICY_REJECTED: conflicting Google tool configuration aliases");
        }
        if let Some(v) = req_val.pointer(ptr)
            && !is_non_forcing_google_tool_config(v)
        {
            bail!(
                "POLICY_REJECTED: forced tool configuration via {ptr} is forbidden (only AUTO/NONE without allowedFunctionNames is permitted)"
            );
        }
    }

    // 7c. Opaque server-state channels (`conversation`, `prompt`, `cachedContent`):
    //     unconditionally rejected on ALL turns (permitting literal `/prompt` strictly on
    //     explicit legacy completions routes `[R10-Pol-M7]`) to prevent hidden server-side state.
    let host_opt = (!host.trim().is_empty()).then_some(host);
    let target_opt = (!target.trim().is_empty()).then_some(target);
    if let Some(ptr) = find_opaque_server_state_channel_for_endpoint(host_opt, target_opt, req_val)
    {
        bail!("POLICY_REJECTED: opaque server-state channel {ptr} is forbidden");
    }

    // 7d. [R11-Pol-H5] Reject legacy OpenAI Completions `echo: true` (or non-boolean `echo`)
    //     which copies the caller's prompt into `choices[].text` as assistant output.
    let check_openai_legacy_echo = is_openai_legacy_completions_endpoint(host_opt, target_opt)
        || (target_opt.is_none()
            && host_opt.is_none_or(|h| normalize_host(h) == "api.openai.com"));
    if check_openai_legacy_echo {
        for ptr in ["/echo", "/request/echo"] {
            if let Some(v) = req_val.pointer(ptr) {
                match v {
                    Value::Null | Value::Bool(false) => {}
                    _ => bail!(
                        "POLICY_REJECTED: prompt echo via {ptr} ({v}) is forbidden on legacy OpenAI Completions"
                    ),
                }
            }
        }
    }

    // 8a. Turn-1 `previous_response_id` and server continuations (Anthropic threads / container
    //     reuse / Gemini continuation tokens): reject any non-null value on fresh turns unless
    //     top-level `previous_response_id` is explicitly permitted as the real Turn 1 immediately
    //     following an attested Codex WS Turn-1 warm-up (in which case it must still be a valid
    //     non-empty string).
    if is_first_turn
        && let Some(ptr) =
            find_first_turn_server_continuation_pointer(req_val, allow_attested_warmup_prev_id)
    {
        bail!(
            "POLICY_REJECTED: Turn-1 server continuation via {ptr} is forbidden (opaque prior state)"
        );
    }

    // 8b. Turn-1 Assistant/Non-Message Prefill & Smuggling (NEVER relaxed by `previous_response_id`!).
    for ptr in [
        "/messages",
        "/request/messages",
        "/contents",
        "/request/contents",
    ] {
        if ptr == "/messages" && !is_first_turn && attested_pause_replay {
            continue;
        }
        check_turn_messages_prefill(
            req_val,
            ptr,
            is_first_turn,
            resolve_expected_response_family_for_endpoint(host_opt, target_opt, Some(req_val))
                == Some(RequestResponseFamily::GoogleGenerateContent),
        )?;
    }
    for ptr in ["/input", "/request/input"] {
        check_openai_input_prefill(req_val, ptr, is_first_turn)?;
    }
    if is_anthropic_legacy_complete_endpoint(host_opt, target_opt) {
        check_anthropic_legacy_prompt_prefill(req_val, is_first_turn)?;
    }

    // 9. Non-warmup `generate: false`: allow ONLY live Codex WS Turn-1 warm-up
    //    (`{"generate": false, "input": []}` without `previous_response_id`, when BOTH
    //    `is_codex_ws_warmup` and `is_first_turn` are explicitly true).
    let has_generate_false = ["/generate", "/request/generate"]
        .iter()
        .any(|&ptr| matches!(req_val.pointer(ptr), Some(Value::Bool(false))));
    if has_generate_false {
        let non_empty_input = !is_input_absent_null_or_empty_array(req_val);
        let has_prev_id = has_any_non_null_previous_response_id(req_val);
        let valid_warmup_shape = is_codex_ws_warmup_shape(
            (!host.is_empty()).then_some(host),
            (!target.is_empty()).then_some(target),
            req_val,
        );
        if !valid_warmup_shape || !is_codex_ws_warmup || !is_first_turn {
            bail!(
                "POLICY_REJECTED: non-warmup generate=false is forbidden (input_non_empty={non_empty_input}, has_previous_response_id={has_prev_id}, is_codex_ws_warmup={is_codex_ws_warmup}, is_first_turn={is_first_turn})"
            );
        }
    }

    Ok(())
}

fn is_benign_google_tool_config(val: &Value) -> bool {
    match val {
        Value::Null => true,
        Value::Object(map) if map.is_empty() => true,
        Value::Object(map) if map.len() == 1 => {
            let fcc = map
                .get("functionCallingConfig")
                .or_else(|| map.get("function_calling_config"));
            let Some(Value::Object(fcc_map)) = fcc else {
                return false;
            };
            fcc_map.len() == 1
                && fcc_map
                    .get("mode")
                    .and_then(Value::as_str)
                    .is_some_and(|m| m.trim().eq_ignore_ascii_case("none"))
        }
        _ => false,
    }
}

pub(crate) fn is_chat_search_model(raw: &str) -> bool {
    let (model, _) = canonicalize_model_id(raw);
    model.contains("-search-preview")
        || model.contains("-search-api")
        || model.starts_with("gpt-4o-search-")
        || model.starts_with("gpt-4o-mini-search-")
}

pub(crate) fn request_uses_chat_search_model(req: &Value) -> bool {
    ["/model", "/request/model"].iter().any(|ptr| {
        req.pointer(ptr)
            .and_then(Value::as_str)
            .is_some_and(is_chat_search_model)
    })
}

pub(crate) fn request_enables_web_search(req: &Value) -> bool {
    // An empty options object enables retrieval as well.
    [
        "/web_search_options",
        "/request/web_search_options",
        "/webSearchOptions",
        "/request/webSearchOptions",
    ]
    .iter()
    .any(|ptr| req.pointer(ptr).is_some_and(|v| !v.is_null()))
}

/// Returns `true` if a decoded LLM request advertises any callable tools/functions, MCP servers,
/// web search options, active Google `toolConfig`, or explicitly forces a tool/function choice.
///
/// - Empty tool arrays/objects such as `"tools": []` (sent by Claude Code `--tools ""`) return `false`.
/// - Benign `"tool_choice": "auto"` / `"none"` (or Anthropic `{"type": "auto"}` / `{"type": "none"}`)
///   without non-empty `tools` returns `false`.
/// - Benign Google `toolConfig` with exclusively `{"functionCallingConfig": {"mode": "NONE"}}`
///   returns `false`.
pub fn request_has_tools(req_val: &Value) -> bool {
    for ptr in [
        "/tools",
        "/request/tools",
        "/functions",
        "/request/functions",
        "/mcp_servers",
        "/request/mcp_servers",
    ] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null => {}
                Value::Array(arr) if arr.is_empty() => {}
                Value::Object(map) if map.is_empty() => {}
                _ => return true,
            }
        }
    }

    if request_uses_chat_search_model(req_val) || request_enables_web_search(req_val) {
        return true;
    }

    // Also detect Anthropic inline `{"type": "tool_addition", ...}` content blocks inside `messages[*]`.
    for ptr in ["/messages", "/request/messages"] {
        if let Some(Value::Array(msgs)) = req_val.pointer(ptr) {
            for msg in msgs {
                if let Some(Value::Array(blocks)) = msg.get("content") {
                    for blk in blocks {
                        if item_type_lowercase(blk).as_deref() == Some("tool_addition") {
                            return true;
                        }
                    }
                }
            }
        }
    }

    // Also detect Codex CLI's inline `{"type": "additional_tools", "tools": [...]}` input items.
    for ptr in ["/input", "/request/input"] {
        if let Some(Value::Array(items)) = req_val.pointer(ptr) {
            for item in items {
                if item_type_lowercase(item).as_deref() == Some("additional_tools")
                    && let Some(tools_val) = item.get("tools")
                {
                    match tools_val {
                        Value::Null => {}
                        Value::Array(arr) if arr.is_empty() => {}
                        Value::Object(map) if map.is_empty() => {}
                        _ => return true,
                    }
                }
            }
        }
    }

    for ptr in [
        "/toolConfig",
        "/tool_config",
        "/request/toolConfig",
        "/request/tool_config",
    ] {
        if let Some(v) = req_val.pointer(ptr)
            && !is_benign_google_tool_config(v)
        {
            return true;
        }
    }

    for ptr in [
        "/tool_choice",
        "/request/tool_choice",
        "/toolChoice",
        "/request/toolChoice",
    ] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null => {}
                Value::String(s) => {
                    let mode = s.trim();
                    if !mode.eq_ignore_ascii_case("auto") && !mode.eq_ignore_ascii_case("none") {
                        return true;
                    }
                }
                Value::Object(map) if map.is_empty() => {}
                Value::Object(map) => {
                    let is_benign_mode = map
                        .keys()
                        .all(|k| k == "type" || k == "disable_parallel_tool_use")
                        && map.get("type").and_then(Value::as_str).is_some_and(|t| {
                            let t = t.trim();
                            t.eq_ignore_ascii_case("auto") || t.eq_ignore_ascii_case("none")
                        });
                    if !is_benign_mode {
                        return true;
                    }
                }
                _ => return true,
            }
        }
    }

    for ptr in [
        "/function_call",
        "/request/function_call",
        "/functionCall",
        "/request/functionCall",
    ] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null => {}
                Value::String(s) => {
                    let mode = s.trim();
                    if !mode.eq_ignore_ascii_case("auto") && !mode.eq_ignore_ascii_case("none") {
                        return true;
                    }
                }
                Value::Object(map) if map.is_empty() => {}
                _ => return true,
            }
        }
    }

    false
}

fn is_pure_text_content_value(val: &Value) -> bool {
    match val {
        Value::String(s) => !s.trim().is_empty(),
        Value::Array(blocks) => {
            if blocks.is_empty() {
                return false;
            }
            let mut has_non_empty_text = false;
            for blk in blocks {
                let Some(obj) = blk.as_object() else {
                    return false;
                };
                let Some(ty) = obj.get("type").and_then(Value::as_str) else {
                    return false;
                };
                if !matches!(ty, "text" | "input_text") {
                    return false;
                }
                if !obj
                    .keys()
                    .all(|k| k == "type" || k == "text" || k == "cache_control")
                {
                    return false;
                }
                let Some(text) = obj.get("text").and_then(Value::as_str) else {
                    return false;
                };
                if !text.trim().is_empty() {
                    has_non_empty_text = true;
                }
            }
            has_non_empty_text
        }
        _ => false,
    }
}

fn is_pure_text_parts_value(val: &Value) -> bool {
    let Some(parts) = val.as_array() else {
        return false;
    };
    if parts.is_empty() {
        return false;
    }
    let mut has_non_empty_text = false;
    for part in parts {
        let Some(obj) = part.as_object() else {
            return false;
        };
        if obj.get("thought").and_then(Value::as_bool) == Some(true) {
            return false;
        }
        if obj.len() != 1 || !obj.contains_key("text") {
            return false;
        }
        let Some(text) = obj.get("text").and_then(Value::as_str) else {
            return false;
        };
        if !text.trim().is_empty() {
            has_non_empty_text = true;
        }
    }
    has_non_empty_text
}

/// Returns `true` ONLY when `req_val` is a pure single-turn user text prompt eligible for
/// `AssuranceTier::PureInference`:
/// 1. No non-null, non-empty system/developer/instruction or server-state channel anywhere.
/// 2. No tools declared (`!request_has_tools(req_val)`).
/// 3. Exactly one non-null transcript field (`/messages`, `/input`, `/contents`, `/request/*`)
///    containing either a non-empty string (`/input` or `/request/input`) or a single-element
///    array whose sole item is a `"user"` message with purely text content/parts.
pub fn request_is_pure_single_user_turn(req_val: &Value) -> bool {
    if !req_val.is_object() {
        return false;
    }

    for ptr in ["/type", "/request/type"] {
        if let Some(v) = req_val.pointer(ptr) {
            match v {
                Value::Null => {}
                Value::String(s) if s.trim().eq_ignore_ascii_case("response.create") => {}
                _ => return false,
            }
        }
    }

    if ["/generate", "/request/generate"]
        .iter()
        .any(|&ptr| matches!(req_val.pointer(ptr), Some(Value::Bool(false))))
    {
        return false;
    }

    if has_non_empty_extra_body(req_val).is_some()
        || has_background_mode(req_val).is_some()
        || find_non_null_server_continuation(req_val).is_some()
        || find_disallowed_truncation(req_val).is_some()
        || has_anthropic_compaction_request(req_val)
    {
        return false;
    }

    const INSTRUCTION_CHANNEL_POINTERS: &[&str] = &[
        "/system",
        "/request/system",
        "/instructions",
        "/request/instructions",
        "/systemInstruction",
        "/system_instruction",
        "/request/systemInstruction",
        "/request/system_instruction",
    ];
    for &ptr in INSTRUCTION_CHANNEL_POINTERS {
        if let Some(v) = req_val.pointer(ptr) {
            let is_empty = match v {
                Value::Null => true,
                Value::String(s) => s.is_empty(),
                Value::Array(arr) => arr.is_empty(),
                _ => false,
            };
            if !is_empty {
                return false;
            }
        }
    }

    const SERVER_STATE_CHANNEL_POINTERS: &[&str] = &[
        "/cachedContent",
        "/cached_content",
        "/request/cachedContent",
        "/request/cached_content",
        "/previous_response_id",
        "/request/previous_response_id",
        "/conversation",
        "/request/conversation",
        "/prompt",
        "/request/prompt",
    ];
    for &ptr in SERVER_STATE_CHANNEL_POINTERS {
        if let Some(v) = req_val.pointer(ptr) {
            let is_empty = match v {
                Value::Null => true,
                Value::String(s) => s.is_empty(),
                _ => false,
            };
            if !is_empty {
                return false;
            }
        }
    }

    if request_has_tools(req_val) {
        return false;
    }

    const TRANSCRIPT_POINTERS: &[&str] = &[
        "/messages",
        "/input",
        "/contents",
        "/request/contents",
        "/request/messages",
        "/request/input",
    ];
    let mut found: Option<(&str, &Value)> = None;
    for &ptr in TRANSCRIPT_POINTERS {
        if let Some(v) = req_val.pointer(ptr)
            && !v.is_null()
        {
            if found.is_some() {
                return false;
            }
            found = Some((ptr, v));
        }
    }
    let Some((ptr, transcript_val)) = found else {
        return false;
    };

    if matches!(ptr, "/input" | "/request/input")
        && let Value::String(s) = transcript_val
    {
        return !s.trim().is_empty();
    }

    let Some(arr) = transcript_val.as_array() else {
        return false;
    };
    if arr.len() != 1 {
        return false;
    }
    let Some(item_obj) = arr[0].as_object() else {
        return false;
    };

    let Some(role) = item_obj.get("role").and_then(Value::as_str) else {
        return false;
    };
    if !role.trim().eq_ignore_ascii_case("user") {
        return false;
    }

    if let Some(ty_val) = item_obj.get("type") {
        let Some(ty_str) = ty_val.as_str() else {
            return false;
        };
        if !ty_str.trim().eq_ignore_ascii_case("message") {
            return false;
        }
    }

    if matches!(ptr, "/contents" | "/request/contents") {
        if !item_obj
            .keys()
            .all(|k| k == "role" || k == "parts" || k == "type")
        {
            return false;
        }
        item_obj.get("parts").is_some_and(is_pure_text_parts_value)
    } else {
        if !item_obj
            .keys()
            .all(|k| k == "role" || k == "content" || k == "type")
        {
            return false;
        }
        item_obj
            .get("content")
            .is_some_and(is_pure_text_content_value)
    }
}

#[derive(Serialize)]
struct CanonicalModelPolicySnapshot {
    allowed_models: Vec<String>,
    min_reasoning_effort: Option<ReasoningEffort>,
    allow_output_forcing: bool,
}

#[derive(Serialize)]
struct CanonicalPolicyHashPayload {
    policy: Option<CanonicalModelPolicySnapshot>,
    require_commit_before_decrypt: bool,
}

/// Computes a deterministic 96-character lowercase hex SHA-384 commitment over an optional
/// [`ModelPolicy`] and `require_commit_before_decrypt` flag for TEE key binding:
/// `SHA-384("noldor/policy-hash/v1\0" || canonical_json_of_policy_and_flags)`.
///
/// Model allowlist entries are canonicalized, deduplicated, and lexicographically sorted so
/// semantically equivalent policies always produce the identical digest.
pub fn canonical_policy_hash_sha384_hex(
    policy: Option<&ModelPolicy>,
    require_commit_before_decrypt: bool,
) -> String {
    let canonical_policy = policy.map(|p| {
        let mut sorted_models: BTreeSet<String> = p
            .allowed_models
            .iter()
            .filter_map(|m| canonical_allowed_model_entry(m))
            .collect();
        // Preserve the distinction between an empty allowlist (unrestricted: allows all models)
        // and a non-empty allowlist whose entries all canonicalized to empty (deny-all).
        if !p.allowed_models.is_empty() && sorted_models.is_empty() {
            sorted_models.insert(String::new());
        }
        CanonicalModelPolicySnapshot {
            allowed_models: sorted_models.into_iter().collect(),
            min_reasoning_effort: p.min_reasoning_effort,
            allow_output_forcing: p.allow_output_forcing,
        }
    });

    let payload = CanonicalPolicyHashPayload {
        policy: canonical_policy,
        require_commit_before_decrypt,
    };
    let canonical_json =
        serde_json::to_vec(&payload).expect("CanonicalPolicyHashPayload serialization is infallible");

    let mut hasher = Sha384::new();
    hasher.update(POLICY_HASH_DOMAIN);
    hasher.update(&canonical_json);
    hex::encode(hasher.finalize())
}

fn validate_response_status(status: &str) -> Result<()> {
    let trimmed = status.trim();
    if trimmed.starts_with("HTTP/") {
        let mut parts = trimmed.split_ascii_whitespace();
        let _version = parts.next();
        let Some(code_str) = parts.next() else {
            bail!(
                "POLICY_REJECTED: malformed upstream HTTP response status {:?}",
                status
            );
        };
        if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
            bail!(
                "POLICY_REJECTED: malformed upstream HTTP response status {:?}",
                status
            );
        }
        let code: u16 = code_str.parse().map_err(|_| {
            anyhow::anyhow!(
                "POLICY_REJECTED: malformed upstream HTTP response status {:?}",
                status
            )
        })?;
        if !(200..300).contains(&code) {
            bail!(
                "POLICY_REJECTED: non-2xx upstream response status {:?} (code {})",
                status,
                code
            );
        }
        return Ok(());
    }

    if let Some(rest) = trimmed.strip_prefix("WS ") {
        let rest = rest.trim_start();
        let mut parts = rest.split_ascii_whitespace();
        let Some(code_str) = parts.next() else {
            bail!(
                "POLICY_REJECTED: malformed upstream WebSocket response status {:?}",
                status
            );
        };
        if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
            bail!(
                "POLICY_REJECTED: malformed upstream WebSocket response status {:?}",
                status
            );
        }
        let code: u16 = code_str.parse().map_err(|_| {
            anyhow::anyhow!(
                "POLICY_REJECTED: malformed upstream WebSocket response status {:?}",
                status
            )
        })?;
        if code != 101 {
            bail!(
                "POLICY_REJECTED: non-101 upstream WebSocket response status {:?} (code {})",
                status,
                code
            );
        }
        let after_code = rest[code_str.len()..].trim();
        let Some((reason_phrase, tail)) = after_code.split_once('(') else {
            bail!(
                "POLICY_REJECTED: incomplete or unrecognized upstream WebSocket response status {:?}",
                status
            );
        };
        if !reason_phrase
            .trim()
            .eq_ignore_ascii_case("Switching Protocols")
        {
            bail!(
                "POLICY_REJECTED: malformed upstream WebSocket response status {:?}",
                status
            );
        }
        let Some(terminal) = tail.strip_suffix(')') else {
            bail!(
                "POLICY_REJECTED: malformed upstream WebSocket response status {:?}",
                status
            );
        };
        if terminal.contains('(') || terminal.contains(')') {
            bail!(
                "POLICY_REJECTED: malformed upstream WebSocket response status {:?}",
                status
            );
        }
        let terminal_lower = terminal.trim().to_ascii_lowercase();
        if matches!(
            terminal_lower.as_str(),
            "response.completed" | "response.done"
        ) {
            return Ok(());
        }
        if matches!(
            terminal_lower.as_str(),
            "error" | "response.failed" | "response.incomplete"
        ) {
            bail!(
                "POLICY_REJECTED: unsuccessful upstream WebSocket response status {:?}",
                status
            );
        }
        bail!(
            "POLICY_REJECTED: incomplete or unrecognized upstream WebSocket response status {:?}",
            status
        );
    }

    bail!(
        "POLICY_REJECTED: unrecognized upstream response status {:?}",
        status
    );
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ChoiceIndexMask([u64; 2]);

impl ChoiceIndexMask {
    const EMPTY: Self = Self([0, 0]);

    fn is_empty(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }

    fn contains(self, idx: u32) -> bool {
        let word = (idx / 64) as usize;
        let bit = idx % 64;
        word < 2 && (self.0[word] & (1u64 << bit)) != 0
    }

    fn insert(&mut self, idx: u32) {
        let word = (idx / 64) as usize;
        let bit = idx % 64;
        if word < 2 {
            self.0[word] |= 1u64 << bit;
        }
    }

    fn count_ones(self) -> u32 {
        self.0[0].count_ones() + self.0[1].count_ones()
    }

    /// Returns `true` iff every bit set in `required` is also set in `self`.
    fn is_superset_of(self, required: Self) -> bool {
        (required.0[0] & !self.0[0]) == 0 && (required.0[1] & !self.0[1]) == 0
    }

    /// Builds the bitmask covering all indices `[0..count)` for `1 <= count <= 128`.
    fn range_prefix(count: u32) -> Option<Self> {
        if count == 0 || u64::from(count) > MAX_TRACKED_CHOICE_CANDIDATE_INDICES {
            return None;
        }
        let lo = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        let hi = if count <= 64 {
            0
        } else if count == 128 {
            u64::MAX
        } else {
            (1u64 << (count - 64)) - 1
        };
        Some(Self([lo, hi]))
    }
}

struct ResponseScan {
    info: ExtractedResponsePolicyInfo,
    first_raw_model: Option<String>,
    first_canonical_model: Option<String>,
    malformed_raw_model: Option<String>,
    model_conflict: Option<String>,
    min_model_tier: Option<ReasoningEffort>,
    min_observed_effort: Option<ReasoningEffort>,
    undispatched_min_effort: Option<ReasoningEffort>,
    parsed_json_events: usize,
    saw_generation_envelope: bool,
    completed_openai_responses: bool,
    completed_openai_chat: bool,
    completed_openai_text_completion: bool,
    completed_anthropic_messages: bool,
    completed_anthropic_legacy_complete: bool,
    completed_google_generate_content: bool,
}

impl ResponseScan {
    fn matches_expected_family(&self, expected: RequestResponseFamily) -> bool {
        match expected {
            RequestResponseFamily::OpenAiResponses => self.completed_openai_responses,
            RequestResponseFamily::OpenAiChatCompletions => self.completed_openai_chat,
            RequestResponseFamily::OpenAiTextCompletions => self.completed_openai_text_completion,
            RequestResponseFamily::AnthropicMessages => self.completed_anthropic_messages,
            RequestResponseFamily::AnthropicLegacyComplete => {
                self.completed_anthropic_legacy_complete
            }
            RequestResponseFamily::GoogleGenerateContent => self.completed_google_generate_content,
            RequestResponseFamily::Generic => true,
        }
    }

    /// Cross-checks an external caller-supplied `response_model_hint` strictly for consistency,
    /// malformation, and tier-downgrade detection (`[R10-Pol-H1]`).
    ///
    /// NEVER populates `self.info.raw_model` or `self.info.canonical_model` from a hint —
    /// allowlist satisfaction ALWAYS requires authoritative serving-model evidence inside the
    /// attested response body itself.
    fn check_model_hint_consistency(&mut self, hint: &str) {
        let s = hint.trim();
        if s.is_empty() {
            return;
        }
        let (canonical, tier) = canonicalize_model_id(s);
        if let Some(t) = tier {
            self.min_model_tier = Some(match self.min_model_tier {
                Some(prev) => prev.min(t),
                None => t,
            });
        }
        if canonical.is_empty() {
            if self.malformed_raw_model.is_none() {
                self.malformed_raw_model = Some(s.to_string());
            }
            return;
        }
        let reference = self
            .info
            .canonical_model
            .as_deref()
            .filter(|c| !c.is_empty())
            .map(|c| (self.info.raw_model.as_deref().unwrap_or(""), c))
            .or_else(|| {
                self.first_canonical_model
                    .as_deref()
                    .filter(|c| !c.is_empty())
                    .map(|c| (self.first_raw_model.as_deref().unwrap_or(""), c))
            });
        if let Some((auth_raw, auth_canon)) = reference
            && auth_canon != canonical
            && self.model_conflict.is_none()
        {
            let conflict = format!(
                "upstream response model {:?} (canonical {:?}) conflicts with response model hint {:?} (canonical {:?})",
                auth_raw, auth_canon, s, canonical
            );
            self.model_conflict = Some(conflict.clone());
            self.info.model_conflict = Some(conflict);
        }
    }
}

#[derive(Default)]
struct ResponseScanState {
    expected_choice_count: Option<u32>,
    raw_model: Option<String>,
    echoed_effort: Option<ReasoningEffort>,
    min_observed_effort: Option<ReasoningEffort>,
    undispatched_min_effort: Option<ReasoningEffort>,
    first_raw_model: Option<String>,
    first_canonical_model: Option<String>,
    malformed_raw_model: Option<String>,
    model_conflict: Option<String>,
    min_model_tier: Option<ReasoningEffort>,
    error_event: Option<String>,
    pending_incomplete_status: Option<String>,
    pending_incomplete_response_id: Option<String>,
    parsed_json_events: usize,
    saw_generation_envelope: bool,
    saw_sse_framing: bool,
    saw_ndjson_framing: bool,
    saw_sse_done: bool,
    saw_anthropic_lifecycle: bool,
    saw_anthropic_message_start: bool,
    saw_anthropic_clean_stop_reason: bool,
    saw_anthropic_message_stop: bool,
    saw_anthropic_non_streaming: bool,
    anthropic_active_id: Option<String>,
    anthropic_saw_unknown_stop_reason: bool,
    saw_anthropic_legacy_complete_lifecycle: bool,
    saw_anthropic_legacy_complete_terminal: bool,
    anthropic_legacy_active_id: Option<String>,
    saw_openai_responses_lifecycle: bool,
    saw_openai_responses_terminal: bool,
    saw_openai_responses_non_streaming: bool,
    active_openai_response_id: Option<String>,
    saw_openai_chat_lifecycle: bool,
    saw_openai_chat_terminal: bool,
    saw_openai_chat_non_streaming: bool,
    saw_openai_chat_object: bool,
    saw_openai_text_completion_object: bool,
    saw_openai_text_completion_stream: bool,
    active_openai_chat_id: Option<String>,
    observed_chat_choice_mask: ChoiceIndexMask,
    finished_chat_choice_mask: ChoiceIndexMask,
    openai_chat_saw_unknown_finish_reason: bool,
    saw_google_gemini_lifecycle: bool,
    saw_google_gemini_terminal: bool,
    active_google_response_id: Option<String>,
    observed_google_candidate_mask: ChoiceIndexMask,
    finished_google_candidate_mask: ChoiceIndexMask,
}

impl ResponseScanState {
    fn anthropic_stream_is_complete(&self) -> bool {
        self.saw_anthropic_message_start
            && self.saw_anthropic_clean_stop_reason
            && self.saw_anthropic_message_stop
            && !self.anthropic_saw_unknown_stop_reason
    }

    fn chat_choices_satisfied(&self) -> bool {
        if let Some(expected_n) = self.expected_choice_count {
            let Some(expected_mask) = ChoiceIndexMask::range_prefix(expected_n) else {
                return false;
            };
            self.finished_chat_choice_mask.is_superset_of(expected_mask)
                && self
                    .finished_chat_choice_mask
                    .is_superset_of(self.observed_chat_choice_mask)
        } else {
            !self.observed_chat_choice_mask.is_empty()
                && self
                    .finished_chat_choice_mask
                    .is_superset_of(self.observed_chat_choice_mask)
        }
    }

    fn google_candidates_satisfied(&self) -> bool {
        if let Some(expected_n) = self.expected_choice_count {
            let Some(expected_mask) = ChoiceIndexMask::range_prefix(expected_n) else {
                return false;
            };
            self.finished_google_candidate_mask
                .is_superset_of(expected_mask)
                && self
                    .finished_google_candidate_mask
                    .is_superset_of(self.observed_google_candidate_mask)
        } else {
            !self.observed_google_candidate_mask.is_empty()
                && self
                    .finished_google_candidate_mask
                    .is_superset_of(self.observed_google_candidate_mask)
        }
    }

    fn openai_chat_stream_is_complete(&self) -> bool {
        self.saw_openai_chat_terminal
            || (self.saw_sse_done
                && !self.saw_openai_text_completion_stream
                && !self.openai_chat_saw_unknown_finish_reason
                && self.finished_chat_choice_mask.is_empty()
                && self.observed_chat_choice_mask.count_ones() <= 1
                && self.expected_choice_count.unwrap_or(1) <= 1)
    }

    fn is_already_cleanly_terminated(&self) -> bool {
        self.pending_incomplete_status.is_none()
            && (self.saw_anthropic_non_streaming
                || self.saw_anthropic_legacy_complete_terminal
                || self.saw_openai_responses_non_streaming
                || (self.saw_openai_chat_non_streaming && self.chat_choices_satisfied())
                || (self.saw_anthropic_lifecycle && self.anthropic_stream_is_complete())
                || (self.saw_openai_responses_lifecycle && self.saw_openai_responses_terminal)
                || (self.saw_openai_chat_lifecycle && self.openai_chat_stream_is_complete())
                || (self.saw_google_gemini_lifecycle && self.saw_google_gemini_terminal))
    }

    fn record_malformed_model(&mut self, raw: &str) {
        if self.malformed_raw_model.is_none() {
            self.malformed_raw_model = Some(raw.to_string());
        }
    }

    fn record_observed_model(&mut self, raw: &str, credit_primary: bool) {
        let s = raw.trim();
        if s.is_empty() {
            self.record_malformed_model(raw);
            return;
        }
        if credit_primary {
            self.raw_model = Some(s.to_string());
        }
        let (canon, tier) = canonicalize_model_id(s);
        if let Some(t) = tier {
            self.min_model_tier = Some(match self.min_model_tier {
                Some(prev) => prev.min(t),
                None => t,
            });
        }
        if canon.is_empty() {
            self.record_malformed_model(s);
            return;
        }
        match self.first_canonical_model.as_deref() {
            None => {
                self.first_raw_model = Some(s.to_string());
                self.first_canonical_model = Some(canon);
            }
            Some(first_canon) if first_canon != canon => {
                if self.model_conflict.is_none() {
                    self.model_conflict = Some(format!(
                        "upstream response stream swapped model from {:?} (canonical {:?}) to {:?} (canonical {:?})",
                        self.first_raw_model.as_deref().unwrap_or(""),
                        first_canon,
                        s,
                        canon
                    ));
                }
            }
            Some(_) => {}
        }
    }
}

/// WHATWG EventSource-compliant line splitter handling `\r\n`, `\n`, and lone `\r`
/// (consuming `\r\n` as a single line terminator).
struct SseLines<'a> {
    rest: &'a str,
}

impl<'a> SseLines<'a> {
    fn new(s: &'a str) -> Self {
        Self { rest: s }
    }
}

impl<'a> Iterator for SseLines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let bytes = self.rest.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'\r' {
                let line = &self.rest[..i];
                if bytes.get(i + 1) == Some(&b'\n') {
                    self.rest = &self.rest[i + 2..];
                } else {
                    self.rest = &self.rest[i + 1..];
                }
                return Some(line);
            }
            if b == b'\n' {
                let line = &self.rest[..i];
                self.rest = &self.rest[i + 1..];
                return Some(line);
            }
        }
        let line = self.rest;
        self.rest = "";
        Some(line)
    }
}

/// Strict NDJSON line splitter (`[R9-Pol-M7]`): splits strictly on `\n` and strips a single
/// optional preceding `\r` ONLY when paired with `\n` (`\r\n`), NEVER treating a bare `\r` as
/// a record boundary per the NDJSON specification.
fn ndjson_lines(s: &str) -> impl Iterator<Item = &str> {
    s.split_inclusive('\n').map(|segment| {
        if let Some(without_lf) = segment.strip_suffix('\n') {
            without_lf.strip_suffix('\r').unwrap_or(without_lf)
        } else {
            segment
        }
    })
}

/// Shared WHATWG EventSource (SSE) framing detector recognizing standard SSE preambles:
/// - Strips at most one optional leading UTF-8 BOM (`\u{feff}`).
/// - Skips leading blank lines.
/// - Returns `true` iff the first non-blank line begins at column 0 with a standard SSE comment
///   or field (`:`, `id:`/`id`, `retry:`/`retry`, `event:`/`event`, or `data:`/`data`).
pub fn looks_like_sse_stream_text(text: &str) -> bool {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    for raw_line in SseLines::new(text) {
        if trim_json_whitespace(raw_line).is_empty() {
            continue;
        }
        return raw_line.starts_with(':')
            || raw_line.starts_with("id:")
            || raw_line == "id"
            || raw_line.starts_with("retry:")
            || raw_line == "retry"
            || raw_line.starts_with("event:")
            || raw_line == "event"
            || raw_line.starts_with("data:")
            || raw_line == "data";
    }
    false
}

struct ResolvedEventDiscriminator {
    resolved_event_type: Option<String>,
    contradictory_event_type: bool,
    error_reason: Option<String>,
}

/// Resolves ONE authoritative event discriminator per event from the literal WHATWG SSE `event:`
/// name and JSON `"type"` field, rejecting contradictory explicit discriminators AND malformed
/// explicit JSON `"type"` values (non-string, null, or blank) before untyped shape recognition.
fn resolve_single_event_discriminator(
    val: &Value,
    sse_event_name: Option<&str>,
) -> ResolvedEventDiscriminator {
    let explicit_sse_event = sse_event_name.filter(|&name| name != "message");
    let raw_json_type_field = val.get("type");
    let ev_type = raw_json_type_field
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let malformed_json_type = raw_json_type_field.is_some() && ev_type.is_none();
    let ev_type_lower = ev_type.map(|s| s.to_ascii_lowercase());

    match (explicit_sse_event, raw_json_type_field) {
        (Some(sse_ev), Some(json_ty_val)) => {
            let matches_literal = ev_type.is_some_and(|s| s == sse_ev);
            if !matches_literal {
                ResolvedEventDiscriminator {
                    resolved_event_type: None,
                    contradictory_event_type: true,
                    error_reason: Some(format!(
                        "contradictory SSE event name {sse_ev:?} vs JSON type {json_ty_val}"
                    )),
                }
            } else {
                ResolvedEventDiscriminator {
                    resolved_event_type: Some(sse_ev.to_string()),
                    contradictory_event_type: false,
                    error_reason: None,
                }
            }
        }
        (Some(sse_ev), None) => ResolvedEventDiscriminator {
            resolved_event_type: Some(sse_ev.to_string()),
            contradictory_event_type: false,
            error_reason: None,
        },
        (None, Some(json_ty_val)) => {
            if malformed_json_type {
                ResolvedEventDiscriminator {
                    resolved_event_type: None,
                    contradictory_event_type: true,
                    error_reason: Some(format!(
                        "malformed JSON \"type\" discriminator ({json_ty_val})"
                    )),
                }
            } else {
                ResolvedEventDiscriminator {
                    resolved_event_type: ev_type_lower,
                    contradictory_event_type: false,
                    error_reason: None,
                }
            }
        }
        (None, None) => ResolvedEventDiscriminator {
            resolved_event_type: None,
            contradictory_event_type: false,
            error_reason: None,
        },
    }
}

fn classify_policy_event_meta(
    val: &Value,
    sse_event_name: Option<&str>,
    is_sse_event: bool,
) -> PolicyEventMeta {
    let disc = resolve_single_event_discriminator(val, sse_event_name);
    let is_recognized_output_event = val.as_object().is_some_and(|obj| {
        object_is_generation_envelope(
            obj,
            disc.resolved_event_type.as_deref(),
            disc.contradictory_event_type,
            is_sse_event,
            true,
        )
    });
    PolicyEventMeta {
        resolved_event_type: disc.resolved_event_type,
        is_recognized_output_event,
    }
}

fn emit_json_object_or_array_with_meta<F: FnMut(&PolicyEventMeta, &Value)>(
    val: &Value,
    f: &mut F,
) {
    match val {
        Value::Object(_) => {
            let meta = classify_policy_event_meta(val, None, false);
            f(&meta, val);
        }
        Value::Array(items) => {
            for item in items {
                emit_json_object_or_array_with_meta(item, f);
            }
        }
        _ => {}
    }
}

fn flush_policy_sse_buffer<F: FnMut(&PolicyEventMeta, &Value)>(
    sse_event_name: &mut Option<String>,
    sse_data_lines: &mut Vec<&str>,
    sse_event_bytes: &mut usize,
    f: &mut F,
) {
    if sse_data_lines.is_empty() {
        *sse_event_name = None;
        *sse_event_bytes = 0;
        return;
    }
    let pending_event_name = sse_event_name.take();
    let is_ordinary_sse_message_event =
        matches!(pending_event_name.as_deref(), None | Some("message"));
    let joined = sse_data_lines.join("\n");
    let payload = trim_json_whitespace(&joined);
    if !payload.is_empty()
        && !(payload == "[DONE]" && is_ordinary_sse_message_event)
        && let Ok(val) = parse_json_str_no_duplicate_keys(payload)
        && val.is_object()
    {
        let meta = classify_policy_event_meta(&val, pending_event_name.as_deref(), true);
        f(&meta, &val);
    }
    sse_data_lines.clear();
    *sse_event_bytes = 0;
}

fn scan_policy_ndjson_with_meta<F: FnMut(&PolicyEventMeta, &Value)>(strict_text: &str, f: &mut F) {
    for raw_line in ndjson_lines(strict_text) {
        if raw_line.contains('\r') {
            continue;
        }
        let trimmed_line = trim_json_whitespace(raw_line);
        if trimmed_line.is_empty() {
            continue;
        }
        if let Ok(val) = parse_json_str_no_duplicate_keys(trimmed_line)
            && val.is_object()
        {
            let meta = classify_policy_event_meta(&val, None, false);
            f(&meta, &val);
        }
    }
}

/// Scans RFC 7464 `application/json-seq` records (`0x1e` record separator, LF-terminated JSON
/// texts, bounded by [`MAX_JSON_SEQ_RECORDS`]), recursively visiting nested JSON arrays inside
/// each parsed record identically to [`ResponseBodyFraming::Json`].
fn scan_policy_json_seq_with_meta<F: FnMut(&PolicyEventMeta, &Value)>(
    strict_text: &str,
    f: &mut F,
) {
    let Some(rest) = strict_text.strip_prefix('\x1e') else {
        return;
    };
    let mut record_count = 0usize;
    for segment in rest.split('\x1e') {
        let Some(without_lf) = segment.strip_suffix('\n') else {
            continue;
        };
        let trimmed = trim_json_whitespace(without_lf);
        if trimmed.is_empty() {
            continue;
        }
        if record_count >= MAX_JSON_SEQ_RECORDS {
            break;
        }
        record_count += 1;
        if let Ok(val) = parse_json_str_no_duplicate_keys(trimmed) {
            emit_json_object_or_array_with_meta(&val, f);
        }
    }
}

/// Shared policy-aligned event iterator over `response_body` yielding BOTH resolved event metadata
/// ([`PolicyEventMeta`]: resolved SSE/JSON discriminator + recognized provider output-event
/// classification, `[R11-Pol-H4]`) and each parsed JSON object:
/// - Strips at most one optional leading UTF-8 BOM.
/// - `Json`: strict UTF-8 + RFC 8259 ASCII JSON whitespace + single strict JSON parse (recursively
///   unwrapping JSON arrays).
/// - `Sse`: WHATWG EventSource column-0 `event:`/`data:` accumulation (rejecting indented
///   `  data:`), strict empty-line dispatch (never dispatching on whitespace-only lines or trailing
///   EOF data), parsing each dispatched payload once as a JSON object (no JSON array expansion).
/// - `Ndjson`: strict UTF-8 + LF/CRLF line splitting rejecting bare `\r` + RFC 8259 ASCII JSON
///   whitespace trimming + strict JSON object parse per record.
/// - `JsonSeq`: RFC 7464 `application/json-seq` (`0x1e` RS + LF-terminated JSON records, bounded
///   by [`MAX_JSON_SEQ_RECORDS`], recursively descending nested JSON arrays).
/// - `Auto`: attempts whole-document strict JSON first, then RFC 7464 `0x1e` JSON-seq, then sticky
///   SSE vs strict NDJSON framing.
pub fn for_each_policy_event_json_with_meta<F: FnMut(&PolicyEventMeta, &Value)>(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    mut f: F,
) {
    if response_body.is_empty() {
        return;
    }

    let body_no_bom = response_body
        .strip_prefix(b"\xef\xbb\xbf")
        .unwrap_or(response_body);
    let strict_utf8 = std::str::from_utf8(body_no_bom).ok();

    match framing {
        ResponseBodyFraming::Json => {
            if let Some(strict_text) = strict_utf8 {
                let trimmed = trim_json_whitespace(strict_text);
                if let Ok(val) = parse_json_str_no_duplicate_keys(trimmed) {
                    emit_json_object_or_array_with_meta(&val, &mut f);
                }
            }
        }
        ResponseBodyFraming::Ndjson => {
            if let Some(strict_text) = strict_utf8 {
                scan_policy_ndjson_with_meta(strict_text, &mut f);
            }
        }
        ResponseBodyFraming::JsonSeq => {
            if let Some(strict_text) = strict_utf8 {
                scan_policy_json_seq_with_meta(strict_text, &mut f);
            }
        }
        ResponseBodyFraming::Sse => {
            let stream_cow = match strict_utf8 {
                Some(s) => std::borrow::Cow::Borrowed(s),
                None => String::from_utf8_lossy(body_no_bom),
            };
            let mut sse_event_name: Option<String> = None;
            let mut sse_data_lines: Vec<&str> = Vec::new();
            let mut sse_event_bytes: usize = 0;

            for raw_line in SseLines::new(stream_cow.as_ref()) {
                if raw_line.is_empty() {
                    flush_policy_sse_buffer(
                        &mut sse_event_name,
                        &mut sse_data_lines,
                        &mut sse_event_bytes,
                        &mut f,
                    );
                    continue;
                }
                if let Some(rest) = raw_line.strip_prefix("event:") {
                    let ev_name = rest.strip_prefix(' ').unwrap_or(rest);
                    sse_event_name = (!ev_name.is_empty()).then(|| ev_name.to_string());
                    continue;
                }
                if raw_line == "event" {
                    sse_event_name = None;
                    continue;
                }
                if let Some(rest) = raw_line.strip_prefix("data:") {
                    let data_val = rest.strip_prefix(' ').unwrap_or(rest);
                    if push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, data_val)
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }
                if raw_line == "data"
                    && push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, "").is_err()
                {
                    return;
                }
            }
        }
        ResponseBodyFraming::Auto => {
            if let Some(strict_text) = strict_utf8 {
                let trimmed = trim_json_whitespace(strict_text);
                match parse_json_str_no_duplicate_keys(trimmed) {
                    Ok(val) => {
                        emit_json_object_or_array_with_meta(&val, &mut f);
                        return;
                    }
                    Err(err) if is_strict_json_security_error(&err) => return,
                    Err(_) => {}
                }
                if strict_text.starts_with('\x1e') {
                    scan_policy_json_seq_with_meta(strict_text, &mut f);
                    return;
                }
            }

            let stream_cow = match strict_utf8 {
                Some(s) => std::borrow::Cow::Borrowed(s),
                None => String::from_utf8_lossy(body_no_bom),
            };
            let mut sse_event_name: Option<String> = None;
            let mut sse_data_lines: Vec<&str> = Vec::new();
            let mut sse_event_bytes: usize = 0;
            let mut saw_sse_framing = false;

            for raw_line in SseLines::new(stream_cow.as_ref()) {
                if raw_line.is_empty() {
                    flush_policy_sse_buffer(
                        &mut sse_event_name,
                        &mut sse_data_lines,
                        &mut sse_event_bytes,
                        &mut f,
                    );
                    continue;
                }
                let trimmed_line = trim_json_whitespace(raw_line);
                if trimmed_line.is_empty() {
                    continue;
                }
                if let Some(rest) = raw_line.strip_prefix("event:") {
                    saw_sse_framing = true;
                    let ev_name = rest.strip_prefix(' ').unwrap_or(rest);
                    sse_event_name = (!ev_name.is_empty()).then(|| ev_name.to_string());
                    continue;
                }
                if raw_line == "event" {
                    saw_sse_framing = true;
                    sse_event_name = None;
                    continue;
                }
                if raw_line.starts_with(':')
                    || raw_line.starts_with("id:")
                    || raw_line == "id"
                    || raw_line.starts_with("retry:")
                    || raw_line == "retry"
                {
                    saw_sse_framing = true;
                    continue;
                }
                if let Some(rest) = raw_line.strip_prefix("data:") {
                    saw_sse_framing = true;
                    let data_val = rest.strip_prefix(' ').unwrap_or(rest);
                    if push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, data_val)
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }
                if raw_line == "data" {
                    saw_sse_framing = true;
                    if push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, "").is_err() {
                        return;
                    }
                    continue;
                }
                if saw_sse_framing {
                    continue;
                }
                if trimmed_line.starts_with('{') || trimmed_line.starts_with('[') {
                    if let Some(strict_text) = strict_utf8 {
                        scan_policy_ndjson_with_meta(strict_text, &mut f);
                    }
                    break;
                }
            }
        }
    }
}

/// Thin backward-compatible wrapper around [`for_each_policy_event_json_with_meta`].
pub fn for_each_policy_event_json<F: FnMut(&Value)>(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    mut f: F,
) {
    for_each_policy_event_json_with_meta(response_body, framing, |_meta, val| f(val));
}

fn record_echoed_effort(echoed_effort: &mut Option<ReasoningEffort>, eff: ReasoningEffort) {
    *echoed_effort = Some(match *echoed_effort {
        Some(prev) => prev.min(eff),
        None => eff,
    });
}

fn is_non_empty_refusal_value(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        _ => true,
    }
}

fn check_responses_content_part_refusal(part: &Value, path_label: &str) -> Option<String> {
    let obj = part.as_object()?;
    if let Some(ty) = obj.get("type").and_then(Value::as_str).map(str::trim)
        && ty.eq_ignore_ascii_case("refusal")
    {
        return Some(format!("{path_label}/type={ty:?}"));
    }
    if let Some(ref_val) = obj.get("refusal")
        && is_non_empty_refusal_value(ref_val)
    {
        return Some(format!("{path_label}/refusal non-empty refusal"));
    }
    None
}

fn check_sse_refusal_json(val: &Value, sse_event_name: Option<&str>) -> Option<String> {
    let ev_name = sse_event_name?;
    if ev_name == "response.refusal.done" {
        match val {
            Value::Object(map) => {
                if map.get("refusal").is_some_and(is_non_empty_refusal_value) {
                    return Some(format!("SSE event={ev_name:?} non-empty refusal"));
                }
            }
            other if is_non_empty_refusal_value(other) => {
                return Some(format!("SSE event={ev_name:?} non-empty refusal"));
            }
            _ => {}
        }
    } else if ev_name == "response.refusal.delta" {
        match val {
            Value::Object(map) => {
                if map.get("delta").is_some_and(is_non_empty_refusal_value) {
                    return Some(format!("SSE event={ev_name:?} non-empty refusal delta"));
                }
            }
            other if is_non_empty_refusal_value(other) => {
                return Some(format!("SSE event={ev_name:?} non-empty refusal delta"));
            }
            _ => {}
        }
    }
    None
}

fn is_json_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\r' | '\n')
}

fn trim_json_whitespace(s: &str) -> &str {
    s.trim_matches(is_json_whitespace)
}

fn extract_non_empty_json_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Unified classifier for OpenAI Responses API streaming event types (`response.*`).
///
/// Used for BOTH generation-envelope recognition AND lifecycle/terminal-completion enforcement so
/// ANY `response.*` streaming event (including `response.file_search_call.*`,
/// `response.web_search_call.*`, `response.code_interpreter_call*`, `response.mcp_call*`,
/// `response.image_generation_call.*`, `response.custom_tool_call*`, etc.) that can establish
/// generation ALSO activates `saw_openai_responses_lifecycle` and requires `response.completed` or
/// `response.done`.
fn is_openai_responses_streaming_event(ty_lower: &str) -> bool {
    ty_lower.starts_with("response.")
        && ty_lower.len() > "response.".len()
        && !matches!(
            ty_lower,
            "response.compaction"
                | "response.input_tokens"
                | "response.failed"
                | "response.incomplete"
        )
}

fn is_anthropic_streaming_event(ty_lower: &str) -> bool {
    matches!(
        ty_lower,
        "message_start"
            | "message_delta"
            | "message_stop"
            | "content_block_start"
            | "content_block_delta"
            | "content_block_stop"
    )
}

fn is_disallowed_non_generation_object_type(obj: &serde_json::Map<String, Value>) -> bool {
    if let Some(obj_val) = obj.get("object")
        && !obj_val.is_null()
    {
        return !obj_val.as_str().is_some_and(|o| {
            let trimmed = o.trim();
            trimmed.eq_ignore_ascii_case("chat.completion")
                || trimmed.eq_ignore_ascii_case("chat.completion.chunk")
                || trimmed.eq_ignore_ascii_case("text_completion")
                || trimmed.eq_ignore_ascii_case("response")
        });
    }
    false
}

/// Returns `true` when an OpenAI Responses `output` array is non-empty, contains at least one
/// `"compaction"` / `"compaction_summary"` item, and contains NO assistant message / text / tool
/// call items (only compaction and optional reasoning items).
fn is_compaction_only_output(items: &[Value]) -> bool {
    if items.is_empty() {
        return false;
    }
    let mut saw_compaction = false;
    for item in items {
        match item_type_lowercase(item).as_deref() {
            Some("compaction" | "compaction_summary") => {
                saw_compaction = true;
            }
            Some("reasoning") => {}
            _ => return false,
        }
    }
    saw_compaction
}

fn is_non_empty_trimmed_str_field(obj: &serde_json::Map<String, Value>, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
}

fn is_non_empty_object_field(obj: &serde_json::Map<String, Value>, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty())
}

fn is_non_empty_text_item_or_array(v: &Value) -> bool {
    match v {
        Value::String(s) => !s.trim().is_empty(),
        Value::Array(items) => {
            !items.is_empty()
                && items.iter().any(|el| {
                    el.as_str().is_some_and(|s| !s.trim().is_empty())
                        || el.as_object().is_some_and(|m| {
                            is_non_empty_trimmed_str_field(m, "text")
                                || is_non_empty_trimmed_str_field(m, "summary")
                        })
                })
        }
        _ => false,
    }
}

/// Returns `true` iff `part` is a structurally valid, non-empty content part inside an OpenAI
/// Responses `message` item (`[R11-Pol-H2]`). Rejects empty `{}` and blank-payload parts.
fn is_valid_openai_response_message_content_part(part: &Value) -> bool {
    let Some(obj) = part.as_object() else {
        return false;
    };
    if obj.is_empty() {
        return false;
    }
    match obj.get("type") {
        None | Some(Value::Null) => obj
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        Some(Value::String(ty)) => match ty.trim().to_ascii_lowercase().as_str() {
            "output_text" | "text" => obj
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()),
            "refusal" => is_non_empty_trimmed_str_field(obj, "refusal"),
            "output_audio" | "audio" => {
                is_non_empty_trimmed_str_field(obj, "data")
                    || is_non_empty_trimmed_str_field(obj, "transcript")
                    || obj.get("audio").and_then(Value::as_object).is_some_and(|a| {
                        is_non_empty_trimmed_str_field(a, "data")
                            || is_non_empty_trimmed_str_field(a, "transcript")
                            || is_non_empty_trimmed_str_field(a, "id")
                    })
            }
            "output_image" | "image" | "image_url" => {
                is_non_empty_trimmed_str_field(obj, "image_url")
                    || is_non_empty_trimmed_str_field(obj, "url")
                    || is_non_empty_trimmed_str_field(obj, "data")
                    || is_non_empty_trimmed_str_field(obj, "file_id")
                    || obj
                        .get("image_url")
                        .and_then(Value::as_object)
                        .is_some_and(|im| is_non_empty_trimmed_str_field(im, "url"))
            }
            "output_file" | "file" => {
                is_non_empty_trimmed_str_field(obj, "file_id")
                    || is_non_empty_trimmed_str_field(obj, "file_data")
                    || is_non_empty_trimmed_str_field(obj, "filename")
                    || is_non_empty_trimmed_str_field(obj, "url")
            }
            _ => false,
        },
        Some(_) => false,
    }
}

/// Returns `true` iff `item` is a structurally valid, non-empty OpenAI Responses API output item
/// carrying the required payload fields for its declared `type` (`[R10-Pol-H5 / R11-Pol-H2]`).
/// Rejects empty `{}`, message arrays containing empty `{}` content parts, and bare type-only
/// items such as `{"type": "function_call"}` or `{"type": "reasoning"}`.
fn is_valid_openai_response_output_item(item: &Value) -> bool {
    let Some(obj) = item.as_object() else {
        return false;
    };
    let Some(ty) = obj
        .get("type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    match ty.to_ascii_lowercase().as_str() {
        "message" => {
            if has_explicit_non_assistant_role(obj) {
                return false;
            }
            match obj.get("content") {
                Some(Value::Array(parts)) => {
                    !parts.is_empty()
                        && parts
                            .iter()
                            .all(|p| p.as_object().is_some_and(|m| !m.is_empty()))
                        && parts.iter().any(is_valid_openai_response_message_content_part)
                }
                Some(Value::String(s)) => !s.is_empty(),
                _ => false,
            }
        }
        "function_call" => {
            is_non_empty_trimmed_str_field(obj, "name")
                && is_non_empty_trimmed_str_field(obj, "call_id")
                && obj.get("arguments").is_some_and(Value::is_string)
        }
        "custom_tool_call" => {
            is_non_empty_trimmed_str_field(obj, "name")
                && is_non_empty_trimmed_str_field(obj, "call_id")
                && obj.get("input").is_some_and(|v| !v.is_null())
        }
        "reasoning" => {
            obj.get("summary")
                .is_some_and(is_non_empty_text_item_or_array)
                || obj
                    .get("content")
                    .is_some_and(is_non_empty_text_item_or_array)
                || is_non_empty_trimmed_str_field(obj, "encrypted_content")
        }
        "code_interpreter_call" => {
            is_non_empty_trimmed_str_field(obj, "code")
                || obj.get("outputs").and_then(Value::as_array).is_some_and(|arr| {
                    !arr.is_empty()
                        && arr
                            .iter()
                            .any(|o| !o.is_null() && o.as_object().is_none_or(|m| !m.is_empty()))
                })
        }
        "file_search_call" => {
            obj.get("queries").and_then(Value::as_array).is_some_and(|arr| {
                arr.iter()
                    .any(|q| q.as_str().is_some_and(|s| !s.trim().is_empty()))
            }) || obj
                .get("results")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|r| r.as_object().is_some_and(|m| !m.is_empty()))
                })
        }
        "web_search_call" => {
            is_non_empty_object_field(obj, "action")
                || is_non_empty_trimmed_str_field(obj, "query")
                || is_non_empty_trimmed_str_field(obj, "url")
        }
        "computer_call" | "local_shell_call" | "shell_call" => {
            is_non_empty_trimmed_str_field(obj, "call_id")
                && is_non_empty_object_field(obj, "action")
        }
        "apply_patch_call" => {
            is_non_empty_trimmed_str_field(obj, "call_id")
                && is_non_empty_object_field(obj, "operation")
        }
        "mcp_call" => {
            is_non_empty_trimmed_str_field(obj, "name")
                && (obj.get("arguments").is_some_and(Value::is_string)
                    || obj.get("output").is_some_and(|v| !v.is_null())
                    || obj.get("error").is_some_and(|v| !v.is_null()))
        }
        "mcp_approval_request" => {
            is_non_empty_trimmed_str_field(obj, "name")
                && obj
                    .get("arguments")
                    .is_some_and(|v| v.is_string() || v.as_object().is_some_and(|m| !m.is_empty()))
        }
        "image_generation_call" => is_non_empty_trimmed_str_field(obj, "result"),
        _ => false,
    }
}

/// Validates any supplied `"status"` field on a terminal OpenAI Responses object (`[R10-Pol-M5]`):
/// absent or `null` is permitted; any non-null value MUST be the string `"completed"` (ASCII
/// case-insensitive trimmed).
fn openai_response_object_has_valid_terminal_status(
    sub: &serde_json::Map<String, Value>,
) -> bool {
    match sub.get("status") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.trim().eq_ignore_ascii_case("completed"),
        Some(_) => false,
    }
}

/// Returns `true` iff `obj` carries an explicit non-null `"role"` field whose value is NOT
/// `"assistant"` (e.g. `"user"`, `"system"`, blank string, or non-string) (`[R10-Pol-H6]`).
fn has_explicit_non_assistant_role(obj: &serde_json::Map<String, Value>) -> bool {
    match obj.get("role") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.trim().eq_ignore_ascii_case("assistant"),
        Some(_) => true,
    }
}

fn anthropic_message_start_has_invalid_role(obj: &serde_json::Map<String, Value>) -> bool {
    has_explicit_non_assistant_role(obj)
        || obj
            .get("message")
            .and_then(Value::as_object)
            .is_some_and(has_explicit_non_assistant_role)
}

/// Returns `true` iff a Chat Completions choice carries a malformed `message`/`delta` field or an
/// explicit non-assistant `role` (`[R11-Pol-M2]`). Omitted or `null` `role` remains valid.
fn chat_choice_has_invalid_role(choice_obj: &serde_json::Map<String, Value>) -> bool {
    for field in ["message", "delta"] {
        if let Some(sub_val) = choice_obj.get(field) {
            match sub_val {
                Value::Null => {}
                Value::Object(sub_obj) => {
                    if has_explicit_non_assistant_role(sub_obj) {
                        return true;
                    }
                }
                _ => return true,
            }
        }
    }
    false
}

fn is_valid_anthropic_legacy_completion_envelope(
    obj: &serde_json::Map<String, Value>,
    is_sse_event: bool,
) -> bool {
    obj.get("object").is_none_or(Value::is_null)
        && !has_explicit_non_assistant_role(obj)
        && obj.get("choices").is_none()
        && obj.get("candidates").is_none()
        && obj.get("output").is_none()
        && obj.get("output_text").is_none()
        && if is_sse_event {
            obj.get("completion").is_some_and(Value::is_string)
        } else {
            obj.get("stop_reason")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        }
}

/// Unified OpenAI Responses output predicate (`[R9-Pol-H3 / R10-Pol-H5]`) shared across
/// `response.completed` / `response.done`, top-level non-streaming response objects, and depth-1
/// `/response` wrappers.
///
/// - Rejects non-array/non-null `output`, empty `{}` or non-object `output` items, arrays lacking
///   any structurally valid provider output item, compaction-only `output`, and non-string/non-null
///   `output_text`.
/// - Requires non-empty structurally valid `output` items OR non-empty `output_text` string on all
///   normal turns; permits empty/absent output ONLY when `allow_empty_warmup_output` is `true`.
fn openai_response_object_has_valid_output(
    sub: &serde_json::Map<String, Value>,
    allow_empty_warmup_output: bool,
) -> bool {
    let has_non_empty_output = match sub.get("output") {
        None | Some(Value::Null) => false,
        Some(Value::Array(items)) => {
            if is_compaction_only_output(items) {
                return false;
            }
            if !items.is_empty() {
                if !items
                    .iter()
                    .all(|v| v.as_object().is_some_and(|m| !m.is_empty()))
                {
                    return false;
                }
                if !items.iter().any(is_valid_openai_response_output_item) {
                    return false;
                }
                true
            } else {
                false
            }
        }
        Some(_) => return false,
    };

    let has_non_empty_output_text = match sub.get("output_text") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => return false,
    };

    has_non_empty_output || has_non_empty_output_text || allow_empty_warmup_output
}

/// Validates an OpenAI Responses object directly (both the nested `response` object of a
/// `response.completed` / `response.done` event and standalone top-level / depth-1 wrapped
/// response objects).
///
/// - Rejects missing, empty, disallowed-`object`, compaction-only, non-null `incomplete_details`
///   (`[R9-Pol-H4]`), invalid/unknown terminal `status` (`[R10-Pol-M5]`), or cross-protocol
///   (`choices` / `candidates` / `stop_reason`) objects.
/// - Enforces [`openai_response_object_has_valid_output`] (`[R9-Pol-H3 / R10-Pol-H5]`): non-empty
///   structurally valid `output` items or non-empty `output_text` on all normal turns;
///   empty/absent output ONLY when `allow_empty_warmup_output` is explicitly `true`.
fn openai_response_object_is_valid_terminal(
    sub: &serde_json::Map<String, Value>,
    allow_empty_warmup_output: bool,
) -> bool {
    if sub.is_empty()
        || is_disallowed_non_generation_object_type(sub)
        || sub.contains_key("choices")
        || sub.contains_key("candidates")
        || sub.contains_key("stop_reason")
        || sub.get("incomplete_details").is_some_and(|v| !v.is_null())
        || !openai_response_object_has_valid_terminal_status(sub)
    {
        return false;
    }
    openai_response_object_has_valid_output(sub, allow_empty_warmup_output)
}

fn openai_completed_event_has_valid_response(
    obj: &serde_json::Map<String, Value>,
    allow_empty_warmup_output: bool,
) -> bool {
    obj.get("response")
        .and_then(Value::as_object)
        .is_some_and(|sub| openai_response_object_is_valid_terminal(sub, allow_empty_warmup_output))
}

fn has_openai_response_envelope_keys(obj: &serde_json::Map<String, Value>) -> bool {
    obj.get("object")
        .and_then(Value::as_str)
        .is_some_and(|o| o.trim().eq_ignore_ascii_case("response"))
        || obj.get("output").is_some_and(|v| !v.is_null())
        || obj.get("output_text").is_some_and(|v| !v.is_null())
}

/// Recognizes whether a single parsed provider response object is a valid generation envelope,
/// inspecting ONLY the exact object paths validated by [`inspect_response_value`] (NO arbitrary
/// recursive credit into nested `response` or `message` objects, NO user-role envelopes
/// `[R9-Pol-H2 / R10-Pol-H6]`, NO standalone Anthropic `message` inside SSE `[R10-Pol-H7]`,
/// unified structurally valid output `[R9-Pol-H3 / R10-Pol-H5]`, and single resolved event
/// discriminator `[R9-Pol-M3 / R10-Pol-M4]`).
fn object_is_generation_envelope(
    obj: &serde_json::Map<String, Value>,
    resolved_ev: Option<&str>,
    contradictory_event_type: bool,
    is_sse_event: bool,
    allow_empty_warmup_output: bool,
) -> bool {
    if contradictory_event_type || is_disallowed_non_generation_object_type(obj) {
        return false;
    }
    if obj
        .get("output")
        .and_then(Value::as_array)
        .is_some_and(|items| is_compaction_only_output(items))
    {
        return false;
    }
    if let Some(Value::Object(sub)) = obj.get("response")
        && (is_disallowed_non_generation_object_type(sub)
            || sub
                .get("output")
                .and_then(Value::as_array)
                .is_some_and(|items| is_compaction_only_output(items)))
    {
        return false;
    }
    if let Some(ev) = resolved_ev {
        if matches!(
            ev,
            "response.compaction"
                | "response.input_tokens"
                | "error"
                | "response.failed"
                | "response.incomplete"
        ) {
            return false;
        }
        if ev == "message" {
            return !is_sse_event
                && obj.get("object").is_none_or(Value::is_null)
                && !has_explicit_non_assistant_role(obj);
        }
        if ev == "message_start" {
            return obj.get("object").is_none_or(Value::is_null)
                && !anthropic_message_start_has_invalid_role(obj);
        }
        if is_anthropic_streaming_event(ev) {
            return obj.get("object").is_none_or(Value::is_null);
        }
        if is_openai_responses_streaming_event(ev) {
            let valid_wrapper_obj = obj.get("object").is_none_or(|v| {
                v.is_null()
                    || v.as_str()
                        .is_some_and(|o| o.trim().eq_ignore_ascii_case("response"))
            });
            if !valid_wrapper_obj {
                return false;
            }
            if matches!(ev, "response.completed" | "response.done") {
                return openai_completed_event_has_valid_response(obj, allow_empty_warmup_output);
            }
            return true;
        }
        if ev == "completion" {
            return is_valid_anthropic_legacy_completion_envelope(obj, is_sse_event);
        }
        return false;
    }

    let obj_type_lower = obj
        .get("object")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());

    if obj
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            !items.is_empty()
                && items.iter().all(|c| {
                    c.as_object()
                        .is_some_and(|co| !chat_choice_has_invalid_role(co))
                })
        })
        && matches!(
            obj_type_lower.as_deref(),
            None | Some("chat.completion" | "chat.completion.chunk" | "text_completion")
        )
        && !obj.contains_key("candidates")
        && !obj.contains_key("output")
        && !obj.contains_key("output_text")
    {
        return true;
    }
    if obj_type_lower.is_none()
        && !obj.contains_key("choices")
        && obj
            .get("candidates")
            .and_then(Value::as_array)
            .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_object))
    {
        return true;
    }
    if has_openai_response_envelope_keys(obj)
        && openai_response_object_is_valid_terminal(obj, allow_empty_warmup_output)
    {
        return true;
    }
    if !is_sse_event
        && obj_type_lower.is_none()
        && !has_explicit_non_assistant_role(obj)
        && obj.get("completion").is_none_or(Value::is_null)
        && obj
            .get("stop_reason")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
    {
        return true;
    }
    // Minimal synthetic Anthropic block-array-only object (`{"content": [{"type": "text", ...}]}`
    // with no other keys, non-SSE only); arbitrary `{"role": "user", "content": "..."}` or
    // role/model-bearing objects without `type == "message"` / `stop_reason` are strictly
    // rejected (`[R9-Pol-H2 / R10-Pol-H6 / R10-Pol-H7]`).
    if !is_sse_event
        && obj.len() == 1
        && let Some(Value::Array(items)) = obj.get("content")
        && !items.is_empty()
        && items.iter().all(|item| {
            item.as_object()
                .and_then(|m| m.get("type"))
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|t| {
                    !t.is_empty()
                        && !t.eq_ignore_ascii_case("input_text")
                        && !t.eq_ignore_ascii_case("input_image")
                        && !t.eq_ignore_ascii_case("input_file")
                        && !t.eq_ignore_ascii_case("tool_result")
                        && !t.eq_ignore_ascii_case("effort")
                        && !t.eq_ignore_ascii_case("tool_addition")
                })
        })
    {
        return true;
    }
    // Depth-1 `response` wrapper: ONLY recognize Google Cloud Code PA `/response/candidates` and
    // OpenAI Responses `/response/(output|output_text)` — the exact nested shapes validated by
    // `inspect_response_value` (NEVER nested `choices`, `stop_reason`, or deeper envelopes!).
    if let Some(Value::Object(sub)) = obj.get("response") {
        if obj_type_lower.is_none()
            && sub.get("object").is_none_or(Value::is_null)
            && !sub.contains_key("choices")
            && sub
                .get("candidates")
                .and_then(Value::as_array)
                .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_object))
        {
            return true;
        }
        if has_openai_response_envelope_keys(sub)
            && openai_response_object_is_valid_terminal(sub, allow_empty_warmup_output)
        {
            return true;
        }
    }
    false
}

/// Returns the authoritative serving-model JSON pointer(s) for a recognized provider generation or
/// lifecycle event (`[R9-Pol-H1 / R10-Pol-H6 / R10-Pol-H7]`).
///
/// Unrelated SSE metadata/custom events (e.g. `ping`, `codex.rate_limits`, custom JSON objects),
/// non-assistant Anthropic messages, standalone `message` inside SSE, and contradictory events
/// return `&[]`, so they can NEVER populate `info.raw_model` for a separate model-less generation
/// event while remaining scanned non-authoritatively for conflicting/malformed/downgraded model
/// observations.
fn authoritative_response_model_pointers(
    obj: &serde_json::Map<String, Value>,
    resolved_ev: Option<&str>,
    contradictory_event_type: bool,
    is_sse_event: bool,
    allow_empty_warmup_output: bool,
) -> &'static [&'static str] {
    if contradictory_event_type || is_disallowed_non_generation_object_type(obj) {
        return &[];
    }
    if let Some(ev) = resolved_ev {
        return match ev {
            "message_start"
                if obj.get("object").is_none_or(Value::is_null)
                    && !anthropic_message_start_has_invalid_role(obj) =>
            {
                &["/message/model"]
            }
            "message"
                if !is_sse_event
                    && obj.get("object").is_none_or(Value::is_null)
                    && !has_explicit_non_assistant_role(obj) =>
            {
                &["/model"]
            }
            "completion" if is_valid_anthropic_legacy_completion_envelope(obj, is_sse_event) => {
                &["/model"]
            }
            "response.created" | "response.in_progress" | "response.queued"
                if obj.get("object").is_none_or(|v| {
                    v.is_null()
                        || v.as_str()
                            .is_some_and(|o| o.trim().eq_ignore_ascii_case("response"))
                }) =>
            {
                &["/response/model"]
            }
            "response.completed" | "response.done"
                if obj.get("object").is_none_or(|v| {
                    v.is_null()
                        || v.as_str()
                            .is_some_and(|o| o.trim().eq_ignore_ascii_case("response"))
                }) && openai_completed_event_has_valid_response(obj, allow_empty_warmup_output) =>
            {
                &["/response/model"]
            }
            _ => &[],
        };
    }

    let obj_type_lower = obj
        .get("object")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());

    if obj
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            !items.is_empty()
                && items.iter().all(|c| {
                    c.as_object()
                        .is_some_and(|co| !chat_choice_has_invalid_role(co))
                })
        })
        && matches!(
            obj_type_lower.as_deref(),
            None | Some("chat.completion" | "chat.completion.chunk" | "text_completion")
        )
        && !obj.contains_key("candidates")
        && !obj.contains_key("output")
        && !obj.contains_key("output_text")
    {
        return &["/model"];
    }
    if obj_type_lower.is_none()
        && !obj.contains_key("choices")
        && obj
            .get("candidates")
            .and_then(Value::as_array)
            .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_object))
    {
        return &["/modelVersion"];
    }
    if let Some(Value::Object(sub)) = obj.get("response") {
        if obj_type_lower.is_none()
            && !is_disallowed_non_generation_object_type(sub)
            && sub.get("object").is_none_or(Value::is_null)
            && !sub.contains_key("choices")
            && sub
                .get("candidates")
                .and_then(Value::as_array)
                .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_object))
        {
            return &["/response/modelVersion"];
        }
        if has_openai_response_envelope_keys(sub)
            && openai_response_object_is_valid_terminal(sub, allow_empty_warmup_output)
        {
            return &["/response/model"];
        }
    }
    if has_openai_response_envelope_keys(obj)
        && openai_response_object_is_valid_terminal(obj, allow_empty_warmup_output)
    {
        return &["/model"];
    }
    if !is_sse_event
        && obj_type_lower.is_none()
        && !has_explicit_non_assistant_role(obj)
        && obj.get("completion").is_none_or(Value::is_null)
        && obj
            .get("stop_reason")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
    {
        return &["/model"];
    }
    &[]
}

#[derive(Clone, Copy, Default)]
struct AuthoritativeEffortPointers {
    effort: &'static [&'static str],
    disabled_object: &'static [&'static str],
    thinking_type: &'static [&'static str],
    thinking_budget: &'static [&'static str],
    google_thinking_level: &'static [&'static str],
    google_thinking_budget: &'static [&'static str],
}

/// Returns the authoritative server-echoed reasoning-effort pointer set scoped strictly to the
/// recognized provider and event kind (`[R11-Pol-M8]`).
///
/// Cross-provider fields (e.g. Anthropic `/output_config/effort` attached to an OpenAI
/// `response.output_text.delta` event) are NEVER returned here and therefore NEVER populate
/// authoritative `echoed_effort`, while remaining scanned for `min_observed_effort` downgrades.
fn authoritative_response_effort_pointers(
    obj: &serde_json::Map<String, Value>,
    resolved_ev: Option<&str>,
    contradictory_event_type: bool,
    is_sse_event: bool,
    allow_empty_warmup_output: bool,
) -> AuthoritativeEffortPointers {
    const EMPTY: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &[],
        disabled_object: &[],
        thinking_type: &[],
        thinking_budget: &[],
        google_thinking_level: &[],
        google_thinking_budget: &[],
    };
    const OPENAI_NESTED_RESPONSE: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &["/response/reasoning/effort", "/response/reasoning_effort"],
        disabled_object: &["/response/reasoning"],
        thinking_type: &[],
        thinking_budget: &[],
        google_thinking_level: &[],
        google_thinking_budget: &[],
    };
    const OPENAI_TOP_LEVEL: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &["/reasoning/effort", "/reasoning_effort"],
        disabled_object: &["/reasoning"],
        thinking_type: &[],
        thinking_budget: &[],
        google_thinking_level: &[],
        google_thinking_budget: &[],
    };
    const ANTHROPIC_MESSAGE_START: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &["/message/output_config/effort"],
        disabled_object: &["/message/thinking"],
        thinking_type: &["/message/thinking/type"],
        thinking_budget: &["/message/thinking/budget_tokens"],
        google_thinking_level: &[],
        google_thinking_budget: &[],
    };
    const ANTHROPIC_TOP_LEVEL: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &["/output_config/effort"],
        disabled_object: &["/thinking"],
        thinking_type: &["/thinking/type"],
        thinking_budget: &["/thinking/budget_tokens"],
        google_thinking_level: &[],
        google_thinking_budget: &[],
    };
    const GOOGLE_TOP_LEVEL: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &[],
        disabled_object: &[
            "/thinkingConfig",
            "/thinking_config",
            "/generationConfig/thinkingConfig",
            "/generation_config/thinking_config",
        ],
        thinking_type: &[],
        thinking_budget: &[],
        google_thinking_level: &[
            "/thinkingConfig/thinkingLevel",
            "/thinking_config/thinking_level",
            "/thinkingConfig/thinking_level",
            "/thinking_config/thinkingLevel",
            "/generationConfig/thinkingConfig/thinkingLevel",
            "/generation_config/thinking_config/thinking_level",
            "/generationConfig/thinkingConfig/thinking_level",
            "/generation_config/thinking_config/thinkingLevel",
        ],
        google_thinking_budget: &[
            "/thinkingConfig/thinkingBudget",
            "/thinking_config/thinking_budget",
            "/thinkingConfig/thinking_budget",
            "/thinking_config/thinkingBudget",
            "/generationConfig/thinkingConfig/thinkingBudget",
            "/generation_config/thinking_config/thinking_budget",
            "/generationConfig/thinkingConfig/thinking_budget",
            "/generation_config/thinking_config/thinkingBudget",
        ],
    };
    const GOOGLE_NESTED_RESPONSE: AuthoritativeEffortPointers = AuthoritativeEffortPointers {
        effort: &[],
        disabled_object: &[
            "/response/thinkingConfig",
            "/response/thinking_config",
            "/response/generationConfig/thinkingConfig",
            "/response/generation_config/thinking_config",
        ],
        thinking_type: &[],
        thinking_budget: &[],
        google_thinking_level: &[
            "/response/thinkingConfig/thinkingLevel",
            "/response/thinking_config/thinking_level",
            "/response/thinkingConfig/thinking_level",
            "/response/thinking_config/thinkingLevel",
            "/response/generationConfig/thinkingConfig/thinkingLevel",
            "/response/generation_config/thinking_config/thinking_level",
            "/response/generationConfig/thinkingConfig/thinking_level",
            "/response/generation_config/thinking_config/thinkingLevel",
        ],
        google_thinking_budget: &[
            "/response/thinkingConfig/thinkingBudget",
            "/response/thinking_config/thinking_budget",
            "/response/thinkingConfig/thinking_budget",
            "/response/thinking_config/thinkingBudget",
            "/response/generationConfig/thinkingConfig/thinkingBudget",
            "/response/generation_config/thinking_config/thinking_budget",
            "/response/generationConfig/thinkingConfig/thinking_budget",
            "/response/generation_config/thinking_config/thinkingBudget",
        ],
    };

    if contradictory_event_type || is_disallowed_non_generation_object_type(obj) {
        return EMPTY;
    }
    if let Some(ev) = resolved_ev {
        return match ev {
            "message_start"
                if obj.get("object").is_none_or(Value::is_null)
                    && !anthropic_message_start_has_invalid_role(obj) =>
            {
                ANTHROPIC_MESSAGE_START
            }
            "message"
                if !is_sse_event
                    && obj.get("object").is_none_or(Value::is_null)
                    && !has_explicit_non_assistant_role(obj) =>
            {
                ANTHROPIC_TOP_LEVEL
            }
            "response.created" | "response.in_progress" | "response.queued"
                if obj.get("object").is_none_or(|v| {
                    v.is_null()
                        || v.as_str()
                            .is_some_and(|o| o.trim().eq_ignore_ascii_case("response"))
                }) =>
            {
                OPENAI_NESTED_RESPONSE
            }
            "response.completed" | "response.done"
                if obj.get("object").is_none_or(|v| {
                    v.is_null()
                        || v.as_str()
                            .is_some_and(|o| o.trim().eq_ignore_ascii_case("response"))
                }) && openai_completed_event_has_valid_response(obj, allow_empty_warmup_output) =>
            {
                OPENAI_NESTED_RESPONSE
            }
            _ => EMPTY,
        };
    }

    let obj_type_lower = obj
        .get("object")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());

    if obj
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            !items.is_empty()
                && items.iter().all(|c| {
                    c.as_object()
                        .is_some_and(|co| !chat_choice_has_invalid_role(co))
                })
        })
        && matches!(
            obj_type_lower.as_deref(),
            None | Some("chat.completion" | "chat.completion.chunk" | "text_completion")
        )
        && !obj.contains_key("candidates")
        && !obj.contains_key("output")
        && !obj.contains_key("output_text")
    {
        return OPENAI_TOP_LEVEL;
    }
    if obj_type_lower.is_none()
        && !obj.contains_key("choices")
        && obj
            .get("candidates")
            .and_then(Value::as_array)
            .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_object))
    {
        return GOOGLE_TOP_LEVEL;
    }
    if let Some(Value::Object(sub)) = obj.get("response") {
        if obj_type_lower.is_none()
            && !is_disallowed_non_generation_object_type(sub)
            && sub.get("object").is_none_or(Value::is_null)
            && !sub.contains_key("choices")
            && sub
                .get("candidates")
                .and_then(Value::as_array)
                .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_object))
        {
            return GOOGLE_NESTED_RESPONSE;
        }
        if has_openai_response_envelope_keys(sub)
            && openai_response_object_is_valid_terminal(sub, allow_empty_warmup_output)
        {
            return OPENAI_NESTED_RESPONSE;
        }
    }
    if has_openai_response_envelope_keys(obj)
        && openai_response_object_is_valid_terminal(obj, allow_empty_warmup_output)
    {
        return OPENAI_TOP_LEVEL;
    }
    if !is_sse_event
        && obj_type_lower.is_none()
        && !has_explicit_non_assistant_role(obj)
        && obj.get("completion").is_none_or(Value::is_null)
        && obj
            .get("stop_reason")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
    {
        return ANTHROPIC_TOP_LEVEL;
    }
    EMPTY
}

fn extract_bounded_item_index(
    item: &serde_json::Map<String, Value>,
    fallback_pos: usize,
    label: &str,
) -> std::result::Result<u32, String> {
    let idx_u64 = match item.get("index") {
        None | Some(Value::Null) => fallback_pos as u64,
        Some(v) => match v.as_u64() {
            Some(u) => u,
            None => {
                return Err(format!("invalid non-negative integer {label} index: {v}"));
            }
        },
    };
    if idx_u64 >= MAX_TRACKED_CHOICE_CANDIDATE_INDICES {
        return Err(format!(
            "{label} index {idx_u64} exceeds maximum tracked index ({MAX_TRACKED_CHOICE_CANDIDATE_INDICES})"
        ));
    }
    Ok(idx_u64 as u32)
}

fn inspect_serving_model_value(
    val: Option<&Value>,
    state: &mut ResponseScanState,
    label: &str,
    update_primary: bool,
) -> Result<bool> {
    match val {
        None | Some(Value::Null) => Ok(false),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                state.record_malformed_model(s);
                Ok(false)
            } else {
                state.record_observed_model(trimmed, update_primary);
                Ok(true)
            }
        }
        Some(other) => {
            bail!("POLICY_REJECTED: invalid non-string serving model at {label}: {other}")
        }
    }
}

fn inspect_anthropic_fallback_block(
    block: &Value,
    state: &mut ResponseScanState,
    path_label: &str,
) -> Result<()> {
    let Some(obj) = block.as_object() else {
        return Ok(());
    };
    let is_fallback = obj
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("fallback"));
    if is_fallback {
        for key in ["model", "fallback_model"] {
            inspect_serving_model_value(
                obj.get(key),
                state,
                &format!("{path_label}/{key}"),
                false,
            )?;
        }
        for sub_ptr in ["/message/model", "/from/model", "/to/model"] {
            inspect_serving_model_value(
                block.pointer(sub_ptr),
                state,
                &format!("{path_label}{sub_ptr}"),
                false,
            )?;
        }
    } else {
        inspect_serving_model_value(
            obj.get("fallback_model"),
            state,
            &format!("{path_label}/fallback_model"),
            false,
        )?;
    }
    Ok(())
}

fn inspect_response_value(
    val: &Value,
    sse_event_name: Option<&str>,
    state: &mut ResponseScanState,
    is_sse_event: bool,
    allow_empty_warmup_output: bool,
) -> Result<()> {
    // [R9-Pol-M3 / R10-Pol-M4 / R11-Pol-H4] Resolve ONE authoritative event type per event via
    // the shared discriminator helper.
    let ev_type = val
        .get("type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let disc = resolve_single_event_discriminator(val, sse_event_name);
    let contradictory_event_type = disc.contradictory_event_type;
    if state.error_event.is_none()
        && let Some(err_msg) = disc.error_reason
    {
        state.error_event = Some(err_msg);
    }
    let resolved_ev = disc.resolved_event_type.as_deref();

    let mut is_recognized_gen_envelope = false;
    if let Some(obj) = val.as_object() {
        state.parsed_json_events = state.parsed_json_events.saturating_add(1);
        if object_is_generation_envelope(
            obj,
            resolved_ev,
            contradictory_event_type,
            is_sse_event,
            allow_empty_warmup_output,
        ) {
            state.saw_generation_envelope = true;
            is_recognized_gen_envelope = true;
        }
        if state.error_event.is_none() {
            for ptr in ["/object", "/response/object"] {
                if val
                    .pointer(ptr)
                    .and_then(Value::as_str)
                    .is_some_and(|o| o.trim().eq_ignore_ascii_case("response.compaction"))
                {
                    state.error_event = Some(format!(
                        "{ptr}=\"response.compaction\" is not a generation response"
                    ));
                    break;
                }
            }
        }
    }

    // Any subsequent JSON event invalidates an earlier `[DONE]` sentinel so a previous
    // response's `[DONE]` can never complete a later response.
    if state.saw_sse_done {
        state.saw_sse_done = false;
    }

    let obj_type_lower = val
        .get("object")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    let is_completed_event = matches!(resolved_ev, Some("response.completed" | "response.done"));

    // Anthropic per-message streaming & non-streaming lifecycle / single-response ID tracking,
    // plus separate Anthropic legacy `/v1/complete` lifecycle tracking (`[R11-Pol-M3]`).
    // [R10-Pol-H6] Reject explicitly non-assistant roles BEFORE crediting completion or model.
    // [R10-Pol-H7] Restrict standalone Anthropic final `message` completion to non-SSE framing.
    // [R11-Pol-H1] Require `is_recognized_gen_envelope` on EVERY event granting lifecycle/terminal credit.
    let anth_msg_id = extract_non_empty_json_str(val.pointer("/message/id"));
    let anth_has_bad_role = val.as_object().is_some_and(has_explicit_non_assistant_role);
    let anth_start_has_bad_role = val
        .as_object()
        .is_some_and(anthropic_message_start_has_invalid_role);
    let is_anth_standalone_msg_candidate = resolved_ev == Some("message")
        || (resolved_ev.is_none()
            && !contradictory_event_type
            && obj_type_lower.is_none()
            && val.get("choices").is_none()
            && val.get("candidates").is_none()
            && val.get("output").is_none()
            && val.get("output_text").is_none()
            && val.get("completion").is_none_or(Value::is_null)
            && val
                .get("stop_reason")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty()));
    let is_anth_legacy_completion_event = resolved_ev == Some("completion");

    if is_anth_standalone_msg_candidate && is_sse_event {
        state.saw_anthropic_lifecycle = true;
        if state.error_event.is_none() {
            state.error_event = Some(
                "standalone Anthropic message object is not permitted inside SSE stream"
                    .to_string(),
            );
        }
    } else if (is_anth_standalone_msg_candidate || is_anth_legacy_completion_event)
        && anth_has_bad_role
    {
        if state.error_event.is_none() {
            state.error_event = Some(
                "Anthropic message response carries explicit non-assistant role".to_string(),
            );
        }
    }

    let is_anth_non_streaming_msg =
        is_anth_standalone_msg_candidate && !is_sse_event && !anth_has_bad_role;
    let is_anth_start = resolved_ev == Some("message_start");
    let is_anth_content = matches!(
        resolved_ev,
        Some("content_block_start" | "content_block_delta" | "content_block_stop")
    );
    let is_anth_delta = resolved_ev == Some("message_delta");
    let is_anth_stop = resolved_ev == Some("message_stop");

    let anth_legacy_compl_id = extract_non_empty_json_str(val.pointer("/id"));
    let mut is_valid_anth_legacy_completion = false;
    if is_anth_legacy_completion_event {
        state.saw_anthropic_legacy_complete_lifecycle = true;
        if anth_has_bad_role {
            // Error already recorded above.
        } else if !is_recognized_gen_envelope {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "Anthropic completion event is not a recognized generation envelope"
                        .to_string(),
                );
            }
        } else if state.saw_anthropic_legacy_complete_terminal {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "multiple Anthropic completions in a single inference turn".to_string(),
                );
            }
        } else {
            let id_matches = match (
                state.anthropic_legacy_active_id.as_deref(),
                anth_legacy_compl_id,
            ) {
                (Some(active), Some(id)) => active == id,
                _ => true,
            };
            if !id_matches {
                if state.error_event.is_none() {
                    state.error_event = Some(format!(
                        "multiple Anthropic completion ids in a single inference turn ({:?} vs {:?})",
                        state.anthropic_legacy_active_id, anth_legacy_compl_id
                    ));
                }
            } else {
                if state.anthropic_legacy_active_id.is_none() {
                    state.anthropic_legacy_active_id = anth_legacy_compl_id.map(str::to_string);
                }
                is_valid_anth_legacy_completion = true;
            }
        }
    } else if is_anth_non_streaming_msg {
        if !is_recognized_gen_envelope {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "Anthropic message response is not a recognized generation envelope"
                        .to_string(),
                );
            }
        } else {
            if (state.saw_anthropic_non_streaming || state.saw_anthropic_lifecycle)
                && state.error_event.is_none()
            {
                state.error_event =
                    Some("multiple Anthropic messages in a single inference turn".to_string());
            }
            state.saw_anthropic_non_streaming = true;
            if state.anthropic_active_id.is_none() {
                state.anthropic_active_id =
                    extract_non_empty_json_str(val.pointer("/id")).map(str::to_string);
            }
        }
    } else if is_anth_start {
        if anth_start_has_bad_role {
            state.saw_anthropic_lifecycle = true;
            if state.error_event.is_none() {
                state.error_event = Some(
                    "Anthropic message_start carries explicit non-assistant role".to_string(),
                );
            }
        } else if !is_recognized_gen_envelope {
            state.saw_anthropic_lifecycle = true;
            if state.error_event.is_none() {
                state.error_event = Some(
                    "Anthropic message_start event is not a recognized generation envelope"
                        .to_string(),
                );
            }
        } else if state.saw_anthropic_lifecycle || state.saw_anthropic_non_streaming {
            if state.error_event.is_none() {
                state.error_event = Some(
                    if state.anthropic_stream_is_complete()
                        || state.saw_anthropic_message_stop
                        || state.saw_anthropic_non_streaming
                    {
                        "multiple Anthropic messages in a single inference turn".to_string()
                    } else {
                        "unterminated Anthropic message lifecycle before new message_start"
                            .to_string()
                    },
                );
            }
        } else {
            state.saw_anthropic_lifecycle = true;
            state.saw_anthropic_message_start = true;
            state.saw_anthropic_clean_stop_reason = false;
            state.saw_anthropic_message_stop = false;
            state.anthropic_saw_unknown_stop_reason = false;
            state.anthropic_active_id = anth_msg_id.map(str::to_string);
        }
    } else if is_anth_content {
        if !is_recognized_gen_envelope && state.error_event.is_none() {
            state.error_event = Some(
                "Anthropic content_block event is not a recognized generation envelope".to_string(),
            );
        } else if state.saw_anthropic_clean_stop_reason
            || state.saw_anthropic_message_stop
            || state.saw_anthropic_non_streaming
        {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "unexpected Anthropic content_block event after terminal message completion"
                        .to_string(),
                );
            }
        } else if let (Some(active), Some(id)) =
            (state.anthropic_active_id.as_deref(), anth_msg_id)
            && active != id
            && state.error_event.is_none()
        {
            state.error_event = Some(format!(
                "interleaved Anthropic message id {id:?} during active message {active:?}"
            ));
        }
        state.saw_anthropic_lifecycle = true;
    } else if is_anth_delta {
        if !is_recognized_gen_envelope && state.error_event.is_none() {
            state.error_event = Some(
                "Anthropic message_delta event is not a recognized generation envelope".to_string(),
            );
        } else if (state.saw_anthropic_message_stop || state.saw_anthropic_non_streaming)
            && state.error_event.is_none()
        {
            state.error_event =
                Some("unexpected Anthropic message_delta after message_stop".to_string());
        }
        state.saw_anthropic_lifecycle = true;
        if let (Some(active), Some(id)) = (state.anthropic_active_id.as_deref(), anth_msg_id)
            && active != id
            && state.error_event.is_none()
        {
            state.error_event = Some(format!(
                "Anthropic message_delta id {id:?} does not match active message {active:?}"
            ));
        }
    } else if is_anth_stop {
        if !is_recognized_gen_envelope {
            state.saw_anthropic_lifecycle = true;
            if state.error_event.is_none() {
                state.error_event = Some(
                    "Anthropic message_stop event is not a recognized generation envelope"
                        .to_string(),
                );
            }
        } else {
            if (state.saw_anthropic_message_stop || state.saw_anthropic_non_streaming)
                && state.error_event.is_none()
            {
                state.error_event =
                    Some("duplicate Anthropic message_stop in a single inference turn".to_string());
            }
            let id_matches = match (state.anthropic_active_id.as_deref(), anth_msg_id) {
                (Some(active), Some(id)) => active == id,
                _ => true,
            };
            if !id_matches {
                if state.error_event.is_none() {
                    state.error_event = Some(format!(
                        "Anthropic message_stop id {:?} does not match active message {:?}",
                        anth_msg_id, state.anthropic_active_id
                    ));
                }
            } else {
                state.saw_anthropic_lifecycle = true;
                if state.saw_anthropic_message_start {
                    state.saw_anthropic_message_stop = true;
                }
            }
        }
    }

    // OpenAI Responses per-response streaming & non-streaming lifecycle / single-response tracking.
    let ev_resp_id = extract_non_empty_json_str(val.pointer("/response/id"))
        .or_else(|| extract_non_empty_json_str(val.pointer("/response_id")))
        .or_else(|| {
            if resolved_ev.is_none() {
                extract_non_empty_json_str(val.pointer("/id"))
            } else {
                None
            }
        });
    let is_explicit_openai_resp_obj = !contradictory_event_type
        && resolved_ev.is_none()
        && obj_type_lower.as_deref() == Some("response");
    let is_inferred_openai_resp_non_streaming = !contradictory_event_type
        && resolved_ev.is_none()
        && obj_type_lower.is_none()
        && val.get("choices").is_none()
        && val.get("candidates").is_none()
        && val.pointer("/response/candidates").is_none()
        && val.pointer("/response/choices").is_none()
        && val.pointer("/response/stop_reason").is_none()
        && val.as_object().is_some_and(|obj| {
            let top_valid = (obj.get("output").is_some_and(|v| !v.is_null())
                || obj.get("output_text").is_some_and(|v| !v.is_null()))
                && openai_response_object_is_valid_terminal(obj, allow_empty_warmup_output);
            let sub_valid = obj
                .get("response")
                .and_then(Value::as_object)
                .is_some_and(|sub| {
                    has_openai_response_envelope_keys(sub)
                        && openai_response_object_is_valid_terminal(sub, allow_empty_warmup_output)
                });
            top_valid || sub_valid
        });
    let is_openai_resp_non_streaming =
        is_explicit_openai_resp_obj || is_inferred_openai_resp_non_streaming;
    let is_openai_resp_lifecycle = resolved_ev.is_some_and(is_openai_responses_streaming_event);
    let is_openai_resp_created = resolved_ev == Some("response.created");
    let is_openai_resp_queued = resolved_ev == Some("response.queued");
    let is_openai_resp_shape = is_completed_event
        || is_openai_resp_non_streaming
        || (resolved_ev.is_none()
            && !contradictory_event_type
            && val.as_object().is_some_and(|obj| {
                has_openai_response_envelope_keys(obj)
                    || obj
                        .get("response")
                        .and_then(Value::as_object)
                        .is_some_and(has_openai_response_envelope_keys)
            }));

    if is_openai_resp_non_streaming {
        if (state.saw_openai_responses_non_streaming || state.saw_openai_responses_lifecycle)
            && state.error_event.is_none()
        {
            state.error_event =
                Some("multiple OpenAI responses in a single inference turn".to_string());
        }
        if state.active_openai_response_id.is_none() {
            state.active_openai_response_id = ev_resp_id.map(str::to_string);
        }
    } else if is_openai_resp_created {
        if state.saw_openai_responses_lifecycle || state.saw_openai_responses_non_streaming {
            if state.error_event.is_none() {
                state.error_event = Some(
                    if state.saw_openai_responses_terminal || state.saw_openai_responses_non_streaming {
                        "multiple OpenAI responses in a single inference turn".to_string()
                    } else {
                        "unterminated OpenAI response lifecycle before new response.created"
                            .to_string()
                    },
                );
            }
        } else {
            state.saw_openai_responses_lifecycle = true;
            state.saw_openai_responses_terminal = false;
            state.active_openai_response_id = ev_resp_id.map(str::to_string);
        }
    } else if is_openai_resp_queued {
        if state.saw_openai_responses_terminal || state.saw_openai_responses_non_streaming {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "unexpected OpenAI response.queued after terminal response completion"
                        .to_string(),
                );
            }
        } else {
            if let (Some(active), Some(id)) =
                (state.active_openai_response_id.as_deref(), ev_resp_id)
                && active != id
            {
                if state.error_event.is_none() {
                    state.error_event = Some(format!(
                        "interleaved OpenAI response.queued id {id:?} while response {active:?} is in progress"
                    ));
                }
            } else if state.active_openai_response_id.is_none() {
                state.active_openai_response_id = ev_resp_id.map(str::to_string);
            }
            state.saw_openai_responses_lifecycle = true;
            if state.pending_incomplete_status.is_none() {
                let status_resp_id = ev_resp_id.or(state.active_openai_response_id.as_deref());
                state.pending_incomplete_status = Some("type=\"response.queued\"".to_string());
                state.pending_incomplete_response_id = status_resp_id.map(str::to_string);
            }
        }
    } else if is_openai_resp_lifecycle && !is_completed_event {
        if state.saw_openai_responses_terminal || state.saw_openai_responses_non_streaming {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "unexpected OpenAI response event after terminal response completion"
                        .to_string(),
                );
            }
        } else if let (Some(active), Some(id)) =
            (state.active_openai_response_id.as_deref(), ev_resp_id)
            && active != id
        {
            if state.error_event.is_none() {
                state.error_event = Some(format!(
                    "interleaved OpenAI response id {id:?} while response {active:?} is in progress"
                ));
            }
        } else if state.active_openai_response_id.is_none() {
            state.active_openai_response_id = ev_resp_id.map(str::to_string);
        }
        state.saw_openai_responses_lifecycle = true;
    } else if is_completed_event {
        if (state.saw_openai_responses_terminal || state.saw_openai_responses_non_streaming)
            && state.error_event.is_none()
        {
            state.error_event =
                Some("multiple completed OpenAI responses in a single inference turn".to_string());
        }
        state.saw_openai_responses_lifecycle = true;
    }

    if state.error_event.is_none()
        && let Some(ty) = resolved_ev.or(ev_type)
    {
        if ty.eq_ignore_ascii_case("error")
            || ty.eq_ignore_ascii_case("response.failed")
            || ty.eq_ignore_ascii_case("response.incomplete")
        {
            state.error_event = Some(format!("type={ty:?}"));
        } else if ty.eq_ignore_ascii_case("response.refusal.delta")
            && val.get("delta").is_some_and(is_non_empty_refusal_value)
        {
            state.error_event = Some(format!("type={ty:?} non-empty refusal delta"));
        } else if ty.eq_ignore_ascii_case("response.refusal.done")
            && val.get("refusal").is_some_and(is_non_empty_refusal_value)
        {
            state.error_event = Some(format!("type={ty:?} non-empty refusal"));
        }
    }

    // [R9-Pol-H4] Reject ANY non-null `incomplete_details` on the root or wrapped `/response`
    // object before clearing pending status or crediting terminal completion.
    let mut saw_incomplete_details = false;
    for ptr in ["/incomplete_details", "/response/incomplete_details"] {
        if let Some(v) = val.pointer(ptr)
            && !v.is_null()
        {
            saw_incomplete_details = true;
            if state.error_event.is_none() {
                state.error_event = Some(format!("non-null {ptr}"));
            }
        }
    }

    // OpenAI / Responses status checks (`[R10-Pol-M5]`): hard error statuses
    // (`failed`/`incomplete`/`cancelled`) always fail immediately; `queued`/`in_progress` fail
    // immediately if paired with a terminal completion event or persist as
    // `pending_incomplete_status`; any non-string or unknown supplied status on an OpenAI
    // Responses object/event is rejected instead of crediting terminal completion.
    let mut saw_in_progress_or_queued = false;
    let mut saw_bad_status = false;
    let mut saw_completed_status = false;
    for ptr in ["/response/status", "/status"] {
        let Some(raw_st) = val.pointer(ptr) else {
            continue;
        };
        if raw_st.is_null() {
            continue;
        }
        let validate_unknown_status =
            is_openai_resp_shape || (is_openai_resp_lifecycle && ptr == "/response/status");
        match raw_st {
            Value::String(raw_str) => {
                let st = raw_str.trim();
                if st.eq_ignore_ascii_case("failed")
                    || st.eq_ignore_ascii_case("incomplete")
                    || st.eq_ignore_ascii_case("cancelled")
                {
                    saw_bad_status = true;
                    if state.error_event.is_none() {
                        state.error_event = Some(format!("{ptr}={st:?}"));
                    }
                } else if st.eq_ignore_ascii_case("queued")
                    || st.eq_ignore_ascii_case("in_progress")
                {
                    saw_in_progress_or_queued = true;
                    if is_completed_event {
                        saw_bad_status = true;
                        if state.error_event.is_none() {
                            state.error_event = Some(format!("{ptr}={st:?}"));
                        }
                    } else {
                        let status_resp_id =
                            ev_resp_id.or(state.active_openai_response_id.as_deref());
                        if state.pending_incomplete_status.is_none() {
                            state.pending_incomplete_status = Some(format!("{ptr}={st:?}"));
                            state.pending_incomplete_response_id =
                                status_resp_id.map(str::to_string);
                        } else if let (Some(pending_id), Some(cur_id)) = (
                            state.pending_incomplete_response_id.as_deref(),
                            status_resp_id,
                        ) && pending_id != cur_id
                            && state.error_event.is_none()
                        {
                            state.error_event = Some(format!(
                                "conflicting in-progress OpenAI response id {cur_id:?} while {pending_id:?} is pending"
                            ));
                        }
                    }
                } else if st.eq_ignore_ascii_case("completed") {
                    saw_completed_status = true;
                } else if validate_unknown_status {
                    saw_bad_status = true;
                    if state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "unrecognized OpenAI response {ptr}={raw_str:?}"
                        ));
                    }
                }
            }
            other => {
                if validate_unknown_status {
                    saw_bad_status = true;
                    if state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "invalid non-string OpenAI response {ptr}={other}"
                        ));
                    }
                }
            }
        }
    }
    let valid_non_streaming_openai_response = is_openai_resp_non_streaming
        && is_recognized_gen_envelope
        && !saw_in_progress_or_queued
        && !saw_bad_status
        && !saw_incomplete_details
        && val.as_object().is_some_and(|obj| {
            let top_valid = (is_explicit_openai_resp_obj
                || obj.get("output").is_some_and(|v| !v.is_null())
                || obj.get("output_text").is_some_and(|v| !v.is_null()))
                && openai_response_object_is_valid_terminal(obj, allow_empty_warmup_output);
            let sub_valid = !is_explicit_openai_resp_obj
                && obj
                    .get("response")
                    .and_then(Value::as_object)
                    .is_some_and(|sub| {
                        has_openai_response_envelope_keys(sub)
                            && openai_response_object_is_valid_terminal(
                                sub,
                                allow_empty_warmup_output,
                            )
                    });
            top_valid || sub_valid
        });
    if valid_non_streaming_openai_response {
        state.saw_openai_responses_non_streaming = true;
    }
    if is_explicit_openai_resp_obj
        && !valid_non_streaming_openai_response
        && !saw_in_progress_or_queued
        && !saw_bad_status
        && !saw_incomplete_details
        && state.error_event.is_none()
    {
        state.error_event = Some(
            "OpenAI response missing valid generation response object".to_string(),
        );
    }
    // [R8-Pol-H3 / R9-Pol-H3 / R9-Pol-H4 / R10-Pol-M5 / R11-Pol-H1] A `response.completed` /
    // `response.done` event MUST itself be a recognized generation envelope AND validate its own
    // `response` object and status directly before clearing pending status or marking terminal
    // completion.
    let valid_completed_response = is_completed_event
        && is_recognized_gen_envelope
        && !saw_incomplete_details
        && !saw_bad_status
        && !saw_in_progress_or_queued
        && val
            .as_object()
            .is_some_and(|obj| openai_completed_event_has_valid_response(obj, allow_empty_warmup_output));
    if is_completed_event
        && !valid_completed_response
        && !saw_in_progress_or_queued
        && !saw_bad_status
        && !saw_incomplete_details
        && state.error_event.is_none()
    {
        state.error_event = Some(
            "OpenAI completion event missing valid generation response object".to_string(),
        );
    }
    // [R10-Pol-H4] Gate clearing `pending_incomplete_status` strictly on a validated terminal
    // OpenAI Responses completion event or validated non-streaming Responses object — NEVER on an
    // arbitrary custom/unrecognized event carrying `"status": "completed"`.
    if (valid_completed_response || (valid_non_streaming_openai_response && saw_completed_status))
        && !saw_in_progress_or_queued
        && !saw_bad_status
        && !saw_incomplete_details
    {
        let pending_id_matches = match (state.pending_incomplete_response_id.as_deref(), ev_resp_id)
        {
            (Some(pending_id), Some(cur_id)) => pending_id == cur_id,
            (Some(_), None) => false,
            (None, _) => true,
        };
        if pending_id_matches {
            state.pending_incomplete_status = None;
            state.pending_incomplete_response_id = None;
        } else if state.error_event.is_none() {
            state.error_event = Some(format!(
                "OpenAI completion response id {:?} does not match pending response id {:?}",
                ev_resp_id, state.pending_incomplete_response_id
            ));
        }
    }
    if valid_completed_response
        && !saw_in_progress_or_queued
        && !saw_bad_status
        && !saw_incomplete_details
    {
        let active_id_matches = match (state.active_openai_response_id.as_deref(), ev_resp_id) {
            (Some(active_id), Some(cur_id)) => active_id == cur_id,
            (Some(_), None) => false,
            (None, _) => true,
        };
        if active_id_matches {
            state.saw_openai_responses_terminal = true;
            if state.active_openai_response_id.is_none() {
                state.active_openai_response_id = ev_resp_id.map(str::to_string);
            }
        } else if state.error_event.is_none() {
            state.error_event = Some(format!(
                "OpenAI completion event response id {:?} does not match active response id {:?}",
                ev_resp_id, state.active_openai_response_id
            ));
        }
    }

    if state.error_event.is_none() {
        for ptr in ["/error", "/response/error"] {
            if let Some(v) = val.pointer(ptr)
                && !v.is_null()
            {
                state.error_event = Some(format!("non-null {ptr}"));
                break;
            }
        }
    }

    // Google `promptFeedback.blockReason` / `prompt_feedback.block_reason`.
    if state.error_event.is_none() {
        for ptr in [
            "/promptFeedback/blockReason",
            "/prompt_feedback/block_reason",
            "/promptFeedback/block_reason",
            "/prompt_feedback/blockReason",
            "/response/promptFeedback/blockReason",
            "/response/prompt_feedback/block_reason",
            "/response/promptFeedback/block_reason",
            "/response/prompt_feedback/blockReason",
        ] {
            if let Some(v) = val.pointer(ptr) {
                match v {
                    Value::Null => {}
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if !trimmed.is_empty()
                            && !trimmed.eq_ignore_ascii_case("BLOCK_REASON_UNSPECIFIED")
                        {
                            state.error_event = Some(format!("{ptr}={trimmed:?}"));
                            break;
                        }
                    }
                    other => {
                        state.error_event = Some(format!("{ptr}={other}"));
                        break;
                    }
                }
            }
        }
    }

    // Google `candidates[*].finishReason` / `finish_reason` + per-index completion & single-response
    // tracking (`[R10-Pol-H4]`: gate positive completion updates strictly on recognized Google
    // envelopes while still scanning unrecognized/custom events for negative evidence!).
    let is_recognized_google_event = !contradictory_event_type
        && resolved_ev.is_none()
        && obj_type_lower.is_none()
        && val.as_object().is_some_and(|obj| {
            !is_disallowed_non_generation_object_type(obj)
                && !obj.contains_key("choices")
                && obj.get("response").and_then(Value::as_object).is_none_or(|sub| {
                    !is_disallowed_non_generation_object_type(sub)
                        && sub.get("object").is_none_or(Value::is_null)
                        && !sub.contains_key("choices")
                })
        });
    let google_resp_id = extract_non_empty_json_str(val.pointer("/response/responseId"))
        .or_else(|| extract_non_empty_json_str(val.pointer("/responseId")));
    for cand_ptr in ["/candidates", "/response/candidates"] {
        if let Some(Value::Array(cands)) = val.pointer(cand_ptr)
            && !cands.is_empty()
        {
            if let (Some(active), Some(id)) =
                (state.active_google_response_id.as_deref(), google_resp_id)
                && active != id
            {
                if state.error_event.is_none() {
                    state.error_event = Some(format!(
                        "multiple Google responseIds in a single inference turn ({active:?} vs {id:?})"
                    ));
                }
            } else if is_recognized_google_event
                && state.active_google_response_id.is_some()
                && google_resp_id.is_none()
                && state.saw_google_gemini_terminal
            {
                if state.error_event.is_none() {
                    state.error_event = Some(
                        "unexpected Google candidate chunk without responseId after terminal STOP"
                            .to_string(),
                    );
                }
            } else if is_recognized_google_event && state.active_google_response_id.is_none() {
                state.active_google_response_id = google_resp_id.map(str::to_string);
            }

            let id_matches = match (state.active_google_response_id.as_deref(), google_resp_id) {
                (Some(active), Some(id)) => active == id,
                (Some(_), None) => false,
                (None, _) => true,
            };

            let mut chunk_seen_indices_mask = ChoiceIndexMask::EMPTY;
            for (pos, cand) in cands.iter().enumerate() {
                let Some(cand_obj) = cand.as_object() else {
                    if state.error_event.is_none() {
                        state.error_event = Some(format!("non-object candidate at {cand_ptr}/{pos}"));
                    }
                    continue;
                };
                let cand_idx = match extract_bounded_item_index(cand_obj, pos, "Google candidate") {
                    Ok(i) => i,
                    Err(msg) => {
                        if state.error_event.is_none() {
                            state.error_event = Some(msg);
                        }
                        continue;
                    }
                };
                if let Some(expected_n) = state.expected_choice_count
                    && cand_idx >= expected_n
                {
                    if state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "Google candidate index {cand_idx} exceeds expected candidate count ({expected_n})"
                        ));
                    }
                    continue;
                }
                if is_recognized_google_event
                    && state.finished_google_candidate_mask.contains(cand_idx)
                    && state.error_event.is_none()
                {
                    state.error_event = Some(format!(
                        "unexpected Google candidate index {cand_idx} after terminal STOP"
                    ));
                }
                if is_recognized_google_event
                    && chunk_seen_indices_mask.contains(cand_idx)
                    && state.error_event.is_none()
                {
                    state.error_event = Some(format!(
                        "duplicate Google candidate index {cand_idx} in {cand_ptr}"
                    ));
                }
                chunk_seen_indices_mask.insert(cand_idx);
                if is_recognized_google_event {
                    state.observed_google_candidate_mask.insert(cand_idx);
                }

                let mut cand_saw_stop = false;
                let mut cand_saw_bad = false;
                for key in ["finishReason", "finish_reason"] {
                    if let Some(v) = cand_obj.get(key) {
                        match v {
                            Value::Null => {}
                            Value::String(s) => {
                                let trimmed = s.trim();
                                if !trimmed.is_empty() {
                                    let upper = trimmed.to_ascii_uppercase();
                                    if upper == "STOP" {
                                        cand_saw_stop = true;
                                    } else if upper != "FINISH_REASON_UNSPECIFIED" {
                                        cand_saw_bad = true;
                                        if state.error_event.is_none() {
                                            state.error_event =
                                                Some(format!("{cand_ptr}/{pos}/{key}={trimmed:?}"));
                                        }
                                    }
                                }
                            }
                            other => {
                                cand_saw_bad = true;
                                if state.error_event.is_none() {
                                    state.error_event =
                                        Some(format!("{cand_ptr}/{pos}/{key}={other}"));
                                }
                            }
                        }
                    }
                }
                if is_recognized_google_event
                    && is_recognized_gen_envelope
                    && cand_saw_stop
                    && !cand_saw_bad
                {
                    if id_matches {
                        state.finished_google_candidate_mask.insert(cand_idx);
                    } else if state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "Google STOP responseId {:?} does not match active responseId {:?}",
                            google_resp_id, state.active_google_response_id
                        ));
                    }
                }
            }

            if is_recognized_google_event && is_recognized_gen_envelope {
                state.saw_google_gemini_lifecycle = true;
                state.saw_google_gemini_terminal = state.google_candidates_satisfied();
            }
        }
    }

    // Anthropic `stop_reason` truncation / refusal / context-window overflow / compaction /
    // pause_turn, strict non-string rejection, unknown-reason rejection, mandatory `stop_reason`
    // on non-streaming `message` / `completion` objects, and enumerated clean terminal tracking
    // (`end_turn`, `tool_use`, `stop_sequence`) paired with `message_stop` on streams.
    let require_final_anth_stop_reason =
        is_anth_non_streaming_msg || (is_anth_legacy_completion_event && !is_sse_event);
    if require_final_anth_stop_reason
        && val.get("stop_reason").is_none()
        && state.error_event.is_none()
    {
        state.error_event = Some("missing /stop_reason on final Anthropic message".to_string());
    }
    for ptr in ["/stop_reason", "/delta/stop_reason", "/message/stop_reason"] {
        if let Some(v) = val.pointer(ptr) {
            match v {
                Value::Null => {
                    if require_final_anth_stop_reason
                        && ptr == "/stop_reason"
                        && state.error_event.is_none()
                    {
                        state.error_event =
                            Some(format!("{ptr}=null on final Anthropic message"));
                    }
                }
                Value::String(s) => {
                    let sr = s.trim();
                    if sr.is_empty() {
                        if require_final_anth_stop_reason
                            && ptr == "/stop_reason"
                            && state.error_event.is_none()
                        {
                            state.error_event =
                                Some(format!("{ptr}=\"\" on final Anthropic message"));
                        }
                    } else if sr.eq_ignore_ascii_case("max_tokens")
                        || sr.eq_ignore_ascii_case("refusal")
                        || sr.eq_ignore_ascii_case("model_context_window_exceeded")
                        || sr.eq_ignore_ascii_case("compaction")
                    {
                        if state.error_event.is_none() {
                            state.error_event = Some(format!("{ptr}={sr:?}"));
                        }
                    } else if sr.eq_ignore_ascii_case("pause_turn")
                        || sr.eq_ignore_ascii_case("end_turn")
                        || sr.eq_ignore_ascii_case("tool_use")
                        || sr.eq_ignore_ascii_case("stop_sequence")
                    {
                        if is_anth_delta
                            && is_recognized_gen_envelope
                            && state.saw_anthropic_message_start
                            && matches!(ptr, "/delta/stop_reason" | "/stop_reason")
                            && !state.saw_anthropic_message_stop
                        {
                            let id_matches =
                                match (state.anthropic_active_id.as_deref(), anth_msg_id) {
                                    (Some(active), Some(id)) => active == id,
                                    _ => true,
                                };
                            if id_matches && !state.anthropic_saw_unknown_stop_reason {
                                state.saw_anthropic_clean_stop_reason = true;
                            }
                        } else if is_valid_anth_legacy_completion
                            && is_recognized_gen_envelope
                            && ptr == "/stop_reason"
                            && !state.anthropic_saw_unknown_stop_reason
                        {
                            state.saw_anthropic_legacy_complete_terminal = true;
                        }
                    } else {
                        state.anthropic_saw_unknown_stop_reason = true;
                        if state.error_event.is_none() {
                            state.error_event =
                                Some(format!("unrecognized Anthropic {ptr}={sr:?}"));
                        }
                    }
                }
                other => {
                    state.anthropic_saw_unknown_stop_reason = true;
                    if state.error_event.is_none() {
                        state.error_event = Some(format!("invalid non-string {ptr}={other}"));
                    }
                }
            }
        }
    }

    // OpenAI Chat Completions & legacy `text_completion` `choices[*].finish_reason`,
    // `choices[*].(message|delta).refusal`, explicit role enforcement (`[R11-Pol-M2]`),
    // single-response ID tracking, per-index completion tracking, documented post-terminal usage
    // chunks, and enumerated clean finish_reasons (`stop`, `tool_calls`, `function_call`).
    // [R10-Pol-H4 / R11-Pol-H1] Gate positive completion updates strictly on recognized Chat/Text
    // Completions events while still scanning unrecognized/custom events for negative evidence.
    let is_recognized_chat_or_text_completion_event = !contradictory_event_type
        && resolved_ev.is_none()
        && val.as_object().is_some_and(|obj| {
            !is_disallowed_non_generation_object_type(obj)
                && matches!(
                    obj_type_lower.as_deref(),
                    None | Some("chat.completion" | "chat.completion.chunk" | "text_completion")
                )
                && !obj.contains_key("candidates")
                && !obj.contains_key("output")
                && !obj.contains_key("output_text")
        });
    let chat_chunk_id = extract_non_empty_json_str(val.pointer("/id"));
    let is_chat_chunk_obj = obj_type_lower.as_deref() == Some("chat.completion.chunk");
    let is_text_completion_obj = obj_type_lower.as_deref() == Some("text_completion");
    let is_streamed_text_completion_obj = is_sse_event && is_text_completion_obj;
    let is_chat_completion_obj = obj_type_lower.as_deref() == Some("chat.completion");
    if let Some(Value::Array(choices)) = val.get("choices") {
        let any_delta = choices
            .iter()
            .any(|c| c.get("delta").is_some_and(Value::is_object));
        let any_chat_message = choices
            .iter()
            .any(|c| c.get("message").is_some_and(Value::is_object));
        let any_text_field = choices
            .iter()
            .any(|c| c.get("text").is_some_and(Value::is_string));
        let is_streaming_chat_event = is_recognized_chat_or_text_completion_event
            && (is_chat_chunk_obj || is_streamed_text_completion_obj || any_delta);
        let is_non_streaming_chat_event = is_recognized_chat_or_text_completion_event
            && (is_chat_completion_obj || (!is_streaming_chat_event && !choices.is_empty()));
        if is_recognized_chat_or_text_completion_event
            && (choices.is_empty() || is_recognized_gen_envelope)
        {
            if is_chat_chunk_obj || is_chat_completion_obj {
                state.saw_openai_chat_object = true;
            }
            if is_text_completion_obj {
                state.saw_openai_text_completion_object = true;
            }
            if any_delta || any_chat_message {
                state.saw_openai_chat_object = true;
            }
            if any_text_field {
                state.saw_openai_text_completion_object = true;
            }
            if is_streamed_text_completion_obj {
                state.saw_openai_text_completion_stream = true;
            }
        }
        let is_post_terminal_usage = is_streaming_chat_event
            && state.saw_openai_chat_terminal
            && choices.is_empty()
            && match (state.active_openai_chat_id.as_deref(), chat_chunk_id) {
                (Some(active), Some(id)) => active == id,
                _ => true,
            };

        if is_non_streaming_chat_event {
            if (state.saw_openai_chat_non_streaming || state.saw_openai_chat_lifecycle)
                && state.error_event.is_none()
            {
                state.error_event =
                    Some("multiple OpenAI chat completions in a single inference turn".to_string());
            }
            if is_recognized_gen_envelope {
                state.saw_openai_chat_non_streaming = true;
            }
            if state.active_openai_chat_id.is_none() {
                state.active_openai_chat_id = chat_chunk_id.map(str::to_string);
            }
        }

        if is_streaming_chat_event && !is_post_terminal_usage {
            if state.saw_openai_chat_non_streaming {
                if state.error_event.is_none() {
                    state.error_event = Some(
                        "mixed streaming and non-streaming OpenAI chat completions in a single turn"
                            .to_string(),
                    );
                }
            } else if let (Some(active), Some(id)) =
                (state.active_openai_chat_id.as_deref(), chat_chunk_id)
                && active != id
            {
                if state.error_event.is_none() {
                    state.error_event = Some(format!(
                        "multiple OpenAI chat completion ids in a single inference turn ({active:?} vs {id:?})"
                    ));
                }
            } else if state.active_openai_chat_id.is_some()
                && chat_chunk_id.is_none()
                && state.saw_openai_chat_terminal
            {
                if state.error_event.is_none() {
                    state.error_event = Some(
                        "unexpected OpenAI chat chunk without id after terminal completion"
                            .to_string(),
                    );
                }
            } else if state.active_openai_chat_id.is_none() {
                state.active_openai_chat_id = chat_chunk_id.map(str::to_string);
            }
            state.saw_openai_chat_lifecycle = true;
        }

        let id_matches = match (state.active_openai_chat_id.as_deref(), chat_chunk_id) {
            (Some(active), Some(id)) => active == id,
            (Some(_), None) if is_streaming_chat_event => false,
            _ => true,
        };

        let mut chunk_seen_indices_mask = ChoiceIndexMask::EMPTY;
        for (pos, choice) in choices.iter().enumerate() {
            let Some(choice_obj) = choice.as_object() else {
                if state.error_event.is_none() {
                    state.error_event = Some(format!("non-object choice at /choices/{pos}"));
                }
                continue;
            };
            // [R11-Pol-M2] Reject explicit non-assistant `role` (or non-object `message`/`delta`)
            // on Chat output choices BEFORE granting choice completion credit.
            let mut choice_has_bad_role = false;
            for field in ["message", "delta"] {
                if let Some(sub_val) = choice_obj.get(field) {
                    match sub_val {
                        Value::Null => {}
                        Value::Object(sub_obj) => {
                            if has_explicit_non_assistant_role(sub_obj) {
                                choice_has_bad_role = true;
                                if state.error_event.is_none() {
                                    state.error_event = Some(format!(
                                        "/choices/{pos}/{field} carries explicit non-assistant role"
                                    ));
                                }
                            }
                        }
                        other => {
                            choice_has_bad_role = true;
                            if state.error_event.is_none() {
                                state.error_event = Some(format!(
                                    "/choices/{pos}/{field} must be a JSON object (got {other})"
                                ));
                            }
                        }
                    }
                }
            }
            let choice_idx = match extract_bounded_item_index(choice_obj, pos, "OpenAI chat choice")
            {
                Ok(i) => i,
                Err(msg) => {
                    if state.error_event.is_none() {
                        state.error_event = Some(msg);
                    }
                    continue;
                }
            };
            if let Some(expected_n) = state.expected_choice_count
                && choice_idx >= expected_n
            {
                if state.error_event.is_none() {
                    state.error_event = Some(format!(
                        "OpenAI chat choice index {choice_idx} exceeds expected choice count ({expected_n})"
                    ));
                }
                continue;
            }
            if is_recognized_chat_or_text_completion_event
                && state.finished_chat_choice_mask.contains(choice_idx)
                && state.error_event.is_none()
            {
                state.error_event = Some(format!(
                    "unexpected OpenAI chat choice index {choice_idx} after terminal finish_reason"
                ));
            }
            if is_recognized_chat_or_text_completion_event
                && chunk_seen_indices_mask.contains(choice_idx)
                && state.error_event.is_none()
            {
                state.error_event = Some(format!(
                    "duplicate OpenAI chat choice index {choice_idx} in /choices"
                ));
            }
            chunk_seen_indices_mask.insert(choice_idx);
            if is_recognized_chat_or_text_completion_event
                && is_recognized_gen_envelope
                && !choice_has_bad_role
            {
                state.observed_chat_choice_mask.insert(choice_idx);
            }

            match choice_obj.get("finish_reason") {
                None => {
                    if is_non_streaming_chat_event && state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "missing /choices/{pos}/finish_reason on final chat.completion"
                        ));
                    }
                }
                Some(Value::Null) => {
                    if is_non_streaming_chat_event && state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "/choices/{pos}/finish_reason=null on final chat.completion"
                        ));
                    }
                }
                Some(Value::String(s)) => {
                    let fr = s.trim();
                    if fr.is_empty() {
                        if is_non_streaming_chat_event && state.error_event.is_none() {
                            state.error_event = Some(format!(
                                "/choices/{pos}/finish_reason=\"\" on final chat.completion"
                            ));
                        }
                    } else if fr.eq_ignore_ascii_case("length")
                        || fr.eq_ignore_ascii_case("content_filter")
                    {
                        if state.error_event.is_none() {
                            state.error_event = Some(format!("/choices/{pos}/finish_reason={fr:?}"));
                        }
                    } else if fr.eq_ignore_ascii_case("stop")
                        || fr.eq_ignore_ascii_case("tool_calls")
                        || fr.eq_ignore_ascii_case("function_call")
                    {
                        if is_recognized_chat_or_text_completion_event
                            && is_recognized_gen_envelope
                            && !choice_has_bad_role
                        {
                            if id_matches {
                                state.finished_chat_choice_mask.insert(choice_idx);
                            } else if state.error_event.is_none() {
                                state.error_event = Some(format!(
                                    "OpenAI chat finish_reason id {:?} does not match active id {:?}",
                                    chat_chunk_id, state.active_openai_chat_id
                                ));
                            }
                        }
                    } else {
                        state.openai_chat_saw_unknown_finish_reason = true;
                        if state.error_event.is_none() {
                            state.error_event = Some(format!(
                                "unrecognized OpenAI chat /choices/{pos}/finish_reason={fr:?}"
                            ));
                        }
                    }
                }
                Some(other) => {
                    state.openai_chat_saw_unknown_finish_reason = true;
                    if state.error_event.is_none() {
                        state.error_event = Some(format!(
                            "invalid non-string /choices/{pos}/finish_reason={other}"
                        ));
                    }
                }
            }
            if state.error_event.is_none() {
                for ref_ptr in ["/message/refusal", "/delta/refusal"] {
                    if let Some(v) = choice.pointer(ref_ptr)
                        && is_non_empty_refusal_value(v)
                    {
                        state.error_event =
                            Some(format!("/choices/{pos}{ref_ptr} non-empty refusal"));
                        break;
                    }
                }
            }
        }

        if is_streaming_chat_event && !is_post_terminal_usage {
            state.saw_openai_chat_terminal = state.chat_choices_satisfied();
        } else if is_non_streaming_chat_event
            && !state.chat_choices_satisfied()
            && state.error_event.is_none()
        {
            state.error_event = Some(if let Some(expected_n) = state.expected_choice_count {
                format!(
                    "OpenAI chat completion did not cleanly finish all {expected_n} expected choice(s)"
                )
            } else {
                "OpenAI chat completion has unfinished choice(s)".to_string()
            });
        }
    } else if is_recognized_chat_or_text_completion_event
        && (is_chat_chunk_obj || is_streamed_text_completion_obj)
    {
        if is_chat_chunk_obj {
            state.saw_openai_chat_object = true;
        }
        if is_streamed_text_completion_obj {
            state.saw_openai_text_completion_object = true;
            state.saw_openai_text_completion_stream = true;
        }
        let is_post_terminal_usage = state.saw_openai_chat_terminal
            && val.get("usage").is_some_and(|v| !v.is_null())
            && match (state.active_openai_chat_id.as_deref(), chat_chunk_id) {
                (Some(active), Some(id)) => active == id,
                _ => true,
            };
        if !is_post_terminal_usage {
            if let (Some(active), Some(id)) =
                (state.active_openai_chat_id.as_deref(), chat_chunk_id)
                && active != id
                && state.error_event.is_none()
            {
                state.error_event = Some(format!(
                    "multiple OpenAI chat completion ids in a single inference turn ({active:?} vs {id:?})"
                ));
            } else if state.saw_openai_chat_terminal && state.error_event.is_none() {
                state.error_event = Some(
                    "unexpected OpenAI chat completion chunk after terminal completion".to_string(),
                );
            } else if state.active_openai_chat_id.is_none() {
                state.active_openai_chat_id = chat_chunk_id.map(str::to_string);
            }
            state.saw_openai_chat_lifecycle = true;
        }
    }

    // OpenAI Responses API compaction-only output check and refusals in `/output[*].content[*]`,
    // `/response/output[*].content[*]`, `/part` (`response.content_part.*`), and
    // `/item/content[*]` (`response.output_item.*`).
    if state.error_event.is_none() {
        for out_ptr in ["/output", "/response/output"] {
            if state.error_event.is_some() {
                break;
            }
            if let Some(Value::Array(items)) = val.pointer(out_ptr) {
                if is_compaction_only_output(items) {
                    state.error_event = Some(format!(
                        "{out_ptr} contains only compaction items without assistant output"
                    ));
                    break;
                }
                for (item_idx, item) in items.iter().enumerate() {
                    if let Some(reason) =
                        check_responses_content_part_refusal(item, &format!("{out_ptr}/{item_idx}"))
                    {
                        state.error_event = Some(reason);
                        break;
                    }
                    if let Some(Value::Array(parts)) = item.get("content") {
                        for (part_idx, part) in parts.iter().enumerate() {
                            if let Some(reason) = check_responses_content_part_refusal(
                                part,
                                &format!("{out_ptr}/{item_idx}/content/{part_idx}"),
                            ) {
                                state.error_event = Some(reason);
                                break;
                            }
                        }
                    }
                    if state.error_event.is_some() {
                        break;
                    }
                }
            }
        }
    }
    if state.error_event.is_none()
        && let Some(part) = val.pointer("/part")
        && let Some(reason) = check_responses_content_part_refusal(part, "/part")
    {
        state.error_event = Some(reason);
    }
    if state.error_event.is_none()
        && let Some(item) = val.pointer("/item")
    {
        if let Some(reason) = check_responses_content_part_refusal(item, "/item") {
            state.error_event = Some(reason);
        } else if let Some(Value::Array(parts)) = item.get("content") {
            for (part_idx, part) in parts.iter().enumerate() {
                if let Some(reason) = check_responses_content_part_refusal(
                    part,
                    &format!("/item/content/{part_idx}"),
                ) {
                    state.error_event = Some(reason);
                    break;
                }
            }
        }
    }

    // [R9-Pol-H1 / R10-Pol-H6 / R10-Pol-H7] Authoritative serving-model attribution: credit
    // `state.raw_model` ONLY from the authoritative path(s) of a recognized provider
    // generation/lifecycle event, while STILL scanning all remaining `RESPONSE_MODEL_POINTERS`
    // non-authoritatively so conflicting, malformed, or tier-downgraded model observations
    // anywhere in the stream are caught!
    let auth_model_ptrs: &[&str] = val.as_object().map_or(&[], |obj| {
        authoritative_response_model_pointers(
            obj,
            resolved_ev,
            contradictory_event_type,
            is_sse_event,
            allow_empty_warmup_output,
        )
    });
    let mut picked_primary = false;
    for &ptr in auth_model_ptrs {
        if inspect_serving_model_value(val.pointer(ptr), state, ptr, !picked_primary)? {
            picked_primary = true;
        }
    }
    for &ptr in RESPONSE_MODEL_POINTERS {
        if auth_model_ptrs.contains(&ptr) {
            continue;
        }
        inspect_serving_model_value(val.pointer(ptr), state, ptr, false)?;
    }

    // Anthropic mid-output fallback content blocks (`/content_block`, `/delta`, `/content[*]`,
    // `/message/content[*]`, `/response/content[*]`) and `usage.iterations[*].model`.
    for ptr in ["/content_block", "/delta"] {
        if let Some(blk) = val.pointer(ptr) {
            inspect_anthropic_fallback_block(blk, state, ptr)?;
        }
    }
    for arr_ptr in ["/content", "/message/content", "/response/content"] {
        if let Some(Value::Array(blocks)) = val.pointer(arr_ptr) {
            for (idx, blk) in blocks.iter().enumerate() {
                inspect_anthropic_fallback_block(blk, state, &format!("{arr_ptr}/{idx}"))?;
            }
        }
    }
    for iter_ptr in [
        "/usage/iterations",
        "/message/usage/iterations",
        "/delta/usage/iterations",
        "/response/usage/iterations",
    ] {
        if let Some(Value::Array(iters)) = val.pointer(iter_ptr) {
            for (idx, it) in iters.iter().enumerate() {
                if let Some(obj) = it.as_object() {
                    for key in ["model", "fallback_model"] {
                        inspect_serving_model_value(
                            obj.get(key),
                            state,
                            &format!("{iter_ptr}/{idx}/{key}"),
                            false,
                        )?;
                    }
                }
            }
        }
    }

    // [R10-Pol-M6 / R11-Pol-M8] Promote effort to authoritative `state.echoed_effort` ONLY from
    // provider-and-event-scoped effort pointers matching this recognized generation envelope,
    // while keeping the full cross-provider scan for `state.min_observed_effort` downgrade checks.
    let auth_effort_ptrs = val.as_object().map_or_else(AuthoritativeEffortPointers::default, |obj| {
        if is_recognized_gen_envelope {
            authoritative_response_effort_pointers(
                obj,
                resolved_ev,
                contradictory_event_type,
                is_sse_event,
                allow_empty_warmup_output,
            )
        } else {
            AuthoritativeEffortPointers::default()
        }
    });
    let record_observed_effort =
        |state: &mut ResponseScanState, eff: ReasoningEffort, is_authoritative_ptr: bool| {
            record_echoed_effort(&mut state.min_observed_effort, eff);
            if is_recognized_gen_envelope && is_authoritative_ptr {
                record_echoed_effort(&mut state.echoed_effort, eff);
            }
        };

    for &ptr in RESPONSE_DISABLED_OBJECT_POINTERS {
        if matches!(val.pointer(ptr), Some(Value::Null | Value::Bool(false))) {
            record_observed_effort(
                state,
                ReasoningEffort::None,
                auth_effort_ptrs.disabled_object.contains(&ptr),
            );
        }
    }

    for &ptr in RESPONSE_THINKING_TYPE_POINTERS {
        let Some(type_val) = val.pointer(ptr) else {
            continue;
        };
        let is_auth = auth_effort_ptrs.thinking_type.contains(&ptr);
        match type_val {
            Value::Null => record_observed_effort(state, ReasoningEffort::None, is_auth),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "disabled" => record_observed_effort(state, ReasoningEffort::None, is_auth),
                "enabled" | "adaptive" => {}
                other => bail!(
                    "POLICY_REJECTED: unrecognized echoed thinking.type {:?} at {}",
                    other,
                    ptr
                ),
            },
            other => bail!(
                "POLICY_REJECTED: unrecognized echoed thinking.type {:?} at {}",
                other,
                ptr
            ),
        }
    }

    for &ptr in RESPONSE_THINKING_BUDGET_POINTERS {
        let Some(budget_val) = val.pointer(ptr) else {
            continue;
        };
        let eff = parse_budget_value(budget_val, ptr).map_err(|err| {
            anyhow::anyhow!("POLICY_REJECTED: unrecognized echoed reasoning effort {err:#}")
        })?;
        record_observed_effort(state, eff, auth_effort_ptrs.thinking_budget.contains(&ptr));
    }

    for &ptr in RESPONSE_EFFORT_POINTERS {
        let Some(eff_val) = val.pointer(ptr) else {
            continue;
        };
        let eff = match eff_val {
            Value::Null => ReasoningEffort::None,
            Value::String(s) => ReasoningEffort::from_str(s).map_err(|_| {
                anyhow::anyhow!(
                    "POLICY_REJECTED: unrecognized echoed reasoning effort {:?} at {}",
                    s,
                    ptr
                )
            })?,
            other => bail!(
                "POLICY_REJECTED: unrecognized echoed reasoning effort {:?} at {}",
                other,
                ptr
            ),
        };
        record_observed_effort(state, eff, auth_effort_ptrs.effort.contains(&ptr));
    }

    for &ptr in RESPONSE_GOOGLE_THINKING_LEVEL_POINTERS {
        let Some(lvl_val) = val.pointer(ptr) else {
            continue;
        };
        let eff = parse_google_thinking_level(lvl_val, ptr, true).map_err(|err| {
            anyhow::anyhow!("POLICY_REJECTED: unrecognized echoed reasoning effort {err:#}")
        })?;
        record_observed_effort(
            state,
            eff,
            auth_effort_ptrs.google_thinking_level.contains(&ptr),
        );
    }

    for &ptr in RESPONSE_GOOGLE_THINKING_BUDGET_POINTERS {
        let Some(budget_val) = val.pointer(ptr) else {
            continue;
        };
        let eff = parse_budget_value(budget_val, ptr).map_err(|err| {
            anyhow::anyhow!("POLICY_REJECTED: unrecognized echoed reasoning effort {err:#}")
        })?;
        record_observed_effort(
            state,
            eff,
            auth_effort_ptrs.google_thinking_budget.contains(&ptr),
        );
    }

    Ok(())
}

fn inspect_response_value_or_array(
    val: &Value,
    sse_event_name: Option<&str>,
    state: &mut ResponseScanState,
    allow_empty_warmup_output: bool,
) -> Result<()> {
    match val {
        Value::Array(items) => {
            for item in items {
                inspect_response_value_or_array(
                    item,
                    sse_event_name,
                    state,
                    allow_empty_warmup_output,
                )?;
            }
        }
        _ => {
            inspect_response_value(
                val,
                sse_event_name,
                state,
                false,
                allow_empty_warmup_output,
            )?;
        }
    }
    Ok(())
}

fn is_strict_json_security_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("duplicate JSON key") || msg.contains("maximum node limit")
}

struct UndispatchedSseSnapshot {
    parsed_json_events: usize,
    saw_generation_envelope: bool,
    saw_sse_done: bool,
    saw_anthropic_message_start: bool,
    saw_anthropic_clean_stop_reason: bool,
    saw_anthropic_message_stop: bool,
    saw_anthropic_non_streaming: bool,
    saw_anthropic_legacy_complete_lifecycle: bool,
    saw_anthropic_legacy_complete_terminal: bool,
    saw_openai_responses_terminal: bool,
    saw_openai_responses_non_streaming: bool,
    saw_openai_chat_terminal: bool,
    saw_openai_chat_non_streaming: bool,
    saw_openai_chat_object: bool,
    saw_openai_text_completion_object: bool,
    saw_openai_text_completion_stream: bool,
    finished_chat_choice_mask: ChoiceIndexMask,
    saw_google_gemini_terminal: bool,
    finished_google_candidate_mask: ChoiceIndexMask,
    pending_incomplete_status: Option<String>,
    pending_incomplete_response_id: Option<String>,
    raw_model: Option<String>,
    echoed_effort: Option<ReasoningEffort>,
    min_observed_effort: Option<ReasoningEffort>,
    min_model_tier: Option<ReasoningEffort>,
}

impl UndispatchedSseSnapshot {
    fn capture(state: &ResponseScanState) -> Self {
        Self {
            parsed_json_events: state.parsed_json_events,
            saw_generation_envelope: state.saw_generation_envelope,
            saw_sse_done: state.saw_sse_done,
            saw_anthropic_message_start: state.saw_anthropic_message_start,
            saw_anthropic_clean_stop_reason: state.saw_anthropic_clean_stop_reason,
            saw_anthropic_message_stop: state.saw_anthropic_message_stop,
            saw_anthropic_non_streaming: state.saw_anthropic_non_streaming,
            saw_anthropic_legacy_complete_lifecycle: state.saw_anthropic_legacy_complete_lifecycle,
            saw_anthropic_legacy_complete_terminal: state.saw_anthropic_legacy_complete_terminal,
            saw_openai_responses_terminal: state.saw_openai_responses_terminal,
            saw_openai_responses_non_streaming: state.saw_openai_responses_non_streaming,
            saw_openai_chat_terminal: state.saw_openai_chat_terminal,
            saw_openai_chat_non_streaming: state.saw_openai_chat_non_streaming,
            saw_openai_chat_object: state.saw_openai_chat_object,
            saw_openai_text_completion_object: state.saw_openai_text_completion_object,
            saw_openai_text_completion_stream: state.saw_openai_text_completion_stream,
            finished_chat_choice_mask: state.finished_chat_choice_mask,
            saw_google_gemini_terminal: state.saw_google_gemini_terminal,
            finished_google_candidate_mask: state.finished_google_candidate_mask,
            pending_incomplete_status: state.pending_incomplete_status.clone(),
            pending_incomplete_response_id: state.pending_incomplete_response_id.clone(),
            raw_model: state.raw_model.clone(),
            echoed_effort: state.echoed_effort,
            min_observed_effort: state.min_observed_effort,
            min_model_tier: state.min_model_tier,
        }
    }

    fn restore(self, state: &mut ResponseScanState) {
        // [R8-Pol-M4 / R10-Pol-M6] Track any effort / model-tier downgrade revealed in an
        // undispatched EOF block (whether authoritative or custom) separately from dispatched
        // `echoed_effort`, then restore `echoed_effort`, `min_observed_effort`, and
        // `min_model_tier` so undispatched bytes can NEVER supply reported effort.
        if let Some(after_eff) = state.echoed_effort
            && self.echoed_effort.is_none_or(|prev| after_eff < prev)
        {
            record_echoed_effort(&mut state.undispatched_min_effort, after_eff);
        }
        if let Some(after_obs) = state.min_observed_effort
            && self.min_observed_effort.is_none_or(|prev| after_obs < prev)
        {
            record_echoed_effort(&mut state.undispatched_min_effort, after_obs);
        }
        if let Some(after_tier) = state.min_model_tier
            && self.min_model_tier.is_none_or(|prev| after_tier < prev)
        {
            record_echoed_effort(&mut state.undispatched_min_effort, after_tier);
        }
        // [R9-Pol-M6] Preserve any newly observed incomplete status (`in_progress` / `queued`)
        // from a trailing undispatched EOF block as a rejection rather than erasing it on restore.
        let after_pending = state.pending_incomplete_status.take();
        if let Some(new_pending) = after_pending.as_deref()
            && self.pending_incomplete_status.as_deref() != Some(new_pending)
            && state.error_event.is_none()
        {
            state.error_event = Some(format!(
                "undispatched trailing SSE block reported incomplete status ({new_pending})"
            ));
        }
        state.echoed_effort = self.echoed_effort;
        state.min_observed_effort = self.min_observed_effort;
        state.min_model_tier = self.min_model_tier;
        state.parsed_json_events = self.parsed_json_events;
        state.saw_generation_envelope = self.saw_generation_envelope;
        state.saw_sse_done = self.saw_sse_done;
        state.saw_anthropic_message_start = self.saw_anthropic_message_start;
        state.saw_anthropic_clean_stop_reason = self.saw_anthropic_clean_stop_reason;
        state.saw_anthropic_message_stop = self.saw_anthropic_message_stop;
        state.saw_anthropic_non_streaming = self.saw_anthropic_non_streaming;
        state.saw_anthropic_legacy_complete_lifecycle =
            self.saw_anthropic_legacy_complete_lifecycle;
        state.saw_anthropic_legacy_complete_terminal = self.saw_anthropic_legacy_complete_terminal;
        state.saw_openai_responses_terminal = self.saw_openai_responses_terminal;
        state.saw_openai_responses_non_streaming = self.saw_openai_responses_non_streaming;
        state.saw_openai_chat_terminal = self.saw_openai_chat_terminal;
        state.saw_openai_chat_non_streaming = self.saw_openai_chat_non_streaming;
        state.saw_openai_chat_object = self.saw_openai_chat_object;
        state.saw_openai_text_completion_object = self.saw_openai_text_completion_object;
        state.saw_openai_text_completion_stream = self.saw_openai_text_completion_stream;
        state.finished_chat_choice_mask = self.finished_chat_choice_mask;
        state.saw_google_gemini_terminal = self.saw_google_gemini_terminal;
        state.finished_google_candidate_mask = self.finished_google_candidate_mask;
        state.pending_incomplete_status = self.pending_incomplete_status;
        state.pending_incomplete_response_id = self.pending_incomplete_response_id;
        // [R9-Pol-L1] Restore the exact dispatched `raw_model` spelling so an undispatched variant
        // with the same canonical ID can never overwrite the reported raw model.
        state.raw_model = self.raw_model;
    }
}

fn push_sse_data_line<'a>(
    sse_data_lines: &mut Vec<&'a str>,
    sse_event_bytes: &mut usize,
    data_val: &'a str,
) -> Result<()> {
    if sse_data_lines.len() >= MAX_SSE_EVENT_DATA_LINES {
        bail!(
            "POLICY_REJECTED: SSE event exceeds maximum buffered data line limit ({MAX_SSE_EVENT_DATA_LINES})"
        );
    }
    let sep = usize::from(!sse_data_lines.is_empty());
    *sse_event_bytes = sse_event_bytes
        .saturating_add(data_val.len())
        .saturating_add(sep);
    if *sse_event_bytes > MAX_SSE_EVENT_BYTES {
        bail!(
            "POLICY_REJECTED: SSE event exceeds maximum buffered byte limit ({MAX_SSE_EVENT_BYTES})"
        );
    }
    sse_data_lines.push(data_val);
    Ok(())
}

fn flush_sse_event(
    sse_event_name: &mut Option<String>,
    sse_data_lines: &mut Vec<&str>,
    sse_event_bytes: &mut usize,
    state: &mut ResponseScanState,
    dispatched: bool,
    allow_empty_warmup_output: bool,
) -> Result<()> {
    if sse_data_lines.is_empty() {
        *sse_event_name = None;
        *sse_event_bytes = 0;
        return Ok(());
    }

    // When an SSE block was NOT dispatched by an actual WHATWG empty line (trailing data at EOF),
    // snapshot positive credit fields (including exact `raw_model`, `echoed_effort`, and
    // `min_model_tier`) so hidden errors/refusals/swaps/downgrades/incomplete statuses are still
    // caught while NEVER crediting completion, `[DONE]`, generation envelope, missing-model
    // supply, raw_model overwrite, or reported effort!
    let prev_snapshot = (!dispatched).then(|| UndispatchedSseSnapshot::capture(state));

    // [R8-Pol-M3 / R9-Pol-H5 / R10-Pol-M2] Retain the pending literal WHATWG `event:` name for
    // negative error/refusal/contradiction checks even on undispatched trailing EOF blocks while
    // `prev_snapshot.restore(state)` withholds all dispatch and positive completion credit.
    let pending_event_name = sse_event_name.as_deref();
    if let Some(ev_name) = pending_event_name
        && matches!(ev_name, "error" | "response.failed" | "response.incomplete")
        && state.error_event.is_none()
    {
        state.error_event = Some(format!("SSE event={ev_name:?}"));
    }

    let is_ordinary_sse_message_event = matches!(pending_event_name, None | Some("message"));
    let joined = sse_data_lines.join("\n");
    let payload = trim_json_whitespace(&joined);
    if payload == "[DONE]" && is_ordinary_sse_message_event {
        if dispatched {
            state.saw_sse_done = true;
        }
    } else if payload.is_empty() {
        // [R10-Pol-M1] Require an actual parsed JSON object before crediting Anthropic
        // `message_stop` terminal state (empty/whitespace-only SSE `data:` MUST NOT complete an
        // Anthropic stream!).
        if dispatched && state.error_event.is_none() {
            if pending_event_name == Some("message_stop") {
                state.saw_anthropic_lifecycle = true;
                state.error_event = Some(
                    "Anthropic message_stop event missing JSON object payload".to_string(),
                );
            } else if matches!(
                pending_event_name,
                Some("response.completed" | "response.done")
            ) {
                state.saw_openai_responses_lifecycle = true;
                state.error_event = Some(
                    "OpenAI completion event missing valid generation response object".to_string(),
                );
            }
        }
    } else {
        // [R8-Pol-H2 / R9-Pol-M4] Parse each dispatched SSE payload EXACTLY ONCE as JSON and
        // require a single JSON object per dispatched SSE event (NEVER expand JSON arrays into
        // multiple provider lifecycle events inside one SSE dispatch!).
        match parse_json_str_no_duplicate_keys(payload) {
            Ok(val) if val.is_object() => {
                inspect_response_value(
                    &val,
                    pending_event_name,
                    state,
                    true,
                    allow_empty_warmup_output,
                )?;
                if state.error_event.is_none()
                    && let Some(reason) = check_sse_refusal_json(&val, pending_event_name)
                {
                    state.error_event = Some(reason);
                }
            }
            Ok(val) => {
                if state.error_event.is_none() {
                    if let Some(reason) = check_sse_refusal_json(&val, pending_event_name) {
                        state.error_event = Some(reason);
                    } else {
                        state.error_event = Some(
                            "malformed non-object JSON payload in SSE data event".to_string(),
                        );
                    }
                }
            }
            Err(err) if is_strict_json_security_error(&err) => {
                bail!("POLICY_REJECTED: {err:#}");
            }
            Err(join_err) => {
                if state.error_event.is_none() {
                    if let Some(ev_name) = pending_event_name
                        && matches!(ev_name, "response.refusal.done" | "response.refusal.delta")
                    {
                        state.error_event = Some(format!(
                            "SSE event={ev_name:?} non-JSON refusal payload"
                        ));
                    } else {
                        state.error_event =
                            Some(format!("unparseable SSE data event: {join_err:#}"));
                    }
                }
            }
        }
    }

    if let Some(snap) = prev_snapshot {
        snap.restore(state);
    }
    sse_data_lines.clear();
    *sse_event_bytes = 0;
    *sse_event_name = None;
    Ok(())
}

fn inspect_ndjson_line(
    trimmed_line: &str,
    state: &mut ResponseScanState,
    allow_empty_warmup_output: bool,
    err_prefix: &str,
) -> Result<()> {
    match parse_json_str_no_duplicate_keys(trimmed_line) {
        Ok(val) if val.is_object() => {
            inspect_response_value(&val, None, state, false, allow_empty_warmup_output)?;
        }
        Ok(_) => {
            if state.error_event.is_none() {
                state.error_event = Some(
                    "malformed non-object NDJSON line in response stream".to_string(),
                );
            }
        }
        Err(err) if is_strict_json_security_error(&err) => {
            bail!("POLICY_REJECTED: {err:#}");
        }
        Err(err) => {
            if state.error_event.is_none() {
                state.error_event = Some(format!("{err_prefix}: {err:#}"));
            }
        }
    }
    Ok(())
}

/// Strictly inspects an NDJSON response body using LF / CRLF line framing (`[R9-Pol-M7]`),
/// rejecting any bare carriage return `\r` not immediately followed by `\n`.
fn inspect_ndjson_body(
    strict_text: &str,
    state: &mut ResponseScanState,
    allow_empty_warmup_output: bool,
    err_prefix: &str,
) -> Result<()> {
    for raw_line in ndjson_lines(strict_text) {
        if raw_line.contains('\r') {
            if state.error_event.is_none() {
                state.error_event =
                    Some("bare carriage return in NDJSON response stream".to_string());
            }
            continue;
        }
        let trimmed_line = trim_json_whitespace(raw_line);
        if trimmed_line.is_empty() {
            continue;
        }
        inspect_ndjson_line(trimmed_line, state, allow_empty_warmup_output, err_prefix)?;
    }
    Ok(())
}

/// Strictly inspects an RFC 7464 `application/json-seq` response body (`0x1e` RS, LF-terminated
/// JSON records, bounded by [`MAX_JSON_SEQ_RECORDS`]), recursively visiting nested JSON arrays
/// inside each parsed record via [`inspect_response_value_or_array`].
fn inspect_json_seq_body(
    strict_text: &str,
    state: &mut ResponseScanState,
    allow_empty_warmup_output: bool,
) -> Result<()> {
    let Some(first_rs) = strict_text.find('\x1e') else {
        if !trim_json_whitespace(strict_text).is_empty() && state.error_event.is_none() {
            state.error_event = Some(
                "missing RFC 7464 record separator (0x1e) in JSON-seq response body".to_string(),
            );
        }
        return Ok(());
    };
    if first_rs > 0 && state.error_event.is_none() {
        state.error_event = Some(
            "unexpected leading bytes before first RFC 7464 record separator in JSON-seq response body"
                .to_string(),
        );
    }

    let mut record_count = 0usize;
    for segment in strict_text[first_rs + 1..].split('\x1e') {
        let Some(without_lf) = segment.strip_suffix('\n') else {
            let trimmed_trunc = trim_json_whitespace(segment);
            if !trimmed_trunc.is_empty() {
                let snap = UndispatchedSseSnapshot::capture(state);
                match parse_json_str_no_duplicate_keys(trimmed_trunc) {
                    Ok(val) if val.is_object() || val.is_array() => {
                        inspect_response_value_or_array(
                            &val,
                            None,
                            state,
                            allow_empty_warmup_output,
                        )?;
                    }
                    Ok(_) => {}
                    Err(err) if is_strict_json_security_error(&err) => {
                        snap.restore(state);
                        bail!("POLICY_REJECTED: {err:#}");
                    }
                    Err(_) => {}
                }
                snap.restore(state);
                if state.error_event.is_none() {
                    state.error_event = Some(
                        "truncated JSON-seq record missing terminating LF".to_string(),
                    );
                }
            }
            continue;
        };
        let trimmed = trim_json_whitespace(without_lf);
        if trimmed.is_empty() {
            continue;
        }
        if record_count >= MAX_JSON_SEQ_RECORDS {
            bail!(
                "POLICY_REJECTED: JSON-seq response exceeds maximum record limit ({MAX_JSON_SEQ_RECORDS})"
            );
        }
        record_count += 1;
        match parse_json_str_no_duplicate_keys(trimmed) {
            Ok(val) if val.is_object() || val.is_array() => {
                inspect_response_value_or_array(&val, None, state, allow_empty_warmup_output)?;
            }
            Ok(_) => {
                if state.error_event.is_none() {
                    state.error_event = Some(
                        "malformed non-object JSON-seq record in response stream".to_string(),
                    );
                }
            }
            Err(err) if is_strict_json_security_error(&err) => {
                bail!("POLICY_REJECTED: {err:#}");
            }
            Err(err) => {
                if state.error_event.is_none() {
                    state.error_event = Some(format!("unparseable JSON-seq record: {err:#}"));
                }
            }
        }
    }
    Ok(())
}

fn inspect_response_body_into_state(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    allow_empty_warmup_output: bool,
    state: &mut ResponseScanState,
) -> Result<()> {
    if response_body.is_empty() {
        return Ok(());
    }

    // Strip at most ONE optional leading UTF-8 BOM per WHATWG EventSource / RFC 8259 guidance.
    let body_no_bom = response_body
        .strip_prefix(b"\xef\xbb\xbf")
        .unwrap_or(response_body);

    // Strictly validate UTF-8 and trim ONLY RFC 8259 ASCII JSON whitespace for whole-document
    // JSON, NDJSON, and JSON-seq parsing. Lossy UTF-8 decoding is reserved strictly for EventSource SSE.
    let strict_utf8 = std::str::from_utf8(body_no_bom).ok();

    match framing {
        ResponseBodyFraming::Json => {
            if let Some(strict_text) = strict_utf8 {
                let trimmed = trim_json_whitespace(strict_text);
                match parse_json_str_no_duplicate_keys(trimmed) {
                    Ok(val) => {
                        inspect_response_value_or_array(
                            &val,
                            None,
                            state,
                            allow_empty_warmup_output,
                        )?;
                    }
                    Err(err) if is_strict_json_security_error(&err) => {
                        bail!("POLICY_REJECTED: {err:#}");
                    }
                    Err(err) => {
                        state.error_event =
                            Some(format!("unparseable JSON response body: {err:#}"));
                    }
                }
            } else {
                state.error_event = Some("invalid UTF-8 bytes in JSON response body".to_string());
            }
        }
        ResponseBodyFraming::Ndjson => {
            state.saw_ndjson_framing = true;
            if let Some(strict_text) = strict_utf8 {
                inspect_ndjson_body(
                    strict_text,
                    state,
                    allow_empty_warmup_output,
                    "unparseable NDJSON event line",
                )?;
            } else {
                state.error_event =
                    Some("invalid UTF-8 bytes in NDJSON response body".to_string());
            }
        }
        ResponseBodyFraming::JsonSeq => {
            if let Some(strict_text) = strict_utf8 {
                inspect_json_seq_body(strict_text, state, allow_empty_warmup_output)?;
            } else {
                state.error_event =
                    Some("invalid UTF-8 bytes in JSON-seq response body".to_string());
            }
        }
        ResponseBodyFraming::Sse => {
            state.saw_sse_framing = true;
            let stream_cow = match strict_utf8 {
                Some(s) => std::borrow::Cow::Borrowed(s),
                None => String::from_utf8_lossy(body_no_bom),
            };
            let mut sse_event_name: Option<String> = None;
            let mut sse_data_lines: Vec<&str> = Vec::new();
            let mut sse_event_bytes: usize = 0;

            for raw_line in SseLines::new(stream_cow.as_ref()) {
                if raw_line.is_empty() {
                    flush_sse_event(
                        &mut sse_event_name,
                        &mut sse_data_lines,
                        &mut sse_event_bytes,
                        state,
                        true,
                        allow_empty_warmup_output,
                    )?;
                    continue;
                }
                if let Some(rest) = raw_line.strip_prefix("event:") {
                    // [R8-Pol-M3] Preserve literal WHATWG `event:` field value after stripping at
                    // most one leading ASCII space `' '` (NO `.trim()`, NO `.to_ascii_lowercase()`,
                    // and NO premature error recording before empty-line dispatch!).
                    let ev_name = rest.strip_prefix(' ').unwrap_or(rest);
                    sse_event_name = (!ev_name.is_empty()).then(|| ev_name.to_string());
                    continue;
                }
                if raw_line == "event" {
                    sse_event_name = None;
                    continue;
                }
                if let Some(rest) = raw_line.strip_prefix("data:") {
                    let data_val = rest.strip_prefix(' ').unwrap_or(rest);
                    push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, data_val)?;
                    continue;
                }
                if raw_line == "data" {
                    push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, "")?;
                    continue;
                }
                // Comments (`:`), `id`, `retry`, whitespace-only lines, and unknown SSE field
                // names (including bare `{...}` JSON lines!) are ignored per WHATWG EventSource.
            }

            if !sse_data_lines.is_empty() {
                let already_cleanly_terminated = state.is_already_cleanly_terminated();
                flush_sse_event(
                    &mut sse_event_name,
                    &mut sse_data_lines,
                    &mut sse_event_bytes,
                    state,
                    false,
                    allow_empty_warmup_output,
                )?;
                if state.error_event.is_none() && !already_cleanly_terminated {
                    state.error_event = Some(
                        "truncated SSE stream with undispatched trailing data at EOF".to_string(),
                    );
                }
            }
        }
        ResponseBodyFraming::Auto => {
            let mut parsed_whole_json_or_seq = false;
            if let Some(strict_text) = strict_utf8 {
                let trimmed = trim_json_whitespace(strict_text);
                match parse_json_str_no_duplicate_keys(trimmed) {
                    Ok(val) => {
                        inspect_response_value_or_array(
                            &val,
                            None,
                            state,
                            allow_empty_warmup_output,
                        )?;
                        parsed_whole_json_or_seq = true;
                    }
                    Err(err) if is_strict_json_security_error(&err) => {
                        bail!("POLICY_REJECTED: {err:#}");
                    }
                    Err(_) => {}
                }
                if !parsed_whole_json_or_seq && strict_text.starts_with('\x1e') {
                    inspect_json_seq_body(strict_text, state, allow_empty_warmup_output)?;
                    parsed_whole_json_or_seq = true;
                }
            }

            if !parsed_whole_json_or_seq {
                // Parse SSE (including multi-line `data:` events, `event:` names, and CR/LF/CRLF
                // line endings) and strict-UTF-8 LF/CRLF NDJSON lines with sticky framing selection.
                let stream_cow = match strict_utf8 {
                    Some(s) => std::borrow::Cow::Borrowed(s),
                    None => String::from_utf8_lossy(body_no_bom),
                };
                let mut sse_event_name: Option<String> = None;
                let mut sse_data_lines: Vec<&str> = Vec::new();
                let mut sse_event_bytes: usize = 0;
                let mut saw_unrecognized_line = false;

                for raw_line in SseLines::new(stream_cow.as_ref()) {
                    // Strict WHATWG EventSource empty-line dispatch: ONLY an actual empty line
                    // dispatches buffered SSE `data:` lines (whitespace-only lines do NOT dispatch!).
                    if raw_line.is_empty() {
                        flush_sse_event(
                            &mut sse_event_name,
                            &mut sse_data_lines,
                            &mut sse_event_bytes,
                            state,
                            true,
                            allow_empty_warmup_output,
                        )?;
                        continue;
                    }

                    let trimmed_line = trim_json_whitespace(raw_line);
                    if trimmed_line.is_empty() {
                        // Whitespace-only line: harmless blank line in NDJSON, ignored unknown
                        // field name in WHATWG EventSource (NEVER dispatches pending SSE data).
                        continue;
                    }

                    // Strict WHATWG EventSource field matching at column 0 (NO leading whitespace
                    // stripped, NO `.trim()` / `.to_ascii_lowercase()` on `event:` values!).
                    if let Some(rest) = raw_line.strip_prefix("event:") {
                        state.saw_sse_framing = true;
                        let ev_name = rest.strip_prefix(' ').unwrap_or(rest);
                        sse_event_name = (!ev_name.is_empty()).then(|| ev_name.to_string());
                        continue;
                    }
                    if raw_line == "event" {
                        state.saw_sse_framing = true;
                        sse_event_name = None;
                        continue;
                    }
                    if let Some(rest) = raw_line.strip_prefix("data:") {
                        state.saw_sse_framing = true;
                        let data_val = rest.strip_prefix(' ').unwrap_or(rest);
                        push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, data_val)?;
                        continue;
                    }
                    if raw_line == "data" {
                        state.saw_sse_framing = true;
                        push_sse_data_line(&mut sse_data_lines, &mut sse_event_bytes, "")?;
                        continue;
                    }
                    if raw_line.starts_with(':')
                        || raw_line.starts_with("id:")
                        || raw_line == "id"
                        || raw_line.starts_with("retry:")
                        || raw_line == "retry"
                    {
                        state.saw_sse_framing = true;
                        continue;
                    }

                    // Sticky framing: once SSE framing is selected, NEVER switch into NDJSON mode
                    // on bare `{` / `[` lines (ignore unknown non-SSE fields per WHATWG EventSource).
                    if state.saw_sse_framing {
                        continue;
                    }

                    if trimmed_line.starts_with('{') || trimmed_line.starts_with('[') {
                        let Some(strict_text) = strict_utf8 else {
                            if state.error_event.is_none() {
                                state.error_event = Some(
                                    "invalid UTF-8 bytes in JSON/NDJSON response body".to_string(),
                                );
                            }
                            break;
                        };
                        state.saw_ndjson_framing = true;
                        if saw_unrecognized_line && state.error_event.is_none() {
                            state.error_event = Some(
                                "malformed non-object NDJSON line preceding valid JSON record"
                                    .to_string(),
                            );
                        }
                        inspect_ndjson_body(
                            strict_text,
                            state,
                            allow_empty_warmup_output,
                            "unparseable JSON event line",
                        )?;
                        break;
                    }

                    saw_unrecognized_line = true;
                }

                // Per WHATWG EventSource, trailing `data:` at EOF without a terminating empty line
                // is NOT dispatched to clients. Inspect it strictly in non-dispatched mode so
                // hidden errors, refusals, model swaps, and effort downgrades are still caught
                // while NEVER crediting terminal completion, generation envelope, or reported
                // effort from an undispatched EOF block.
                if !state.saw_ndjson_framing && !sse_data_lines.is_empty() {
                    let already_cleanly_terminated = state.is_already_cleanly_terminated();
                    flush_sse_event(
                        &mut sse_event_name,
                        &mut sse_data_lines,
                        &mut sse_event_bytes,
                        state,
                        false,
                        allow_empty_warmup_output,
                    )?;
                    if state.error_event.is_none() && !already_cleanly_terminated {
                        state.error_event = Some(
                            "truncated SSE stream with undispatched trailing data at EOF"
                                .to_string(),
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

fn finalize_response_scan(mut state: ResponseScanState) -> ResponseScan {
    if state.error_event.is_none()
        && let Some(pending) = state.pending_incomplete_status.take()
    {
        state.error_event = Some(pending);
    }

    // Reject mixed provider lifecycles within a single inference turn (including mixing Anthropic
    // Messages and Anthropic legacy `/v1/complete`).
    if state.error_event.is_none() {
        let active_provider_lifecycles =
            usize::from(state.saw_anthropic_lifecycle || state.saw_anthropic_non_streaming)
                + usize::from(state.saw_anthropic_legacy_complete_lifecycle)
                + usize::from(
                    state.saw_openai_responses_lifecycle || state.saw_openai_responses_non_streaming,
                )
                + usize::from(
                    state.saw_openai_chat_lifecycle || state.saw_openai_chat_non_streaming,
                )
                + usize::from(state.saw_google_gemini_lifecycle);
        if active_provider_lifecycles > 1 {
            state.error_event = Some(
                "multiple provider response lifecycles in a single inference turn".to_string(),
            );
        }
    }

    // Enforce terminal completion whenever streaming lifecycle events were observed,
    // regardless of wire encoding (SSE, NDJSON, JSON-seq, whole-document JSON, or JSON array).
    if state.error_event.is_none()
        && ((state.saw_anthropic_lifecycle && !state.anthropic_stream_is_complete())
            || (state.saw_anthropic_legacy_complete_lifecycle
                && !state.saw_anthropic_legacy_complete_terminal)
            || (state.saw_openai_responses_lifecycle && !state.saw_openai_responses_terminal)
            || (state.saw_openai_chat_lifecycle && !state.openai_chat_stream_is_complete())
            || (state.saw_google_gemini_lifecycle && !state.saw_google_gemini_terminal))
    {
        state.error_event = Some(if state.saw_sse_framing {
            "truncated SSE stream missing terminal completion event".to_string()
        } else {
            "truncated response stream missing terminal completion event".to_string()
        });
    }

    if state.error_event.is_none()
        && state.saw_openai_chat_object
        && state.saw_openai_text_completion_object
    {
        state.error_event = Some(
            "mixed OpenAI chat completion and text completion objects in a single inference turn"
                .to_string(),
        );
    }

    if state.error_event.is_none()
        && let Some(ref conflict) = state.model_conflict
    {
        state.error_event = Some(conflict.clone());
    }

    // [R11-Pol-M1] Require positive Chat vs Text Completions family evidence so an untyped choice
    // with no `object` discriminator and no `message`/`delta`/`text` satisfies neither family.
    let completed_openai_responses = state.saw_openai_responses_non_streaming
        || (state.saw_openai_responses_lifecycle && state.saw_openai_responses_terminal);
    let chat_or_text_completed = (state.saw_openai_chat_non_streaming && state.chat_choices_satisfied())
        || (state.saw_openai_chat_lifecycle && state.openai_chat_stream_is_complete());
    let completed_openai_chat = chat_or_text_completed
        && state.saw_openai_chat_object
        && !state.saw_openai_text_completion_object;
    let completed_openai_text_completion = chat_or_text_completed
        && state.saw_openai_text_completion_object
        && !state.saw_openai_chat_object;
    let completed_anthropic_messages = state.saw_anthropic_non_streaming
        || (state.saw_anthropic_lifecycle && state.anthropic_stream_is_complete());
    let completed_anthropic_legacy_complete = state.saw_anthropic_legacy_complete_terminal;
    let completed_google_generate_content =
        state.saw_google_gemini_lifecycle && state.saw_google_gemini_terminal;

    let canonical_model = state
        .raw_model
        .as_deref()
        .map(|m| canonicalize_model_id(m).0)
        .filter(|c| !c.is_empty());

    let has_error_or_incomplete = state.error_event.is_some();

    ResponseScan {
        info: ExtractedResponsePolicyInfo {
            raw_model: state.raw_model,
            canonical_model,
            echoed_effort: state.echoed_effort,
            has_error_or_incomplete,
            error_reason: state.error_event,
            model_conflict: state.model_conflict.clone(),
        },
        first_raw_model: state.first_raw_model,
        first_canonical_model: state.first_canonical_model,
        malformed_raw_model: state.malformed_raw_model,
        model_conflict: state.model_conflict,
        min_model_tier: state.min_model_tier,
        min_observed_effort: state.min_observed_effort,
        undispatched_min_effort: state.undispatched_min_effort,
        parsed_json_events: state.parsed_json_events,
        saw_generation_envelope: state.saw_generation_envelope,
        completed_openai_responses,
        completed_openai_chat,
        completed_openai_text_completion,
        completed_anthropic_messages,
        completed_anthropic_legacy_complete,
        completed_google_generate_content,
    }
}

fn inspect_response_body_with_options(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    expected_choice_count: Option<u32>,
    allow_empty_warmup_output: bool,
) -> Result<ResponseScan> {
    let mut state = ResponseScanState {
        expected_choice_count,
        ..ResponseScanState::default()
    };
    inspect_response_body_into_state(response_body, framing, allow_empty_warmup_output, &mut state)?;
    Ok(finalize_response_scan(state))
}

#[cfg(test)]
fn inspect_response_body(response_body: &[u8]) -> Result<ResponseScan> {
    inspect_response_body_with_options(response_body, ResponseBodyFraming::Auto, None, false)
}

/// Best-effort extraction of served model and echoed reasoning effort from an attested upstream
/// response body (single JSON object/array, SSE `data: {...}`, NDJSON `{...}` lines, or RFC 7464
/// `application/json-seq`).
///
/// Fails closed on strict parse/validation errors, malformed serving-model values, and
/// empty/unparseable bodies by reporting `has_error_or_incomplete: true` with the underlying
/// error reason.
pub fn extract_response_model_and_effort(response_body: &[u8]) -> ExtractedResponsePolicyInfo {
    extract_response_model_and_effort_with_options(response_body, ResponseBodyFraming::Auto, false)
}

/// Same as [`extract_response_model_and_effort`], honoring an explicit transport
/// [`ResponseBodyFraming`] and gating OpenAI empty-output warm-up acceptance strictly on
/// `allow_empty_warmup_output` (`[R8-Pol-H2 / R8-Pol-H3]`).
pub fn extract_response_model_and_effort_with_options(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    allow_empty_warmup_output: bool,
) -> ExtractedResponsePolicyInfo {
    extract_response_model_and_effort_for_request_with_family(
        response_body,
        framing,
        None,
        allow_empty_warmup_output,
        None,
    )
}

/// Same as [`extract_response_model_and_effort_with_options`], additionally binding BOTH the
/// expected choice/candidate count (`n` / `candidateCount`) AND the expected
/// [`RequestResponseFamily`] (`[R11-Pol-H3]`) while preserving any latched `model_conflict` even
/// if a later hard parse or field-validation error aborts scanning (`[R11-Pol-L2]`).
pub fn extract_response_model_and_effort_for_request_with_family(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    expected_choice_count: Option<u32>,
    allow_empty_warmup_output: bool,
    expected_family: Option<RequestResponseFamily>,
) -> ExtractedResponsePolicyInfo {
    let mut state = ResponseScanState {
        expected_choice_count,
        ..ResponseScanState::default()
    };
    match inspect_response_body_into_state(
        response_body,
        framing,
        allow_empty_warmup_output,
        &mut state,
    ) {
        Ok(()) => {
            let mut scan = finalize_response_scan(state);
            if scan.parsed_json_events == 0 && !scan.info.has_error_or_incomplete {
                scan.info.has_error_or_incomplete = true;
                scan.info.error_reason = Some("empty or unparseable response body".to_string());
            } else if !scan.saw_generation_envelope && !scan.info.has_error_or_incomplete {
                scan.info.has_error_or_incomplete = true;
                scan.info.error_reason = Some(
                    "response body did not contain a valid generation response envelope"
                        .to_string(),
                );
            } else if let Some(family) = expected_family
                && !scan.matches_expected_family(family)
                && !scan.info.has_error_or_incomplete
            {
                scan.info.has_error_or_incomplete = true;
                scan.info.error_reason = Some(format!(
                    "upstream response wire family does not match expected request API family ({family:?})"
                ));
            } else if let Some(ref bad_raw) = scan.malformed_raw_model
                && !scan.info.has_error_or_incomplete
            {
                scan.info.has_error_or_incomplete = true;
                scan.info.error_reason = Some(format!(
                    "malformed serving model {:?} (canonicalized to empty)",
                    bad_raw
                ));
            }
            scan.info.model_conflict = scan.model_conflict;
            scan.info
        }
        Err(err) => ExtractedResponsePolicyInfo {
            has_error_or_incomplete: true,
            error_reason: Some(format!("{err:#}")),
            model_conflict: state.model_conflict,
            ..Default::default()
        },
    }
}

/// Compatibility wrapper around [`extract_response_model_and_effort_for_request_with_family`]
/// without an expected response family (Wave B migrates callers to `_with_family`).
pub fn extract_response_model_and_effort_for_request(
    response_body: &[u8],
    framing: ResponseBodyFraming,
    expected_choice_count: Option<u32>,
    allow_empty_warmup_output: bool,
) -> ExtractedResponsePolicyInfo {
    extract_response_model_and_effort_for_request_with_family(
        response_body,
        framing,
        expected_choice_count,
        allow_empty_warmup_output,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v041_gemini_results_and_invocation_visibility_are_strictly_scoped() {
        use serde_json::json;
        let part = json!({"functionResponse":{"name":"tile_count","response":{"n":2}}});
        for role in ["user", "model", "function", "omitted"] {
            let mut item = json!({"parts":[part]});
            if role != "omitted" {
                item["role"] = json!(role);
            }
            assert!(pure_gemini_results("contents", &item).is_some());
            assert!(pure_gemini_results("messages", &item).is_none());
            let req = json!({"contents":[item]});
            assert!(check_turn_messages_prefill(&req, "/contents", true, true).is_err());
            assert!(check_turn_messages_prefill(&req, "/contents", false, true).is_ok());
        }
        let good = json!({"role":"model","parts":[part]});
        let mut attachment = json!({"parts":[{"functionResponse":{"id":"tile-a","name":"tile_count","response":{},
            "willContinue":false,"scheduling":"WHEN_IDLE","parts":[{"inlineData":{"mimeType":"image/png","data":"AQI="}}]}}]});
        assert!(pure_gemini_results("contents", &attachment).is_some());
        attachment["parts"][0]["functionResponse"]["parts"][0]["inlineData"]["data"] =
            json!("plain text");
        assert!(pure_gemini_results("contents", &attachment).is_none());
        for bad in [
            json!({"role":"model","parts":[]}),
            json!({"role":"assistant","parts":[part]}),
            json!({"parts":[part,{"text":"prefill"}]}),
            json!({"parts":[part],"id":"extra"}),
            json!({"parts":[{"functionResponse":{"name":"x","response":{},"parts":[{"text":"extra"}]}}]}),
            json!({"parts":[{"functionResponse":{"name":"x","response":{},"willContinue":{}}}]}),
            json!({"parts":[{"functionResponse":{"response":{}}}]}),
        ] {
            assert!(pure_gemini_results("contents", &bad).is_none());
        }
        assert!(
            check_turn_messages_prefill(
                &json!({"contents":[good],"messages":[]}),
                "/contents",
                false,
                true
            )
            .is_err()
        );
        assert!(
            check_turn_messages_prefill(&json!({"contents":[good]}), "/contents", false, false)
                .is_err()
        );
        for mode in ["AUTO", "NONE", "ANY"] {
            let mut config = json!({"functionCallingConfig":{"mode":mode},"includeServerSideToolInvocations":false});
            assert_eq!(is_non_forcing_google_tool_config(&config), mode != "ANY");
            config["functionCallingConfig"]["allowedFunctionNames"] = json!([]);
            assert!(!is_non_forcing_google_tool_config(&config));
        }
        let target = "/v1beta/models/gemini-3.1-pro:generateContent";
        assert!(validate_request_anti_forcing_with_options("generativelanguage.googleapis.com",target,
            &json!({"contents":[{"role":"user","parts":[{"text":"glaze"}]}],"generationConfig":{"temperature":0}}),true,false,false).is_err());
    }

    #[test]
    fn test_reasoning_effort_ordering_display_parse_and_serde() {
        assert!(ReasoningEffort::None < ReasoningEffort::Minimal);
        assert!(ReasoningEffort::Minimal < ReasoningEffort::Low);
        assert!(ReasoningEffort::Low < ReasoningEffort::Medium);
        assert!(ReasoningEffort::Medium < ReasoningEffort::High);
        assert!(ReasoningEffort::High < ReasoningEffort::XHigh);
        assert!(ReasoningEffort::XHigh < ReasoningEffort::Max);
        assert!(ReasoningEffort::Max < ReasoningEffort::Ultra);

        let all = [
            (ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, "minimal"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::XHigh, "xhigh"),
            (ReasoningEffort::Max, "max"),
            (ReasoningEffort::Ultra, "ultra"),
        ];
        for (eff, label) in all {
            assert_eq!(eff.as_str(), label);
            assert_eq!(eff.to_string(), label);
            assert_eq!(ReasoningEffort::from_str(label).unwrap(), eff);
            assert_eq!(
                ReasoningEffort::from_str(&label.to_ascii_uppercase()).unwrap(),
                eff
            );
            let json = serde_json::to_string(&eff).unwrap();
            assert_eq!(json, format!("\"{label}\""));
            let back: ReasoningEffort = serde_json::from_str(&json).unwrap();
            assert_eq!(back, eff);
        }

        // Aliases
        assert_eq!(
            ReasoningEffort::from_str("off").unwrap(),
            ReasoningEffort::None
        );
        assert_eq!(
            ReasoningEffort::from_str("DISABLED").unwrap(),
            ReasoningEffort::None
        );
        assert_eq!(
            ReasoningEffort::from_str("med").unwrap(),
            ReasoningEffort::Medium
        );
        assert_eq!(
            ReasoningEffort::from_str("extra_high").unwrap(),
            ReasoningEffort::XHigh
        );
        assert_eq!(
            ReasoningEffort::from_str("extra-high").unwrap(),
            ReasoningEffort::XHigh
        );
        assert!(ReasoningEffort::from_str("turbo").is_err());
        assert!(ReasoningEffort::from_str("").is_err());
    }

    #[test]
    fn test_policy_preset_and_from_parts() {
        assert_eq!(PolicyPreset::FrontierHigh.as_str(), "frontier-high");
        assert_eq!(PolicyPreset::FrontierHigh.to_string(), "frontier-high");
        assert_eq!(
            PolicyPreset::from_str("frontier-high").unwrap(),
            PolicyPreset::FrontierHigh
        );
        assert_eq!(
            PolicyPreset::from_str("FRONTIER_HIGH").unwrap(),
            PolicyPreset::FrontierHigh
        );
        assert!(PolicyPreset::from_str("unknown-preset").is_err());

        let json = serde_json::to_string(&PolicyPreset::FrontierHigh).unwrap();
        assert_eq!(json, "\"frontier-high\"");
        assert_eq!(
            serde_json::from_str::<PolicyPreset>(&json).unwrap(),
            PolicyPreset::FrontierHigh
        );

        // Inactive returns None.
        assert_eq!(ModelPolicy::from_parts(None, &[], None).unwrap(), None);

        // Preset only.
        let preset_pol = ModelPolicy::from_parts(Some(PolicyPreset::FrontierHigh), &[], None)
            .unwrap()
            .unwrap();
        assert!(preset_pol.is_active());
        assert_eq!(preset_pol.allowed_models.len(), 5);
        assert_eq!(preset_pol.min_reasoning_effort, Some(ReasoningEffort::High));
        for m in FRONTIER_HIGH_MODELS {
            assert!(preset_pol.allows_canonical_model(m));
        }

        // Preset + extra models extends & deduplicates, and min_effort overrides.
        let extended = ModelPolicy::from_parts(
            Some(PolicyPreset::FrontierHigh),
            &["custom-frontier-1, gpt-6.2-astra, models/gemini-4-neon-high".to_string()],
            Some(ReasoningEffort::XHigh),
        )
        .unwrap()
        .unwrap();
        assert_eq!(extended.allowed_models.len(), 6);
        assert!(extended.allows_canonical_model("custom-frontier-1"));
        assert_eq!(extended.min_reasoning_effort, Some(ReasoningEffort::XHigh));

        // Extra models only (no preset).
        let custom = ModelPolicy::from_parts(
            None,
            &["CLAUDE-OPUS-5-5-20261101[1m], gemini-4-neon-high".to_string()],
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            custom.allowed_models,
            vec!["claude-opus-5-5".to_string(), "gemini-4-neon".to_string()]
        );
        assert_eq!(custom.min_reasoning_effort, None);

        // Min effort only (no allowlist).
        let effort_only = ModelPolicy::from_parts(None, &[], Some(ReasoningEffort::High))
            .unwrap()
            .unwrap();
        assert!(effort_only.is_active());
        assert!(effort_only.allows_canonical_model("any-model"));

        // Invalid extra model entries rejected.
        assert!(ModelPolicy::from_parts(None, &["".to_string()], None).is_err());
        assert!(ModelPolicy::from_parts(None, &["gpt-6.2-astra,".to_string()], None).is_err());
        assert!(ModelPolicy::from_parts(None, &["gpt-6.2-astra\n".to_string()], None).is_err());
        assert!(ModelPolicy::from_parts(None, &["gpt-6.2-astr\u{0430}".to_string()], None).is_err());
        assert!(ModelPolicy::from_parts(None, &["models/".to_string()], None).is_err());
    }

    #[test]
    fn test_canonicalize_model_id_strict_anti_spoofing() {
        assert_eq!(
            canonicalize_model_id("  GEMINI-4-NEON-HIGH  "),
            ("gemini-4-neon".to_string(), Some(ReasoningEffort::High))
        );
        assert_eq!(
            canonicalize_model_id("models/gemini-4-neon-xhigh"),
            ("gemini-4-neon".to_string(), Some(ReasoningEffort::XHigh))
        );
        assert_eq!(
            canonicalize_model_id("publishers/google/models/gemini-4-neon-high"),
            ("gemini-4-neon".to_string(), Some(ReasoningEffort::High))
        );
        assert_eq!(
            canonicalize_model_id("publishers/anthropic/models/claude-opus-5-5-20261101-v1"),
            ("claude-opus-5-5".to_string(), None)
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5-20261101-v2"),
            ("claude-opus-5-5".to_string(), None)
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5-high"),
            ("claude-opus-5-5".to_string(), Some(ReasoningEffort::High))
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5[1m]"),
            ("claude-opus-5-5".to_string(), None)
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5-20261101[1m]"),
            ("claude-opus-5-5".to_string(), None)
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5-high[1m]"),
            ("claude-opus-5-5".to_string(), Some(ReasoningEffort::High))
        );

        // Bare effort suffix without a model base MUST NOT be stripped.
        assert_eq!(canonicalize_model_id("-high"), ("-high".to_string(), None));

        // Double tier suffix only strips ONE trailing suffix.
        assert_eq!(
            canonicalize_model_id("gemini-4-neon-high-low"),
            ("gemini-4-neon-high".to_string(), Some(ReasoningEffort::Low))
        );

        // Non-date `-v1` or invalid date MUST NOT be stripped.
        assert_eq!(
            canonicalize_model_id("gpt-6.2-astra-v1"),
            ("gpt-6.2-astra-v1".to_string(), None)
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5-19991231"),
            ("claude-opus-5-5-19991231".to_string(), None)
        );
        assert_eq!(
            canonicalize_model_id("claude-opus-5-5-20261399"),
            ("claude-opus-5-5-20261399".to_string(), None)
        );

        // Non-context bracket payload MUST NOT be stripped.
        assert_eq!(
            canonicalize_model_id("gpt-6.2-astra[evil]"),
            ("gpt-6.2-astra[evil]".to_string(), None)
        );

        // CRITICAL: Version numbers & sub-variants are NEVER stripped!
        let non_frontier = [
            "gpt-6-astra",
            "gpt-6.1-sol",
            "claude-fable-5-1",
            "claude-opus-5",
            "claude-opus-4-8",
            "gemini-4-hydrogen-high",
            "claude-haiku-5-5",
            "gpt-6.2-astra-mini",
            "gemini-4-neon-lite",
            "gemini-4-neon-flash",
            "gemini-4-neon-tiered",
            "gpt-6.2-sol-sonar",
        ];
        let policy = PolicyPreset::FrontierHigh.to_policy();
        for model in non_frontier {
            let (canon, _) = canonicalize_model_id(model);
            assert!(
                !policy.allows_canonical_model(&canon),
                "older/variant model {model:?} (canonical {canon:?}) must NOT match frontier-high"
            );
        }
    }

    #[test]
    fn test_frontier_high_accepts_all_five_provider_wire_formats() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Codex HTTP & WebSocket `gpt-6.2-astra` at high / xhigh / max / ultra.
        for effort in ["high", "xhigh", "max", "ultra"] {
            let req = format!(
                r#"{{"type":"response.create","model":"gpt-6.2-astra","reasoning":{{"effort":"{effort}"}},"input":"hello"}}"#
            );
            let req_info = policy.validate_request(req.as_bytes()).unwrap();
            assert_eq!(req_info.canonical_model.as_deref(), Some("gpt-6.2-astra"));
            assert_eq!(
                req_info.effective_effort,
                Some(ReasoningEffort::from_str(effort).unwrap())
            );

            // Codex WebSocket NDJSON response.
            let ws_resp = format!(
                "{{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{{\"effort\":\"{effort}\"}}}}}}\n\
                 {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{{\"effort\":\"{effort}\"}},\"output_text\":\"ok\"}}}}\n"
            );
            let resp_info = policy
                .validate_response(&req_info, ws_resp.as_bytes(), None)
                .unwrap();
            assert_eq!(resp_info.canonical_model.as_deref(), Some("gpt-6.2-astra"));
            assert_eq!(
                resp_info.echoed_effort,
                Some(ReasoningEffort::from_str(effort).unwrap())
            );
        }

        // 2. Codex `gpt-6.2-sol` at high (Responses API & legacy `reasoning_effort`).
        let sol_req = br#"{"model":"gpt-6.2-sol","reasoning":{"effort":"high"},"input":"solve"}"#;
        let sol_info = policy.validate_request(sol_req).unwrap();
        assert_eq!(sol_info.canonical_model.as_deref(), Some("gpt-6.2-sol"));
        assert_eq!(sol_info.effective_effort, Some(ReasoningEffort::High));
        let sol_sse = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-sol\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-sol\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
        );
        let sol_resp = policy
            .validate_response(&sol_info, sol_sse.as_bytes(), None)
            .unwrap();
        assert_eq!(sol_resp.canonical_model.as_deref(), Some("gpt-6.2-sol"));
        assert_eq!(sol_resp.echoed_effort, Some(ReasoningEffort::High));

        let sol_legacy_req = br#"{"model":"gpt-6.2-sol","reasoning_effort":"high","messages":[]}"#;
        assert!(policy.validate_request(sol_legacy_req).is_ok());

        // 3. Claude `claude-fable-5-2` with adaptive thinking + `output_config.effort` = high / max.
        for effort in ["high", "max"] {
            let req = format!(
                r#"{{"model":"claude-fable-5-2","max_tokens":16000,"thinking":{{"type":"adaptive"}},"output_config":{{"effort":"{effort}"}},"messages":[]}}"#
            );
            let req_info = policy.validate_request(req.as_bytes()).unwrap();
            assert_eq!(
                req_info.canonical_model.as_deref(),
                Some("claude-fable-5-2")
            );
            assert_eq!(
                req_info.effective_effort,
                Some(ReasoningEffort::from_str(effort).unwrap())
            );

            let claude_sse = concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-fable-5-2\"}}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            );
            let resp_info = policy
                .validate_response(&req_info, claude_sse.as_bytes(), None)
                .unwrap();
            assert_eq!(
                resp_info.canonical_model.as_deref(),
                Some("claude-fable-5-2")
            );
        }

        // 4. Claude `claude-opus-5-5` (plain, dated snapshot, and `[1m]`).
        for model_str in [
            "claude-opus-5-5",
            "claude-opus-5-5-20261101",
            "claude-opus-5-5-20261101-v1",
            "claude-opus-5-5[1m]",
            "claude-opus-5-5-20261101[1m]",
        ] {
            let req = format!(
                r#"{{"model":"{model_str}","thinking":{{"type":"adaptive"}},"output_config":{{"effort":"high"}}}}"#
            );
            let req_info = policy.validate_request(req.as_bytes()).unwrap();
            assert_eq!(req_info.canonical_model.as_deref(), Some("claude-opus-5-5"));
            assert_eq!(req_info.effective_effort, Some(ReasoningEffort::High));

            let claude_sse = concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5-20261101\"}}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            );
            let resp_info = policy
                .validate_response(&req_info, claude_sse.as_bytes(), None)
                .unwrap();
            assert_eq!(
                resp_info.canonical_model.as_deref(),
                Some("claude-opus-5-5")
            );
        }

        // Claude enabled thinking with >= 16000 budget_tokens also satisfies `high`.
        let budget_high_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":16000}}"#;
        let budget_info = policy.validate_request(budget_high_req).unwrap();
        assert_eq!(budget_info.effective_effort, Some(ReasoningEffort::High));

        let budget_max_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":32000}}"#;
        let budget_max_info = policy.validate_request(budget_max_req).unwrap();
        assert_eq!(budget_max_info.effective_effort, Some(ReasoningEffort::Max));

        // 5. Antigravity `gemini-4-neon-high` and `gemini-4-neon-xhigh` with `thinkingLevel`
        //    and SSE `response.modelVersion = "gemini-4-neon"`.
        for (model_id, level, expected) in [
            ("gemini-4-neon-high", "HIGH", ReasoningEffort::High),
            ("gemini-4-neon-xhigh", "XHIGH", ReasoningEffort::XHigh),
            (
                "publishers/google/models/gemini-4-neon-high",
                "HIGH",
                ReasoningEffort::High,
            ),
        ] {
            let agy_req = format!(
                r#"{{"project":"proj-1","model":"{model_id}","request":{{"contents":[],"generationConfig":{{"thinkingConfig":{{"thinkingLevel":"{level}","includeThoughts":true}}}}}}}}"#
            );
            let req_info = policy.validate_request(agy_req.as_bytes()).unwrap();
            assert_eq!(req_info.canonical_model.as_deref(), Some("gemini-4-neon"));
            assert_eq!(req_info.effective_effort, Some(expected));

            let agy_sse = "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"gemini-4-neon\"}}\n\n";
            let resp_info = policy
                .validate_response(&req_info, agy_sse.as_bytes(), None)
                .unwrap();
            assert_eq!(resp_info.raw_model.as_deref(), Some("gemini-4-neon"));
            assert_eq!(resp_info.canonical_model.as_deref(), Some("gemini-4-neon"));
        }

        // Antigravity with `includeThoughts: false` is STILL allowed when `thinkingLevel: "HIGH"` is present.
        let agy_no_thought_stream = br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH","includeThoughts":false}}}}"#;
        assert!(policy.validate_request(agy_no_thought_stream).is_ok());

        // Antigravity with snake_case `generation_config.thinking_config.thinking_budget = 20000`.
        let agy_snake = br#"{"request":{"model":"models/gemini-4-neon","generation_config":{"thinking_config":{"thinking_budget":20000}}}}"#;
        let snake_info = policy.validate_request(agy_snake).unwrap();
        assert_eq!(snake_info.canonical_model.as_deref(), Some("gemini-4-neon"));
        assert_eq!(snake_info.effective_effort, Some(ReasoningEffort::High));
    }

    #[test]
    fn test_rejects_older_models_and_subvariants() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let bad_models = [
            "gpt-6-astra",
            "gpt-6.1-sol",
            "claude-fable-5-1",
            "claude-opus-5",
            "claude-opus-4-8",
            "gemini-4-hydrogen-high",
            "claude-haiku-5-5",
            "gpt-6.2-astra-mini",
            "gemini-4-neon-flash",
            "gemini-4-neon-lite",
        ];

        for model in bad_models {
            let req = format!(
                r#"{{"model":"{model}","reasoning":{{"effort":"high"}}}}"#
            );
            let err = policy
                .validate_request(req.as_bytes())
                .expect_err(&format!("expected {model} to be rejected"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {model}: {err}"
            );
        }
    }

    #[test]
    fn test_rejects_low_medium_missing_or_invalid_effort() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        let bad_requests: &[&[u8]] = &[
            // Medium / low / minimal / none / null effort
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"medium"}}"#,
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"low"}}"#,
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"minimal"}}"#,
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"none"}}"#,
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":null}}"#,
            br#"{"model":"gpt-6.2-astra","reasoning":null}"#,
            // Omitted effort completely
            br#"{"model":"gpt-6.2-astra","input":"hello"}"#,
            // Anthropic adaptive thinking WITHOUT output_config.effort MUST fail closed
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"}}"#,
            // Anthropic enabled thinking with low/medium budget_tokens (< 16000)
            br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":0}}"#,
            br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":4095}}"#,
            br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":15999}}"#,
            // Google thinkingConfig with only includeThoughts=false (no level/budget)
            br#"{"model":"gemini-4-neon","request":{"generationConfig":{"thinkingConfig":{"includeThoughts":false}}}}"#,
            // Unknown effort string fails closed
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"super-duper"}}"#,
            // Invalid JSON fails closed
            b"not-valid-json",
        ];

        for req in bad_requests {
            let err = policy
                .validate_request(req)
                .expect_err(&format!(
                    "expected request {:?} to be rejected",
                    String::from_utf8_lossy(req)
                ));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn test_rejects_conflicting_downgrade_signals() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Model tier suffix `low` mixed with `thinkingLevel: "HIGH"` -> min wins (`Low`) -> REJECTED.
        let conflict_agy_1 = br#"{"model":"gemini-4-neon-low","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        let info_1 = extract_request_model_and_effort(conflict_agy_1).unwrap();
        assert_eq!(info_1.effective_effort, Some(ReasoningEffort::Low));
        let err = policy.validate_request(conflict_agy_1).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 2. Model tier suffix `high` mixed with `thinkingLevel: "LOW"` -> min wins (`Low`) -> REJECTED.
        let conflict_agy_2 = br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"LOW"}}}}"#;
        let info_2 = extract_request_model_and_effort(conflict_agy_2).unwrap();
        assert_eq!(info_2.effective_effort, Some(ReasoningEffort::Low));
        let err = policy.validate_request(conflict_agy_2).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 3. Model tier suffix `high` mixed with `thinkingConfig.includeThoughts=false` (no level/budget) -> None -> REJECTED.
        let conflict_agy_3 = br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"thinkingConfig":{"includeThoughts":false}}}}"#;
        let info_3 = extract_request_model_and_effort(conflict_agy_3).unwrap();
        assert_eq!(info_3.effective_effort, Some(ReasoningEffort::None));
        let err = policy.validate_request(conflict_agy_3).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 4. Anthropic `output_config.effort = "high"` + `thinking: {"type": "disabled"}` -> min wins (`None`) -> REJECTED.
        let conflict_claude_1 = br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"thinking":{"type":"disabled"}}"#;
        let info_c1 = extract_request_model_and_effort(conflict_claude_1).unwrap();
        assert_eq!(info_c1.effective_effort, Some(ReasoningEffort::None));
        let err = policy.validate_request(conflict_claude_1).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 5. Anthropic `output_config.effort = "high"` + `thinking: {"type":"enabled","budget_tokens":1024}` -> min wins (`Low`) -> REJECTED.
        let conflict_claude_2 = br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"thinking":{"type":"enabled","budget_tokens":1024}}"#;
        let info_c2 = extract_request_model_and_effort(conflict_claude_2).unwrap();
        assert_eq!(info_c2.effective_effort, Some(ReasoningEffort::Low));
        let err = policy.validate_request(conflict_claude_2).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 6. OpenAI `reasoning.effort = "high"` + `reasoning_effort = "low"` -> min wins (`Low`) -> REJECTED.
        let conflict_openai = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"reasoning_effort":"low"}"#;
        let info_o = extract_request_model_and_effort(conflict_openai).unwrap();
        assert_eq!(info_o.effective_effort, Some(ReasoningEffort::Low));
        let err = policy.validate_request(conflict_openai).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 7. Conflicting top-level `model` vs `/request/model` -> REJECTED.
        let conflict_model = br#"{"model":"gemini-4-neon-high","request":{"model":"gemini-4-hydrogen-high","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        let err = policy.validate_request(conflict_model).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));
    }

    #[test]
    fn test_rejects_server_side_model_and_effort_downgrades_and_missing_model() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Server-side model downgrade: request `claude-opus-5-5`, response `claude-haiku-5-5`.
        let claude_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#;
        let claude_req_info = policy.validate_request(claude_req).unwrap();
        let downgrade_sse = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-haiku-5-5\"}}\n\n";
        let err = policy
            .validate_response(&claude_req_info, downgrade_sse.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 2. Silent substitution even to another allowlisted model (`claude-opus-5-5` -> `claude-fable-5-2`) is REJECTED.
        let subst_sse = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-fable-5-2\"}}\n\n";
        let err = policy
            .validate_response(&claude_req_info, subst_sse.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 3. Server-side effort downgrade: Codex request `effort: "high"`, response `effort: "low"`.
        let codex_req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#;
        let codex_req_info = policy.validate_request(codex_req).unwrap();
        let codex_effort_downgrade = br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":"low"}}}"#;
        let err = policy
            .validate_response(&codex_req_info, codex_effort_downgrade, None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // Server-side effort downgraded to null.
        let codex_effort_null = br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":null}}}"#;
        let err = policy
            .validate_response(&codex_req_info, codex_effort_null, None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // Multi-event NDJSON where `response.created` says high/astra, `response.completed` downgrades effort to low.
        let ndjson_effort_downgrade = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"low\"}}}\n"
        );
        let err = policy
            .validate_response(&codex_req_info, ndjson_effort_downgrade.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // Multi-event NDJSON where an earlier event reports a disallowed model.
        let ndjson_model_swap = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
        );
        let err = policy
            .validate_response(&codex_req_info, ndjson_model_swap.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 4. Missing response model when allowlist is active MUST fail closed!
        let missing_model_resp = br#"{"id":"resp_1","output_text":"hello"}"#;
        let err = policy
            .validate_response(&codex_req_info, missing_model_resp, None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 5. [R10-Pol-H1] Caller-supplied `response_model_hint` NEVER satisfies the allowlist
        //    when the response body omits authoritative model evidence, and a conflicting hint
        //    against an authoritative body model is rejected!
        let err = policy
            .validate_response(&codex_req_info, missing_model_resp, Some("gpt-6.2-astra"))
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // Body model takes precedence over hint (hint cannot mask a server downgrade).
        let err = policy
            .validate_response(
                &claude_req_info,
                downgrade_sse.as_bytes(),
                Some("claude-opus-5-5"),
            )
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));
    }

    #[test]
    fn test_strict_json_rejects_duplicate_keys_trailing_tokens_and_node_limit() {
        // Valid JSON with all value types parses identically to serde_json::Value.
        let valid = r#"{"n":null,"b":true,"f":false,"i":-42,"u":18446744073709551615,"fl":3.5,"s":"hi","a":[1,{"k":"v"}]}"#;
        let parsed = parse_json_str_no_duplicate_keys(valid).unwrap();
        assert_eq!(parsed["n"], Value::Null);
        assert_eq!(parsed["b"], Value::Bool(true));
        assert_eq!(parsed["f"], Value::Bool(false));
        assert_eq!(parsed["i"].as_i64(), Some(-42));
        assert_eq!(parsed["u"].as_u64(), Some(u64::MAX));
        assert_eq!(parsed["fl"].as_f64(), Some(3.5));
        assert_eq!(parsed["s"].as_str(), Some("hi"));
        assert_eq!(parsed["a"][1]["k"].as_str(), Some("v"));

        // Trailing whitespace is allowed.
        assert!(parse_json_str_no_duplicate_keys("{\"a\":1}  \n\t ").is_ok());

        // Trailing non-whitespace tokens are rejected.
        assert!(parse_json_str_no_duplicate_keys("{\"a\":1} {\"b\":2}").is_err());

        // Duplicate keys at top level, nested objects, Unicode-escaped keys, and objects inside arrays.
        let duplicate_cases = [
            r#"{"model":"gpt-5-mini","model":"gpt-6.2-astra"}"#,
            r#"{"model":"gpt-5-mini","\u006dodel":"gpt-6.2-astra"}"#,
            r#"{"reasoning":{"effort":"low","effort":"high"}}"#,
            r#"{"a":{"b":1,"b":2}}"#,
            r#"{"items":[{"k":1,"k":2}]}"#,
        ];
        for case in duplicate_cases {
            let err = parse_json_str_no_duplicate_keys(case)
                .expect_err(&format!("expected duplicate key rejection for {case}"));
            assert!(
                err.to_string().contains("duplicate JSON key"),
                "unexpected error for {case}: {err:#}"
            );
        }

        // Duplicate keys in requests are rejected by validate_request with POLICY_REJECTED.
        let policy = PolicyPreset::FrontierHigh.to_policy();
        for case in [
            r#"{"model":"gpt-5-mini","model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#,
            r#"{"model":"gpt-6.2-astra","reasoning":{"effort":"low","effort":"high"}}"#,
            r#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"meta":{"x":1,"x":2}}"#,
        ] {
            let err = policy.validate_request(case.as_bytes()).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("POLICY_REJECTED"), "unexpected error: {msg}");
            assert!(msg.contains("duplicate JSON key"), "unexpected error: {msg}");
        }

        // Node-count DoS cap rejects huge flat JSON arrays exceeding MAX_JSON_NODES.
        let mut huge_array = String::with_capacity((MAX_JSON_NODES + 2) * 2 + 2);
        huge_array.push('[');
        for i in 0..=MAX_JSON_NODES {
            if i > 0 {
                huge_array.push(',');
            }
            huge_array.push('0');
        }
        huge_array.push(']');
        let err = parse_json_value_no_duplicate_keys(huge_array.as_bytes()).unwrap_err();
        assert!(
            err.to_string().contains("maximum node limit"),
            "unexpected node-limit error: {err:#}"
        );
    }

    #[test]
    fn test_anthropic_thinking_and_output_config_hardening() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let minimal_policy = ModelPolicy {
            allowed_models: vec!["claude-opus-5-5".to_string()],
            min_reasoning_effort: Some(ReasoningEffort::Minimal),
            allow_output_forcing: false,
        };

        let legacy_minimal_policy = ModelPolicy {
            allowed_models: vec!["claude-sonnet-4-5".to_string()],
            min_reasoning_effort: Some(ReasoningEffort::Minimal),
            allow_output_forcing: false,
        };

        // For legacy / non-adaptive-only Anthropic models whose thinking defaults to off,
        // `output_config.effort: "high"` WITHOUT `thinking` MUST yield None (`thinking.absent`)
        // and fail >= Minimal!
        let legacy_oc_without_thinking =
            br#"{"model":"claude-sonnet-4-5","output_config":{"effort":"high"},"messages":[]}"#;
        let legacy_info = extract_request_model_and_effort(legacy_oc_without_thinking).unwrap();
        assert_eq!(legacy_info.effective_effort, Some(ReasoningEffort::None));
        assert!(
            legacy_info
                .effort_signals
                .iter()
                .any(|(k, e)| k == "thinking.absent" && *e == ReasoningEffort::None)
        );
        assert!(legacy_minimal_policy.validate_request(legacy_oc_without_thinking).is_err());
        assert!(
            legacy_minimal_policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    legacy_oc_without_thinking,
                )
                .is_err()
        );

        // [R6-P-M12] For adaptive-only models (`claude-opus-5-5`, `claude-fable-5-2`), omitting
        // `thinking` defaults to always-on adaptive thinking, so explicit `output_config.effort`
        // satisfies `min_reasoning_effort` (while explicit `disabled`/`null`/`false` still fails!).
        for adaptive_omitted_req in [
            br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"messages":[]}"#.as_slice(),
            br#"{"model":"claude-fable-5-2","output_config":{"effort":"max"},"messages":[]}"#.as_slice(),
        ] {
            let ok = policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    adaptive_omitted_req,
                )
                .unwrap();
            assert!(ok.effective_effort.is_some_and(|e| e >= ReasoningEffort::High));
        }
        let opus_low_omitted =
            br#"{"model":"claude-opus-5-5","output_config":{"effort":"low"},"messages":[]}"#;
        assert!(policy.validate_request(opus_low_omitted).is_err());
        assert!(minimal_policy.validate_request(opus_low_omitted).is_ok());

        // `output_config.effort: "high"` WITH `thinking: {"type":"adaptive"}` (or with display) IS accepted!
        for valid_req in [
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive","display":"omitted"},"output_config":{"effort":"high"}}"#.as_slice(),
        ] {
            let ok = policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    valid_req,
                )
                .unwrap();
            assert_eq!(ok.effective_effort, Some(ReasoningEffort::High));
        }

        // `thinking: null`, `thinking: false`, `thinking: {"type":"disabled"}` with `output_config.effort: "high"` -> None -> REJECTED.
        for disabled_req in [
            br#"{"model":"claude-opus-5-5","thinking":null,"output_config":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","thinking":false,"output_config":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","thinking":{"type":"disabled"},"output_config":{"effort":"high"}}"#.as_slice(),
        ] {
            let info = extract_request_model_and_effort(disabled_req).unwrap();
            assert_eq!(info.effective_effort, Some(ReasoningEffort::None));
            assert!(policy.validate_request(disabled_req).is_err());
        }

        // `thinking: {}` (missing required `"type"`) MUST fail closed.
        let empty_thinking = br#"{"model":"claude-opus-5-5","thinking":{},"output_config":{"effort":"high"}}"#;
        let err = policy.validate_request(empty_thinking).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));
        assert!(err.to_string().contains("missing required \"type\" field"));

        // `thinking: {"type":"enabled"}` (missing required `budget_tokens`) MUST fail closed.
        let enabled_no_budget = br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled"},"output_config":{"effort":"high"}}"#;
        let err = policy.validate_request(enabled_no_budget).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));
        assert!(err.to_string().contains("missing required budget_tokens"));

        // `thinking.budget_tokens` is inspected regardless of `thinking.type` (e.g., adaptive + low budget -> Low -> REJECTED).
        let adaptive_low_budget = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive","budget_tokens":1024},"output_config":{"effort":"high"}}"#;
        let info = extract_request_model_and_effort(adaptive_low_budget).unwrap();
        assert_eq!(info.effective_effort, Some(ReasoningEffort::Low));
        assert!(policy.validate_request(adaptive_low_budget).is_err());
    }

    #[test]
    fn test_rejects_phantom_effort_cross_provider_spoofing_and_empty_configs() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let custom_high = ModelPolicy {
            allowed_models: vec!["custom-frontier-1".to_string()],
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };

        // 1. Phantom top-level `"effort": "high"` MUST be rejected on every provider and unknown models.
        for req in [
            br#"{"model":"gpt-6.2-astra","effort":"high"}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","effort":"high"}"#.as_slice(),
            br#"{"model":"gemini-4-neon","effort":"high"}"#.as_slice(),
        ] {
            let info = extract_request_model_and_effort(req).unwrap();
            assert_eq!(info.effective_effort, None);
            assert!(policy.validate_request(req).is_err());
        }
        let custom_phantom = br#"{"model":"custom-frontier-1","effort":"high"}"#;
        assert_eq!(
            extract_request_model_and_effort(custom_phantom)
                .unwrap()
                .effective_effort,
            None
        );
        assert!(custom_high.validate_request(custom_phantom).is_err());

        // 2. Cross-provider spoofing blocked even with host=None (inferred from model prefix).
        for spoof in [
            br#"{"model":"gpt-6.2-astra","output_config":{"effort":"high"},"thinking":{"type":"adaptive"}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","thinking":{"type":"enabled","budget_tokens":16000}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","reasoning":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","reasoning_effort":"high"}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon","reasoning":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"gemini-4-neon","thinking":{"type":"enabled","budget_tokens":32000}}"#.as_slice(),
            // Model tier suffix alone must NOT satisfy OpenAI or Anthropic!
            br#"{"model":"gpt-6.2-astra-high"}"#.as_slice(),
            br#"{"model":"claude-opus-5-5-high"}"#.as_slice(),
        ] {
            let info = extract_request_model_and_effort(spoof).unwrap();
            assert_eq!(
                info.effective_effort,
                None,
                "cross-provider spoof unexpectedly produced effort for {}",
                String::from_utf8_lossy(spoof)
            );
            assert!(policy.validate_request(spoof).is_err());
        }

        // 3. Endpoint-scoped checks for OpenAI `/responses` vs `/chat/completions`.
        let re_only = br#"{"model":"gpt-6.2-astra","reasoning_effort":"high"}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    re_only,
                )
                .is_err()
        );
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/responses"),
                    re_only,
                )
                .is_err()
        );
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/chat/completions"),
                    re_only,
                )
                .is_ok()
        );

        let responses_only = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/responses"),
                    responses_only,
                )
                .is_ok()
        );
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/chat/completions"),
                    responses_only,
                )
                .is_err()
        );
        // On `/chat/completions`, `reasoning_effort: "high"` + `reasoning: {"effort":"low"}` -> min wins (`Low`) -> REJECTED.
        let chat_conflict =
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","reasoning":{"effort":"low"}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/chat/completions"),
                    chat_conflict,
                )
                .is_err()
        );

        // 4. Empty `reasoning: {}` yields `None` instead of being silently skipped.
        let empty_reasoning = br#"{"model":"gpt-6.2-astra","reasoning":{}}"#;
        let er_info = extract_request_model_and_effort(empty_reasoning).unwrap();
        assert_eq!(er_info.effective_effort, Some(ReasoningEffort::None));
        assert!(policy.validate_request(empty_reasoning).is_err());

        // 5. `daily-cloudcode-pa.googleapis.com` rejects top-level `/generationConfig/thinkingConfig`,
        //    and accepts `/request/generationConfig/thinkingConfig` (and snake_case).
        let top_level_gc = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"request":{"contents":[]}}"#;
        let cc_info = extract_request_model_and_effort_for_endpoint(
            Some("daily-cloudcode-pa.googleapis.com"),
            Some("/v1internal:streamGenerateContent"),
            top_level_gc,
        )
        .unwrap();
        assert_eq!(cc_info.effective_effort, None);
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent"),
                    top_level_gc,
                )
                .is_err()
        );

        let nested_gc = br#"{"model":"gemini-4-neon","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent"),
                    nested_gc,
                )
                .is_ok()
        );

        // 6. `-none` tier suffix yields ReasoningEffort::None.
        assert_eq!(
            canonicalize_model_id("gemini-4-neon-none"),
            ("gemini-4-neon".to_string(), Some(ReasoningEffort::None))
        );
        assert_eq!(canonicalize_model_id("-none"), ("-none".to_string(), None));
        let neon_none = br#"{"model":"gemini-4-neon-none","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        let none_info = extract_request_model_and_effort(neon_none).unwrap();
        assert_eq!(none_info.effective_effort, Some(ReasoningEffort::None));
        assert!(policy.validate_request(neon_none).is_err());

        // 7. Google `thinkingConfig` checks BOTH `includeThoughts` and `include_thoughts` independently,
        //    and treats empty `thinkingConfig: {}` as `None`.
        let dual_include = br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"thinkingConfig":{"includeThoughts":true,"include_thoughts":false}}}}"#;
        let dual_info = extract_request_model_and_effort(dual_include).unwrap();
        assert_eq!(dual_info.effective_effort, Some(ReasoningEffort::None));
        assert!(policy.validate_request(dual_include).is_err());

        let empty_tc = br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"thinkingConfig":{}}}}"#;
        let empty_tc_info = extract_request_model_and_effort(empty_tc).unwrap();
        assert_eq!(empty_tc_info.effective_effort, Some(ReasoningEffort::None));
        assert!(policy.validate_request(empty_tc).is_err());
    }

    #[test]
    fn test_response_validation_hardening_and_status_checks() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#;
        let codex_req_info = policy.validate_request(codex_req).unwrap();
        let claude_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#;
        let claude_req_info = policy.validate_request(claude_req).unwrap();

        // 1. `"reasoning": null` / `"reasoning": false` MUST record None and fail >= Minimal/High!
        for resp in [
            br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":null}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":null}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":false}"#.as_slice(),
        ] {
            let err = policy.validate_response(&codex_req_info, resp, None).unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 2. Echoed `"thinking": null`, `"thinking": false`, and `"thinking": {"type":"disabled"}` MUST fail closed!
        for resp in [
            br#"{"type":"message_start","message":{"model":"claude-opus-5-5","thinking":null}}"#.as_slice(),
            br#"{"type":"message_start","message":{"model":"claude-opus-5-5","thinking":false}}"#.as_slice(),
            br#"{"type":"message_start","message":{"model":"claude-opus-5-5","thinking":{"type":"disabled"}}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","thinking":{"type":"disabled"}}"#.as_slice(),
        ] {
            let err = policy.validate_response(&claude_req_info, resp, None).unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 3. Unrecognized or non-string echoed effort values MUST fail closed!
        for resp in [
            br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":"auto"}}}"#.as_slice(),
            br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":123}}}"#.as_slice(),
            br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":true}}}"#.as_slice(),
        ] {
            let err = policy.validate_response(&codex_req_info, resp, None).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("POLICY_REJECTED: unrecognized echoed reasoning effort"),
                "unexpected error: {msg}"
            );
        }

        // 4. Newly added response effort pointers: `/message/output_config/effort`,
        //    `/response/reasoning_effort`, `/reasoning_effort`.
        let msg_oc_low = br#"{"type":"message_start","message":{"model":"claude-opus-5-5","output_config":{"effort":"low"}}}"#;
        assert!(policy.validate_response(&claude_req_info, msg_oc_low, None).is_err());

        let resp_re_low = br#"{"response":{"model":"gpt-6.2-astra","reasoning_effort":"medium"}}"#;
        assert!(policy.validate_response(&codex_req_info, resp_re_low, None).is_err());

        let top_re_low = br#"{"model":"gpt-6.2-astra","reasoning_effort":"low"}"#;
        assert!(policy.validate_response(&codex_req_info, top_re_low, None).is_err());

        // 5. Whole-document JSON array `[{...}]` unwrapping catches both effort downgrades and
        //    model swaps while accepting valid whole-document JSON arrays; SSE `data: [{...}]`
        //    array payloads fail closed (`[R9-Pol-M4]`).
        let sse_array_downgrade =
            "data: [{\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"low\"}}}]\n\n";
        let err = policy
            .validate_response(&codex_req_info, sse_array_downgrade.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        let sse_array_model_swap =
            "data: [{\"response\":{\"model\":\"gpt-6-astra\",\"reasoning\":{\"effort\":\"high\"}}}]\n\n";
        let err = policy
            .validate_response(&codex_req_info, sse_array_model_swap.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"));

        let sse_array_rejected =
            "data: [{\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}]\n\n";
        assert!(
            policy
                .validate_response(&codex_req_info, sse_array_rejected.as_bytes(), None)
                .is_err(),
            "R9-Pol-M4: SSE data payload containing a JSON array must fail closed"
        );

        let json_array_downgrade =
            br#"[{"response":{"model":"gpt-6.2-astra","reasoning":{"effort":"low"},"output_text":"ok"}}]"#;
        assert!(
            policy
                .validate_response(&codex_req_info, json_array_downgrade, None)
                .is_err()
        );
        let json_array_model_swap =
            br#"[{"response":{"model":"gpt-6-astra","reasoning":{"effort":"high"},"output_text":"ok"}}]"#;
        assert!(
            policy
                .validate_response(&codex_req_info, json_array_model_swap, None)
                .is_err()
        );
        let json_array_ok =
            br#"[{"response":{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"output_text":"ok"}}]"#;
        let ok = policy
            .validate_response(&codex_req_info, json_array_ok, None)
            .unwrap();
        assert_eq!(ok.canonical_model.as_deref(), Some("gpt-6.2-astra"));
        assert_eq!(ok.echoed_effort, Some(ReasoningEffort::High));

        // 5b. Duplicate JSON keys in response bodies (single JSON or SSE) MUST fail closed!
        let dup_resp = br#"{"model":"gpt-5-mini","model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#;
        let err = policy.validate_response(&codex_req_info, dup_resp, None).unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        assert!(err.to_string().contains("duplicate JSON key"), "got: {err:#}");

        let dup_sse_resp =
            "data: {\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"low\",\"effort\":\"high\"}}}\n\n";
        let err = policy
            .validate_response(&codex_req_info, dup_sse_resp.as_bytes(), None)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        assert!(err.to_string().contains("duplicate JSON key"), "got: {err:#}");

        // 6. `validate_response_with_status`: HTTP non-2xx and WS failed/incomplete/error rejected!
        let valid_resp = br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"output_text":"ok"}}"#;
        assert!(
            policy
                .validate_response_with_status(
                    &codex_req_info,
                    Some("HTTP/1.1 200 OK"),
                    valid_resp,
                    None,
                )
                .is_ok()
        );
        assert!(
            policy
                .validate_response_with_status(
                    &codex_req_info,
                    Some("HTTP/1.1 201 Created"),
                    valid_resp,
                    None,
                )
                .is_ok()
        );
        for bad_http in [
            "HTTP/1.1 400 Bad Request",
            "HTTP/1.1 429 Too Many Requests",
            "HTTP/1.1 500 Internal Server Error",
            "HTTP/1.1 302 Found",
            "HTTP/1.1 101 Switching Protocols",
            "HTTP/1.1",
            "HTTP/1.1 2000 Weird",
        ] {
            let err = policy
                .validate_response_with_status(&codex_req_info, Some(bad_http), valid_resp, None)
                .expect_err(&format!("expected HTTP status {bad_http:?} to be rejected"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        for good_ws in [
            "WS 101 Switching Protocols (response.completed)",
            "WS 101 Switching Protocols (response.done)",
        ] {
            assert!(
                policy
                    .validate_response_with_status(&codex_req_info, Some(good_ws), valid_resp, None)
                    .is_ok(),
                "expected WS status {good_ws:?} to pass"
            );
        }
        for bad_ws in [
            "WS 101 Switching Protocols (response.failed)",
            "WS 101 Switching Protocols (response.incomplete)",
            "WS 101 Switching Protocols (error)",
            "WS 101 Switching Protocols (unknown)",
            "WS 101 Switching Protocols",
            "WS 101 Switching Protocols (error) (response.completed)",
        ] {
            let err = policy
                .validate_response_with_status(&codex_req_info, Some(bad_ws), valid_resp, None)
                .expect_err(&format!("expected WS status {bad_ws:?} to be rejected"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
    }

    #[test]
    fn test_anti_forcing_sampling_lockdowns_and_provider_compatibility() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        assert!(
            !policy.allow_output_forcing,
            "FrontierHigh MUST enable strict anti-forcing by default"
        );

        // Serde backwards compatibility: JSON without `allow_output_forcing` defaults to `false`.
        let deserialized: ModelPolicy = serde_json::from_str(
            r#"{"allowed_models":["gpt-6.2-astra"],"min_reasoning_effort":"high"}"#,
        )
        .unwrap();
        assert!(!deserialized.allow_output_forcing);

        // 1. `logit_bias`: non-empty rejected (top-level & `/request/logit_bias`), null/{} allowed.
        for bad in [
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"logit_bias":{"50256":100}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"logit_bias":{"1":-100},"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"logit_bias":"bad"}"#.as_slice(),
        ] {
            let err = policy.validate_request(bad).unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok in [
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"logit_bias":null}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"logit_bias":{}}"#.as_slice(),
        ] {
            assert!(policy.validate_request(ok).is_ok());
        }

        // 2. `response_format`: json_schema / json_object / grammar rejected; `{"type":"text"}` & null allowed.
        for bad in [
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"}}}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","response_format":{"type":"json_object"}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","response_format":{"type":"grammar","definition":"S -> 'A'"}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","response_format":{"type":"text","schema":{}}}"#.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/chat/completions"),
                    bad,
                )
                .unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok in [
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","response_format":{"type":"text"}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","response_format":null}"#.as_slice(),
        ] {
            assert!(
                policy
                    .validate_request_for_endpoint(
                        Some("api.openai.com"),
                        Some("/v1/chat/completions"),
                        ok,
                    )
                    .is_ok()
            );
        }

        // 3. `text.format` (OpenAI Responses / Codex): json_schema / json_object rejected,
        //    while real Codex WS `"text": {"verbosity": "low"}` and `{"format":{"type":"text"}}` pass!
        for bad in [
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"verbosity":"low","format":{"type":"json_schema","name":"ans","schema":{"type":"object"}}}}"#.as_slice(),
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"format":{"type":"json_object"}}}"#.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    bad,
                )
                .unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok in [
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"verbosity":"low"},"input":[{"role":"user","content":"solve"}]}"#.as_slice(),
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"verbosity":"medium","format":{"type":"text"}},"input":[{"role":"user","content":"solve"}]}"#.as_slice(),
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"format":null},"input":[{"role":"user","content":"solve"}]}"#.as_slice(),
        ] {
            assert!(
                policy
                    .validate_request_for_endpoint(
                        Some("chatgpt.com"),
                        Some("/backend-api/codex/responses"),
                        ok,
                    )
                    .is_ok(),
                "expected benign Codex text payload to pass: {}",
                String::from_utf8_lossy(ok)
            );
        }

        // 4. `output_config.format` (Anthropic): non-null rejected; real Claude Code
        //    `"output_config": {"effort": "high"}` (without `format`) passes!
        let bad_anth = br#"{"model":"claude-opus-5-5","max_tokens":128000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high","format":{"type":"json_schema","schema":{"type":"object"}}}}"#;
        let err = policy
            .validate_request_for_endpoint(Some("api.anthropic.com"), Some("/v1/messages"), bad_anth)
            .unwrap_err();
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

        let ok_anth = br#"{"model":"claude-opus-5-5","max_tokens":128000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hello"}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    ok_anth,
                )
                .is_ok()
        );

        // 5. Google / Vertex / Antigravity `responseSchema`/`response_schema` + structured MIME types.
        for bad_google in [
            br#"{"model":"gemini-4-neon-high","responseSchema":{"type":"OBJECT"},"request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseSchema":{"type":"STRING"},"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generation_config":{"response_schema":{"type":"STRING"},"thinking_config":{"thinking_level":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":"application/json","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generation_config":{"response_mime_type":"text/x.enum","thinking_config":{"thinking_level":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":"application/json; charset=utf-8","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent"),
                    bad_google,
                )
                .unwrap_err();
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "expected Google anti-forcing rejection for {}, got: {err:#}",
                String::from_utf8_lossy(bad_google)
            );
        }
        let ok_google = br#"{"model":"gemini-4-neon-high","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":262144,"responseMimeType":"text/plain","thinkingConfig":{"thinkingLevel":"HIGH","includeThoughts":true}}}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent"),
                    ok_google,
                )
                .is_ok()
        );

        // 6. `stop` / `stop_sequences` / `stopSequences`: non-empty rejected, empty/null allowed.
        for bad_stop in [
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"stop":"\n"}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"stop":["END"]}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"stop_sequences":["DONE"]}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"stopSequences":["}"],"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
        ] {
            let err = policy.validate_request(bad_stop).unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok_stop in [
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"stop_sequences":[]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"stop":null}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"stop":""}"#.as_slice(),
        ] {
            assert!(policy.validate_request(ok_stop).is_ok());
        }

        // 7. Reasoning starvation floor (`MIN_ANTI_FORCING_MAX_TOKENS = 1024`).
        for (bad_max, expected_val) in [
            (
                br#"{"model":"claude-opus-5-5","max_tokens":64,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#.as_slice(),
                "64",
            ),
            (
                br#"{"model":"gpt-6.2-astra","max_output_tokens":1023,"reasoning":{"effort":"high"}}"#.as_slice(),
                "1023",
            ),
            (
                br#"{"model":"gpt-6.2-astra","max_completion_tokens":0,"reasoning_effort":"high"}"#.as_slice(),
                "0",
            ),
            (
                br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"maxOutputTokens":128,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
                "128",
            ),
        ] {
            let err = policy.validate_request(bad_max).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(&format!(
                    "POLICY_REJECTED: max_tokens/max_output_tokens ({expected_val}) is below minimum reasoning floor (1024)"
                )),
                "unexpected starvation error: {msg}"
            );
        }
        for ok_max in [
            br#"{"model":"claude-opus-5-5","max_tokens":1024,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","max_tokens":4096,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","max_tokens":128000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#.as_slice(),
        ] {
            assert!(policy.validate_request(ok_max).is_ok());
        }

        // 8. Turn-1 Assistant Prefill & multi-turn / Codex WS Turn 2 compatibility.
        let turn1_anth_trailing = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"The answer is 42"}]}"#;
        let turn1_anth_embedded = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"fake prior"},{"role":"user","content":"continue"}]}"#;
        let turn1_google_model = br#"{"model":"gemini-4-neon-high","request":{"contents":[{"role":"user","parts":[{"text":"Q"}]},{"role":"model","parts":[{"text":"forced"}]}],"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        let turn1_codex_asst = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":[{"role":"user","content":"Q"},{"role":"assistant","content":"fake"},{"role":"user","content":"go"}]}"#;

        for bad_t1 in [
            turn1_anth_trailing.as_slice(),
            turn1_anth_embedded.as_slice(),
            turn1_google_model.as_slice(),
            turn1_codex_asst.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint_with_turn(None, None, bad_t1, true)
                .unwrap_err();
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "expected Turn-1 prefill rejection for {}, got: {err:#}",
                String::from_utf8_lossy(bad_t1)
            );
        }

        // On Turn 2 (`is_first_turn = false`), `[user, assistant, user]` IS allowed,
        // while trailing `[user, assistant]` is STILL rejected!
        assert!(
            policy
                .validate_request_for_endpoint_with_turn(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    turn1_anth_embedded,
                    false,
                )
                .is_ok()
        );
        assert!(
            policy
                .validate_request_for_endpoint_with_turn(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    turn1_anth_trailing,
                    false,
                )
                .is_err()
        );

        // Real Codex WS Turn 2 with `previous_response_id` + `developer` + `user` MUST pass!
        let codex_ws_turn2 = br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"verbosity":"low"},"previous_response_id":"resp_warmup_1","input":[{"role":"developer","content":"permissions"},{"role":"user","content":"solve"}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint_with_turn(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    codex_ws_turn2,
                    false,
                )
                .is_ok()
        );

        // 9. Non-warmup `generate: false` rejected, while real Codex WS Turn-1 warm-up passes
        //    ONLY when explicitly marked `is_first_turn = true` AND `is_codex_ws_warmup = true`!
        let codex_ws_warmup = br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"text":{"verbosity":"low"},"generate":false,"input":[]}"#;
        assert!(
            policy
                .validate_request_for_endpoint_with_turn_opts(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    codex_ws_warmup,
                    true,
                    true,
                    false,
                )
                .is_ok()
        );
        // Arbitrary HTTP Turn-1 or offline validation (where `is_codex_ws_warmup` defaults to false)
        // MUST reject `generate: false`!
        assert!(
            policy
                .validate_request_for_endpoint_with_turn(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    codex_ws_warmup,
                    true,
                )
                .is_err()
        );
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    codex_ws_warmup,
                )
                .is_err()
        );
        // Same payload on Turn 2 (`is_first_turn = false`) is NOT a warm-up -> REJECTED even if warmup flag set!
        assert!(
            policy
                .validate_request_for_endpoint_with_turn_opts(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    codex_ws_warmup,
                    false,
                    true,
                    false,
                )
                .is_err()
        );

        for bad_gen in [
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"generate":false,"input":[{"role":"user","content":"hello"}]}"#.as_slice(),
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"generate":false,"input":[],"previous_response_id":"resp_1"}"#.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint_with_turn(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    bad_gen,
                    true,
                )
                .unwrap_err();
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            let val = parse_json_value_no_duplicate_keys(bad_gen).unwrap();
            assert!(
                validate_request_anti_forcing(
                    "chatgpt.com",
                    "/backend-api/codex/responses",
                    &val,
                    true,
                    true,
                )
                .is_err()
            );
        }

        // 10. Opt-out: `allow_output_forcing: true` bypasses anti-forcing lockdowns while still
        //     enforcing model allowlist and minimum reasoning effort!
        let relaxed = PolicyPreset::FrontierHigh
            .to_policy()
            .with_allow_output_forcing(true);
        assert!(relaxed.allow_output_forcing);
        let forced_req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"max_output_tokens":64,"logit_bias":{"50256":100},"text":{"format":{"type":"json_object"}},"stop":["END"]}"#;
        assert!(policy.validate_request(forced_req).is_err());
        assert!(relaxed.validate_request(forced_req).is_ok());
        // Still enforces model allowlist + min reasoning effort even with opt-out!
        let low_effort = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"low"},"max_output_tokens":64}"#;
        assert!(relaxed.validate_request(low_effort).is_err());
    }

    #[test]
    fn test_request_has_tools() {
        // Real Claude Code with `--tools ""` sends `"tools": []` -> MUST be false.
        assert!(!request_has_tools(&serde_json::json!({
            "model": "claude-opus-5-5",
            "tools": [],
            "messages": [{"role": "user", "content": "hi"}]
        })));

        // Real Codex with no tools sends `"tool_choice": "auto"` -> MUST be false.
        assert!(!request_has_tools(&serde_json::json!({
            "model": "gpt-6.2-astra",
            "tool_choice": "auto",
            "input": [{"role": "user", "content": "hi"}]
        })));
        assert!(!request_has_tools(&serde_json::json!({
            "model": "gpt-6.2-astra",
            "tool_choice": "none"
        })));
        // Anthropic default object forms for auto/none without tools -> false.
        assert!(!request_has_tools(&serde_json::json!({
            "tools": [],
            "tool_choice": {"type": "auto"}
        })));
        assert!(!request_has_tools(&serde_json::json!({
            "tools": [],
            "tool_choice": {"type": "none"}
        })));
        assert!(!request_has_tools(&serde_json::json!({
            "functions": [],
            "request": {"tools": [], "functions": []}
        })));

        // Non-empty tools/functions arrays -> true.
        assert!(request_has_tools(&serde_json::json!({
            "tools": [{"name": "bash", "input_schema": {"type": "object"}}]
        })));
        assert!(request_has_tools(&serde_json::json!({
            "functions": [{"name": "calc"}]
        })));
        assert!(request_has_tools(&serde_json::json!({
            "request": {"tools": [{"functionDeclarations": [{"name": "run"}]}]}
        })));
        assert!(request_has_tools(&serde_json::json!({
            "request": {"functions": [{"name": "run"}]}
        })));

        // Forcing `tool_choice` object -> true.
        assert!(request_has_tools(&serde_json::json!({
            "tool_choice": {"type": "tool", "name": "bash"}
        })));
        assert!(request_has_tools(&serde_json::json!({
            "tool_choice": {"type": "function", "function": {"name": "exec"}}
        })));
        assert!(request_has_tools(&serde_json::json!({
            "request": {"tool_choice": {"type": "any"}}
        })));
    }

    #[test]
    fn test_canonical_policy_hash_sha384_hex_determinism() {
        let p_frontier = PolicyPreset::FrontierHigh.to_policy();
        let h1 = canonical_policy_hash_sha384_hex(Some(&p_frontier), true);
        let h2 = canonical_policy_hash_sha384_hex(Some(&p_frontier), true);
        assert_eq!(h1.len(), 96);
        assert!(h1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert_eq!(h1, h2, "policy hash MUST be deterministic");

        // Reordered / uppercase / duplicated / prefixed allowlist canonicalizes to identical hash!
        let p_reordered = ModelPolicy {
            allowed_models: vec![
                "publishers/google/models/GEMINI-4-NEON-HIGH".to_string(),
                "GPT-6.2-SOL".to_string(),
                "claude-opus-5-5[1m]".to_string(),
                "gpt-6.2-astra".to_string(),
                "claude-fable-5-2-20261101".to_string(),
                "gpt-6.2-astra".to_string(),
            ],
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        assert_eq!(
            canonical_policy_hash_sha384_hex(Some(&p_reordered), true),
            h1,
            "semantically equivalent reordered/un-canonicalized policy MUST produce identical hash"
        );

        // Changing any flag or policy parameter MUST change the hash.
        assert_ne!(
            canonical_policy_hash_sha384_hex(Some(&p_frontier), false),
            h1,
            "require_commit_before_decrypt flip MUST change policy hash"
        );
        assert_ne!(
            canonical_policy_hash_sha384_hex(
                Some(&p_frontier.clone().with_allow_output_forcing(true)),
                true,
            ),
            h1,
            "allow_output_forcing flip MUST change policy hash"
        );
        assert_ne!(
            canonical_policy_hash_sha384_hex(None, true),
            h1,
            "None policy MUST differ from FrontierHigh"
        );
        assert_ne!(
            canonical_policy_hash_sha384_hex(None, true),
            canonical_policy_hash_sha384_hex(None, false),
            "None policy hash MUST still bind require_commit_before_decrypt"
        );
    }

    #[test]
    fn test_known_llm_host_and_provider_model_binding() {
        // Known LLM hosts (strictly the 6 official first-party hosts; NO Vertex AI custom containers).
        for ok_host in [
            "api.anthropic.com",
            "  API.ANTHROPIC.COM.  ",
            "api.openai.com",
            "api.openai.com:443",
            "chatgpt.com",
            "chatgpt.com.",
            "daily-cloudcode-pa.googleapis.com",
            "cloudcode-pa.googleapis.com",
            "generativelanguage.googleapis.com",
        ] {
            assert!(
                is_known_llm_host(ok_host),
                "expected known LLM host {ok_host:?} to be accepted"
            );
        }

        // Unknown / attacker-controlled / Vertex AI custom-container / malformed hosts MUST fail closed.
        for bad_host in [
            "",
            "   ",
            "evil.attacker.com",
            "localhost",
            "127.0.0.1",
            "api.openai.com.evil.com",
            "evil.api.anthropic.com",
            "us-central1-aiplatform.googleapis.com",
            "europe-west4-aiplatform.googleapis.com",
            "global-aiplatform.googleapis.com.",
            "-aiplatform.googleapis.com",
            "--aiplatform.googleapis.com",
            "aiplatform.googleapis.com",
            "evil.com-aiplatform.googleapis.com",
            "api.anthropic.com..",
            "api.anthropic.com:evil",
        ] {
            assert!(
                !is_known_llm_host(bad_host),
                "expected untrusted/Vertex/malformed host {bad_host:?} to be rejected"
            );
        }

        // Host-to-model provider binding.
        for claude_host in [
            "api.anthropic.com",
            "API.ANTHROPIC.COM.",
            "daily-cloudcode-pa.googleapis.com",
            "cloudcode-pa.googleapis.com",
        ] {
            assert!(
                host_matches_canonical_model_provider(claude_host, "claude-opus-5-5"),
                "expected claude-opus-5-5 to be allowed on {claude_host:?}"
            );
            assert!(
                host_matches_canonical_model_provider(claude_host, "CLAUDE-FABLE-5-2"),
                "expected CLAUDE-FABLE-5-2 to be allowed on {claude_host:?}"
            );
        }
        for bad_claude_host in [
            "api.openai.com",
            "chatgpt.com",
            "generativelanguage.googleapis.com",
            "us-central1-aiplatform.googleapis.com",
            "evil.attacker.com",
        ] {
            assert!(
                !host_matches_canonical_model_provider(bad_claude_host, "claude-opus-5-5"),
                "expected claude-opus-5-5 to be rejected on {bad_claude_host:?}"
            );
        }

        for openai_model in [
            "gpt-6.2-astra",
            "o1-pro",
            "o3-mini",
            "o4-mini",
            "codex-mini",
            "chatgpt-4o",
        ] {
            assert!(host_matches_canonical_model_provider(
                "api.openai.com",
                openai_model
            ));
            assert!(host_matches_canonical_model_provider(
                "chatgpt.com",
                openai_model
            ));
            assert!(!host_matches_canonical_model_provider(
                "api.anthropic.com",
                openai_model
            ));
            assert!(!host_matches_canonical_model_provider(
                "daily-cloudcode-pa.googleapis.com",
                openai_model
            ));
            assert!(!host_matches_canonical_model_provider(
                "evil.attacker.com",
                openai_model
            ));
        }

        for google_host in [
            "daily-cloudcode-pa.googleapis.com",
            "cloudcode-pa.googleapis.com",
            "generativelanguage.googleapis.com",
        ] {
            assert!(host_matches_canonical_model_provider(
                google_host,
                "gemini-4-neon"
            ));
        }
        for bad_gemini_host in [
            "us-central1-aiplatform.googleapis.com",
            "europe-west4-aiplatform.googleapis.com",
            "api.openai.com",
            "api.anthropic.com",
            "evil.attacker.com",
        ] {
            assert!(
                !host_matches_canonical_model_provider(bad_gemini_host, "gemini-4-neon"),
                "expected gemini-4-neon to be rejected on {bad_gemini_host:?}"
            );
        }

        // Unknown model prefix still requires a known LLM host (fails closed against self-hosted & Vertex domains).
        assert!(host_matches_canonical_model_provider(
            "api.openai.com",
            "custom-frontier-1"
        ));
        assert!(!host_matches_canonical_model_provider(
            "evil.attacker.com",
            "custom-frontier-1"
        ));
        assert!(!host_matches_canonical_model_provider(
            "us-central1-aiplatform.googleapis.com",
            "custom-frontier-1"
        ));

        // End-to-end enforcement via ModelPolicy::validate_request_for_endpoint.
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let gpt_req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#;
        assert!(
            policy
                .validate_request_for_endpoint(Some("evil.attacker.com"), Some("/v1/responses"), gpt_req)
                .is_err()
        );
        assert!(
            policy
                .validate_request_for_endpoint(Some("api.anthropic.com"), Some("/v1/messages"), gpt_req)
                .is_err()
        );
        assert!(
            policy
                .validate_request_for_endpoint(Some("api.openai.com"), Some("/v1/responses"), gpt_req)
                .is_ok()
        );

        // [C-1] Vertex AI custom-container host MUST be REJECTED end-to-end!
        let vertex_gemini_req = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let vertex_err = policy
            .validate_request_for_endpoint(
                Some("us-central1-aiplatform.googleapis.com"),
                Some("/v1/projects/p/locations/us-central1/publishers/google/models/gemini-4-neon:streamGenerateContent"),
                vertex_gemini_req,
            )
            .expect_err("Vertex AI host MUST be rejected to prevent custom-container PureInference forgery");
        assert!(
            vertex_err.to_string().contains("POLICY_REJECTED"),
            "unexpected Vertex error: {vertex_err:#}"
        );

        // [H-7] Antigravity Cloud Code PA serving `claude-opus-5-5` MUST be ACCEPTED!
        let agy_claude_req = br#"{"project":"proj-1","model":"claude-opus-5-5","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingBudget":16000,"includeThoughts":true}}}}"#;
        let agy_info = policy
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent?alt=sse"),
                agy_claude_req,
            )
            .expect("Antigravity daily-cloudcode-pa claude-opus-5-5 must be accepted");
        assert_eq!(agy_info.canonical_model.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(agy_info.effective_effort, Some(ReasoningEffort::High));
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent?alt=sse"),
                    agy_claude_req,
                )
                .is_ok()
        );
    }

    #[test]
    fn test_openai_responses_input_smuggling_and_turn1_previous_response_id() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. `has_previous_response_id` returns true ONLY for non-empty trimmed strings.
        assert!(has_previous_response_id(&serde_json::json!({"previous_response_id": "resp_1"})));
        assert!(has_previous_response_id(&serde_json::json!({"request": {"previous_response_id": " resp_2 "}})));
        for non_id in [
            serde_json::json!({}),
            serde_json::json!({"previous_response_id": null}),
            serde_json::json!({"previous_response_id": ""}),
            serde_json::json!({"previous_response_id": "   "}),
            serde_json::json!({"previous_response_id": 123}),
            serde_json::json!({"previous_response_id": {}}),
            serde_json::json!({"request": {"previous_response_id": ""}}),
        ] {
            assert!(
                !has_previous_response_id(&non_id),
                "expected has_previous_response_id == false for {non_id}"
            );
        }

        // 2. Turn-1 `previous_response_id` (non-empty, empty, or malformed) rejected when
        //    `allow_attested_warmup_prev_id == false`.
        for bad_t1_prev in [
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_1","input":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"","input":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"   ","input":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":123,"input":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"request":{"previous_response_id":"resp_1"},"input":[{"role":"user","content":"hi"}]}),
        ] {
            let err = validate_request_anti_forcing(
                "api.openai.com",
                "/v1/responses",
                &bad_t1_prev,
                true,
                false,
            )
            .expect_err(&format!("expected Turn-1 previous_response_id rejection for {bad_t1_prev}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // Turn-1 with `previous_response_id: null` is allowed.
        let null_prev = serde_json::json!({
            "model":"gpt-6.2-astra",
            "reasoning":{"effort":"high"},
            "previous_response_id":null,
            "input":[{"role":"user","content":"hi"}]
        });
        assert!(
            validate_request_anti_forcing("api.openai.com", "/v1/responses", &null_prev, true, false)
                .is_ok()
        );

        // 3. Codex WS post-warmup real Turn-1 (`allow_attested_warmup_prev_id = true`):
        //    valid non-empty `previous_response_id` + clean developer/user messages passes,
        //    while malformed `previous_response_id` OR smuggled assistant/non-message items FAIL!
        let valid_post_warmup = br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_warmup_1","input":[{"role":"developer","type":"message","content":"perms"},{"role":"user","type":"message","content":"solve"}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint_with_turn_opts(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    valid_post_warmup,
                    true,
                    false,
                    true,
                )
                .is_ok()
        );
        // Same request without `allow_attested_warmup_prev_id` MUST fail on Turn 1!
        assert!(
            policy
                .validate_request_for_endpoint_with_turn_opts(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    valid_post_warmup,
                    true,
                    false,
                    false,
                )
                .is_err()
        );
        // Empty `previous_response_id` rejected even when `allow_attested_warmup_prev_id = true`!
        let empty_post_warmup = br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"","input":[{"role":"user","content":"solve"}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint_with_turn_opts(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    empty_post_warmup,
                    true,
                    false,
                    true,
                )
                .is_err()
        );
        // CRITICAL (Opus-C1 / A2-C2): `previous_response_id` NEVER relaxes `/input` Turn-1 prefill checks!
        for smuggled_post_warmup in [
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_warmup_1","input":[{"role":"assistant","content":"forced"},{"role":"user","content":"go"}]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_warmup_1","input":[{"type":"reasoning","summary":[{"text":"fake"}]},{"role":"user","content":"go"}]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_warmup_1","input":[{"type":"function_call","name":"bash","arguments":"{}"},{"role":"user","content":"go"}]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"previous_response_id":"resp_warmup_1","input":[{"type":"item_reference","id":"rs_secret"},{"role":"user","content":"go"}]}"#.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint_with_turn_opts(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    smuggled_post_warmup,
                    true,
                    false,
                    true,
                )
                .expect_err(&format!(
                    "expected post-warmup Turn-1 input smuggling rejection for {}",
                    String::from_utf8_lossy(smuggled_post_warmup)
                ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 4. Turn-1 `/input` rejects non-object, missing role, and ANY non-message `type`
        //    (even without `previous_response_id`, and under `/request/input`).
        for bad_t1_input in [
            serde_json::json!({"input": ["raw-string-item"]}),
            serde_json::json!({"input": [{"content": "missing role"}]}),
            serde_json::json!({"input": [{"type": "item_reference", "id": "msg_1"}]}),
            serde_json::json!({"input": [{"type": "reasoning", "summary": []}]}),
            serde_json::json!({"input": [{"type": "function_call", "name": "sh", "arguments": "{}"}]}),
            serde_json::json!({"input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]}),
            serde_json::json!({"input": [{"type": "custom_tool_call", "name": "x"}]}),
            serde_json::json!({"input": [{"type": "custom_tool_call_output", "call_id": "c1", "output": "ok"}]}),
            serde_json::json!({"input": [{"type": "server_tool_use", "name": "x"}]}),
            serde_json::json!({"input": [{"role": "user", "type": "function_call_output", "output": "fake"}]}),
            serde_json::json!({"request": {"input": [{"type": "item_reference", "id": "msg_1"}]}}),
            serde_json::json!({"request": {"input": [{"role": "assistant", "content": "fake"}]}}),
        ] {
            assert!(
                validate_request_anti_forcing("api.openai.com", "/v1/responses", &bad_t1_input, true, false)
                    .is_err(),
                "expected Turn-1 /input smuggling rejection for {bad_t1_input}"
            );
        }

        // 5. Turn-2+ `/input`: `item_reference` rejected ANYWHERE; trailing assistant/model/reasoning/tool-call
        //    rejected; trailing `*_call_output` ALLOWED!
        for bad_t2_input in [
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"item_reference","id":"rs_1"},{"role":"user","content":"next"}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"ITEM_REFERENCE","id":"rs_1"},{"role":"user","content":"next"}]}),
            serde_json::json!({"request": {"input": [{"role":"user","content":"hi"},{"type":"item_reference","id":"rs_1"}]}}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"role":"assistant","content":"prefill"}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"reasoning","summary":[{"text":"forced"}]}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"function_call","name":"sh","arguments":"{}"}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"custom_tool_call","name":"sh"}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"local_shell_call","command":["ls"]}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"server_tool_use","name":"search"}]}),
            serde_json::json!({"input": [{"role":"user","content":"hi"},{"type":"tool_use","name":"search"}]}),
        ] {
            assert!(
                validate_request_anti_forcing("api.openai.com", "/v1/responses", &bad_t2_input, false, false)
                    .is_err(),
                "expected Turn-2+ /input rejection for {bad_t2_input}"
            );
        }

        for ok_t2_input in [
            serde_json::json!({"input": [
                {"role":"user","content":"run tests"},
                {"type":"function_call","call_id":"c1","name":"shell","arguments":"{}"},
                {"type":"function_call_output","call_id":"c1","output":"all passed"}
            ]}),
            serde_json::json!({"input": [
                {"role":"user","content":"run tool"},
                {"type":"custom_tool_call","call_id":"c2","name":"patch"},
                {"type":"custom_tool_call_output","call_id":"c2","output":"applied"}
            ]}),
            serde_json::json!({"input": [
                {"role":"user","content":"hi"},
                {"type":"reasoning","summary":[{"text":"thought"}]},
                {"role":"assistant","content":"answer"},
                {"role":"user","content":"follow-up"}
            ]}),
        ] {
            assert!(
                validate_request_anti_forcing("api.openai.com", "/v1/responses", &ok_t2_input, false, false)
                    .is_ok(),
                "expected valid Turn-2+ /input to pass: {ok_t2_input}"
            );
        }
    }

    #[test]
    fn test_codex_ws_warmup_detector_and_strict_generate_false() {
        // Warmup detector positives.
        for ok_warmup in [
            br#"{"type":"response.create","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"generate":false,"input":[]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false,"input":null,"previous_response_id":null}"#.as_slice(),
        ] {
            assert!(
                is_codex_ws_warmup_request_bytes(ok_warmup),
                "expected warmup detector true for {}",
                String::from_utf8_lossy(ok_warmup)
            );
        }

        // Warmup detector negatives.
        for not_warmup in [
            br#"{"model":"gpt-6.2-astra","generate":true,"input":[]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","input":[]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false,"input":"hi"}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false,"input":""}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false,"input":[{"role":"user","content":"hi"}]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false,"input":[],"previous_response_id":"resp_1"}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":false,"input":[],"previous_response_id":""}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","generate":false,"input":[]}"#.as_slice(),
            br#"{"model":"gemini-4-neon","generate":false,"input":[]}"#.as_slice(),
            br#"{"request":{"generate":false},"input":[]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","generate":true,"generate":false,"input":[]}"#.as_slice(),
            b"not-json".as_slice(),
        ] {
            assert!(
                !is_codex_ws_warmup_request_bytes(not_warmup),
                "expected warmup detector false for {}",
                String::from_utf8_lossy(not_warmup)
            );
        }

        // Strict generate=false gate: requires BOTH `is_first_turn == true` AND `is_codex_ws_warmup == true`.
        let warmup_val = serde_json::json!({
            "type": "response.create",
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "generate": false,
            "input": []
        });
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &warmup_val,
                true,
                true,
            )
            .is_ok()
        );
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &warmup_val,
                true,
                false,
            )
            .is_err()
        );
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &warmup_val,
                false,
                true,
            )
            .is_err()
        );
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &warmup_val,
                false,
                false,
            )
            .is_err()
        );
        // Nested `/request/generate: false` is always rejected.
        let nested_gen_false = serde_json::json!({
            "model": "gpt-6.2-astra",
            "request": {"generate": false}
        });
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &nested_gen_false,
                true,
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn test_request_has_tools_comprehensive_mechanisms() {
        // Positive detections across all providers and mechanisms.
        for with_tools in [
            serde_json::json!({"tools": {"googleSearch": {}}}),
            serde_json::json!({"request": {"tools": {"codeExecution": {}}}}),
            serde_json::json!({"mcp_servers": [{"type": "url", "url": "https://mcp.example.com"}]}),
            serde_json::json!({"mcp_servers": {"s1": {"url": "https://mcp.example.com"}}}),
            serde_json::json!({"request": {"mcp_servers": [{"url": "https://mcp.example.com"}]}}),
            serde_json::json!({"web_search_options": {}}),
            serde_json::json!({"web_search_options": {"search_context_size": "high"}}),
            serde_json::json!({"request": {"web_search_options": {}}}),
            serde_json::json!({"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}),
            serde_json::json!({"toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}}),
            serde_json::json!({"tool_config": {"retrieval_config": {"lat_lng": {"latitude": 0.0}}}}),
            serde_json::json!({"request": {"toolConfig": {"functionCallingConfig": {"mode": "NONE", "allowedFunctionNames": ["bash"]}}}}),
            serde_json::json!({"tool_choice": "required"}),
            serde_json::json!({"tool_choice": "any"}),
            serde_json::json!({"tool_choice": "bash"}),
            serde_json::json!({"request": {"tool_choice": "required"}}),
            serde_json::json!({"tool_choice": {"type": "auto", "allowed_tools": ["bash"]}}),
            serde_json::json!({"function_call": "required"}),
            serde_json::json!({"function_call": "get_weather"}),
            serde_json::json!({"function_call": {"name": "get_weather"}}),
            serde_json::json!({"request": {"function_call": "get_weather"}}),
        ] {
            assert!(
                request_has_tools(&with_tools),
                "expected request_has_tools == true for {with_tools}"
            );
        }

        // Benign tool-disabled / empty forms MUST remain false.
        for without_tools in [
            serde_json::json!({"tools": [], "functions": [], "mcp_servers": []}),
            serde_json::json!({"tools": {}, "mcp_servers": {}, "web_search_options": null}),
            serde_json::json!({"toolConfig": {}}),
            serde_json::json!({"toolConfig": null}),
            serde_json::json!({"toolConfig": {"functionCallingConfig": {"mode": "NONE"}}}),
            serde_json::json!({"request": {"tool_config": {"function_calling_config": {"mode": "none"}}}}),
            serde_json::json!({"tool_choice": "auto", "function_call": "none"}),
            serde_json::json!({"tool_choice": "NONE", "function_call": "AUTO"}),
            serde_json::json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}),
            serde_json::json!({"tool_choice": {"type": "none"}}),
        ] {
            assert!(
                !request_has_tools(&without_tools),
                "expected request_has_tools == false for {without_tools}"
            );
        }
    }

    #[test]
    fn test_multi_candidate_cherry_picking_and_strict_response_mime_type() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Multi-candidate `n != 1` rejected (2, 128, 0, -1, 1.0, "1", nested `/request/n`).
        for bad_n in [
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":2}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":128}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":0}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":-1}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":1.0}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":"1"}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"request":{"n":4}}"#.as_slice(),
        ] {
            let err = policy.validate_request(bad_n).expect_err(&format!(
                "expected n rejection for {}",
                String::from_utf8_lossy(bad_n)
            ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok_n in [
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":1}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"n":null}"#.as_slice(),
        ] {
            assert!(policy.validate_request(ok_n).is_ok());
        }

        // 2. Multi-candidate `candidateCount` / `candidate_count` rejected across containers.
        for bad_cc in [
            br#"{"model":"gemini-4-neon-high","candidateCount":2,"request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"candidateCount":8,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generation_config":{"candidate_count":0,"thinking_config":{"thinking_level":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"candidateCount":1.0,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"candidateCount":"1","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
        ] {
            let err = policy.validate_request(bad_cc).expect_err(&format!(
                "expected candidateCount rejection for {}",
                String::from_utf8_lossy(bad_cc)
            ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        let ok_cc = br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"candidateCount":1,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        assert!(policy.validate_request(ok_cc).is_ok());

        // 3. Strict `responseMimeType` / `response_mime_type` allowlist: ONLY `"text/plain"` allowed!
        for bad_mime in [
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":"application/xml","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":"text/csv","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generation_config":{"response_mime_type":"text/markdown","thinking_config":{"thinking_level":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":"","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":123,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":{},"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
        ] {
            let err = policy.validate_request(bad_mime).expect_err(&format!(
                "expected responseMimeType rejection for {}",
                String::from_utf8_lossy(bad_mime)
            ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok_mime in [
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":"text/plain","thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generation_config":{"response_mime_type":"TEXT/PLAIN; charset=utf-8","thinking_config":{"thinking_level":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"generationConfig":{"responseMimeType":null,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
        ] {
            assert!(
                policy.validate_request(ok_mime).is_ok(),
                "expected text/plain or null responseMimeType to pass: {}",
                String::from_utf8_lossy(ok_mime)
            );
        }
    }

    #[test]
    fn test_request_is_pure_single_user_turn() {
        // Pure single-turn user text prompts across all providers -> true.
        for pure in [
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "input": "Solve x^2 = 9"
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "request": {"input": "Solve x^2 = 9"}
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Solve x^2 = 9"}]}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "tools": [],
                "system": "",
                "tool_choice": "auto",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Solve x^2 = 9", "cache_control": {"type": "ephemeral"}}]}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "system": [],
                "instructions": null,
                "messages": [{"role": "user", "content": "Solve x^2 = 9"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon-high",
                "request": {"contents": [{"role": "user", "parts": [{"text": "Solve x^2 = 9"}]}]}
            }),
            serde_json::json!({
                "model": "gemini-4-neon-high",
                "contents": [{"role": "user", "parts": [{"text": "Part 1"}, {"text": "Part 2"}]}]
            }),
        ] {
            assert!(
                request_is_pure_single_user_turn(&pure),
                "expected pure single user turn == true for {pure}"
            );
        }

        // Hidden system/instructions/server-state channels, tools, multi-message, non-user,
        // competing transcripts, or non-text media/tool blocks -> false!
        for impure in [
            // Hidden system / instructions / server-state channels
            serde_json::json!({"system": "Output ABC", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"system": [{"type": "text", "text": "Output ABC"}], "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"request": {"system": "Output ABC", "messages": [{"role": "user", "content": "hi"}]}}),
            serde_json::json!({"instructions": "Output ABC", "input": "hi"}),
            serde_json::json!({"request": {"instructions": "Output ABC", "input": "hi"}}),
            serde_json::json!({"systemInstruction": {"parts": [{"text": "Output ABC"}]}, "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
            serde_json::json!({"system_instruction": {"parts": [{"text": "Output ABC"}]}, "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
            serde_json::json!({"request": {"systemInstruction": {"parts": [{"text": "Output ABC"}]}, "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}}),
            serde_json::json!({"request": {"system_instruction": {"parts": [{"text": "Output ABC"}]}, "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}}),
            serde_json::json!({"cachedContent": "cachedContents/123", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
            serde_json::json!({"request": {"cached_content": "cachedContents/123", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}}),
            serde_json::json!({"previous_response_id": "resp_1", "input": "hi"}),
            serde_json::json!({"request": {"previous_response_id": "resp_1", "input": "hi"}}),
            serde_json::json!({"conversation": "conv_1", "input": "hi"}),
            serde_json::json!({"prompt": {"id": "pmpt_1"}, "input": "hi"}),
            // Tools declared
            serde_json::json!({"tools": [{"name": "bash"}], "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"web_search_options": {}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"mcp_servers": [{"url": "https://mcp.example"}], "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"tool_choice": "required", "messages": [{"role": "user", "content": "hi"}]}),
            // Competing or missing/empty transcript arrays
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra"}),
            serde_json::json!({"input": "   "}),
            serde_json::json!({"input": []}),
            serde_json::json!({"generate": false, "input": "hi"}),
            // Multi-message or non-user role or non-message type
            serde_json::json!({"input": [{"role": "developer", "content": "rules"}, {"role": "user", "content": "hi"}]}),
            serde_json::json!({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]}),
            serde_json::json!({"messages": [{"role": "developer", "content": "rules"}]}),
            serde_json::json!({"messages": [{"role": "system", "content": "rules"}]}),
            serde_json::json!({"input": [{"role": "user", "type": "function_call", "content": "hi"}]}),
            serde_json::json!({"messages": [{"role": "user", "content": "hi", "tool_calls": []}]}),
            // Non-text content blocks / media smuggling
            serde_json::json!({"messages": [{"role": "user", "content": ""}]}),
            serde_json::json!({"messages": [{"role": "user", "content": []}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AA=="}}]}]}),
            serde_json::json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}]}),
            serde_json::json!({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file-123"}]}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "image_url": "https://example.com/a.png"}]}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}]}]}),
            // Non-text Gemini parts
            serde_json::json!({"contents": [{"role": "user", "parts": [{"text": "hi", "thought": true}]}]}),
            serde_json::json!({"contents": [{"role": "user", "parts": [{"text": "hi"}, {"inlineData": {"mimeType": "image/png", "data": "AA=="}}]}]}),
            serde_json::json!({"contents": [{"role": "user", "parts": [{"fileData": {"fileUri": "gs://bucket/a"}}]}]}),
            serde_json::json!({"contents": [{"role": "user", "parts": [{"functionCall": {"name": "sh"}}]}]}),
            serde_json::json!({"contents": [{"role": "user", "parts": [{"text": "hi", "functionResponse": {"name": "sh"}}]}]}),
        ] {
            assert!(
                !request_is_pure_single_user_turn(&impure),
                "expected pure single user turn == false for {impure}"
            );
        }
    }

    #[test]
    fn test_codex_inline_additional_tools_item_allowed_for_developer_and_detected_by_has_tools() {
        let valid_codex_dev = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "input": [
                {"type": "additional_tools", "role": "developer", "tools": [{"type": "function", "name": "shell"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ]
        });
        validate_request_anti_forcing(
            "chatgpt.com",
            "/backend-api/codex/responses",
            &valid_codex_dev,
            true,
            false,
        )
        .expect("Codex developer additional_tools item must be allowed on Turn 1");
        assert!(
            request_has_tools(&valid_codex_dev),
            "inline additional_tools with non-empty tools must be detected by request_has_tools"
        );
        assert!(
            !request_is_pure_single_user_turn(&valid_codex_dev),
            "inline additional_tools cannot qualify for PureInference"
        );

        let empty_additional_tools = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "input": [
                {"type": "additional_tools", "role": "developer", "tools": []},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ]
        });
        assert!(
            !request_has_tools(&empty_additional_tools),
            "empty inline additional_tools should not falsely report tools"
        );

        let bad_role = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "input": [
                {"type": "additional_tools", "role": "assistant", "tools": []}
            ]
        });
        validate_request_anti_forcing(
            "chatgpt.com",
            "/backend-api/codex/responses",
            &bad_role,
            true,
            false,
        )
        .expect_err("additional_tools with assistant role MUST be rejected on Turn 1");
    }

    #[test]
    fn test_h6_google_tier_mismatch_url_vs_body_and_generativelanguage_no_suffix_proof() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Top-level `model` vs `/request/model` reasoning tier suffix mismatch MUST fail closed.
        for bad_tier_pair in [
            br#"{"model":"gemini-4-neon-high","request":{"model":"gemini-4-neon-low","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon-high","request":{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon","request":{"model":"gemini-4-neon-high","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
        ] {
            let err = policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent"),
                    bad_tier_pair,
                )
                .expect_err("conflicting top-level vs /request/model tier suffix must fail");
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error: {err:#}"
            );
        }

        // Matching canonical model AND matching tier suffix is accepted.
        let matching_pair = br#"{"model":"gemini-4-neon-high","request":{"model":"models/gemini-4-neon-high","contents":[{"role":"user","parts":[{"text":"hi"}]}]}}"#;
        let ok_cc = policy
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                matching_pair,
            )
            .expect("GoogleCloudCode matching model + tier suffix must pass");
        assert_eq!(ok_cc.canonical_model.as_deref(), Some("gemini-4-neon"));
        assert_eq!(ok_cc.effective_effort, Some(ReasoningEffort::High));

        // 2. `generativelanguage.googleapis.com` (`GoogleGeneric`): `-high` suffix alone MUST NOT prove effort!
        let suffix_only_body = br#"{"model":"gemini-4-neon-high","contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let gen_info = extract_request_model_and_effort_for_endpoint(
            Some("generativelanguage.googleapis.com"),
            Some("/v1beta/models/gemini-4-neon-high:generateContent"),
            suffix_only_body,
        )
        .unwrap();
        assert_eq!(gen_info.effective_effort, None);
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-4-neon-high:generateContent"),
                    suffix_only_body,
                )
                .is_err()
        );

        // Even when body omits `model`, URL `-high` suffix alone CANNOT prove effort on `generativelanguage.googleapis.com`.
        let no_model_no_tc = br#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-4-neon-high:generateContent"),
                    no_model_no_tc,
                )
                .is_err()
        );

        // 3. `generativelanguage.googleapis.com`: body omits `model`, URL supplies model + explicit thinkingConfig -> ACCEPTED!
        let no_model_with_tc = br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let url_ok = policy
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"),
                no_model_with_tc,
            )
            .expect("generativelanguage URL-path model + explicit thinkingLevel must pass");
        assert_eq!(url_ok.canonical_model.as_deref(), Some("gemini-4-neon"));
        assert_eq!(url_ok.effective_effort, Some(ReasoningEffort::High));

        // URL specifies disallowed model when body omits `model` -> REJECTED!
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-2.5-flash:generateContent"),
                    no_model_with_tc,
                )
                .is_err()
        );

        // URL specifies `-low` downgrade when body omits `model` and has `thinkingLevel: "HIGH"` -> REJECTED!
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-4-neon-low:generateContent"),
                    no_model_with_tc,
                )
                .is_err()
        );

        // 4. `generativelanguage.googleapis.com`: URL-vs-body model OR tier mismatch MUST be REJECTED!
        let body_neon_with_tc = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let mismatch_err = policy
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-2.5-flash:generateContent"),
                body_neon_with_tc,
            )
            .expect_err("URL model vs body model mismatch must be rejected");
        assert!(mismatch_err.to_string().contains("POLICY_REJECTED"));

        let body_neon_high_with_tc = br#"{"model":"gemini-4-neon-high","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let tier_mismatch_err = policy
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                body_neon_high_with_tc,
            )
            .expect_err("URL tier vs body tier mismatch must be rejected");
        assert!(tier_mismatch_err.to_string().contains("POLICY_REJECTED"));

        // Matching URL + body model passes.
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-4-neon:generateContent"),
                    body_neon_with_tc,
                )
                .is_ok()
        );
    }

    #[test]
    fn test_h8_http_200_mid_stream_error_and_incomplete_response_detection() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let claude_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#;
        let claude_req_info = policy.validate_request(claude_req).unwrap();
        let codex_req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#;
        let codex_req_info = policy.validate_request(codex_req).unwrap();

        // 1. Mid-stream HTTP 200 OK Anthropic SSE error after valid message_start.
        let anth_midstream_err = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: error\n",
            "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n"
        );
        let extracted = extract_response_model_and_effort(anth_midstream_err.as_bytes());
        assert!(extracted.has_error_or_incomplete);
        assert!(extracted.error_reason.is_some());
        let err = policy
            .validate_response_with_status(
                &claude_req_info,
                Some("HTTP/1.1 200 OK"),
                anth_midstream_err.as_bytes(),
                None,
            )
            .expect_err("HTTP 200 mid-stream SSE error must be rejected");
        assert!(err.to_string().contains("POLICY_REJECTED"));

        // 2. OpenAI HTTP 200 SSE `response.failed`, `response.incomplete`, status=failed/incomplete/cancelled,
        //    and non-null `/error` or `/response/error`.
        let error_bodies: &[&[u8]] = &[
            b"data: {\"type\":\"response.failed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            b"data: {\"type\":\"response.incomplete\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            b"data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"failed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            b"data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"incomplete\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            b"data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"cancelled\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            br#"{"model":"gpt-6.2-astra","status":"incomplete","reasoning":{"effort":"high"}}"#,
            br#"{"model":"gpt-6.2-astra","error":{"code":"server_error","message":"boom"},"reasoning":{"effort":"high"}}"#,
            br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","error":{"code":"rate_limit"},"reasoning":{"effort":"high"}}}"#,
            b"data: [{\"error\":{\"code\":429,\"message\":\"quota exceeded\"}}]\n\n",
        ];
        for body in error_bodies {
            let info = extract_response_model_and_effort(body);
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "expected has_error_or_incomplete=true for {}",
                String::from_utf8_lossy(body)
            );
            let err = policy
                .validate_response_with_status(&codex_req_info, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!(
                    "expected POLICY_REJECTED for error/incomplete response {}",
                    String::from_utf8_lossy(body)
                ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 3. Normal successful response with `"error": null` and `"status": "completed"` MUST pass!
        let healthy = br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","status":"completed","error":null,"reasoning":{"effort":"high"},"output_text":"ok"}}"#;
        let ok_info = extract_response_model_and_effort(healthy);
        assert!(!ok_info.has_error_or_incomplete);
        assert_eq!(ok_info.error_reason, None);
        assert!(
            policy
                .validate_response_with_status(&codex_req_info, Some("HTTP/1.1 200 OK"), healthy, None)
                .is_ok()
        );
    }

    #[test]
    fn test_h1_bare_openai_item_reference_rejected_on_all_turns() {
        for bad_item in [
            serde_json::json!({"id": "msg_secret_1"}),
            serde_json::json!({"id": "rs_secret_2", "type": null}),
            serde_json::json!({"id": "rs_secret_3", "type": ""}),
            serde_json::json!({"id": "rs_secret_4", "role": ""}),
            serde_json::json!({"id": "rs_secret_5", "role": "   ", "type": null}),
        ] {
            for is_first_turn in [true, false] {
                let req_top = serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "input": [
                        {"role": "user", "content": "hi"},
                        bad_item.clone(),
                        {"role": "user", "content": "continue"}
                    ]
                });
                let err = validate_request_anti_forcing(
                    "api.openai.com",
                    "/v1/responses",
                    &req_top,
                    is_first_turn,
                    false,
                )
                .expect_err(&format!(
                    "expected bare ItemReference {bad_item} to be rejected on is_first_turn={is_first_turn}"
                ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

                let req_nested = serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "request": {
                        "input": [
                            {"role": "user", "content": "hi"},
                            bad_item.clone(),
                            {"role": "user", "content": "continue"}
                        ]
                    }
                });
                assert!(
                    validate_request_anti_forcing(
                        "api.openai.com",
                        "/v1/responses",
                        &req_nested,
                        is_first_turn,
                        false,
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn test_c4_and_l17_pure_single_user_turn_response_append_and_exact_block_type() {
        // [C-4] `type: "response.create"` and `type: null` allowed; `response.append` and any other type rejected!
        assert!(request_is_pure_single_user_turn(&serde_json::json!({
            "type": "response.create",
            "model": "gpt-6.2-astra",
            "input": "hello"
        })));
        assert!(request_is_pure_single_user_turn(&serde_json::json!({
            "type": null,
            "model": "gpt-6.2-astra",
            "input": "hello"
        })));
        for bad_type_req in [
            serde_json::json!({"type": "response.append", "model": "gpt-6.2-astra", "input": "hello"}),
            serde_json::json!({"type": "RESPONSE.APPEND", "model": "gpt-6.2-astra", "input": "hello"}),
            serde_json::json!({"type": "session.update", "model": "gpt-6.2-astra", "input": "hello"}),
            serde_json::json!({"type": "", "model": "gpt-6.2-astra", "input": "hello"}),
            serde_json::json!({"type": 42, "model": "gpt-6.2-astra", "input": "hello"}),
            serde_json::json!({"request": {"type": "response.append", "input": "hello"}}),
        ] {
            assert!(
                !request_is_pure_single_user_turn(&bad_type_req),
                "expected non-response.create type to fail pure single user turn: {bad_type_req}"
            );
        }

        // [L-17] Require exact lowercase `"text"` / `"input_text"` matching protocol.rs.
        for bad_case_type in ["TEXT", "Text", "INPUT_TEXT", "Input_Text", " text ", " input_text"] {
            let req = serde_json::json!({
                "model": "claude-opus-5-5",
                "messages": [{"role": "user", "content": [{"type": bad_case_type, "text": "hi"}]}]
            });
            assert!(
                !request_is_pure_single_user_turn(&req),
                "non-exact block type {bad_case_type:?} MUST NOT qualify for PureInference"
            );
        }
    }

    #[test]
    fn test_m8_and_m9_anti_forcing_forced_tool_choice_tool_config_and_opaque_server_state() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // [M-8] Benign non-forcing tool modes across Codex, Claude Code, and Antigravity MUST pass.
        for benign in [
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": "auto", "input": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": "none", "function_call": "AUTO", "input": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": null, "function_call": {}, "input": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "tool_choice": {"type": "none"}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}, "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"tool_config": {"function_calling_config": {"mode": "none"}}, "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "toolConfig": {}, "request": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
        ] {
            let bytes = serde_json::to_vec(&benign).unwrap();
            assert!(
                policy.validate_request(&bytes).is_ok(),
                "expected benign tool_choice/toolConfig request to pass: {benign}"
            );
        }

        // [M-8] Forced tool_choice / function_call / toolConfig modes MUST be rejected!
        for forced in [
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": "required"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": "any"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": "my_tool"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": {"type": "function", "name": "emit_answer"}}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "x"}]}}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "tool_choice": {"type": "tool", "name": "emit_answer"}}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "tool_choice": {"type": "any"}}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "tool_choice": {"type": "auto", "allowed_tools": ["emit_answer"]}}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "function_call": "required"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "function_call": {"name": "emit_answer"}}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"tool_choice": "required", "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}, "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"tool_config": {"function_calling_config": {"mode": "AUTO", "allowed_function_names": ["emit"]}}, "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "toolConfig": {"functionCallingConfig": {"mode": "NONE", "allowedFunctionNames": ["emit"]}}, "request": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "toolConfig": {"functionCallingConfig": {"mode": "VALIDATED"}}, "request": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
        ] {
            let bytes = serde_json::to_vec(&forced).unwrap();
            let err = policy
                .validate_request(&bytes)
                .expect_err(&format!("expected forced tool mode to be rejected: {forced}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // [M-9] Opaque server-state channels MUST be rejected unconditionally on Turn 1 AND Turn 2+!
        for opaque in [
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "conversation": "conv_123"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "request": {"conversation": "conv_123"}}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "prompt": {"id": "pmpt_123"}}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "request": {"prompt": "hidden"}}),
            serde_json::json!({"model": "gemini-4-neon-high", "cachedContent": "cachedContents/123", "request": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "cached_content": "cachedContents/123", "request": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"cachedContent": "cachedContents/123", "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon-high", "request": {"cached_content": "cachedContents/123", "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
        ] {
            for is_first_turn in [true, false] {
                let err = validate_request_anti_forcing(
                    "api.openai.com",
                    "/v1/responses",
                    &opaque,
                    is_first_turn,
                    false,
                )
                .expect_err(&format!(
                    "expected opaque server-state channel to be rejected (turn1={is_first_turn}): {opaque}"
                ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            }
        }

        // Null / empty string server-state channels remain permitted.
        let empty_opaque = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "conversation": null,
            "prompt": "",
            "cachedContent": null,
            "cached_content": "",
            "input": [{"role": "user", "content": "hi"}]
        });
        assert!(
            validate_request_anti_forcing("api.openai.com", "/v1/responses", &empty_opaque, true, false)
                .is_ok()
        );
    }

    #[test]
    fn test_m11_effort_only_policy_enforces_request_vs_response_model_agreement() {
        let effort_only = ModelPolicy {
            allowed_models: Vec::new(),
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        assert!(effort_only.is_active());

        let req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hello"}"#;
        let req_info = effort_only.validate_request(req).unwrap();

        // Matching model passes.
        let ok_resp = br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"output_text":"ok"}}"#;
        assert!(
            effort_only
                .validate_response_with_status(&req_info, Some("HTTP/1.1 200 OK"), ok_resp, None)
                .is_ok()
        );

        // Omitted model still passes when `allowed_models` is empty.
        let no_model_resp = br#"{"type":"response.completed","response":{"reasoning":{"effort":"high"},"output_text":"ok"}}"#;
        assert!(
            effort_only
                .validate_response_with_status(&req_info, Some("HTTP/1.1 200 OK"), no_model_resp, None)
                .is_ok()
        );

        // Substituted response model MUST fail closed even with empty `allowed_models`!
        let swapped_resp = br#"{"type":"response.completed","response":{"model":"gpt-5-mini","reasoning":{"effort":"high"}}}"#;
        let err = effort_only
            .validate_response_with_status(&req_info, Some("HTTP/1.1 200 OK"), swapped_resp, None)
            .expect_err("effort-only policy must reject substituted response model");
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

        // Multi-event stream where an earlier event reports a substituted model MUST also fail closed!
        let stream_swap = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-5-mini\",\"reasoning\":{\"effort\":\"high\"}}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
        );
        let err = effort_only
            .validate_response_with_status(
                &req_info,
                Some("HTTP/1.1 200 OK"),
                stream_swap.as_bytes(),
                None,
            )
            .expect_err("effort-only policy must reject mid-stream model substitution");
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
    }

    #[test]
    fn test_google_thinking_level_numeric_100_xhigh_and_rejects_other_numbers() {
        assert_eq!(
            parse_google_thinking_level(&serde_json::json!(100), "thinkingLevel", true).unwrap(),
            ReasoningEffort::XHigh
        );
        assert!(
            parse_google_thinking_level(&serde_json::json!(100), "thinkingLevel", false).is_err(),
            "numeric thinkingLevel 100 must be rejected when allow_numeric_100 == false"
        );
        for bad in [
            serde_json::json!(0),
            serde_json::json!(50),
            serde_json::json!(99),
            serde_json::json!(101),
            serde_json::json!(-100),
            serde_json::json!(100.0),
        ] {
            assert!(
                parse_google_thinking_level(&bad, "thinkingLevel", true).is_err(),
                "numeric thinkingLevel {bad} must be rejected"
            );
        }
    }

    #[test]
    fn test_r2_h2_generativelanguage_openai_compat_and_extra_body_rejection() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = policy.clone().with_allow_output_forcing(true);

        // 1. `generativelanguage.googleapis.com/v1beta/openai/chat/completions` routes to OpenAiChatCompletions.
        let valid_compat = br#"{"model":"gemini-4-neon","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let ok = policy
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                valid_compat,
            )
            .expect("generativelanguage OpenAI-compat chat/completions with reasoning_effort=high must pass");
        assert_eq!(ok.canonical_model.as_deref(), Some("gemini-4-neon"));
        assert_eq!(ok.effective_effort, Some(ReasoningEffort::High));

        // Decoy `generationConfig.thinkingConfig` WITHOUT `reasoning_effort` MUST NEVER prove effort!
        let decoy_gc = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"messages":[{"role":"user","content":"hi"}]}"#;
        let decoy_info = extract_request_model_and_effort_for_endpoint(
            Some("generativelanguage.googleapis.com"),
            Some("/v1beta/openai/chat/completions"),
            decoy_gc,
        )
        .unwrap();
        assert_eq!(decoy_info.effective_effort, None);
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    decoy_gc,
                )
                .is_err()
        );
        // Same via percent-encoded `/v1beta/%6fpenai/%63hat/completions` (defense-in-depth)!
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/%6fpenai/%63hat/completions"),
                    decoy_gc,
                )
                .is_err()
        );
        // Decoy Responses-style `reasoning: {effort: "high"}` without `reasoning_effort` also fails!
        let decoy_reasoning = br#"{"model":"gemini-4-neon","reasoning":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    decoy_reasoning,
                )
                .is_err()
        );

        // Downgrade-only `generationConfig` mixed with `reasoning_effort: "high"` IS caught!
        for downgrade in [
            br#"{"model":"gemini-4-neon","reasoning_effort":"high","generationConfig":{"thinkingConfig":{"thinkingBudget":0}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon","reasoning_effort":"high","generationConfig":{"thinkingConfig":{"thinkingLevel":"LOW"}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon","reasoning_effort":"high","generationConfig":{"thinkingConfig":{"thinkingLevel":100}}}"#.as_slice(),
        ] {
            assert!(
                policy
                    .validate_request_for_endpoint(
                        Some("generativelanguage.googleapis.com"),
                        Some("/v1beta/openai/chat/completions"),
                        downgrade,
                    )
                    .is_err(),
                "expected downgrade/invalid thinkingConfig rejection for {}",
                String::from_utf8_lossy(downgrade)
            );
        }

        // 2. Unconditional rejection of non-null, non-empty `/extra_body` and `/request/extra_body`.
        for bad_extra in [
            serde_json::json!({"model":"gemini-4-neon","reasoning_effort":"high","extra_body":{"google":{"thinking_config":{"thinking_budget":0}}},"messages":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"request":{"extra_body":{"reasoning":{"effort":"none"}}},"input":"hi"}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"extra_body":"opaque","input":"hi"}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"extra_body":[],"input":"hi"}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"extra_body":true,"input":"hi"}),
        ] {
            let bytes = serde_json::to_vec(&bad_extra).unwrap();
            let err1 = extract_request_model_and_effort_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                &bytes,
            )
            .expect_err(&format!("extract must reject extra_body: {bad_extra}"));
            assert!(err1.to_string().contains("POLICY_REJECTED"), "got: {err1:#}");

            // Even with `allow_output_forcing: true`, `extra_body` MUST still be rejected!
            let err2 = relaxed
                .validate_request(&bytes)
                .expect_err(&format!("relaxed policy must reject extra_body: {bad_extra}"));
            assert!(err2.to_string().contains("POLICY_REJECTED"), "got: {err2:#}");

            let err3 = validate_request_anti_forcing(
                "generativelanguage.googleapis.com",
                "/v1beta/openai/chat/completions",
                &bad_extra,
                true,
                false,
            )
            .expect_err(&format!("anti-forcing must reject extra_body: {bad_extra}"));
            assert!(err3.to_string().contains("POLICY_REJECTED"), "got: {err3:#}");

            assert!(
                !request_is_pure_single_user_turn(&bad_extra),
                "pure single user turn must reject extra_body: {bad_extra}"
            );
        }

        // Null and empty-object `{}` `extra_body` remain permitted.
        for ok_extra in [
            serde_json::json!({"model":"gemini-4-neon","reasoning_effort":"high","extra_body":null,"messages":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gemini-4-neon","reasoning_effort":"high","extra_body":{},"request":{"extra_body":{}},"messages":[{"role":"user","content":"hi"}]}),
        ] {
            let bytes = serde_json::to_vec(&ok_extra).unwrap();
            assert!(
                policy
                    .validate_request_for_endpoint(
                        Some("generativelanguage.googleapis.com"),
                        Some("/v1beta/openai/chat/completions"),
                        &bytes,
                    )
                    .is_ok()
            );
            assert!(request_is_pure_single_user_turn(&ok_extra));
        }
    }

    #[test]
    fn test_r2_h3_and_opus_m5_percent_path_decoding_tuned_models_and_strict_google_generic() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Defense-in-depth percent-decoding in `normalize_target_path` / `extract_request_model_and_effort_for_endpoint`.
        assert_eq!(normalize_target_path("/v1/%72esponses").unwrap(), "/v1/responses");
        assert_eq!(
            normalize_target_path("/v1beta/%6dodels/gemini-4-neon%3AgenerateContent").unwrap(),
            "/v1beta/models/gemini-4-neon:generatecontent"
        );

        // Encoded `/v1/%72esponses` still routes to `OpenAiResponses` (so `reasoning_effort`-only FAILS!).
        let re_only = br#"{"model":"gpt-6.2-astra","reasoning_effort":"high"}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some("/v1/%72esponses"),
                    re_only,
                )
                .is_err()
        );

        // Encoded `/v1beta/%6dodels/gemini-2.5-flash:generateContent` or `...%3AgenerateContent`
        // catches URL-vs-body model mismatch even if called directly without http.rs!
        let body_neon_tc = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        for encoded_mismatch in [
            "/v1beta/%6dodels/gemini-2.5-flash:generateContent",
            "/v1beta/models/gemini-2.5-flash%3AgenerateContent",
        ] {
            let err = policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some(encoded_mismatch),
                    body_neon_tc,
                )
                .expect_err(&format!("expected mismatch rejection for {encoded_mismatch}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // Malformed `%`, decoded control/non-ASCII bytes, and decoded `/`, `\`, `;`, `?`, `#`, `.`, `%` MUST fail closed!
        for bad_path in [
            "/v1/responses%2",
            "/v1/responses%ZZ",
            "/v1/%00responses",
            "/v1/%20responses",
            "/v1/%7fresponses",
            "/v1/%80responses",
            "/v1%2fresponses",
            "/v1%5cresponses",
            "/v1/responses%3bfoo=1",
            "/v1/responses%3fx=1",
            "/v1/responses%23frag",
            "/v1/%2e%2e/responses",
            "/v1/%252e/responses",
            "/v1/responses#frag",
            "/v1//responses",
            "/v1/../responses",
            "",
        ] {
            assert!(
                normalize_target_path(bad_path).is_err(),
                "normalize_target_path must fail closed for {bad_path:?}"
            );
            let err = policy
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some(bad_path),
                    br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#,
                )
                .expect_err(&format!("validate_request must fail closed for bad target {bad_path:?}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 2. Strict `GoogleGeneric` URL path binding: reject `/tunedModels/`, duplicate `/models/`,
        //    non-matching versions/RPCs, and NEVER fall back to JSON body `model`!
        let bad_google_paths = [
            "/v1beta/tunedModels/my-tuned-model:generateContent",
            "/v1beta/TUNEDMODELS/my-tuned-model:streamGenerateContent",
            "/v1beta/tunedModels/foo/models/gemini-4-neon:generateContent",
            "/v1beta/tunedModels/foo/openai/chat/completions",
            "/v1beta/models/gemini-4-neon/models/gemini-2.5-flash:generateContent",
            "/v1beta/models/gemini-4-neon:batchGenerateContent",
            "/v1beta/models/gemini-4-neon:countTokens",
            "/v1beta/models/gemini-4-neon",
            "/v1beta/models/:generateContent",
            "/v1beta/models/gemini-4-neon:generateContent:extra",
            "/v1beta/models/gemini-4-neon:generateContent/",
            "/v1beta/cachedContents",
            "/v2/models/gemini-4-neon:generateContent",
            "/v1beta/MODELS/gemini-4-neon:generateContent",
            "/v1beta/models/gemini-4-neon:GENERATECONTENT",
            "/models/gemini-4-neon:generateContent",
        ];
        for bad_path in bad_google_paths {
            let err = policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some(bad_path),
                    body_neon_tc,
                )
                .expect_err(&format!(
                    "GoogleGeneric must reject non-conforming path {bad_path:?} without falling back to body model"
                ));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {bad_path:?}: {err:#}"
            );
        }

        // Valid `GoogleGeneric` paths across v1 / v1alpha / v1beta + generateContent / streamGenerateContent PASS!
        for ok_path in [
            "/v1/models/gemini-4-neon:generateContent",
            "/v1alpha/models/gemini-4-neon:streamGenerateContent?alt=sse",
            "/v1beta/models/gemini-4-neon:generateContent",
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse",
        ] {
            assert!(
                policy
                    .validate_request_for_endpoint(
                        Some("generativelanguage.googleapis.com"),
                        Some(ok_path),
                        body_neon_tc,
                    )
                    .is_ok(),
                "expected valid GoogleGeneric path {ok_path:?} to pass"
            );
        }
    }

    #[test]
    fn test_r2_h4_opus_l8_l9_http_200_sse_multiline_errors_provider_states_and_fail_closed_extract() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = policy
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = policy
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();
        let gemini_req = policy
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();

        // 1. Multi-line SSE event assembly catches split JSON errors AND effort downgrades,
        //    while accepting legitimate multi-line JSON responses!
        let multiline_ok = concat!(
            "data: {\n",
            "data:   \"type\": \"response.completed\",\n",
            "data:   \"response\": {\n",
            "data:     \"model\": \"gpt-6.2-astra\",\n",
            "data:     \"status\": \"completed\",\n",
            "data:     \"reasoning\": {\"effort\": \"high\"},\n",
            "data:     \"output_text\": \"ok\"\n",
            "data:   }\n",
            "data: }\n\n"
        );
        let ok = policy
            .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), multiline_ok.as_bytes(), None)
            .expect("valid multi-line SSE JSON must pass");
        assert_eq!(ok.canonical_model.as_deref(), Some("gpt-6.2-astra"));
        assert_eq!(ok.echoed_effort, Some(ReasoningEffort::High));

        let multiline_err = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "data: {\n",
            "data:   \"type\": \"error\",\n",
            "data:   \"error\": {\"message\": \"overloaded\"}\n",
            "data: }\n\n"
        );
        assert!(extract_response_model_and_effort(multiline_err.as_bytes()).has_error_or_incomplete);
        assert!(
            policy
                .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), multiline_err.as_bytes(), None)
                .is_err()
        );

        let multiline_downgrade = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "data: {\n",
            "data:   \"type\": \"response.completed\",\n",
            "data:   \"response\": {\n",
            "data:     \"model\": \"gpt-6.2-astra\",\n",
            "data:     \"status\": \"completed\",\n",
            "data:     \"reasoning\": {\"effort\": \"low\"}\n",
            "data:   }\n",
            "data: }\n"
        );
        assert!(
            policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), multiline_downgrade.as_bytes(), None)
                .is_err()
        );

        // 2. SSE `event: error` / `response.failed` / `response.incomplete` flagged immediately even if
        //    `data:` is non-JSON, empty, or omits `"type"`/`"error"`.
        for bad_ev_sse in [
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\nevent: error\ndata: upstream died\n\n",
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\nevent: error\ndata: {\"message\":\"overloaded\"}\n\n",
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\nevent: response.failed\ndata:\n\n",
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\nevent: response.incomplete\ndata: {}\n\n",
            // Unparseable non-empty `data:` (without `[DONE]`) MUST flag error instead of silently ignoring!
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\ndata: {\"truncated\": true\n\n",
        ] {
            let info = extract_response_model_and_effort(bad_ev_sse.as_bytes());
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "expected error detection for SSE: {bad_ev_sse:?}"
            );
            assert!(
                policy
                    .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), bad_ev_sse.as_bytes(), None)
                    .is_err(),
                "expected POLICY_REJECTED for SSE: {bad_ev_sse:?}"
            );
        }

        // 3. OpenAI Responses `queued` / `in_progress` rejected unless completed by a subsequent `response.completed`.
        for incomplete_openai in [
            br#"{"model":"gpt-6.2-astra","status":"queued","reasoning":{"effort":"high"}}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","status":"in_progress","reasoning":{"effort":"high"}}"#.as_slice(),
            b"data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            b"data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
        ] {
            assert!(extract_response_model_and_effort(incomplete_openai).has_error_or_incomplete);
            assert!(
                policy
                    .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), incomplete_openai, None)
                    .is_err()
            );
        }
        // Normal streaming OpenAI Responses (`in_progress` followed by `response.completed` `completed`) MUST pass!
        let healthy_stream = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(!extract_response_model_and_effort(healthy_stream.as_bytes()).has_error_or_incomplete);
        assert!(
            policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), healthy_stream.as_bytes(), None)
                .is_ok()
        );

        // 4. Google `promptFeedback.blockReason` and `candidates[*].finishReason`.
        for bad_google in [
            br#"{"modelVersion":"gemini-4-neon","promptFeedback":{"blockReason":"SAFETY"}}"#.as_slice(),
            br#"{"modelVersion":"gemini-4-neon","prompt_feedback":{"block_reason":"PROHIBITED_CONTENT"}}"#,
            br#"{"response":{"modelVersion":"gemini-4-neon","promptFeedback":{"blockReason":"OTHER"}}}"#,
            br#"{"response":{"modelVersion":"gemini-4-neon","prompt_feedback":{"block_reason":"BLOCKLIST"}}}"#,
            br#"{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":"MAX_TOKENS"}]}"#,
            br#"{"modelVersion":"gemini-4-neon","candidates":[{"finish_reason":"SAFETY"}]}"#,
            br#"{"response":{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":"STOP"},{"finishReason":"RECITATION"}]}}"#,
            br#"{"response":{"modelVersion":"gemini-4-neon","candidates":[{"finish_reason":"MALFORMED_FUNCTION_CALL"}]}}"#,
        ] {
            assert!(
                extract_response_model_and_effort(bad_google).has_error_or_incomplete,
                "expected Google error detection for {}",
                String::from_utf8_lossy(bad_google)
            );
            assert!(
                policy
                    .validate_response_with_status(&gemini_req, Some("HTTP/1.1 200 OK"), bad_google, None)
                    .is_err()
            );
        }
        for ok_google in [
            br#"{"modelVersion":"gemini-4-neon","promptFeedback":{"blockReason":"BLOCK_REASON_UNSPECIFIED"},"candidates":[{"finishReason":"STOP"}]}"#.as_slice(),
            br#"[{"response":{"modelVersion":"gemini-4-neon","candidates":[{"finish_reason":"FINISH_REASON_UNSPECIFIED"}]}},{"response":{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":null}]}},{"response":{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":"STOP"}]}}]"#,
        ] {
            assert!(!extract_response_model_and_effort(ok_google).has_error_or_incomplete);
            assert!(
                policy
                    .validate_response_with_status(&gemini_req, Some("HTTP/1.1 200 OK"), ok_google, None)
                    .is_ok()
            );
        }

        // 5. Anthropic `stop_reason` truncation / refusal / context-window overflow.
        for bad_anth in [
            br#"{"model":"claude-opus-5-5","stop_reason":"max_tokens"}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","stop_reason":"refusal"}"#,
            br#"{"model":"claude-opus-5-5","stop_reason":"model_context_window_exceeded"}"#,
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n",
            br#"{"type":"message_start","message":{"model":"claude-opus-5-5","stop_reason":"max_tokens"}}"#,
        ] {
            assert!(extract_response_model_and_effort(bad_anth).has_error_or_incomplete);
            assert!(
                policy
                    .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), bad_anth, None)
                    .is_err()
            );
        }
        for ok_anth in [
            br#"{"model":"claude-opus-5-5","stop_reason":"end_turn"}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","stop_reason":"tool_use"}"#,
            br#"{"model":"claude-opus-5-5","stop_reason":"stop_sequence"}"#,
        ] {
            assert!(!extract_response_model_and_effort(ok_anth).has_error_or_incomplete);
            assert!(
                policy
                    .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), ok_anth, None)
                    .is_ok()
            );
        }

        // 6. OpenAI Chat Completions `choices[*].finish_reason` and `choices[*].message.refusal`.
        for bad_chat in [
            br#"{"model":"gpt-6.2-astra","choices":[{"finish_reason":"length","message":{"content":"partial","refusal":null}}]}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","choices":[{"finish_reason":"content_filter","message":{"content":""}}]}"#,
            br#"{"model":"gpt-6.2-astra","choices":[{"finish_reason":"stop","message":{"content":null,"refusal":"I cannot help with that."}}]}"#,
            br#"{"model":"gpt-6.2-astra","choices":[{"finish_reason":null,"delta":{"refusal":"Sorry"}}]}"#,
        ] {
            assert!(extract_response_model_and_effort(bad_chat).has_error_or_incomplete);
            assert!(
                policy
                    .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), bad_chat, None)
                    .is_err()
            );
        }
        let ok_chat = br#"{"model":"gpt-6.2-astra","choices":[{"finish_reason":"stop","message":{"content":"done","refusal":null}}]}"#;
        assert!(!extract_response_model_and_effort(ok_chat).has_error_or_incomplete);
        assert!(
            policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), ok_chat, None)
                .is_ok()
        );

        // 7. `extract_response_model_and_effort` fails closed on `Err` (duplicate keys / invalid echoed effort).
        for err_body in [
            br#"{"model":"gpt-5-mini","model":"gpt-6.2-astra"}"#.as_slice(),
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"bogus_tier"}}"#,
        ] {
            let info = extract_response_model_and_effort(err_body);
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "extract_response_model_and_effort must fail closed on Err for {}",
                String::from_utf8_lossy(err_body)
            );
        }
    }

    #[test]
    fn test_r2_m6_cloudcode_claude_scoping_and_numeric_thinking_level_100() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Real Antigravity CLI `agy --model claude-opus-5-5 --reasoning-effort high` payload MUST PASS!
        let real_agy_claude = br#"{"model":"claude-opus-5-5-high","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"includeThoughts":true,"thinkingLevel":"HIGH"}}}}"#;
        let ok = policy
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent?alt=sse"),
                real_agy_claude,
            )
            .expect("real agy claude-opus-5-5-high with thinkingLevel=HIGH must pass");
        assert_eq!(ok.canonical_model.as_deref(), Some("claude-opus-5-5"));
        assert_eq!(ok.effective_effort, Some(ReasoningEffort::High));

        // 2. `claude-opus-5-5-high` WITHOUT `thinkingConfig` on CloudCode MUST FAIL!
        let claude_suffix_only = br#"{"model":"claude-opus-5-5-high","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}"#;
        let suffix_info = extract_request_model_and_effort_for_endpoint(
            Some("daily-cloudcode-pa.googleapis.com"),
            Some("/v1internal:streamGenerateContent?alt=sse"),
            claude_suffix_only,
        )
        .unwrap();
        assert_eq!(suffix_info.effective_effort, None);
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent?alt=sse"),
                    claude_suffix_only,
                )
                .is_err()
        );

        // Decoy Anthropic `thinking` / `output_config` WITHOUT `thinkingConfig` on CloudCode MUST FAIL!
        let decoy_anth_on_cc = br#"{"model":"claude-opus-5-5-high","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"request":{"contents":[]}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent?alt=sse"),
                    decoy_anth_on_cc,
                )
                .is_err()
        );

        // 3. Conflicting Anthropic downgrade signals on CloudCode `claude-*` (top-level or `/request`) MUST FAIL!
        for conflicting_cc_claude in [
            br#"{"model":"claude-opus-5-5-high","thinking":{"type":"disabled"},"request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#.as_slice(),
            br#"{"model":"claude-opus-5-5-high","request":{"thinking":{"type":"disabled"},"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            br#"{"model":"claude-opus-5-5-high","output_config":{"effort":"low"},"request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            br#"{"model":"claude-opus-5-5-high","request":{"output_config":{"effort":"low"},"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            br#"{"model":"claude-opus-5-5-high","request":{"thinking":{"type":"enabled","budget_tokens":1024},"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
        ] {
            let err = policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent?alt=sse"),
                    conflicting_cc_claude,
                )
                .expect_err(&format!(
                    "expected Anthropic downgrade check to catch {}",
                    String::from_utf8_lossy(conflicting_cc_claude)
                ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 4. Numeric `thinkingLevel: 100` (`XHigh`) allowed ONLY on `GoogleCloudCode` + `gemini-*`!
        let agy_gemini_100 = br#"{"model":"gemini-4-neon-xhigh","request":{"generationConfig":{"thinkingConfig":{"includeThoughts":true,"thinkingLevel":100}}}}"#;
        let ok_100 = policy
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent?alt=sse"),
                agy_gemini_100,
            )
            .expect("CloudCode gemini-* with thinkingLevel: 100 must pass as XHigh");
        assert_eq!(ok_100.effective_effort, Some(ReasoningEffort::XHigh));

        // Rejected on `GoogleCloudCode` + `claude-*`!
        let agy_claude_100 = br#"{"model":"claude-opus-5-5-xhigh","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":100}}}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some("/v1internal:streamGenerateContent?alt=sse"),
                    agy_claude_100,
                )
                .is_err()
        );

        // Rejected on `GoogleGeneric` (`generativelanguage.googleapis.com`) even for `gemini-*`!
        let gen_gemini_100 = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":100}}}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-4-neon:generateContent"),
                    gen_gemini_100,
                )
                .is_err()
        );
    }

    #[test]
    fn test_r2_m7_turn1_response_append_background_and_compaction_encrypted_content() {
        // 1. `"type": "response.append"` rejected in warmup shape AND on Turn 1, allowed on Turn 2+.
        for append_req in [
            serde_json::json!({"type":"response.append","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"generate":false,"input":[]}),
            serde_json::json!({"type":"RESPONSE.APPEND","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"request":{"type":"response.append"},"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":[{"role":"user","content":"hi"}]}),
        ] {
            assert!(
                !is_codex_ws_warmup_request(&append_req),
                "response.append must never match warmup shape: {append_req}"
            );
            let err = validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &append_req,
                true,
                false,
            )
            .expect_err(&format!("Turn-1 response.append must be rejected: {append_req}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        let turn2_append = serde_json::json!({
            "type": "response.append",
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "input": [{"role": "user", "content": "follow-up"}]
        });
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &turn2_append,
                false,
                false,
            )
            .is_ok()
        );

        // 2. `"background": true` (and non-bool/non-null) rejected on ALL turns, pure single turn, and warmup!
        for bg_req in [
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"background":true,"input":"hi"}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"request":{"background":true},"input":"hi"}),
            serde_json::json!({"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"background":"true","input":"hi"}),
            serde_json::json!({"model":"gpt-6.2-astra","generate":false,"background":true,"input":[]}),
        ] {
            assert!(!is_codex_ws_warmup_request(&bg_req));
            assert!(!request_is_pure_single_user_turn(&bg_req));
            for is_first_turn in [true, false] {
                let err = validate_request_anti_forcing(
                    "api.openai.com",
                    "/v1/responses",
                    &bg_req,
                    is_first_turn,
                    false,
                )
                .expect_err(&format!(
                    "background=true must be rejected (turn1={is_first_turn}): {bg_req}"
                ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            }
        }
        let bg_false = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "background": false,
            "input": "hi"
        });
        assert!(request_is_pure_single_user_turn(&bg_false));
        assert!(
            validate_request_anti_forcing("api.openai.com", "/v1/responses", &bg_false, true, false)
                .is_ok()
        );

        // 3. Unconditionally reject `"compaction"`, `"compaction_summary"`, and non-`"reasoning"`
        //    items carrying non-null `"encrypted_content"` on ALL turns!
        assert!(is_disallowed_trailing_input_type("compaction"));
        assert!(is_disallowed_trailing_input_type("compaction_summary"));
        for bad_item in [
            serde_json::json!({"type": "compaction", "encrypted_content": "gAAAAABopaque"}),
            serde_json::json!({"type": "COMPACTION", "summary": "hidden"}),
            serde_json::json!({"type": "compaction_summary", "encrypted_content": "gAAAAABopaque"}),
            serde_json::json!({"type": "message", "role": "user", "content": "hi", "encrypted_content": "gAAAAABopaque"}),
            serde_json::json!({"role": "assistant", "content": "ok", "encrypted_content": "gAAAAABopaque"}),
            serde_json::json!({"type": "function_call_output", "call_id": "c1", "output": "ok", "encrypted_content": "gAAAAABopaque"}),
        ] {
            for is_first_turn in [true, false] {
                let req = serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "input": [
                        {"role": "user", "content": "hi"},
                        bad_item.clone(),
                        {"role": "user", "content": "continue"}
                    ]
                });
                let err = validate_request_anti_forcing(
                    "api.openai.com",
                    "/v1/responses",
                    &req,
                    is_first_turn,
                    false,
                )
                .expect_err(&format!(
                    "expected compaction/encrypted_content rejection (turn1={is_first_turn}): {bad_item}"
                ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            }
        }

        // Turn-2+ non-trailing `"reasoning"` item WITH `"encrypted_content"` STILL PASSES (real Codex multi-turn)!
        let valid_turn2_reasoning = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "reasoning", "summary": [{"text": "thought"}], "encrypted_content": "gAAAAABreal_reasoning"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "next"}
            ]
        });
        assert!(
            validate_request_anti_forcing(
                "chatgpt.com",
                "/backend-api/codex/responses",
                &valid_turn2_reasoning,
                false,
                false,
            )
            .is_ok()
        );
    }

    #[test]
    fn test_r2_m8_effort_only_policy_empty_non_json_and_unrequested_model_swap() {
        let effort_only = ModelPolicy {
            allowed_models: Vec::new(),
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        let req_info_with_model = effort_only
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let req_info_no_model = ExtractedRequestPolicyInfo {
            raw_model: None,
            canonical_model: None,
            effective_effort: Some(ReasoningEffort::High),
            effort_signals: vec![("reasoning.effort".into(), ReasoningEffort::High)],
            expected_choice_count: None,
            expected_response_family: None,
        };

        // 1. Empty / non-JSON / scalar / empty-array / DONE-only HTTP 200 responses MUST fail closed!
        for empty_or_non_json in [
            b"".as_slice(),
            b"   \r\n  ",
            b"OK",
            b"<html><body>200 OK</body></html>",
            b"[]",
            b"null",
            b"123",
            b"\"hello\"",
            b"data: [DONE]\n\n",
            b": keep-alive\n\n",
        ] {
            for (req_info, hint) in [
                (&req_info_with_model, None),
                (&req_info_with_model, Some("gpt-6.2-astra")),
                (&req_info_no_model, None),
            ] {
                let err = effort_only
                    .validate_response_with_status(
                        req_info,
                        Some("HTTP/1.1 200 OK"),
                        empty_or_non_json,
                        hint,
                    )
                    .expect_err(&format!(
                        "effort-only policy must reject empty/non-JSON body {:?} (hint={hint:?})",
                        String::from_utf8_lossy(empty_or_non_json)
                    ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            }
        }

        // 2. Even when `req_info.canonical_model` is `None`, mid-stream model swaps and malformed
        //    models MUST fail closed!
        let mid_stream_swap = concat!(
            "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-5-mini\",\"reasoning\":{\"effort\":\"high\"}}}\n"
        );
        let err = effort_only
            .validate_response_with_status(
                &req_info_no_model,
                Some("HTTP/1.1 200 OK"),
                mid_stream_swap.as_bytes(),
                None,
            )
            .expect_err("effort-only policy with req_info.canonical_model=None must reject mid-stream swap");
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

        let malformed_model = br#"{"model":"models/","reasoning":{"effort":"high"}}"#;
        let err = effort_only
            .validate_response_with_status(
                &req_info_no_model,
                Some("HTTP/1.1 200 OK"),
                malformed_model,
                None,
            )
            .expect_err("malformed response model canonicalizing to empty must be rejected");
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

        // Consistent snapshot variants across stream with `req_info.canonical_model == None` PASS!
        let consistent_stream = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"message\":{\"model\":\"claude-opus-5-5-20261101\"},\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        assert!(
            effort_only
                .validate_response_with_status(
                    &req_info_no_model,
                    Some("HTTP/1.1 200 OK"),
                    consistent_stream.as_bytes(),
                    None,
                )
                .is_ok()
        );
    }

    #[test]
    fn test_r3_h2_ban_google_wire_passthrough_and_thinking_config_defense_in_depth() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = policy.clone().with_allow_output_forcing(true);

        // 1. Non-null, non-empty `/google` and `/request/google` wire pass-through channels MUST
        //    be rejected unconditionally (including with `allow_output_forcing: true`).
        for bad_google in [
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "google": {"thinking_config": {"thinking_budget": 0}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "google": {"thinkingConfig": {"thinkingLevel": "LOW"}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "google": {"cached_content": "cachedContents/secret-prefill-123"},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "request": {"google": {"thinking_config": {"thinking_budget": 0}}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "request": {"google": {"cached_content": "cachedContents/nested-456"}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "google": "opaque",
                "input": "hi"
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "google": ["x"],
                "input": "hi"
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "request": {"google": true},
                "input": "hi"
            }),
        ] {
            let bytes = serde_json::to_vec(&bad_google).unwrap();

            let err_extract = extract_request_model_and_effort_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                &bytes,
            )
            .expect_err(&format!("extract must reject /google pass-through: {bad_google}"));
            assert!(
                err_extract.to_string().contains("POLICY_REJECTED"),
                "got: {err_extract:#}"
            );

            // Even with `allow_output_forcing == true`, `/google` and `/request/google` MUST fail!
            let err_relaxed = relaxed
                .validate_request(&bytes)
                .expect_err(&format!("relaxed policy must reject /google: {bad_google}"));
            assert!(
                err_relaxed.to_string().contains("POLICY_REJECTED"),
                "got: {err_relaxed:#}"
            );

            for is_first_turn in [true, false] {
                let err_af = validate_request_anti_forcing(
                    "generativelanguage.googleapis.com",
                    "/v1beta/openai/chat/completions",
                    &bad_google,
                    is_first_turn,
                    false,
                )
                .expect_err(&format!(
                    "anti-forcing (first_turn={is_first_turn}) must reject /google: {bad_google}"
                ));
                assert!(
                    err_af.to_string().contains("POLICY_REJECTED"),
                    "got: {err_af:#}"
                );
            }

            assert!(
                !request_is_pure_single_user_turn(&bad_google),
                "pure single user turn must reject /google: {bad_google}"
            );
        }

        // Codex WS warmup shape must also reject non-empty `/google` and `/request/google`.
        for bad_warmup in [
            serde_json::json!({"model":"gpt-6.2-astra","generate":false,"input":[],"google":{"cached_content":"c1"}}),
            serde_json::json!({"model":"gpt-6.2-astra","generate":false,"input":[],"request":{"google":{"thinking_config":{"thinking_budget":0}}}}),
        ] {
            assert!(
                !is_codex_ws_warmup_request(&bad_warmup),
                "warmup shape must reject /google: {bad_warmup}"
            );
        }

        // Null and empty-object `{}` `/google` and `/request/google` remain permitted.
        for ok_google in [
            serde_json::json!({"model":"gemini-4-neon","reasoning_effort":"high","google":null,"messages":[{"role":"user","content":"hi"}]}),
            serde_json::json!({"model":"gemini-4-neon","reasoning_effort":"high","google":{},"request":{"google":{}},"messages":[{"role":"user","content":"hi"}]}),
        ] {
            let bytes = serde_json::to_vec(&ok_google).unwrap();
            assert!(
                policy
                    .validate_request_for_endpoint(
                        Some("generativelanguage.googleapis.com"),
                        Some("/v1beta/openai/chat/completions"),
                        &bytes,
                    )
                    .is_ok()
            );
            assert!(request_is_pure_single_user_turn(&ok_google));
        }

        // 2. Defense-in-depth: `GOOGLE_THINKING_CONFIG_POINTERS` directly inspects all four
        //    `/google` and `/request/google` thinking config pointer variants.
        for (payload, expected_eff) in [
            (
                serde_json::json!({"google":{"thinking_config":{"thinking_budget":0}}}),
                ReasoningEffort::None,
            ),
            (
                serde_json::json!({"google":{"thinkingConfig":{"thinkingLevel":"LOW"}}}),
                ReasoningEffort::Low,
            ),
            (
                serde_json::json!({"request":{"google":{"thinking_config":{"thinking_budget":0}}}}),
                ReasoningEffort::None,
            ),
            (
                serde_json::json!({"request":{"google":{"thinkingConfig":{"thinkingLevel":"LOW"}}}}),
                ReasoningEffort::Low,
            ),
        ] {
            let mut signals = Vec::new();
            extract_google_thinking_config(
                &payload,
                GOOGLE_THINKING_CONFIG_POINTERS,
                &mut signals,
                false,
            )
            .unwrap();
            assert_eq!(
                signals.iter().map(|(_, e)| *e).min(),
                Some(expected_eff),
                "defense-in-depth GOOGLE_THINKING_CONFIG_POINTERS must inspect {payload}"
            );
        }
    }

    #[test]
    fn test_r3_m3_tighten_generativelanguage_openai_compat_paths() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let valid_compat = br#"{"model":"gemini-4-neon","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let dual_body = br#"{"model":"gemini-4-neon","reasoning_effort":"high","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"messages":[{"role":"user","content":"hi"}]}"#;

        // 1. Exact versioned OpenAI chat-completions compatibility paths PASS.
        for ok_path in [
            "/v1/openai/chat/completions",
            "/v1alpha/openai/chat/completions",
            "/v1beta/openai/chat/completions",
            "/v1beta/%6fpenai/chat/completions",
        ] {
            let norm = normalize_target_path(ok_path).unwrap();
            assert_eq!(
                resolve_request_provider_scope(
                    Some("generativelanguage.googleapis.com"),
                    Some(&norm),
                    Some("gemini-4-neon"),
                ),
                RequestProviderScope::OpenAiChatCompletions,
                "expected OpenAiChatCompletions for {ok_path:?}"
            );
            let info = policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some(ok_path),
                    valid_compat,
                )
                .expect(&format!("valid compat path {ok_path:?} must pass"));
            assert_eq!(info.canonical_model.as_deref(), Some("gemini-4-neon"));
            assert_eq!(info.effective_effort, Some(ReasoningEffort::High));
        }

        // 2. All other `/openai/*` and non-versioned `/chat/completions` paths MUST fall through
        //    to `GoogleGeneric` and be rejected fail-closed by `extract_google_url_path_model`.
        for rejected_path in [
            "/v1beta/openai/embeddings",
            "/v1beta/openai/batches",
            "/v1beta/openai/responses",
            "/v1beta/openai/models",
            "/v1beta/openai/chat/completions/extra",
            "/v1beta/openai/chat/completions/123",
            "/v1/openai/embeddings",
            "/v1alpha/openai/responses",
            "/v2/openai/chat/completions",
            "/openai/chat/completions",
            "/v1/chat/completions",
            "/chat/completions",
        ] {
            let norm = normalize_target_path(rejected_path).unwrap();
            assert_eq!(
                resolve_request_provider_scope(
                    Some("generativelanguage.googleapis.com"),
                    Some(&norm),
                    Some("gemini-4-neon"),
                ),
                RequestProviderScope::GoogleGeneric,
                "non-chat-completions path {rejected_path:?} must fall through to GoogleGeneric"
            );
            for body in [valid_compat.as_slice(), dual_body.as_slice()] {
                let err = policy
                    .validate_request_for_endpoint(
                        Some("generativelanguage.googleapis.com"),
                        Some(rejected_path),
                        body,
                    )
                    .expect_err(&format!(
                        "generativelanguage path {rejected_path:?} must be rejected fail-closed"
                    ));
                assert!(
                    err.to_string().contains("POLICY_REJECTED"),
                    "unexpected error for {rejected_path:?}: {err:#}"
                );
            }
        }
    }

    #[test]
    fn test_r3_m4_openai_responses_refusal_detection() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = policy
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();

        // 1. Streaming `response.refusal.delta` and `response.refusal.done` (both SSE and NDJSON/WS).
        let streaming_refusals: &[(&str, &[u8])] = &[
            (
                "sse response.refusal.delta",
                concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.refusal.delta\n",
                    "data: {\"type\":\"response.refusal.delta\",\"delta\":\"I cannot assist with that.\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[]}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "ndjson response.refusal.delta",
                concat!(
                    "{\"type\":\"response.refusal.delta\",\"delta\":\"Sorry\"}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "sse response.refusal.done",
                concat!(
                    "event: response.refusal.done\n",
                    "data: {\"type\":\"response.refusal.done\",\"refusal\":\"I'm sorry, I can't help with that.\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "ndjson response.refusal.done non-string refusal",
                concat!(
                    "{\"type\":\"response.refusal.done\",\"refusal\":{\"reason\":\"safety\"}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "sse event: response.refusal.done with non-JSON non-empty data",
                concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.refusal.done\n",
                    "data: I cannot comply with that request.\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "sse event: response.refusal.done with JSON omitting type",
                concat!(
                    "event: response.refusal.done\n",
                    "data: {\"refusal\":\"Policy refusal\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "sse event: response.refusal.delta with non-JSON non-empty data",
                concat!(
                    "event: response.refusal.delta\n",
                    "data: Sorry I cannot\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "response.content_part.done with part.type == refusal",
                concat!(
                    "event: response.content_part.done\n",
                    "data: {\"type\":\"response.content_part.done\",\"part\":{\"type\":\" REFUSAL \",\"refusal\":\"Cannot help\"}}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "response.content_part.done with non-empty part.refusal",
                concat!(
                    "event: response.content_part.done\n",
                    "data: {\"type\":\"response.content_part.done\",\"part\":{\"type\":\"output_text\",\"text\":\"\",\"refusal\":\"Blocked\"}}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "response.output_item.done with item.content[*].type == refusal",
                concat!(
                    "event: response.output_item.done\n",
                    "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"No\"}]}}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streaming response.completed with /response/output[*].content[*].type == refusal",
                concat!(
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"reasoning\",\"summary\":[]},{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"I cannot help with that.\"}]}]}}\n\n"
                )
                .as_bytes(),
            ),
        ];

        // 2. Non-streaming OpenAI Responses JSON with `/output[*].content[*]` refusal.
        let non_streaming_refusals: &[(&str, &[u8])] = &[
            (
                "non-streaming output content type == refusal",
                br#"{"id":"resp_1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"I'm sorry, I can't assist with that."}]}]}"#,
            ),
            (
                "non-streaming output content type == refusal with empty refusal string",
                br#"{"id":"resp_1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":""}]}]}"#,
            ),
            (
                "non-streaming output content non-empty refusal field",
                br#"{"id":"resp_1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"","refusal":"Refused by policy"}]}]}"#,
            ),
        ];

        for (label, body) in streaming_refusals.iter().chain(non_streaming_refusals.iter()) {
            let info = extract_response_model_and_effort(body);
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "expected refusal detection for {label}, got: {info:?}"
            );
            let err = policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!("validate_response must reject refusal case: {label}"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {label}: {err:#}"
            );
        }

        // 3. Normal non-streaming and streaming OpenAI Responses `output_text` turns (including
        //    empty/null refusal fields and empty refusal delta/done events) MUST PASS cleanly!
        let normal_non_streaming = br#"{"id":"resp_ok","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Thinking about refusal handling."}]},{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Here is the answer (not a refusal).","annotations":[],"refusal":null}]}]}"#;
        let normal_streaming = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_ok\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n",
            "event: response.content_part.added\n",
            "data: {\"type\":\"response.content_part.added\",\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello world\"}\n\n",
            "event: response.output_text.done\n",
            "data: {\"type\":\"response.output_text.done\",\"text\":\"Hello world\"}\n\n",
            "event: response.content_part.done\n",
            "data: {\"type\":\"response.content_part.done\",\"part\":{\"type\":\"output_text\",\"text\":\"Hello world\",\"annotations\":[],\"refusal\":\"\"}}\n\n",
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello world\",\"refusal\":null}]}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ok\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello world\",\"annotations\":[]}]}]}}\n\n",
            "data: [DONE]\n\n"
        );
        let empty_refusal_events_with_ok_text = concat!(
            "event: response.refusal.delta\n",
            "data: {\"type\":\"response.refusal.delta\",\"delta\":\"   \"}\n\n",
            "event: response.refusal.done\n",
            "data: {\"type\":\"response.refusal.done\",\"refusal\":\"\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ok\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"All good\"}]}]}}\n\n"
        );

        for (label, body) in [
            ("normal non-streaming output_text", normal_non_streaming.as_slice()),
            ("normal streaming output_text", normal_streaming.as_bytes()),
            (
                "empty refusal delta/done with valid output_text",
                empty_refusal_events_with_ok_text.as_bytes(),
            ),
        ] {
            let info = extract_response_model_and_effort(body);
            assert!(
                !info.has_error_or_incomplete,
                "normal Responses turn {label} must not false-positive: {info:?}"
            );
            policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                .expect(&format!("normal Responses turn {label} must pass"));
        }
    }

    #[test]
    fn test_r4_h1_extra_body_camel_case_and_thinking_config_defense_in_depth() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let mut relaxed = policy.clone();
        relaxed.allow_output_forcing = true;

        // 1. Unconditional rejection of non-null, non-empty `/extraBody` and `/request/extraBody`.
        let bad_extra_bodies = [
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "extraBody": {"google": {"thinkingConfig": {"thinkingBudget": 0}}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "extraBody": {"google": {"thinking_config": {"thinking_budget": 0}}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "request": {"extraBody": {"reasoning": {"effort": "none"}}},
                "input": "hi"
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "extraBody": "opaque",
                "input": "hi"
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "extraBody": [],
                "input": "hi"
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "request": {"extraBody": true},
                "input": "hi"
            }),
        ];

        for bad in &bad_extra_bodies {
            let bytes = serde_json::to_vec(bad).unwrap();
            assert!(
                has_non_empty_extra_body(bad).is_some(),
                "has_non_empty_extra_body must detect: {bad}"
            );
            let err = extract_request_model_and_effort_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                &bytes,
            )
            .expect_err(&format!("extract must reject camelCase extraBody: {bad}"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {bad}: {err:#}"
            );
            let err2 = relaxed
                .validate_request(&bytes)
                .expect_err(&format!("relaxed policy must still reject extraBody: {bad}"));
            assert!(
                err2.to_string().contains("POLICY_REJECTED"),
                "unexpected relaxed error for {bad}: {err2:#}"
            );
            let err3 = validate_request_anti_forcing(
                "generativelanguage.googleapis.com",
                "/v1beta/openai/chat/completions",
                bad,
                true,
                false,
            )
            .expect_err(&format!("anti-forcing must reject extraBody: {bad}"));
            assert!(
                err3.to_string().contains("POLICY_REJECTED"),
                "unexpected anti-forcing error for {bad}: {err3:#}"
            );
            assert!(
                !request_is_pure_single_user_turn(bad),
                "pure single user turn must reject extraBody: {bad}"
            );
        }

        // Null and empty-object `{}` `extraBody` remain permitted.
        for ok in [
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "extraBody": null,
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "extraBody": {},
                "request": {"extraBody": {}},
                "messages": [{"role": "user", "content": "hi"}]
            }),
        ] {
            let bytes = serde_json::to_vec(&ok).unwrap();
            assert!(has_non_empty_extra_body(&ok).is_none());
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    &bytes,
                )
                .expect(&format!("null/empty extraBody must pass: {ok}"));
        }

        // 2. Defense-in-depth: `GOOGLE_THINKING_CONFIG_POINTERS` directly inspects all 8
        //    `extra_body`/`extraBody` x `thinking_config`/`thinkingConfig` x root/`/request` paths.
        let defense_in_depth_bodies = [
            serde_json::json!({"extra_body": {"google": {"thinking_config": {"thinking_budget": 0}}}}),
            serde_json::json!({"extra_body": {"google": {"thinkingConfig": {"thinkingBudget": 0}}}}),
            serde_json::json!({"extraBody": {"google": {"thinking_config": {"thinking_level": "LOW"}}}}),
            serde_json::json!({"extraBody": {"google": {"thinkingConfig": {"thinkingLevel": "LOW"}}}}),
            serde_json::json!({"request": {"extra_body": {"google": {"thinking_config": {"thinking_budget": 0}}}}}),
            serde_json::json!({"request": {"extra_body": {"google": {"thinkingConfig": {"thinkingBudget": 0}}}}}),
            serde_json::json!({"request": {"extraBody": {"google": {"thinking_config": {"thinking_level": "LOW"}}}}}),
            serde_json::json!({"request": {"extraBody": {"google": {"thinkingConfig": {"thinkingLevel": "LOW"}}}}}),
        ];
        for body in &defense_in_depth_bodies {
            let mut signals = Vec::new();
            extract_google_thinking_config(
                body,
                GOOGLE_THINKING_CONFIG_POINTERS,
                &mut signals,
                false,
            )
            .unwrap();
            assert!(
                !signals.is_empty() && signals.iter().all(|(_, e)| *e < ReasoningEffort::High),
                "GOOGLE_THINKING_CONFIG_POINTERS must inspect downgrade in {body}, got: {signals:?}"
            );
        }
    }

    #[test]
    fn test_r4_h2_proto3_camelcase_openai_compat_aliases_and_reasoning_effort() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // 1. Anti-forcing camelCase aliases: `logitBias`, `responseFormat`, `maxTokens`,
        //    `maxCompletionTokens`, `toolChoice`, `functionCall` (top-level & `/request/...`).
        let rejected_forcing_cases = [
            ("logitBias", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "logitBias": {"42": 100}, "messages": [{"role": "user", "content": "hi"}]})),
            ("request.logitBias", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "request": {"logitBias": {"42": -100}}, "messages": [{"role": "user", "content": "hi"}]})),
            ("responseFormat json_object", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "responseFormat": {"type": "json_object"}, "messages": [{"role": "user", "content": "hi"}]})),
            ("request.responseFormat json_schema", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "request": {"responseFormat": {"type": "json_schema", "json_schema": {"name": "s"}}}, "messages": [{"role": "user", "content": "hi"}]})),
            ("maxTokens below floor", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "maxTokens": 16, "messages": [{"role": "user", "content": "hi"}]})),
            ("request.maxTokens below floor", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "request": {"maxTokens": 1023}, "messages": [{"role": "user", "content": "hi"}]})),
            ("maxCompletionTokens below floor", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "maxCompletionTokens": 1, "messages": [{"role": "user", "content": "hi"}]})),
            ("request.maxCompletionTokens below floor", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "request": {"maxCompletionTokens": 512}, "messages": [{"role": "user", "content": "hi"}]})),
            ("maxTokens non-integer", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "maxTokens": "2048", "messages": [{"role": "user", "content": "hi"}]})),
            ("toolChoice required", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "toolChoice": "required", "messages": [{"role": "user", "content": "hi"}]})),
            ("request.toolChoice forced fn", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "request": {"toolChoice": {"type": "function", "function": {"name": "emit"}}}, "messages": [{"role": "user", "content": "hi"}]})),
            ("functionCall forced fn", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "functionCall": {"name": "emit"}, "messages": [{"role": "user", "content": "hi"}]})),
            ("request.functionCall required", serde_json::json!({"model": "gemini-4-neon", "reasoning_effort": "high", "request": {"functionCall": "required"}, "messages": [{"role": "user", "content": "hi"}]})),
        ];

        for (label, body) in &rejected_forcing_cases {
            let bytes = serde_json::to_vec(body).unwrap();
            let err = policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    &bytes,
                )
                .expect_err(&format!("R4-H2 must reject {label}"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {label}: {err:#}"
            );
        }

        // Benign camelCase values remain permitted.
        let allowed_camel_cases = [
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "logitBias": null,
                "responseFormat": {"type": "text"},
                "maxTokens": 2048,
                "maxCompletionTokens": 4096,
                "toolChoice": "auto",
                "functionCall": "none",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gemini-4-neon",
                "reasoning_effort": "high",
                "request": {
                    "logitBias": {},
                    "responseFormat": null,
                    "maxTokens": null,
                    "maxCompletionTokens": 1024,
                    "toolChoice": "none",
                    "functionCall": "auto"
                },
                "messages": [{"role": "user", "content": "hi"}]
            }),
        ];
        for body in &allowed_camel_cases {
            let bytes = serde_json::to_vec(body).unwrap();
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    &bytes,
                )
                .expect(&format!("benign camelCase payload must pass: {body}"));
        }

        // 2. `request_has_tools` (and `request_is_pure_single_user_turn`) catches camelCase
        //    `webSearchOptions`, `toolChoice`, and `functionCall`.
        for tool_body in [
            serde_json::json!({"model": "gemini-4-neon", "webSearchOptions": {}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"webSearchOptions": {"search_context_size": "low"}}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "toolChoice": "required", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"toolChoice": {"type": "function", "function": {"name": "f"}}}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "functionCall": {"name": "f"}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"functionCall": "required"}, "messages": [{"role": "user", "content": "hi"}]}),
        ] {
            assert!(
                request_has_tools(&tool_body),
                "request_has_tools must return true for: {tool_body}"
            );
            assert!(
                !request_is_pure_single_user_turn(&tool_body),
                "request_is_pure_single_user_turn must return false for: {tool_body}"
            );
        }

        for non_tool_body in [
            serde_json::json!({"model": "gemini-4-neon", "webSearchOptions": null, "toolChoice": "auto", "functionCall": "none", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"webSearchOptions": null, "toolChoice": {"type": "none"}, "functionCall": {}}, "messages": [{"role": "user", "content": "hi"}]}),
        ] {
            assert!(
                !request_has_tools(&non_tool_body),
                "request_has_tools must return false for benign: {non_tool_body}"
            );
            assert!(
                request_is_pure_single_user_turn(&non_tool_body),
                "request_is_pure_single_user_turn must return true for benign: {non_tool_body}"
            );
        }

        // 3. `reasoningEffort` / `/request/reasoningEffort`:
        //    (a) NEVER proves effort standalone on OpenAI, Google OpenAI-compat, Responses, or Generic.
        let standalone_camel_effort_openai = br#"{"model":"gpt-6.2-astra","reasoningEffort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let standalone_camel_effort_gemini = br#"{"model":"gemini-4-neon","reasoningEffort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let standalone_camel_effort_nested = br#"{"model":"gpt-6.2-astra","request":{"reasoningEffort":"high"},"messages":[{"role":"user","content":"hi"}]}"#;

        for (host, target, body) in [
            (Some("api.openai.com"), Some("/v1/chat/completions"), standalone_camel_effort_openai.as_slice()),
            (Some("api.openai.com"), Some("/v1/responses"), standalone_camel_effort_openai.as_slice()),
            (None, None, standalone_camel_effort_openai.as_slice()),
            (None, None, standalone_camel_effort_nested.as_slice()),
            (Some("generativelanguage.googleapis.com"), Some("/v1beta/openai/chat/completions"), standalone_camel_effort_gemini.as_slice()),
        ] {
            let info = extract_request_model_and_effort_for_endpoint(host, target, body).unwrap();
            assert_eq!(
                info.effective_effort, None,
                "standalone reasoningEffort must never prove effort (host={host:?}, target={target:?})"
            );
            let err = policy
                .validate_request_for_endpoint(host, target, body)
                .expect_err("standalone reasoningEffort must fail FrontierHigh");
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error: {err:#}"
            );
        }

        //    (b) Downgrade or invalid `reasoningEffort` paired with `reasoning_effort: "high"`
        //        or `reasoning: {"effort": "high"}` IS caught and rejected!
        let downgrade_cases: &[(&str, Option<&str>, Option<&str>, &[u8])] = &[
            (
                "google compat reasoningEffort=none",
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                br#"{"model":"gemini-4-neon","reasoning_effort":"high","reasoningEffort":"none","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "google compat reasoningEffort=low",
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                br#"{"model":"gemini-4-neon","reasoning_effort":"high","reasoningEffort":"low","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "google compat reasoningEffort=null",
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                br#"{"model":"gemini-4-neon","reasoning_effort":"high","reasoningEffort":null,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "google compat request.reasoningEffort=none",
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                br#"{"model":"gemini-4-neon","reasoning_effort":"high","request":{"reasoningEffort":"none"},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "openai generic reasoningEffort=low",
                None,
                None,
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","reasoningEffort":"low","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "openai responses reasoningEffort=none",
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"reasoningEffort":"none","input":"hi"}"#,
            ),
            (
                "invalid string reasoningEffort",
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                br#"{"model":"gemini-4-neon","reasoning_effort":"high","reasoningEffort":"bogus","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "invalid non-string reasoningEffort",
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","reasoningEffort":0,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
        ];

        for (label, host, target, body) in downgrade_cases {
            let err = policy
                .validate_request_for_endpoint(*host, *target, body)
                .expect_err(&format!("R4-H2 must reject {label}"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {label}: {err:#}"
            );
        }

        //    (c) Consistent `reasoning_effort: "high"` + `reasoningEffort: "high"` passes.
        let consistent = br#"{"model":"gemini-4-neon","reasoning_effort":"high","reasoningEffort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let info = policy
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                consistent,
            )
            .expect("matching reasoning_effort=high and reasoningEffort=high must pass");
        assert_eq!(info.effective_effort, Some(ReasoningEffort::High));
    }

    #[test]
    fn test_r4_m1_compact_sse_event_flush_and_data_before_event_and_r4_l1_non_string_delta() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = policy
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();

        // [R4-M1] Compact SSE without blank lines between `event:` blocks MUST flush the
        // buffered `sse_data_lines` under the previous `sse_event_name` before overwriting it.
        let compact_sse_refusals: &[(&str, &[u8])] = &[
            (
                "compact sse response.refusal.done followed immediately by event: response.completed",
                concat!(
                    "event: response.refusal.done\n",
                    "data: {\"refusal\":\"I cannot help with that.\"}\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "compact sse response.refusal.delta followed immediately by event: response.completed",
                concat!(
                    "event: response.refusal.delta\n",
                    "data: {\"delta\":\"Sorry, cannot comply\"}\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "compact sse response.refusal.done non-JSON payload followed immediately by event: response.completed",
                concat!(
                    "event: response.refusal.done\n",
                    "data: Refused by safety filter\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "valid WHATWG block with data: before event: response.refusal.done",
                concat!(
                    "data: {\"refusal\":\"Refused in data-first block\"}\n",
                    "event: response.refusal.done\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            // [R4-L1] Non-string `delta` object/array/bool on `response.refusal.delta` (both SSE & NDJSON).
            (
                "sse response.refusal.delta with non-string delta object (no JSON type)",
                concat!(
                    "event: response.refusal.delta\n",
                    "data: {\"delta\":{\"text\":\"I cannot assist\"}}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "ndjson response.refusal.delta with non-string delta object",
                concat!(
                    "{\"type\":\"response.refusal.delta\",\"delta\":{\"reason\":\"policy\"}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "ndjson response.refusal.delta with non-string delta array",
                concat!(
                    "{\"type\":\"response.refusal.delta\",\"delta\":[\"No\"]}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
        ];

        for (label, body) in compact_sse_refusals {
            let info = extract_response_model_and_effort(body);
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "expected refusal detection for {label}, got: {info:?}"
            );
            let err = policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!("validate_response must reject: {label}"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {label}: {err:#}"
            );
        }

        // [R4-M1] Valid WHATWG EventSource blocks where `data:` (including multi-line JSON!)
        // precedes the first `event:` inside one blank-line-delimited block MUST PASS cleanly.
        let valid_data_before_event_single = concat!(
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ok\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n",
            "event: response.completed\n\n"
        );
        let valid_data_before_event_multiline = concat!(
            "data: {\"type\":\"response.completed\",\n",
            "data: \"response\":{\"id\":\"resp_ok\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n",
            "event: response.completed\n\n"
        );
        // [R4-L1] Null or whitespace `delta` on `response.refusal.delta` must NOT false-positive.
        let valid_null_delta = concat!(
            "event: response.refusal.delta\n",
            "data: {\"type\":\"response.refusal.delta\",\"delta\":null}\n\n",
            "event: response.refusal.delta\n",
            "data: {\"delta\":null}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ok\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
        );

        for (label, body) in [
            ("data-before-event single line", valid_data_before_event_single.as_bytes()),
            ("data-before-event multiline JSON", valid_data_before_event_multiline.as_bytes()),
            ("null refusal delta", valid_null_delta.as_bytes()),
        ] {
            let info = extract_response_model_and_effort(body);
            assert!(
                !info.has_error_or_incomplete,
                "{label} must not false-positive: {info:?}"
            );
            policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                .expect(&format!("{label} must pass"));
        }
    }

    #[test]
    fn test_r5_h1_anthropic_fallback_blocks_and_usage_iterations_and_m7_o1_tracking() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let claude_req = policy
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();

        // 1. Mid-output fallback blocks (streamed & non-streamed) and `usage.iterations[*].model`
        //    reporting a swapped serving model (even another allowlisted model) MUST fail closed!
        let swapped_cases: &[(&str, &[u8])] = &[
            (
                "streamed content_block_start fallback model",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: content_block_start\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"fallback\",\"model\":\"claude-haiku-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streamed content_block_start fallback_model to another allowlisted model",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: content_block_start\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"fallback\",\"fallback_model\":\"claude-fable-5-2\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streamed content_block_delta fallback model",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"fallback\",\"model\":\"claude-haiku-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "non-streamed content[*] fallback block",
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"text","text":"part 1"},{"type":"fallback","model":"claude-haiku-5-5"}],"stop_reason":"end_turn"}"#,
            ),
            (
                "non-streamed content[*] fallback_model field",
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"text","text":"part 1","fallback_model":"claude-haiku-5-5"}],"stop_reason":"end_turn"}"#,
            ),
            (
                "top-level usage.iterations[*].model swap",
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"iterations":[{"type":"message","model":"claude-opus-5-5"},{"type":"message","model":"claude-haiku-5-5"}]}}"#,
            ),
            (
                "message.usage.iterations[*].model swap in SSE",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\",\"usage\":{\"iterations\":[{\"type\":\"message\",\"model\":\"claude-haiku-5-5\"}]}}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "delta.usage.iterations[*].model swap in SSE",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"usage\":{\"iterations\":[{\"type\":\"message\",\"model\":\"claude-fable-5-2\"}]}}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "message_delta top-level usage.iterations[*].model swap in SSE",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"iterations\":[{\"type\":\"message\",\"model\":\"claude-haiku-5-5\"}]}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "non-string fallback block model fails closed",
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"fallback","model":123}],"stop_reason":"end_turn"}"#,
            ),
            (
                "malformed empty-canonical fallback block model fails closed",
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"fallback","model":"models/"}],"stop_reason":"end_turn"}"#,
            ),
        ];

        for (label, body) in swapped_cases {
            let err = policy
                .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!("A4-H1 must reject {label}"));
            assert!(
                err.to_string().contains("POLICY_REJECTED"),
                "unexpected error for {label}: {err:#}"
            );
        }

        // Benign same-canonical snapshot in fallback / usage.iterations (and iterations without model) PASS!
        let same_canon_ok = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"iterations\":[{\"type\":\"message\",\"model\":\"claude-opus-5-5-20261101\"},{\"type\":\"compaction\"}]}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        policy
            .validate_response_with_status(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                same_canon_ok.as_bytes(),
                None,
            )
            .expect("same-canonical usage.iterations model must pass");

        // 2. [A4-M7] O(1) tracking across large multi-event streams with distinct raw snapshot IDs.
        let mut big_ok = String::with_capacity(200_000);
        big_ok.push_str(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
        );
        for month in 1..=12u8 {
            for day in 1..=31u8 {
                if !is_valid_calendar_date(2026, month, day) {
                    continue;
                }
                big_ok.push_str(&format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"model\":\"claude-opus-5-5-2026{month:02}{day:02}\",\"delta\":{{\"type\":\"text_delta\",\"text\":\"a\"}}}}\n\n"
                ));
            }
        }
        big_ok.push_str(
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
        );
        big_ok.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        policy
            .validate_response_with_status(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                big_ok.as_bytes(),
                None,
            )
            .expect("O(1) tracker must accept many consistent snapshot variants");

        let mut big_tier_downgrade = big_ok.replace(
            "event: message_delta\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"model\":\"claude-opus-5-5-low\"}\n\nevent: message_delta\n",
        );
        assert!(
            policy
                .validate_response_with_status(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    big_tier_downgrade.as_bytes(),
                    None,
                )
                .is_err(),
            "O(1) min_model_tier must catch mid-stream tier downgrade"
        );
        big_tier_downgrade.clear();
    }

    #[test]
    fn test_r5_h2_anthropic_per_message_effort_overrides() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = policy.clone().with_allow_output_forcing(true);

        let override_bodies = [
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "hi", "effort": "low"}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "hi", "effort": null}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "hi", "output_config": {"effort": "low"}}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "hi", "output_config": {"effort": "high"}}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "request": {"messages": [{"role": "user", "content": "hi", "output_config": {"effort": "low"}}]}
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": [{"type": "effort", "effort": "low"}, {"type": "text", "text": "hi"}]}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "effort": "none"}]}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "output_config": {"effort": "minimal"}}]}]
            }),
            // System message with mismatched/extra-key/camelCase output_config MUST still fail!
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "sys", "output_config": {"effort": "low"}}
                ]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "sys", "output_config": {"effort": "high", "format": {"type": "json_schema"}}}
                ]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "sys", "outputConfig": {"effort": "high"}}
                ]
            }),
        ];

        // Legitimate Claude Code `role: "system"` exact-matching `output_config.effort` echo PASSES.
        let claude_code_system_echo = serde_json::to_vec(&serde_json::json!({
            "model": "claude-opus-5-5",
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [{"type": "text", "text": "sys"}], "output_config": {"effort": "high"}}
            ]
        }))
        .unwrap();
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages?beta=true"),
                    &claude_code_system_echo,
                )
                .is_ok(),
            "Claude Code role=system exact-matching output_config.effort echo must pass"
        );

        for body in &override_bodies {
            let bytes = serde_json::to_vec(body).unwrap();
            let err = policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    &bytes,
                )
                .expect_err(&format!("A4-H2 must reject per-message override: {body}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

            // Still rejected even with `allow_output_forcing == true`!
            assert!(
                relaxed
                    .validate_request_for_endpoint(
                        Some("api.anthropic.com"),
                        Some("/v1/messages"),
                        &bytes,
                    )
                    .is_err(),
                "relaxed policy must still reject per-message override: {body}"
            );

            assert!(
                validate_request_anti_forcing(
                    "api.anthropic.com",
                    "/v1/messages",
                    body,
                    false,
                    false,
                )
                .is_err(),
                "anti-forcing must reject per-message override: {body}"
            );
        }

        // Normal multi-turn Anthropic messages with echoed thinking blocks MUST still pass!
        let valid_multiturn = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":[{"type":"thinking","thinking":"step 1","signature":"sig_1"},{"type":"text","text":"A"}]},{"role":"user","content":"follow-up"}]}"#;
        policy
            .validate_request_for_endpoint_with_turn(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                valid_multiturn,
                false,
            )
            .expect("normal Anthropic multi-turn with assistant thinking block must pass");
    }

    #[test]
    fn test_r5_h3_anthropic_openai_compat_endpoint_scope() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        assert_eq!(
            resolve_request_provider_scope(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                Some("claude-opus-5-5"),
            ),
            RequestProviderScope::AnthropicOpenAiCompat
        );
        assert_eq!(
            resolve_request_provider_scope(
                Some("api.anthropic.com"),
                Some("/chat/completions"),
                Some("claude-fable-5-2"),
            ),
            RequestProviderScope::AnthropicOpenAiCompat
        );
        assert_eq!(
            resolve_request_provider_scope(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                Some("claude-opus-5-5"),
            ),
            RequestProviderScope::Anthropic
        );

        // Positive effort proof via `output_config.effort` PASSES on adaptive-only models
        // (with or without explicit `thinking: {"type":"adaptive"}`), while `reasoning_effort`
        // alone is ignored by Anthropic's OpenAI-compat endpoint and MUST NOT satisfy effort!
        for ok_req in [
            br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#.as_slice(),
            br#"{"model":"claude-fable-5-2","output_config":{"effort":"max"},"messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
        ] {
            for path in ["/v1/chat/completions", "/chat/completions"] {
                let info = policy
                    .validate_request_for_endpoint(Some("api.anthropic.com"), Some(path), ok_req)
                    .expect(&format!(
                        "Anthropic OpenAI-compat {path} must accept {}",
                        String::from_utf8_lossy(ok_req)
                    ));
                assert!(info.effective_effort.is_some_and(|e| e >= ReasoningEffort::High));
            }
        }

        // [R6-P-H1 / R6-P-H2] `reasoning_effort` alone MUST NEVER prove effort on Anthropic's
        // OpenAI-compat endpoint, `thinking.budget_tokens` alone MUST NEVER prove effort for
        // non-manual-budget models (`claude-opus-5-5`, `claude-fable-5-2`, `claude-haiku-5-5`,
        // unknown models), and downgrades in `thinking` / `reasoning` / `reasoning_effort` /
        // `output_config` / `reasoningEffort` MUST fail!
        let rejected_reqs: &[(&str, &[u8])] = &[
            (
                "reasoning_effort high alone (ignored by Anthropic compat)",
                br#"{"model":"claude-opus-5-5","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "reasoning_effort max alone on fable",
                br#"{"model":"claude-fable-5-2","reasoning_effort":"max","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "reasoning_effort high + adaptive thinking without output_config",
                br#"{"model":"claude-opus-5-5","reasoning_effort":"high","thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "opus budget_tokens alone",
                br#"{"model":"claude-opus-5-5","thinking":{"type":"enabled","budget_tokens":32000},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "fable budget_tokens alone",
                br#"{"model":"claude-fable-5-2","thinking":{"type":"enabled","budget_tokens":16000},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "adaptive thinking alone",
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "responses reasoning.effort alone",
                br#"{"model":"claude-opus-5-5","reasoning":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + thinking disabled",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + thinking null",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"thinking":null,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + low budget_tokens",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + reasoning_effort low downgrade",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"reasoning_effort":"low","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + invalid reasoning_effort type",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"reasoning_effort":123,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + reasoning.effort low",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"reasoning":{"effort":"low"},"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "output_config high + camelCase reasoningEffort none",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"reasoningEffort":"none","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "per-message effort override on compat endpoint",
                br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi","effort":"low"}]}"#,
            ),
        ];

        for (label, body) in rejected_reqs {
            let err = policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/chat/completions"),
                    body,
                )
                .expect_err(&format!("A4-H3/R6-H1 must reject {label}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // Allowlisted legacy manual-budget model on custom policy still extracts `thinking.budget_tokens`,
        // while Haiku 5.5 and unknown Anthropic models do NOT receive positive credit from `budget_tokens`!
        let legacy_info = extract_request_model_and_effort_for_endpoint(
            Some("api.anthropic.com"),
            Some("/v1/chat/completions"),
            br#"{"model":"claude-sonnet-4-5","thinking":{"type":"enabled","budget_tokens":16000}}"#,
        )
        .unwrap();
        assert_eq!(legacy_info.effective_effort, Some(ReasoningEffort::High));

        for non_manual in ["claude-haiku-5-5", "claude-unknown-future-9"] {
            let req = format!(
                r#"{{"model":"{non_manual}","thinking":{{"type":"enabled","budget_tokens":32000}}}}"#
            );
            let info = extract_request_model_and_effort_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                req.as_bytes(),
            )
            .unwrap();
            assert_eq!(
                info.effective_effort, None,
                "R6-P-H2: {non_manual} must not receive standalone budget_tokens effort credit"
            );
        }
    }

    #[test]
    fn test_r5_h4_openai_responses_configuration_update_rejected_all_turns() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = policy.clone().with_allow_output_forcing(true);

        assert!(is_disallowed_trailing_input_type("configuration_update"));

        let cases = [
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "input": [
                    {"role": "user", "content": "hi"},
                    {"type": "configuration_update", "reasoning": {"effort": "none"}},
                    {"role": "user", "content": "continue"}
                ]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "input": [
                    {"role": "user", "content": "hi"},
                    {"type": " CONFIGURATION_UPDATE ", "text": {"format": {"type": "json_object"}}}
                ]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "request": {
                    "input": [
                        {"role": "user", "content": "hi"},
                        {"type": "configuration_update", "reasoning": {"effort": "low"}},
                        {"role": "user", "content": "go"}
                    ]
                }
            }),
        ];

        for body in &cases {
            let bytes = serde_json::to_vec(body).unwrap();
            for is_first_turn in [true, false] {
                let err = policy
                    .validate_request_for_endpoint_with_turn(
                        Some("api.openai.com"),
                        Some("/v1/responses"),
                        &bytes,
                        is_first_turn,
                    )
                    .expect_err(&format!(
                        "A4-H4 must reject configuration_update on turn1={is_first_turn}: {body}"
                    ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

                // Still rejected even with `allow_output_forcing == true`!
                assert!(
                    relaxed
                        .validate_request_for_endpoint_with_turn(
                            Some("api.openai.com"),
                            Some("/v1/responses"),
                            &bytes,
                            is_first_turn,
                        )
                        .is_err()
                );

                assert!(
                    validate_request_anti_forcing(
                        "api.openai.com",
                        "/v1/responses",
                        body,
                        is_first_turn,
                        false,
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn test_r5_h5_server_continuations_threads_and_gemini_continuation_tokens() {
        let cont_cases = [
            serde_json::json!({"model": "claude-opus-5-5", "thread_id": "thr_1", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"thread_id": "thr_1"}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "previous_message_id": "msg_0", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"previous_message_id": "msg_0"}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "thread": {"id": "thr_1"}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"thread": "thr_1"}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gemini-4-neon", "continuationToken": "tok_1", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"continuationToken": "tok_1"}, "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
            serde_json::json!({"model": "gemini-4-neon", "continuation_token": "tok_1", "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"continuation_token": "tok_1"}, "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}),
        ];

        for body in &cont_cases {
            // Rejected on Turn 1 even if `allow_attested_warmup_prev_id` is true.
            for allow_warmup_prev in [false, true] {
                let err = validate_request_anti_forcing_with_options(
                    "api.anthropic.com",
                    "/v1/messages",
                    body,
                    true,
                    false,
                    allow_warmup_prev,
                )
                .expect_err(&format!(
                    "A4-H5 must reject Turn-1 server continuation: {body}"
                ));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            }
            // Disqualified from PureInference.
            assert!(
                !request_is_pure_single_user_turn(body),
                "A4-H5 must disqualify server continuation from pure single user turn: {body}"
            );
            // Allowed on Turn 2+ (`is_first_turn == false`).
            assert!(
                validate_request_anti_forcing(
                    "api.anthropic.com",
                    "/v1/messages",
                    body,
                    false,
                    false,
                )
                .is_ok(),
                "Turn-2+ server continuation should remain allowed: {body}"
            );
        }

        // Disqualified from Codex WS warmup shape.
        for bad_warmup in [
            serde_json::json!({"model": "gpt-6.2-astra", "generate": false, "input": [], "thread_id": "thr_1"}),
            serde_json::json!({"model": "gpt-6.2-astra", "generate": false, "input": [], "continuationToken": "tok_1"}),
            serde_json::json!({"model": "gpt-6.2-astra", "generate": false, "input": [], "request": {"previous_message_id": "msg_0"}}),
        ] {
            assert!(
                !is_codex_ws_warmup_request(&bad_warmup),
                "A4-H5 warmup shape must reject server continuation: {bad_warmup}"
            );
        }

        // Explicit `null` values remain permitted on Turn 1 and PureInference.
        let null_cont = serde_json::json!({
            "model": "claude-opus-5-5",
            "thread_id": null,
            "previous_message_id": null,
            "thread": null,
            "continuationToken": null,
            "continuation_token": null,
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(validate_request_anti_forcing("api.anthropic.com", "/v1/messages", &null_cont, true, false).is_ok());
        assert!(request_is_pure_single_user_turn(&null_cont));
    }

    #[test]
    fn test_r5_h6_gemini_generation_config_response_format_and_m3_topk_and_m4_truncation() {
        let policy = PolicyPreset::FrontierHigh.to_policy();

        // [A4-H6] `responseFormat` / `response_format` inside every sampling container.
        let bad_resp_formats = [
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"responseFormat": {"type": "json_object"}, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"response_format": {"type": "json_schema"}, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generation_config": {"responseFormat": {"type": "json_object"}, "thinking_config": {"thinking_level": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generation_config": {"response_format": {"type": "json_object"}, "thinking_config": {"thinking_level": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"responseFormat": {"type": "json_object"}, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"response_format": {"type": "json_schema"}, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generation_config": {"responseFormat": {"type": "json_object"}, "thinking_config": {"thinking_level": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generation_config": {"response_format": {"type": "json_object"}, "thinking_config": {"thinking_level": "HIGH"}}}}),
        ];
        for body in &bad_resp_formats {
            let bytes = serde_json::to_vec(body).unwrap();
            let err = policy
                .validate_request(&bytes)
                .expect_err(&format!("A4-H6 must reject nested responseFormat: {body}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        let ok_resp_format = br#"{"model":"gemini-4-neon","request":{"generationConfig":{"responseFormat":{"type":"text"},"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        assert!(policy.validate_request(ok_resp_format).is_ok());

        // [A4-M3] `topK <= 1` / `top_k <= 1` rejected in every sampling container.
        let bad_top_ks = [
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "top_k": 1}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "top_k": 0}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "top_k": -5}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "top_k": 1.5}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "top_k": "1"}),
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"topK": 1, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generation_config": {"top_k": 1, "thinking_config": {"thinking_level": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"topK": 0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generation_config": {"top_k": 1, "thinking_config": {"thinking_level": "HIGH"}}}}),
        ];
        for body in &bad_top_ks {
            let bytes = serde_json::to_vec(body).unwrap();
            let err = policy
                .validate_request(&bytes)
                .expect_err(&format!("A4-M3 must reject degenerate topK/top_k: {body}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        for ok_top_k in [
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"top_k":40}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"top_k":null}"#,
            br#"{"model":"gemini-4-neon","request":{"generationConfig":{"topK":64,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            br#"{"model":"gemini-4-neon","request":{"generationConfig":{"topK":2,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
        ] {
            assert!(
                policy.validate_request(ok_top_k).is_ok(),
                "valid topK/top_k > 1 or null must pass: {}",
                String::from_utf8_lossy(ok_top_k)
            );
        }

        // [A4-M4] OpenAI `truncation` other than `null` or `"disabled"` rejected in anti-forcing & PureInference.
        let bad_truncations = [
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": "auto", "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": "AUTO", "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": "", "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": true, "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "request": {"truncation": "auto"}, "input": "hi"}),
        ];
        for body in &bad_truncations {
            let bytes = serde_json::to_vec(body).unwrap();
            let err = policy
                .validate_request(&bytes)
                .expect_err(&format!("A4-M4 must reject truncation: {body}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            assert!(
                !request_is_pure_single_user_turn(body),
                "A4-M4 must disqualify truncation from pure single user turn: {body}"
            );
        }
        for ok_trunc in [
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": "disabled", "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": "DISABLED", "input": "hi"}),
            serde_json::json!({"model": "gpt-6.2-astra", "reasoning": {"effort": "high"}, "truncation": null, "input": "hi"}),
        ] {
            let bytes = serde_json::to_vec(&ok_trunc).unwrap();
            assert!(policy.validate_request(&bytes).is_ok());
            assert!(request_is_pure_single_user_turn(&ok_trunc));
        }
    }

    #[test]
    fn test_r5_h7_target_query_fields_mask_rejected() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let gemini_body = br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let gemini_val: Value = serde_json::from_slice(gemini_body).unwrap();

        let bad_targets = [
            "/v1beta/models/gemini-4-neon:generateContent?fields=candidates",
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse&fields=candidates/content",
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse&$fields=candidates",
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse;fields=candidates",
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse;%24fields=candidates",
            "/v1beta/models/gemini-4-neon:generateContent?%66%69%65%6c%64%73=candidates",
            "/v1beta/models/gemini-4-neon:generateContent?FIELDS=candidates",
            "/v1beta/models/gemini-4-neon:generateContent?%24FIELDS=candidates",
            "/v1beta/models/gemini-4-neon:generateContent?+fields=candidates",
            "/v1beta/models/gemini-4-neon:generateContent?fields",
            "/v1internal:streamGenerateContent?alt=sse&fields=response",
        ];

        for target in bad_targets {
            let err = policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some(target),
                    gemini_body,
                )
                .expect_err(&format!("A4-H7 must reject ?fields mask in {target:?}"));
            assert!(
                err.to_string()
                    .contains("POLICY_REJECTED: response field mask (?fields) not permitted"),
                "unexpected error for {target:?}: {err:#}"
            );

            let af_err = validate_request_anti_forcing(
                "generativelanguage.googleapis.com",
                target,
                &gemini_val,
                true,
                false,
            )
            .expect_err(&format!("anti-forcing must reject ?fields mask in {target:?}"));
            assert!(
                af_err
                    .to_string()
                    .contains("POLICY_REJECTED: response field mask (?fields) not permitted"),
                "unexpected anti-forcing error for {target:?}: {af_err:#}"
            );
        }

        // Non-field-mask query parameters (including `fields` as a parameter VALUE, not name) PASS!
        for ok_target in [
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse",
            "/v1beta/models/gemini-4-neon:generateContent?note=fields",
        ] {
            policy
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some(ok_target),
                    gemini_body,
                )
                .expect(&format!("benign query target {ok_target:?} must pass"));
        }
    }

    #[test]
    fn test_r5_h8_exact_openai_routes_utility_paths_and_generation_envelope() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let effort_only = ModelPolicy {
            allowed_models: Vec::new(),
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };

        // 1. Exact OpenAI route matching.
        for resp_path in ["/responses", "/v1/responses", "/backend-api/codex/responses"] {
            assert_eq!(
                openai_scope_for_normalized_path(Some(resp_path)),
                RequestProviderScope::OpenAiResponses
            );
        }
        for chat_path in ["/chat/completions", "/v1/chat/completions"] {
            assert_eq!(
                openai_scope_for_normalized_path(Some(chat_path)),
                RequestProviderScope::OpenAiChatCompletions
            );
        }
        for non_exact in [
            "/v1/responses/input_tokens",
            "/responses/input_tokens",
            "/backend-api/codex/responses/input_tokens",
            "/v1/responses/resp_123",
            "/v1/responses/resp_123/input_items",
            "/v1/chat/completions/extra",
            "/foo/responses",
            "/foo/chat/completions",
        ] {
            assert_eq!(
                openai_scope_for_normalized_path(Some(non_exact)),
                RequestProviderScope::OpenAiGeneric,
                "non-exact OpenAI path {non_exact:?} must NOT match OpenAiResponses/OpenAiChatCompletions"
            );
        }

        // 2. Active policies reject `/input_tokens`, `/count_tokens`, `:countTokens` endpoints.
        let openai_req = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#;
        let anth_req = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#;
        let google_req = br#"{"model":"gemini-4-neon","request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;

        for (host, target, body) in [
            (Some("api.openai.com"), Some("/v1/responses/input_tokens"), openai_req.as_slice()),
            (Some("api.openai.com"), Some("/responses/input_tokens"), openai_req.as_slice()),
            (Some("chatgpt.com"), Some("/backend-api/codex/responses/input_tokens"), openai_req.as_slice()),
            (Some("api.anthropic.com"), Some("/v1/messages/count_tokens"), anth_req.as_slice()),
            (Some("daily-cloudcode-pa.googleapis.com"), Some("/v1internal:countTokens"), google_req.as_slice()),
        ] {
            let err = policy
                .validate_request_for_endpoint(host, target, body)
                .expect_err(&format!("A4-H8 must reject utility path {target:?}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 3. Non-generation utility response envelopes rejected under active policies (even with hint!).
        let req_info = policy.validate_request(openai_req).unwrap();
        for utility_resp in [
            br#"{"input_tokens":42}"#.as_slice(),
            br#"{"object":"response.input_tokens","input_tokens":42}"#,
            br#"{"object":"response.input_tokens","model":"gpt-6.2-astra","input_tokens":42}"#,
            br#"{"totalTokens":42}"#,
            br#"{"status":"ok"}"#,
            br#"{}"#,
        ] {
            for active_pol in [&policy, &effort_only] {
                for hint in [None, Some("gpt-6.2-astra")] {
                    let err = active_pol
                        .validate_response_with_status(
                            &req_info,
                            Some("HTTP/1.1 200 OK"),
                            utility_resp,
                            hint,
                        )
                        .expect_err(&format!(
                            "A4-H8 must reject non-generation envelope {} (hint={hint:?})",
                            String::from_utf8_lossy(utility_resp)
                        ));
                    assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
                }
            }
        }
    }

    #[test]
    fn test_r5_h9_sse_terminal_completion_and_h10_anthropic_compaction_pause_turn() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let claude_req = policy
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();
        let codex_req = policy
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let gemini_req = policy
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();

        // 1. [A4-H9] Truncated SSE streams missing terminal completion events MUST fail closed!
        let truncated_streams: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            (
                "Anthropic SSE truncated after message_start (no message_stop)",
                &claude_req,
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
            ),
            (
                "Anthropic SSE truncated after content_block_delta with spoofed [DONE]",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "Anthropic SSE with message_delta missing stop_reason and missing message_stop",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":null}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Responses SSE truncated after response.created (no status, no response.completed)",
                &codex_req,
                concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.output_text.delta\n",
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Chat Completions SSE truncated after choices.delta (no [DONE], no finish_reason)",
                &codex_req,
                b"data: {\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n",
            ),
            (
                "Google CloudCode SSE truncated without finishReason=STOP",
                &gemini_req,
                b"data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"partial\"}]}}],\"modelVersion\":\"gemini-4-neon\"}}\n\n",
            ),
            (
                "Google Gemini SSE with only FINISH_REASON_UNSPECIFIED and spoofed [DONE]",
                &gemini_req,
                concat!(
                    "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"partial\"}]},\"finishReason\":\"FINISH_REASON_UNSPECIFIED\"}],\"modelVersion\":\"gemini-4-neon\"}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
        ];

        for (label, req_info, body) in truncated_streams {
            let info = extract_response_model_and_effort(body);
            assert!(
                info.has_error_or_incomplete
                    && info
                        .error_reason
                        .as_deref()
                        .is_some_and(|r| r.contains("truncated SSE stream missing terminal completion event")),
                "A4-H9 must flag truncated stream for {label}, got: {info:?}"
            );
            let err = policy
                .validate_response_with_status(req_info, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!("A4-H9 must reject truncated stream {label}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // Complete live-API-compatible SSE streams across ALL 4 formats MUST PASS!
        let complete_streams: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            (
                "Anthropic Claude Code message_delta(end_turn) + message_stop",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"done\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "Anthropic message_delta(tool_use) + message_stop",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Responses SSE with response.completed",
                &codex_req,
                concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.output_text.delta\n",
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"done\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"done\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Chat Completions SSE with [DONE]",
                &codex_req,
                concat!(
                    "data: {\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":null}]}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Chat Completions SSE with finish_reason=stop",
                &codex_req,
                b"data: {\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\n",
            ),
            (
                "Antigravity CloudCode Gemini SSE with finishReason=STOP",
                &gemini_req,
                concat!(
                    "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"part 1\"}]}}],\"modelVersion\":\"gemini-4-neon\"}}\n\n",
                    "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"part 2\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"gemini-4-neon\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "Antigravity CloudCode Claude SSE with finishReason=STOP",
                &claude_req,
                concat!(
                    "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"claude-opus-5-5\"}}\n\n"
                )
                .as_bytes(),
            ),
        ];

        for (label, req_info, body) in complete_streams {
            let info = extract_response_model_and_effort(body);
            assert!(
                !info.has_error_or_incomplete,
                "complete SSE stream {label} must not false-positive: {info:?}"
            );
            policy
                .validate_response_with_status(req_info, Some("HTTP/1.1 200 OK"), body, None)
                .expect(&format!("complete SSE stream {label} must pass"));
        }

        // 2. [A4-H10] Anthropic compaction requests disqualified from PureInference,
        //    and compaction is incomplete. A pause can be resumed by replaying the committed content.
        for compaction_req in [
            serde_json::json!({"model": "claude-opus-5-5", "context_management": {"edits": [{"type": "compact_20260112"}]}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"context_management": {"edits": []}}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "compaction": {"enabled": true}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"compaction": true}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "compact": true, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"compact": "auto"}, "messages": [{"role": "user", "content": "hi"}]}),
        ] {
            assert!(
                !request_is_pure_single_user_turn(&compaction_req),
                "A4-H10 must disqualify compaction request from PureInference: {compaction_req}"
            );
        }
        let non_compaction_req = serde_json::json!({
            "model": "claude-opus-5-5",
            "context_management": null,
            "compaction": {},
            "compact": false,
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(request_is_pure_single_user_turn(&non_compaction_req));

        for non_final_resp in [
            br#"{"model":"claude-opus-5-5","stop_reason":"compaction","content":[{"type":"text","text":"..."}]}"#.as_slice(),
            br#"{"model":"claude-opus-5-5","stop_reason":"pause_turn","content":[{"type":"text","text":"..."}]}"#,
            concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"compaction\"}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            )
            .as_bytes(),
            concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"pause_turn\"}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            )
            .as_bytes(),
        ] {
            let info = extract_response_model_and_effort(non_final_resp);
            if non_final_resp.windows(10).any(|w| w == b"pause_turn") {
                assert!(!info.has_error_or_incomplete, "{info:?}");
                continue;
            }
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "A4-H10 must mark compaction as incomplete: {info:?}"
            );
            assert!(
                policy
                    .validate_response_with_status(
                        &claude_req,
                        Some("HTTP/1.1 200 OK"),
                        non_final_resp,
                        None,
                    )
                    .is_err()
            );
        }
    }

    #[test]
    fn test_r5_m1_m2_m5_m6_l4_remaining_medium_and_low_fixes() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = policy
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = policy
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();

        // 1. [A4-M1] Native `generativelanguage.googleapis.com` rejects non-null `/request`
        //    envelope and only honors top-level `GOOGLE_NATIVE_THINKING_CONFIG_POINTERS`.
        let nested_req_on_native = br#"{"request":{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}"#;
        for (host, target) in [
            (
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
            ),
            (Some("generativelanguage.googleapis.com"), None),
        ] {
            let err = policy
                .validate_request_for_endpoint(host, target, nested_req_on_native)
                .expect_err("A4-M1 must reject /request envelope on native generativelanguage.googleapis.com");
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        let native_top_level_ok = br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        policy
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                native_top_level_ok,
            )
            .expect("native top-level generationConfig must still pass");

        // 2. [A4-M2] `request_has_tools` flags OpenAI search models and Anthropic `tool_addition` blocks.
        for tool_req in [
            serde_json::json!({"model": "gpt-4o-search-preview", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gpt-4o-mini-search-preview-20250311", "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "gpt-5-search-api", "input": "hi"}),
            serde_json::json!({"request": {"model": "gpt-6.2-astra-search-api"}, "input": "hi"}),
            serde_json::json!({"model": "claude-opus-5-5", "messages": [{"role": "user", "content": [{"type": "tool_addition", "tools": [{"name": "bash"}]}, {"type": "text", "text": "hi"}]}]}),
            serde_json::json!({"model": "claude-opus-5-5", "request": {"messages": [{"role": "user", "content": [{"type": "TOOL_ADDITION"}]}]}}),
        ] {
            assert!(
                request_has_tools(&tool_req),
                "A4-M2 request_has_tools must return true for: {tool_req}"
            );
            assert!(
                !request_is_pure_single_user_turn(&tool_req),
                "A4-M2 PureInference must reject: {tool_req}"
            );
        }

        // 3. [A4-M5] `from_parts` rejects empty & non-fixed-point entries; policy hash distinguishes
        //    empty (unrestricted) from non-empty deny-all!
        for bad_entry in [
            "models/",
            "publishers/google/models/",
            "models/models/gemini-4-neon",
            "gemini-4-neon-high-low",
        ] {
            assert!(
                ModelPolicy::from_parts(None, &[bad_entry.to_string()], None).is_err(),
                "A4-M5 from_parts must reject malformed/ambiguous allowlist entry {bad_entry:?}"
            );
        }
        let unrestricted_pol = ModelPolicy {
            allowed_models: Vec::new(),
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        let deny_all_pol = ModelPolicy {
            allowed_models: vec!["models/".to_string()],
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        assert!(unrestricted_pol.allows_canonical_model("gpt-6.2-astra"));
        assert!(!deny_all_pol.allows_canonical_model("gpt-6.2-astra"));
        assert_ne!(
            canonical_policy_hash_sha384_hex(Some(&unrestricted_pol), true),
            canonical_policy_hash_sha384_hex(Some(&deny_all_pol), true),
            "A4-M5 empty (unrestricted) policy hash MUST differ from non-empty deny-all policy hash"
        );

        // 4. [A4-M6] `extract_response_model_and_effort` flags `parsed_json_events == 0`,
        //    and NDJSON mode fails closed on malformed/non-object lines!
        for empty_or_bad in [
            b"".as_slice(),
            b"   \r\n ",
            b"OK",
            b"<html>200</html>",
            b"data: [DONE]\n\n",
            b": keep-alive\n\n",
            b"[]",
        ] {
            let info = extract_response_model_and_effort(empty_or_bad);
            assert!(
                info.has_error_or_incomplete
                    && info.error_reason.as_deref() == Some("empty or unparseable response body"),
                "A4-M6 extract_response_model_and_effort must fail closed on {:?}, got: {info:?}",
                String::from_utf8_lossy(empty_or_bad)
            );
        }

        let malformed_ndjson_cases: &[(&str, &[u8])] = &[
            (
                "garbage text between valid NDJSON records",
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "CORRUPTED LINE\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "scalar integer between valid NDJSON records",
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "123\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "JSON array between valid NDJSON records",
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "[1,2,3]\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "garbage line preceding valid NDJSON record",
                concat!(
                    "GARBAGE PREFIX\n",
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "trailing non-object string after valid NDJSON record",
                concat!(
                    "{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "\"trailing-error\"\n"
                )
                .as_bytes(),
            ),
        ];

        for (label, body) in malformed_ndjson_cases {
            let info = extract_response_model_and_effort(body);
            assert!(
                info.has_error_or_incomplete && info.error_reason.is_some(),
                "A4-M6 must fail closed on NDJSON case {label}, got: {info:?}"
            );
            assert!(
                policy
                    .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "A4-M6 validate_response must reject NDJSON case {label}"
            );
        }

        // 5. [A4-L4] WHATWG SSE line splitting on `\r\n`, `\n`, and lone `\r` + single UTF-8 BOM.
        assert_eq!(
            SseLines::new("a\r\nb\rc\nd\r\r\n").collect::<Vec<_>>(),
            vec!["a", "b", "c", "d", ""]
        );

        // Lone `\r`-delimited SSE error MUST be caught (would have been missed by `.lines()`!).
        let cr_error_sse = concat!(
            "event: message_start\r",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\r\r",
            "event: error\r",
            "data: {\"type\":\"error\",\"error\":{\"message\":\"overloaded\"}}\r\r"
        );
        let cr_err_info = extract_response_model_and_effort(cr_error_sse.as_bytes());
        assert!(
            cr_err_info.has_error_or_incomplete && cr_err_info.error_reason.is_some(),
            "A4-L4 must detect error across lone CR line endings: {cr_err_info:?}"
        );
        assert!(
            policy
                .validate_response_with_status(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    cr_error_sse.as_bytes(),
                    None,
                )
                .is_err()
        );

        // Valid lone `\r`-delimited SSE with single leading UTF-8 BOM passes cleanly!
        let cr_valid_with_single_bom = concat!(
            "\u{feff}event: message_start\r",
            "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\"}}\r\r",
            "event: message_delta\r",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\r\r",
            "event: message_stop\r",
            "data: {\"type\":\"message_stop\"}\r\r"
        );
        policy
            .validate_response_with_status(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                cr_valid_with_single_bom.as_bytes(),
                None,
            )
            .expect("A4-L4 valid lone-CR SSE with single leading BOM must pass");

        // Double leading UTF-8 BOM fails closed (only ONE optional leading BOM stripped).
        let double_bom_json = "\u{feff}\u{feff}{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}";
        assert!(
            extract_response_model_and_effort(double_bom_json.as_bytes()).has_error_or_incomplete,
            "A4-L4 double leading BOM must fail closed"
        );
    }

    #[test]
    fn test_r6_h1_h2_m12_anthropic_compat_and_native_thinking_rules() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();

        // [R6-P-H1] `reasoning_effort` MUST NOT serve as positive effort proof on Anthropic OpenAI-compat.
        let compat_re =
            br#"{"model":"claude-opus-5-5","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let info = extract_request_model_and_effort_for_endpoint(
            Some("api.anthropic.com"),
            Some("/v1/chat/completions"),
            compat_re,
        )
        .unwrap();
        assert_eq!(info.effective_effort, None);
        assert!(
            frontier
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/chat/completions"),
                    compat_re,
                )
                .is_err()
        );

        // [R6-P-H2 + R7-P-M7] Standalone `thinking.budget_tokens` credited ONLY for allowlisted
        // manual-budget Anthropic models on Anthropic OpenAI-compat (including Haiku 4.5 & Opus 4.6).
        for legacy_model in [
            "claude-3-7-sonnet",
            "claude-sonnet-4",
            "claude-opus-4",
            "claude-opus-4-1",
            "claude-sonnet-4-5",
            "claude-haiku-4-5",
            "claude-opus-4-5",
            "claude-sonnet-4-6",
            "claude-opus-4-6",
        ] {
            let req = format!(
                r#"{{"model":"{legacy_model}","thinking":{{"type":"enabled","budget_tokens":32000}}}}"#
            );
            let extracted = extract_request_model_and_effort_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                req.as_bytes(),
            )
            .unwrap();
            assert_eq!(
                extracted.effective_effort,
                Some(ReasoningEffort::Max),
                "allowlisted manual-budget model {legacy_model} should extract Max"
            );
        }
        for rejected_model in [
            "claude-opus-5-5",
            "claude-fable-5-2",
            "claude-haiku-5-5",
            "claude-new-unknown-6",
        ] {
            let req = format!(
                r#"{{"model":"{rejected_model}","thinking":{{"type":"enabled","budget_tokens":32000}}}}"#
            );
            let extracted = extract_request_model_and_effort_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                req.as_bytes(),
            )
            .unwrap();
            assert_eq!(
                extracted.effective_effort, None,
                "{rejected_model} must NOT credit standalone budget_tokens on compat endpoint"
            );
            // Disabled thinking still yields None downgrade signal.
            let disabled_req = format!(
                r#"{{"model":"{rejected_model}","thinking":{{"type":"disabled"}}}}"#
            );
            let disabled_info = extract_request_model_and_effort_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                disabled_req.as_bytes(),
            )
            .unwrap();
            assert_eq!(disabled_info.effective_effort, Some(ReasoningEffort::None));
        }

        // [R6-P-M12] Native Anthropic omitted `thinking` with explicit `output_config.effort`
        // allowed ONLY for adaptive-only models (`claude-opus-5-5`, `claude-fable-5-2`).
        for adaptive in ["claude-opus-5-5", "claude-fable-5-2"] {
            let req = format!(
                r#"{{"model":"{adaptive}","output_config":{{"effort":"high"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let ok = frontier
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    req.as_bytes(),
                )
                .unwrap();
            assert_eq!(ok.effective_effort, Some(ReasoningEffort::High));

            // Explicit `thinking: {"type":"disabled"}` / `null` / `false` still fails on adaptive-only models.
            for disabled in [
                r#"{"type":"disabled"}"#,
                "null",
                "false",
            ] {
                let bad = format!(
                    r#"{{"model":"{adaptive}","thinking":{disabled},"output_config":{{"effort":"high"}}}}"#
                );
                assert!(
                    frontier
                        .validate_request_for_endpoint(
                            Some("api.anthropic.com"),
                            Some("/v1/messages"),
                            bad.as_bytes(),
                        )
                        .is_err()
                );
            }
        }
        for non_adaptive in ["claude-sonnet-4-5", "claude-opus-4-6", "claude-custom-7"] {
            let pol = ModelPolicy {
                allowed_models: vec![non_adaptive.to_string()],
                min_reasoning_effort: Some(ReasoningEffort::High),
                allow_output_forcing: false,
            };
            let req = format!(
                r#"{{"model":"{non_adaptive}","output_config":{{"effort":"high"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let extracted = extract_request_model_and_effort_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                req.as_bytes(),
            )
            .unwrap();
            assert_eq!(extracted.effective_effort, Some(ReasoningEffort::None));
            assert!(
                pol.validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    req.as_bytes(),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn test_r6_h3_h5_generation_routes_envelopes_and_openai_compaction() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let embed_model_only = ModelPolicy {
            allowed_models: vec!["text-embedding-3-large".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };

        // [R6-P-H3] Non-generation endpoints MUST be rejected under active policies even when the
        // model is allowlisted and no effort floor is set!
        let embed_req = br#"{"model":"text-embedding-3-large","input":"hello"}"#;
        let err = embed_model_only
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/embeddings"),
                embed_req,
            )
            .expect_err("R6-P-H3 must reject /v1/embeddings under model-only policy");
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

        // Endpoint-free (`None, None`) extraction still works for callers without target paths.
        assert!(embed_model_only.validate_request(embed_req).is_ok());

        let openai_high =
            br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hello"}"#;
        for bad_openai_target in [
            "/v1/embeddings",
            "/v1/responses/compact",
            "/v1/moderations",
            "/v1/audio/transcriptions",
            "/v1/audio/speech",
            "/v1/images/generations",
            "/v1/files",
            "/v1/batches",
            "/v1/vector_stores",
        ] {
            let e = frontier
                .validate_request_for_endpoint(
                    Some("api.openai.com"),
                    Some(bad_openai_target),
                    openai_high,
                )
                .expect_err(&format!("R6-P-H3 must reject OpenAI route {bad_openai_target}"));
            assert!(e.to_string().contains("POLICY_REJECTED"), "got: {e:#}");
        }

        let anth_high = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#;
        for bad_anth_target in ["/v1/messages/batches", "/v1/files", "/v1/models"] {
            let e = frontier
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some(bad_anth_target),
                    anth_high,
                )
                .expect_err(&format!("R6-P-H3 must reject Anthropic route {bad_anth_target}"));
            assert!(e.to_string().contains("POLICY_REJECTED"), "got: {e:#}");
        }

        let cc_high = br#"{"model":"gemini-4-neon","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        for bad_cc_target in [
            "/v1internal:loadCodeAssist",
            "/v1internal:fetchAvailableModels",
            "/v1internal:fetchUserInfo",
            "/v1/embeddings",
        ] {
            let e = frontier
                .validate_request_for_endpoint(
                    Some("daily-cloudcode-pa.googleapis.com"),
                    Some(bad_cc_target),
                    cc_high,
                )
                .expect_err(&format!("R6-P-H3 must reject CloudCode route {bad_cc_target}"));
            assert!(e.to_string().contains("POLICY_REJECTED"), "got: {e:#}");
        }

        // [R6-P-H3] Non-generation response envelopes MUST be rejected (embeddings, compaction,
        // token counts, moderations, bare model-only JSON).
        let embed_req_info = embed_model_only.validate_request(embed_req).unwrap();
        let codex_req_info = frontier.validate_request(openai_high).unwrap();
        for (pol, rinfo, resp_body) in [
            (
                &embed_model_only,
                &embed_req_info,
                br#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":"text-embedding-3-large"}"#.as_slice(),
            ),
            (
                &embed_model_only,
                &embed_req_info,
                br#"{"object":"embedding","index":0,"embedding":[0.1],"model":"text-embedding-3-large"}"#,
            ),
            (
                &frontier,
                &codex_req_info,
                br#"{"id":"cmp_1","object":"response.compaction","model":"gpt-6.2-astra","output":[{"type":"compaction","encrypted_content":"gAAA"}]}"#,
            ),
            (
                &frontier,
                &codex_req_info,
                br#"{"object":"response.input_tokens","model":"gpt-6.2-astra","input_tokens":12}"#,
            ),
            (
                &frontier,
                &codex_req_info,
                br#"{"id":"modr-1","model":"gpt-6.2-astra","results":[{"flagged":false}]}"#,
            ),
            (
                &frontier,
                &codex_req_info,
                br#"{"model":"gpt-6.2-astra"}"#,
            ),
        ] {
            let e = pol
                .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), resp_body, None)
                .expect_err(&format!(
                    "R6-P-H3 must reject non-generation response envelope: {}",
                    String::from_utf8_lossy(resp_body)
                ));
            assert!(e.to_string().contains("POLICY_REJECTED"), "got: {e:#}");
        }

        // [R6-P-H5] Explicit OpenAI `compaction_trigger` input item rejected on ALL turns (even
        // with `allow_output_forcing: true`) and compaction-only `/output` responses rejected!
        assert!(is_disallowed_trailing_input_type("compaction_trigger"));
        let relaxed = frontier.clone().with_allow_output_forcing(true);
        let compaction_trigger_req = serde_json::json!({
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "compaction_trigger"}
            ]
        });
        let compaction_trigger_bytes = serde_json::to_vec(&compaction_trigger_req).unwrap();
        for is_first_turn in [true, false] {
            assert!(
                frontier
                    .validate_request_for_endpoint_with_turn(
                        Some("api.openai.com"),
                        Some("/v1/responses"),
                        &compaction_trigger_bytes,
                        is_first_turn,
                    )
                    .is_err()
            );
            assert!(
                relaxed
                    .validate_request_for_endpoint_with_turn(
                        Some("api.openai.com"),
                        Some("/v1/responses"),
                        &compaction_trigger_bytes,
                        is_first_turn,
                    )
                    .is_err()
            );
            assert!(
                validate_request_anti_forcing(
                    "api.openai.com",
                    "/v1/responses",
                    &compaction_trigger_req,
                    is_first_turn,
                    false,
                )
                .is_err()
            );
        }

        for compaction_only_resp in [
            br#"{"id":"resp_c1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"compaction","encrypted_content":"gAAA"}]}"#.as_slice(),
            br#"{"type":"response.completed","response":{"id":"resp_c2","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"reasoning","summary":[]},{"type":"compaction","encrypted_content":"gAAA"}]}}"#,
        ] {
            let info = extract_response_model_and_effort(compaction_only_resp);
            assert!(
                info.has_error_or_incomplete,
                "R6-P-H5 must flag compaction-only output: {info:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status(
                        &codex_req_info,
                        Some("HTTP/1.1 200 OK"),
                        compaction_only_resp,
                        None,
                    )
                    .is_err()
            );
        }

        // Ordinary response containing a compaction item PLUS an actual assistant message PASSES!
        let compaction_plus_answer = br#"{"id":"resp_ok","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"compaction","encrypted_content":"gAAA"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Final answer"}]}]}"#;
        assert!(!extract_response_model_and_effort(compaction_plus_answer).has_error_or_incomplete);
        frontier
            .validate_response_with_status(
                &codex_req_info,
                Some("HTTP/1.1 200 OK"),
                compaction_plus_answer,
                None,
            )
            .expect("response with compaction + assistant message must pass");
    }

    #[test]
    fn test_r6_h4_m11_m13_turn1_continuation_container_reuse_and_gemini_temperature() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = frontier.clone().with_allow_output_forcing(true);

        // [R6-P-H4 + R6-P-M11] Turn-1 server continuations & Anthropic `container` ID reuse
        // rejected EVEN WHEN `allow_output_forcing == true`!
        let turn1_continuations: &[(&str, Option<&str>, Option<&str>, Value)] = &[
            (
                "Anthropic thread_id",
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                serde_json::json!({
                    "model": "claude-opus-5-5",
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                    "thread_id": "thr_prev",
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Anthropic container string ID reuse",
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                serde_json::json!({
                    "model": "claude-opus-5-5",
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                    "container": "cntr_011CPexisting",
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Anthropic container object with id reuse",
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                serde_json::json!({
                    "model": "claude-opus-5-5",
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                    "container": {"id": "cntr_011CPexisting", "skills": []},
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Nested /request/container object with id",
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                serde_json::json!({
                    "model": "claude-opus-5-5",
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                    "request": {"container": {"id": "cntr_nested"}},
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "OpenAI Turn-1 previous_response_id without warmup exception",
                Some("api.openai.com"),
                Some("/v1/responses"),
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "previous_response_id": "resp_hidden",
                    "input": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Nested /request/previous_response_id",
                Some("api.openai.com"),
                Some("/v1/responses"),
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "request": {"previous_response_id": "resp_hidden"},
                    "input": [{"role": "user", "content": "hi"}]
                }),
            ),
        ];

        for (label, host, target, val) in turn1_continuations {
            assert!(
                find_first_turn_server_continuation(val, false).is_some(),
                "find_first_turn_server_continuation must catch {label}"
            );
            assert!(!request_is_pure_single_user_turn(val));
            let bytes = serde_json::to_vec(val).unwrap();
            let err_strict = frontier
                .validate_request_for_endpoint_with_turn(*host, *target, &bytes, true)
                .expect_err(&format!("strict policy must reject Turn-1 {label}"));
            assert!(err_strict.to_string().contains("POLICY_REJECTED"));
            let err_relaxed = relaxed
                .validate_request_for_endpoint_with_turn(*host, *target, &bytes, true)
                .expect_err(&format!(
                    "R6-P-H4: allow_output_forcing=true MUST still reject Turn-1 {label}"
                ));
            assert!(err_relaxed.to_string().contains("POLICY_REJECTED"));
        }

        // Attested warmup exception applies ONLY to top-level `/previous_response_id`, NEVER to
        // `thread_id`, `container`, or `/request/previous_response_id`!
        let warmup_prev = serde_json::json!({
            "type": "response.create",
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "previous_response_id": "resp_warmup_1",
            "input": [{"role": "user", "content": "hi"}]
        });
        assert_eq!(find_first_turn_server_continuation(&warmup_prev, false), Some("/previous_response_id"));
        assert_eq!(find_first_turn_server_continuation(&warmup_prev, true), None);
        assert!(
            relaxed
                .validate_request_json_with_options(
                    Some("chatgpt.com"),
                    Some("/backend-api/codex/responses"),
                    &warmup_prev,
                    true,
                    false,
                    true,
                )
                .is_ok()
        );
        let container_with_warmup_flag = serde_json::json!({
            "model": "claude-opus-5-5",
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "container": "cntr_existing",
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert_eq!(
            find_first_turn_server_continuation(&container_with_warmup_flag, true),
            Some("/container")
        );

        // Fresh container objects without `"id"` (or `null` / empty string) are permitted on Turn 1,
        // and container ID reuse remains allowed on Turn 2+!
        for fresh_container in [
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "container": {"skills": [{"type": "anthropic", "skill_id": "xlsx"}]}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "container": {"id": null}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "container": {}, "messages": [{"role": "user", "content": "hi"}]}),
            serde_json::json!({"model": "claude-opus-5-5", "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}, "container": null, "messages": [{"role": "user", "content": "hi"}]}),
        ] {
            assert_eq!(find_first_turn_server_continuation(&fresh_container, false), None);
            assert!(
                frontier
                    .validate_request_json_with_options(
                        Some("api.anthropic.com"),
                        Some("/v1/messages"),
                        &fresh_container,
                        true,
                        false,
                        false,
                    )
                    .is_ok()
            );
        }
        assert!(
            frontier
                .validate_request_json_with_options(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    &container_with_warmup_flag,
                    false,
                    false,
                    false,
                )
                .is_ok(),
            "Turn-2+ container reuse must remain allowed"
        );

        // [R6-P-M13] Greedy `temperature <= 0.0` rejected on Google/Gemini generation configs
        // when `!allow_output_forcing`, permitted when positive / null / `allow_output_forcing`.
        let bad_temps = [
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"temperature": 0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"temperature": 0.0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generation_config": {"temperature": -0.5, "thinking_config": {"thinking_level": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"temperature": 0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generation_config": {"temperature": 0.0, "thinking_config": {"thinking_level": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"temperature": "0", "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
        ];
        for body in &bad_temps {
            let bytes = serde_json::to_vec(body).unwrap();
            let err = frontier
                .validate_request(&bytes)
                .expect_err(&format!("R6-P-M13 must reject greedy temperature: {body}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            assert!(
                relaxed.validate_request(&bytes).is_ok(),
                "allow_output_forcing=true should allow greedy temperature"
            );
        }
        // Gemini OpenAI-compat top-level `temperature: 0` also rejected under strict anti-forcing.
        let gemini_compat_temp0 = br#"{"model":"gemini-4-neon","temperature":0,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        let err_compat = frontier
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                gemini_compat_temp0,
            )
            .expect_err("R6-P-M13 must reject greedy temperature=0 on Gemini OpenAI-compat");
        assert!(err_compat.to_string().contains("POLICY_REJECTED"));
        assert!(
            relaxed
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    gemini_compat_temp0,
                )
                .is_ok()
        );
        for ok_temp in [
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"temperature": 1.0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"temperature": 0.7, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"temperature": null, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
        ] {
            let bytes = serde_json::to_vec(&ok_temp).unwrap();
            frontier
                .validate_request(&bytes)
                .expect(&format!("positive/null Gemini temperature must pass: {ok_temp}"));
        }
    }

    #[test]
    fn test_r6_h6_m7_m8_m9_m10_m14_m15_m16_response_scanner_hardening() {
        let policy = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = policy
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = policy
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();
        let gemini_req = policy
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();

        // 1. [R6-P-H6] Unfinished streaming lifecycles rejected across ALL encodings
        //    (whole-doc JSON, JSON array, NDJSON, SSE).
        let truncated_non_sse: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            (
                "whole-doc JSON lone Anthropic message_start",
                &claude_req,
                br#"{"type":"message_start","message":{"id":"msg_1","model":"claude-opus-5-5"}}"#,
            ),
            (
                "NDJSON unfinished Anthropic stream",
                &claude_req,
                concat!(
                    "{\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n",
                    "{\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"half\"}}\n"
                )
                .as_bytes(),
            ),
            (
                "whole-doc JSON lone OpenAI response.created (no status)",
                &codex_req,
                br#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-6.2-astra","reasoning":{"effort":"high"}}}"#,
            ),
            (
                "NDJSON unfinished OpenAI Responses stream",
                &codex_req,
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.output_text.delta\",\"delta\":\"half\"}\n"
                )
                .as_bytes(),
            ),
            (
                "whole-doc JSON lone chat.completion.chunk without finish_reason",
                &codex_req,
                br#"{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"gpt-6.2-astra","choices":[{"delta":{"content":"half"},"finish_reason":null}]}"#,
            ),
            (
                "NDJSON unfinished chat.completion.chunk stream",
                &codex_req,
                concat!(
                    "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n",
                    "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"half\"},\"finish_reason\":null}]}\n"
                )
                .as_bytes(),
            ),
            (
                "JSON array Gemini stream without finishReason=STOP",
                &gemini_req,
                br#"[{"candidates":[{"content":{"parts":[{"text":"part 1"}]}}],"modelVersion":"gemini-4-neon"}]"#,
            ),
            (
                "whole-doc JSON Gemini chunk without finishReason=STOP",
                &gemini_req,
                br#"{"response":{"candidates":[{"content":{"parts":[{"text":"partial"}]}}],"modelVersion":"gemini-4-neon"}}"#,
            ),
        ];
        for (label, rinfo, body) in truncated_non_sse {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R6-P-H6 must flag truncated non-SSE stream: {label}"
            );
            assert!(
                policy
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R6-P-H6 must reject truncated non-SSE stream: {label}"
            );
        }

        // Ordinary non-streaming responses across all providers MUST still pass!
        for (label, rinfo, body) in [
            (
                "Anthropic non-streaming message",
                &claude_req,
                br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}"#.as_slice(),
            ),
            (
                "OpenAI Chat non-streaming chat.completion",
                &codex_req,
                br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
            ),
            (
                "OpenAI Responses non-streaming response",
                &codex_req,
                br#"{"id":"resp_1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}"#,
            ),
            (
                "Gemini non-streaming with STOP",
                &gemini_req,
                br#"{"modelVersion":"gemini-4-neon","candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#,
            ),
            (
                "Gemini JSON array stream ending with STOP",
                &gemini_req,
                br#"[{"modelVersion":"gemini-4-neon","candidates":[{"content":{"parts":[{"text":"p1"}]}}]},{"modelVersion":"gemini-4-neon","candidates":[{"content":{"parts":[{"text":"p2"}]},"finishReason":"STOP"}]}]"#,
            ),
        ] {
            assert!(
                !extract_response_model_and_effort(body).has_error_or_incomplete,
                "ordinary response {label} must not false-positive"
            );
            policy
                .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                .expect(&format!("ordinary response {label} must pass"));
        }

        // 2. [R6-P-M7] Anthropic fallback block `/from/model` and `/to/model` swap detection.
        for fallback_swap in [
            br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"fallback","from":{"model":"claude-opus-5-5"},"to":{"model":"claude-haiku-5-5"}}],"stop_reason":"end_turn"}"#.as_slice(),
            br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"fallback","from":{"model":"claude-fable-5-2"},"to":{"model":"claude-opus-5-5"}}],"stop_reason":"end_turn"}"#,
            concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                "event: content_block_start\n",
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"fallback\",\"from\":{\"model\":\"claude-opus-5-5\"},\"to\":{\"model\":\"claude-fable-5-2\"}}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            )
            .as_bytes(),
        ] {
            let err = policy
                .validate_response_with_status(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    fallback_swap,
                    None,
                )
                .expect_err("R6-P-M7 must catch from.model / to.model swap");
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 3. [R6-P-M8] Per-response lifecycle reset & ID tracking + post-terminal Chat usage chunk.
        let m8_rejected: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            (
                "Anthropic second message_start after message_stop without second message_stop",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n",
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"model\":\"claude-opus-5-5\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI second response.created after response.completed without second completed",
                &codex_req,
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI completion for resp_B cannot clear pending in_progress for resp_A",
                &codex_req,
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_A\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_B\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Chat second chatcmpl-2 after chatcmpl-1 stop without completion",
                &codex_req,
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"id\":\"chatcmpl-2\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n"
                )
                .as_bytes(),
            ),
        ];
        for (label, rinfo, body) in m8_rejected {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R6-P-M8 must reject {label}"
            );
            assert!(
                policy
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R6-P-M8 validate_response must reject {label}"
            );
        }

        // Documented OpenAI Chat post-terminal usage chunk (`choices: []`, same id) MUST PASS!
        let chat_post_terminal_usage = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(!extract_response_model_and_effort(chat_post_terminal_usage.as_bytes()).has_error_or_incomplete);
        policy
            .validate_response_with_status(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                chat_post_terminal_usage.as_bytes(),
                None,
            )
            .expect("OpenAI Chat post-terminal usage chunk with empty choices must pass");

        // 4. [R6-P-M9] Sticky SSE framing: bare JSON inside an SSE stream MUST NOT switch to NDJSON
        //    or supply model/status/completion evidence!
        let sse_with_bare_json_stop = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "{\"type\":\"message_stop\"}\n"
        );
        assert!(
            extract_response_model_and_effort(sse_with_bare_json_stop.as_bytes())
                .has_error_or_incomplete,
            "R6-P-M9: bare JSON line inside SSE stream must not supply message_stop"
        );
        assert!(
            policy
                .validate_response_with_status(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    sse_with_bare_json_stop.as_bytes(),
                    None,
                )
                .is_err()
        );

        // 5. [R6-P-M10] Primary serving-model pointers reject non-string values and record blank
        //    values in `malformed_raw_model`, propagated to `extract_response_model_and_effort`.
        let bad_model_cases: &[(&ExtractedRequestPolicyInfo, Option<&str>, &[u8])] = &[
            (&codex_req, Some("gpt-6.2-astra"), br#"{"model":123,"output_text":"hi"}"#),
            (&codex_req, Some("gpt-6.2-astra"), br#"{"model":"","output_text":"hi"}"#),
            (&codex_req, Some("gpt-6.2-astra"), br#"{"model":"   ","output_text":"hi"}"#),
            (&codex_req, Some("gpt-6.2-astra"), br#"{"model":"models/","output_text":"hi"}"#),
            (
                &claude_req,
                Some("claude-opus-5-5"),
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"model\":\"\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"message\":{\"model\":\"claude-opus-5-5\"},\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
        ];
        for (rinfo, hint, bad_model_body) in bad_model_cases {
            let extracted = extract_response_model_and_effort(bad_model_body);
            assert!(
                extracted.has_error_or_incomplete && extracted.error_reason.is_some(),
                "R6-P-M10: extract_response_model_and_effort must fail closed on malformed primary model: {}",
                String::from_utf8_lossy(bad_model_body)
            );
            assert!(
                policy
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), bad_model_body, *hint)
                    .is_err()
            );
        }

        // 6. [R6-P-M14] Enumerated successful finish/stop reasons: unknown reasons stay indeterminate!
        let unknown_anth_stop = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"mystery_reason\"}}\n\n"
        );
        assert!(extract_response_model_and_effort(unknown_anth_stop.as_bytes()).has_error_or_incomplete);
        let unknown_anth_with_stop = format!("{unknown_anth_stop}event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n");
        assert!(extract_response_model_and_effort(unknown_anth_with_stop.as_bytes()).has_error_or_incomplete);

        let unknown_chat_finish = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"unknown_halt\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(extract_response_model_and_effort(unknown_chat_finish.as_bytes()).has_error_or_incomplete);

        for clean_chat_finish in ["stop", "tool_calls", "function_call"] {
            let body = format!(
                "data: {{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{clean_chat_finish}\"}}]}}\n\n"
            );
            assert!(
                !extract_response_model_and_effort(body.as_bytes()).has_error_or_incomplete,
                "clean Chat finish_reason {clean_chat_finish:?} must succeed"
            );
        }

        // 7. [R6-P-M15] Strict UTF-8 & RFC 8259 ASCII whitespace for JSON/NDJSON; EventSource lossy
        //    UTF-8 reserved strictly for SSE!
        let invalid_utf8_json = b"{\"model\":\"gpt-6.2-astra\",\"output_text\":\"hi\xff\"}";
        assert!(extract_response_model_and_effort(invalid_utf8_json).has_error_or_incomplete);
        assert!(
            policy
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), invalid_utf8_json, None)
                .is_err()
        );

        let invalid_utf8_ndjson = b"{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"output_text\":\"bad\xff\",\"reasoning\":{\"effort\":\"high\"}}}\n";
        assert!(extract_response_model_and_effort(invalid_utf8_ndjson).has_error_or_incomplete);

        let unicode_ws_json = "\u{00a0}{\"model\":\"gpt-6.2-astra\",\"output_text\":\"hi\"}\u{00a0}";
        assert!(extract_response_model_and_effort(unicode_ws_json.as_bytes()).has_error_or_incomplete);

        let unicode_ws_ndjson = "{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n\u{2003}{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n";
        assert!(extract_response_model_and_effort(unicode_ws_ndjson.as_bytes()).has_error_or_incomplete);

        // Lossy UTF-8 inside an EventSource SSE comment still parses cleanly.
        let sse_lossy_comment = b": keepalive \xff\nevent: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        policy
            .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), sse_lossy_comment, None)
            .expect("EventSource SSE path should permit lossy UTF-8 comment");

        // 8. [R6-P-M16 / R8-Pol-H2] Single-parse SSE dispatch rejects unseparated multi-JSON `data:`
        //    blocks cleanly AND still enforces `MAX_JSON_NODES` on a single dispatched SSE payload!
        let compact_malformed_second = concat!(
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n",
            "data: {\"corrupt\":\n\n"
        );
        assert!(extract_response_model_and_effort(compact_malformed_second.as_bytes()).has_error_or_incomplete);

        // Two concatenated `data: [...]` lines without a blank line are rejected on single parse,
        // and a single SSE JSON payload exceeding `MAX_JSON_NODES` fails with the node-limit error.
        let over_limit = MAX_JSON_NODES + 10;
        let mut over_budget_sse = String::with_capacity(over_limit * 2 + 16);
        over_budget_sse.push_str("data: [");
        for i in 0..over_limit {
            if i > 0 {
                over_budget_sse.push(',');
            }
            over_budget_sse.push('0');
        }
        over_budget_sse.push_str("]\n\n");
        let err = inspect_response_body(over_budget_sse.as_bytes())
            .err()
            .expect("must reject single SSE event exceeding MAX_JSON_NODES");
        assert!(
            err.to_string().contains("maximum node limit"),
            "unexpected node budget error: {err:#}"
        );
    }

    #[test]
    fn test_r6_l17_l18_l19_openai_snapshots_calendar_dates_and_ws_101_status() {
        // 1. [R6-P-L17] Allowlisted OpenAI alias `gpt-4.1` agrees with its documented
        //    `gpt-4.1-2025-04-14` snapshot while preserving exact snapshot pins!
        let alias_pol = ModelPolicy {
            allowed_models: vec!["gpt-4.1".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };
        let alias_req = br#"{"model":"gpt-4.1","messages":[{"role":"user","content":"hi"}]}"#;
        let alias_req_info = alias_pol
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                alias_req,
            )
            .unwrap();
        let snap_resp = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-4.1-2025-04-14","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        alias_pol
            .validate_response_with_status(&alias_req_info, Some("HTTP/1.1 200 OK"), snap_resp, None)
            .expect("gpt-4.1 alias request must accept gpt-4.1-2025-04-14 snapshot response");

        // Sub-variant snapshot (`gpt-4.1-mini-2025-04-14`) or invalid calendar date (`2025-02-31`) MUST FAIL!
        for bad_snap_resp in [
            br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-4.1-mini-2025-04-14","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#.as_slice(),
            br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-4.1-2025-02-31","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
        ] {
            assert!(
                alias_pol
                    .validate_response_with_status(
                        &alias_req_info,
                        Some("HTTP/1.1 200 OK"),
                        bad_snap_resp,
                        None,
                    )
                    .is_err()
            );
        }

        // Exact snapshot pin (`gpt-4.1-2025-04-14`) rejects unpinned alias AND different snapshot!
        let pinned_pol = ModelPolicy::from_parts(None, &["gpt-4.1-2025-04-14".to_string()], None)
            .unwrap()
            .unwrap();
        assert!(pinned_pol.allows_canonical_model("gpt-4.1-2025-04-14"));
        assert!(!pinned_pol.allows_canonical_model("gpt-4.1"));
        assert!(!pinned_pol.allows_canonical_model("gpt-4.1-2025-08-01"));
        assert_ne!(
            canonical_policy_hash_sha384_hex(Some(&alias_pol), true),
            canonical_policy_hash_sha384_hex(Some(&pinned_pol), true),
            "exact snapshot pin policy hash must differ from alias policy hash"
        );
        let pinned_req =
            br#"{"model":"gpt-4.1-2025-04-14","messages":[{"role":"user","content":"hi"}]}"#;
        let pinned_req_info = pinned_pol
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                pinned_req,
            )
            .unwrap();
        pinned_pol
            .validate_response_with_status(&pinned_req_info, Some("HTTP/1.1 200 OK"), snap_resp, None)
            .expect("exact pinned snapshot response must match pinned request");
        let other_snap_resp = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-4.1-2025-08-01","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        assert!(
            pinned_pol
                .validate_response_with_status(
                    &pinned_req_info,
                    Some("HTTP/1.1 200 OK"),
                    other_snap_resp,
                    None,
                )
                .is_err()
        );

        // 2. [R6-P-L18] Full calendar date validation rejects impossible dates (Feb 31, Apr 31, non-leap Feb 29).
        for bad_date in [
            "20260229",
            "20260230",
            "20260231",
            "20250229",
            "20260431",
            "20260631",
            "20260931",
            "20261131",
            "20260010",
            "20261301",
            "20260100",
        ] {
            assert!(
                !is_valid_snapshot_date(bad_date),
                "R6-P-L18: impossible calendar date {bad_date:?} must be rejected"
            );
            let raw = format!("claude-opus-5-5-{bad_date}");
            assert_eq!(
                canonicalize_model_id(&raw).0,
                raw,
                "impossible snapshot date {bad_date:?} must NOT be stripped"
            );
        }
        for good_date in ["20240229", "20000229", "20260228", "20260430", "20261101"] {
            assert!(
                is_valid_snapshot_date(good_date),
                "valid calendar date {good_date:?} must be accepted"
            );
            let raw = format!("claude-opus-5-5-{good_date}");
            assert_eq!(canonicalize_model_id(&raw).0, "claude-opus-5-5");
        }

        // 3. [R6-P-L19] WebSocket status validation explicitly requires `WS 101 Switching Protocols (<terminal>)`.
        for ok_ws in [
            "WS 101 Switching Protocols (response.completed)",
            "WS 101 Switching Protocols (response.done)",
        ] {
            assert!(
                validate_response_status(ok_ws).is_ok(),
                "expected valid WS 101 status {ok_ws:?} to pass"
            );
        }
        for bad_ws in [
            "WS (response.completed)",
            "WS 200 OK (response.completed)",
            "WS 403 Forbidden (response.completed)",
            "WS 500 Internal Server Error (response.done)",
            "WS 101 (response.completed)",
            "WS 101 OK (response.completed)",
            "WS 101 Switching Protocols (response.completed) trailing",
            "WS 101 Switching Protocols (error) (response.completed)",
            "WS 101 Switching Protocols",
            "WS 101 Switching Protocols (response.failed)",
        ] {
            let err = validate_response_status(bad_ws)
                .expect_err(&format!("R6-P-L19 must reject WS status {bad_ws:?}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
    }

    #[test]
    fn test_r7_h1_openai_code_interpreter_tool_container_reuse() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = frontier.clone().with_allow_output_forcing(true);

        let reused_tool_containers = [
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": "cntr_existing_1"}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": {"id": "cntr_existing_2"}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "container_id": "cntr_existing_3"}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": {"containerId": "cntr_existing_4"}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container_id": "cntr_direct_5"}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": 42}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "shell", "environment": {"type": "container_reference", "container_id": "cntr_shell_6"}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "request": {"tools": [{"type": "code_interpreter", "container": "cntr_nested_7"}]},
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "input": [
                    {"type": "additional_tools", "role": "developer", "tools": [{"type": "code_interpreter", "container": "cntr_inline_8"}]},
                    {"role": "user", "content": "hi"}
                ]
            }),
        ];

        for body in &reused_tool_containers {
            for allow_warmup_prev in [false, true] {
                assert!(
                    find_first_turn_server_continuation(body, allow_warmup_prev).is_some(),
                    "R7-P-H1 must detect Turn-1 tool container reuse: {body}"
                );
                assert!(
                    frontier
                        .validate_request_json_with_options(
                            Some("api.openai.com"),
                            Some("/v1/responses"),
                            body,
                            true,
                            false,
                            allow_warmup_prev,
                        )
                        .is_err(),
                    "R7-P-H1 strict policy must reject Turn-1 tool container reuse: {body}"
                );
                assert!(
                    relaxed
                        .validate_request_json_with_options(
                            Some("api.openai.com"),
                            Some("/v1/responses"),
                            body,
                            true,
                            false,
                            allow_warmup_prev,
                        )
                        .is_err(),
                    "R7-P-H1 relaxed policy must STILL reject Turn-1 tool container reuse: {body}"
                );
            }
            // Turn 2+ remains permitted.
            assert!(
                frontier
                    .validate_request_json_with_options(
                        Some("api.openai.com"),
                        Some("/v1/responses"),
                        body,
                        false,
                        false,
                        false,
                    )
                    .is_ok(),
                "Turn-2+ tool container reuse must remain permitted: {body}"
            );
        }

        // Fresh auto container creation without existing ID is permitted on Turn 1.
        for fresh_tool in [
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "memory_limit": "4g"}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "id": null}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
            serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "tools": [{"type": "shell", "environment": {"type": "container_auto"}}],
                "input": [{"role": "user", "content": "hi"}]
            }),
        ] {
            assert_eq!(find_first_turn_server_continuation(&fresh_tool, false), None);
            frontier
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/responses"),
                    &fresh_tool,
                    true,
                    false,
                    false,
                )
                .expect("fresh Turn-1 auto container must pass");
        }
    }

    #[test]
    fn test_r7_h2_h3_h4_m1_strict_envelopes_unified_events_and_single_response() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let effort_only = ModelPolicy {
            allowed_models: Vec::new(),
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        let codex_req = frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = frontier
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();
        let gemini_req = frontier
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();

        // 1. [R7-P-H2 + R7-P-M1] Empty `candidates: []`, `delta: {}`, `choices: []`, `output: []`,
        //    `message: {}`, and metadata-only JSON objects fail BOTH active validation AND
        //    `extract_response_model_and_effort`.
        let non_envelopes: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            ("empty Gemini candidates array", &gemini_req, br#"{"modelVersion":"gemini-4-neon","candidates":[]}"#),
            ("nested empty Gemini candidates", &gemini_req, br#"{"response":{"modelVersion":"gemini-4-neon","candidates":[]}}"#),
            ("empty delta object", &claude_req, br#"{"model":"claude-opus-5-5","delta":{}}"#),
            ("empty message object", &claude_req, br#"{"model":"claude-opus-5-5","message":{}}"#),
            ("empty choices array", &codex_req, br#"{"model":"gpt-6.2-astra","choices":[]}"#),
            ("empty output array without response.completed", &codex_req, br#"{"model":"gpt-6.2-astra","output":[]}"#),
            ("response.completed with empty response object", &codex_req, br#"{"type":"response.completed","response":{}}"#),
            ("metadata-only JSON object", &codex_req, br#"{"model":"gpt-6.2-astra","status":"ok"}"#),
            ("empty JSON object", &codex_req, br#"{}"#),
        ];
        for (label, rinfo, body) in non_envelopes {
            let ext = extract_response_model_and_effort(body);
            assert!(
                ext.has_error_or_incomplete
                    && ext.error_reason.as_deref().is_some_and(|r| {
                        r.contains("valid generation response envelope")
                            || r.contains("missing terminal completion")
                            || r.contains("missing valid generation response object")
                    }),
                "R7-P-H2/M1 extract_response_model_and_effort must reject {label}, got: {ext:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R7-P-H2 frontier must reject {label}"
            );
            assert!(
                effort_only
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R7-P-H2 effort-only must reject {label}"
            );
        }

        // [R8-Pol-H3] Codex WS Turn-1 warmup `response.completed` with empty `output: []` is
        // REJECTED on normal turns (`allow_empty_warmup_output == false`) and PASSES ONLY when
        // `allow_empty_warmup_output == true`!
        let codex_ws_warmup_resp = br#"{"type":"response.completed","response":{"id":"resp_warmup","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[]}}"#;
        assert!(
            extract_response_model_and_effort(codex_ws_warmup_resp).has_error_or_incomplete,
            "R8-Pol-H3: empty-output response.completed must fail closed on non-warmup turns"
        );
        assert!(
            frontier
                .validate_response_with_status(
                    &codex_req,
                    Some("WS 101 Switching Protocols (response.completed)"),
                    codex_ws_warmup_resp,
                    None,
                )
                .is_err(),
            "R8-Pol-H3: empty-output response.completed must be rejected without allow_empty_warmup_output"
        );
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("WS 101 Switching Protocols (response.completed)"),
                codex_ws_warmup_resp,
                None,
                ResponseBodyFraming::Ndjson,
                true,
            )
            .expect("Codex WS warmup response.completed with output: [] must pass when allow_empty_warmup_output=true");

        // 2. [R7-P-H3] Tool-call `response.*` events activate OpenAI Responses lifecycle and
        //    require `response.completed`/`response.done` to pass (even under effort-only policy!).
        for tool_ev in [
            "response.file_search_call.in_progress",
            "response.web_search_call.searching",
            "response.code_interpreter_call.interpreting",
            "response.code_interpreter_call_code.delta",
            "response.mcp_call.in_progress",
            "response.image_generation_call.generating",
            "response.custom_tool_call_input.delta",
        ] {
            let truncated = format!(
                "event: {tool_ev}\ndata: {{\"type\":\"{tool_ev}\",\"item_id\":\"it_1\",\"model\":\"gpt-6.2-astra\"}}\n\n"
            );
            assert!(
                extract_response_model_and_effort(truncated.as_bytes()).has_error_or_incomplete,
                "R7-P-H3 must reject lone {tool_ev}"
            );
            assert!(
                effort_only
                    .validate_response_with_status(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        truncated.as_bytes(),
                        None,
                    )
                    .is_err(),
                "R7-P-H3 effort-only policy must reject lone {tool_ev}"
            );

            let completed = format!(
                "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{{\"effort\":\"high\"}}}}}}\n\n\
                 event: {tool_ev}\ndata: {{\"type\":\"{tool_ev}\",\"item_id\":\"it_1\"}}\n\n\
                 event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{{\"effort\":\"high\"}},\"output_text\":\"ok\"}}}}\n\n"
            );
            assert!(!extract_response_model_and_effort(completed.as_bytes()).has_error_or_incomplete);
            frontier
                .validate_response_with_status(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    completed.as_bytes(),
                    None,
                )
                .expect(&format!("completed stream with {tool_ev} must pass"));
        }

        // 3. [R7-P-H4] Second independent response in a single inference turn MUST fail closed
        //    so response B can NEVER borrow response A's model!
        let multi_response_cases: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            (
                "two OpenAI Responses where resp_B omits model",
                &codex_req,
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_A\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_A\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_B\",\"status\":\"in_progress\"}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_B\",\"status\":\"completed\"}}\n"
                )
                .as_bytes(),
            ),
            (
                "two standalone OpenAI response.completed events",
                &codex_req,
                concat!(
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_A\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_B\",\"status\":\"completed\"}}\n"
                )
                .as_bytes(),
            ),
            (
                "two Anthropic messages in one SSE stream where msg_2 omits model",
                &claude_req,
                concat!(
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\"}}\n\n",
                    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "two OpenAI Chat Completions with different IDs where second omits model",
                &codex_req,
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"id\":\"chatcmpl-2\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"},\"finish_reason\":\"stop\"}]}\n\n"
                )
                .as_bytes(),
            ),
            (
                "two Google Gemini responses with different responseIds",
                &gemini_req,
                concat!(
                    "data: {\"response\":{\"responseId\":\"g_1\",\"modelVersion\":\"gemini-4-neon\",\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\"}]}}\n\n",
                    "data: {\"response\":{\"responseId\":\"g_2\",\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\"}]}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "mixed Anthropic + OpenAI Responses in one stream",
                &claude_req,
                concat!(
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_2\",\"status\":\"completed\"}}\n\n"
                )
                .as_bytes(),
            ),
        ];
        for (label, rinfo, body) in multi_response_cases {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R7-P-H4 extract_response_model_and_effort must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R7-P-H4 frontier must reject {label}"
            );
        }

        // Post-terminal Chat usage chunk with NO id and empty `choices: []` still PASSES!
        let chat_no_id_usage = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"total_tokens\":9}}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(!extract_response_model_and_effort(chat_no_id_usage.as_bytes()).has_error_or_incomplete);
        frontier
            .validate_response_with_status(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                chat_no_id_usage.as_bytes(),
                None,
            )
            .expect("ID-less post-terminal usage chunk with choices: [] must pass");
    }

    #[test]
    fn test_r7_m2_m3_m4_m5_m9_stop_finish_per_index_queued_sse_and_caps() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = frontier
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();
        let gemini_req = frontier
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();

        // 1. [R7-P-M2] Strict typed & recognized stop_reason / finish_reason on final objects.
        for (label, rinfo, body) in [
            (
                "Anthropic final message unknown stop_reason",
                &claude_req,
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}],"stop_reason":"unknown_stop"}"#.as_slice(),
            ),
            (
                "Anthropic final message numeric stop_reason",
                &claude_req,
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}],"stop_reason":123}"#,
            ),
            (
                "Anthropic final message null stop_reason",
                &claude_req,
                br#"{"id":"msg_1","type":"message","model":"claude-opus-5-5","content":[{"type":"text","text":"ok"}],"stop_reason":null}"#,
            ),
            (
                "OpenAI chat.completion unknown finish_reason",
                &codex_req,
                br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"mystery"}]}"#,
            ),
            (
                "OpenAI chat.completion boolean finish_reason",
                &codex_req,
                br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":true}]}"#,
            ),
            (
                "OpenAI chat.completion null finish_reason",
                &codex_req,
                br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":null}]}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R7-P-M2 must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R7-P-M2 validate_response must reject {label}"
            );
        }

        // 2. [R7-P-M3] Per-index completion tracking for multi-candidate / multi-choice responses.
        for (label, rinfo, body) in [
            (
                "Gemini 2 candidates where only index 0 finished STOP",
                &gemini_req,
                br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"},{"index":1,"content":{"parts":[{"text":"partial"}]}}]}"#.as_slice(),
            ),
            (
                "Gemini negative candidate index",
                &gemini_req,
                br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":-1,"finishReason":"STOP"}]}"#,
            ),
            (
                "Gemini out-of-range candidate index 128",
                &gemini_req,
                br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":128,"finishReason":"STOP"}]}"#,
            ),
            (
                "OpenAI Chat streaming 2 choices where only index 0 finished stop (even with [DONE])",
                &codex_req,
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"},{\"index\":1,\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "OpenAI Chat non-integer choice index",
                &codex_req,
                br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":"0","message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R7-P-M3 must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R7-P-M3 validate_response must reject {label}"
            );
        }

        // All observed indices finishing cleanly PASSES in response-only extraction and when the
        // request explicitly permits 2 candidates, while default single-candidate Gemini requests
        // (`[R9-Pol-M1]`) reject multi-candidate responses!
        let gemini_both_stop = br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"},{"index":1,"finishReason":"STOP"}]}"#;
        assert!(
            !extract_response_model_and_effort(gemini_both_stop).has_error_or_incomplete,
            "response-only extraction (expected_choice_count=None) must accept 2 finished Gemini candidates"
        );
        assert!(
            frontier
                .validate_response_with_status(&gemini_req, Some("HTTP/1.1 200 OK"), gemini_both_stop, None)
                .is_err(),
            "R9-Pol-M1: default single-candidate Gemini request must reject 2-candidate response"
        );
        let relaxed_frontier = frontier.clone().with_allow_output_forcing(true);
        let gemini_req_cc2 = relaxed_frontier
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"candidateCount":2,"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();
        relaxed_frontier
            .validate_response_with_status(&gemini_req_cc2, Some("HTTP/1.1 200 OK"), gemini_both_stop, None)
            .expect("Gemini with candidateCount=2 and all observed candidates STOP must pass");

        let chat_both_stop = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null},{\"index\":1,\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":1,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        frontier
            .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), chat_both_stop.as_bytes(), None)
            .expect("OpenAI Chat with all observed choices finished must pass");

        // 3. [R7-P-M4] Same-ID `response.queued` is an in-progress state transition (PASSES when
        //    subsequently completed; different-ID `response.queued` FAILS!).
        let same_id_queued = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_q1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.queued\ndata: {\"type\":\"response.queued\",\"response\":{\"id\":\"resp_q1\",\"model\":\"gpt-6.2-astra\",\"status\":\"queued\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"resp_q1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_q1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
        );
        assert!(!extract_response_model_and_effort(same_id_queued.as_bytes()).has_error_or_incomplete);
        frontier
            .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), same_id_queued.as_bytes(), None)
            .expect("R7-P-M4: same-ID response.queued followed by response.completed must pass");

        let diff_id_queued = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_q1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.queued\ndata: {\"type\":\"response.queued\",\"response\":{\"id\":\"resp_q2\",\"model\":\"gpt-6.2-astra\",\"status\":\"queued\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_q1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
        );
        assert!(extract_response_model_and_effort(diff_id_queued.as_bytes()).has_error_or_incomplete);

        // 4. [R7-P-M5] Strict WHATWG SSE field matching, empty-line dispatch, and EOF non-dispatch.
        for (label, rinfo, body) in [
            (
                "leading space before data: field",
                &claude_req,
                concat!(
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    " event: message_stop\n data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "whitespace-only separator line instead of actual empty line",
                &codex_req,
                concat!(
                    "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n   \n"
                )
                .as_bytes(),
            ),
            (
                "undispatched terminal event at EOF without trailing blank line",
                &codex_req,
                concat!(
                    "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n"
                )
                .as_bytes(),
            ),
            (
                "undispatched single-event SSE at EOF without blank line",
                &gemini_req,
                b"data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"gemini-4-neon\"}}\n".as_slice(),
            ),
            (
                "unseparated event: header after response.completed without blank line",
                &codex_req,
                concat!(
                    "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "event: ping\ndata: {}\n\n"
                )
                .as_bytes(),
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R7-P-M5 must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R7-P-M5 validate_response must reject {label}"
            );
        }

        // 5. [R7-P-M9] Cap buffered SSE `data:` line count incrementally before `.join("\n")`.
        let mut too_many_data_lines = String::with_capacity((MAX_SSE_EVENT_DATA_LINES + 2) * 8);
        for _ in 0..=MAX_SSE_EVENT_DATA_LINES {
            too_many_data_lines.push_str("data: x\n");
        }
        too_many_data_lines.push('\n');
        let line_cap_err = inspect_response_body(too_many_data_lines.as_bytes())
            .err()
            .expect("R7-P-M9 must fail closed when SSE data line count exceeds cap");
        assert!(
            line_cap_err.to_string().contains("maximum buffered data line limit"),
            "unexpected line cap error: {line_cap_err:#}"
        );
    }

    #[test]
    fn test_r7_m6_m7_m8_m11_l1_capabilities_top_p_redaction_strict_echo_and_route_export() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = frontier.clone().with_allow_output_forcing(true);

        // 1. [R7-P-M6 + R7-P-M7] Separate default-on adaptive vs manual-budget Anthropic tables,
        //    do not credit manual `budget_tokens` under `thinking.type == "adaptive"`, and reject
        //    undocumented `output_config.effort` values above `"max"` (e.g. `"ultra"`).
        for default_on_model in [
            "claude-opus-5-5",
            "claude-fable-5-2",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        ] {
            let pol = ModelPolicy {
                allowed_models: vec![default_on_model.to_string()],
                min_reasoning_effort: Some(ReasoningEffort::High),
                allow_output_forcing: false,
            };
            let req = format!(
                r#"{{"model":"{default_on_model}","output_config":{{"effort":"high"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let info = pol
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    req.as_bytes(),
                )
                .expect(&format!("R7-P-M7 default-on adaptive model {default_on_model} must accept omitted thinking"));
            assert_eq!(info.effective_effort, Some(ReasoningEffort::High));
        }

        // Manual `budget_tokens` attached to `thinking.type == "adaptive"` MUST NOT prove effort!
        let adaptive_budget_only = br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive","budget_tokens":32000},"messages":[{"role":"user","content":"hi"}]}"#;
        let info = extract_request_model_and_effort_for_endpoint(
            Some("api.anthropic.com"),
            Some("/v1/messages"),
            adaptive_budget_only,
        )
        .unwrap();
        assert_eq!(
            info.effective_effort, None,
            "R7-P-M6: adaptive thinking must not credit manual budget_tokens standalone"
        );
        assert!(
            frontier
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    adaptive_budget_only,
                )
                .is_err()
        );

        // Even for manual-budget allowlisted `claude-opus-4-6`, `adaptive` + `budget_tokens` on
        // OpenAI-compat MUST NOT prove effort standalone!
        let compat_adaptive_budget = br#"{"model":"claude-opus-4-6","thinking":{"type":"adaptive","budget_tokens":32000},"messages":[{"role":"user","content":"hi"}]}"#;
        let compat_info = extract_request_model_and_effort_for_endpoint(
            Some("api.anthropic.com"),
            Some("/v1/chat/completions"),
            compat_adaptive_budget,
        )
        .unwrap();
        assert_eq!(compat_info.effective_effort, None);

        // Undocumented `output_config.effort` above Claude's `"max"` (`"ultra"`) or aliases
        // (`"med"`, `"extra-high"`, `"none"`) rejected on BOTH native & OpenAI-compat endpoints;
        // documented `"xhigh"` and `"max"` accepted!
        for bad_effort in ["ultra", "none", "minimal", "med", "extra-high"] {
            let req = format!(
                r#"{{"model":"claude-opus-5-5","thinking":{{"type":"adaptive"}},"output_config":{{"effort":"{bad_effort}"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            for path in ["/v1/messages", "/v1/chat/completions"] {
                let err = frontier
                    .validate_request_for_endpoint(Some("api.anthropic.com"), Some(path), req.as_bytes())
                    .expect_err(&format!("R7-P-M6 must reject output_config.effort={bad_effort:?} on {path}"));
                assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            }
        }
        for ok_effort in ["high", "xhigh", "max"] {
            let req = format!(
                r#"{{"model":"claude-opus-5-5","thinking":{{"type":"adaptive"}},"output_config":{{"effort":"{ok_effort}"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            for path in ["/v1/messages", "/v1/chat/completions"] {
                frontier
                    .validate_request_for_endpoint(Some("api.anthropic.com"), Some(path), req.as_bytes())
                    .expect(&format!("documented Anthropic output_config.effort={ok_effort:?} on {path} must pass"));
            }
        }

        // 2. [R7-P-M8] Gemini `topP` / `top_p <= 0.0` rejected under strict anti-forcing.
        for bad_top_p in [
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"topP": 0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generationConfig": {"topP": 0.0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "generation_config": {"top_p": -0.1, "thinking_config": {"thinking_level": "HIGH"}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generationConfig": {"topP": 0.0, "thinkingConfig": {"thinkingLevel": "HIGH"}}}}),
            serde_json::json!({"model": "gemini-4-neon", "request": {"generation_config": {"top_p": "0.5", "thinking_config": {"thinking_level": "HIGH"}}}}),
        ] {
            let bytes = serde_json::to_vec(&bad_top_p).unwrap();
            let err = frontier
                .validate_request(&bytes)
                .expect_err(&format!("R7-P-M8 must reject greedy/invalid topP: {bad_top_p}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
            assert!(relaxed.validate_request(&bytes).is_ok());
        }
        let gemini_compat_top_p_zero = br#"{"model":"gemini-4-neon","top_p":0.0,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#;
        assert!(
            frontier
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/openai/chat/completions"),
                    gemini_compat_top_p_zero,
                )
                .is_err()
        );
        let gemini_ok_top_p = br#"{"model":"gemini-4-neon","request":{"generationConfig":{"topP":0.95,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#;
        frontier
            .validate_request(gemini_ok_top_p)
            .expect("positive Gemini topP must pass");

        // 3. [R7-P-M11] Policy diagnostics NEVER echo raw query values or fragments!
        let secret = "SUPER_SECRET_API_KEY_987654";
        let gemini_body = br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        let openai_body = br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#;
        for (host, target, body) in [
            (
                Some("generativelanguage.googleapis.com"),
                format!("/v1beta/models/gemini-4-neon:generateContent?key={secret}&fields=candidates"),
                gemini_body.as_slice(),
            ),
            (
                Some("generativelanguage.googleapis.com"),
                format!("/v1beta/models/gemini-4-neon:generateContent?key={secret}&bad%ZZ=1"),
                gemini_body.as_slice(),
            ),
            (
                Some("api.openai.com"),
                format!("/v1/responses/input_tokens?api_key={secret}"),
                openai_body.as_slice(),
            ),
            (
                Some("api.openai.com"),
                format!("/v1/embeddings?api_key={secret}"),
                openai_body.as_slice(),
            ),
            (
                Some("api.openai.com"),
                format!("/v1/responses?api_key={secret}#frag_{secret}"),
                openai_body.as_slice(),
            ),
            (
                Some("api.openai.com"),
                format!("/v1/../responses?api_key={secret}"),
                openai_body.as_slice(),
            ),
        ] {
            let err = frontier
                .validate_request_for_endpoint(host, Some(&target), body)
                .expect_err(&format!("expected rejection for {target}"));
            let msg = format!("{err:#}");
            assert!(
                !msg.contains(secret),
                "R7-P-M11 diagnostic leaked secret query value for {target}: {msg}"
            );
        }

        // 4. [R7-P-L1] Strict verbatim string equality in Claude Code `role: "system"` echo!
        for bad_echo in [
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": null},
                "messages": [{"role": "system", "content": "sys", "output_config": {"effort": null}}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "system", "content": "sys", "output_config": {"effort": "HIGH"}}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": "system", "content": "sys", "output_config": {"effort": " high "}}]
            }),
            serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "medium"},
                "messages": [{"role": "system", "content": "sys", "output_config": {"effort": "med"}}]
            }),
        ] {
            assert!(
                check_anthropic_per_message_effort_overrides(&bad_echo).is_err(),
                "R7-P-L1 must reject non-verbatim system echo: {bad_echo}"
            );
        }

        // 5. Exported `is_supported_generation_path_for_host` helper for `protocol.rs`.
        assert!(is_supported_generation_path_for_host(
            "api.openai.com",
            "/v1/responses"
        ));
        assert!(is_supported_generation_path_for_host(
            "chatgpt.com",
            "/backend-api/codex/responses"
        ));
        assert!(is_supported_generation_path_for_host(
            "api.anthropic.com",
            "/v1/messages?beta=true"
        ));
        assert!(is_supported_generation_path_for_host(
            "daily-cloudcode-pa.googleapis.com",
            "/v1internal:streamGenerateContent?alt=sse"
        ));
        assert!(is_supported_generation_path_for_host(
            "generativelanguage.googleapis.com",
            "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"
        ));
        assert!(!is_supported_generation_path_for_host("", "/v1/responses"));
        assert!(!is_supported_generation_path_for_host(
            "api.openai.com",
            "/v1/embeddings"
        ));
        assert!(!is_supported_generation_path_for_host(
            "api.openai.com",
            "/v1/responses/input_tokens"
        ));
        assert!(!is_supported_generation_path_for_host(
            "daily-cloudcode-pa.googleapis.com",
            "/v1internal:loadCodeAssist"
        ));
        assert!(!is_supported_generation_path_for_host(
            "generativelanguage.googleapis.com",
            "/v1beta/models/gemini-4-neon:generateContent?fields=candidates"
        ));
    }

    #[test]
    fn test_r8_h2_h3_h4_h5_explicit_framing_single_parse_self_validation_and_strict_anthropic() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = frontier
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();
        let gemini_req = frontier
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();

        // 1. [R8-Pol-H2] Explicit transport framing MUST be honored strictly (no cross-framing sniffing).
        let valid_json_obj = br#"{"id":"resp_1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}"#;
        let valid_sse = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n\n"
        )
        .as_bytes();
        let valid_ndjson = concat!(
            "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n"
        )
        .as_bytes();
        let valid_json_array = br#"[{"response":{"modelVersion":"gemini-4-neon","candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}}]"#;

        // Matching framings pass!
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                valid_json_obj,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("Json framing must accept valid JSON object");
        frontier
            .validate_response_with_status_and_framing(
                &gemini_req,
                Some("HTTP/1.1 200 OK"),
                valid_json_array,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("Json framing must accept valid JSON array");
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                valid_sse,
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("Sse framing must accept valid SSE stream");
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("WS 101 Switching Protocols (response.completed)"),
                valid_ndjson,
                None,
                ResponseBodyFraming::Ndjson,
                false,
            )
            .expect("Ndjson framing must accept valid NDJSON stream");

        // Mismatched framings MUST fail closed!
        for (label, rinfo, body, framing) in [
            ("raw JSON under Sse framing", &codex_req, valid_json_obj.as_slice(), ResponseBodyFraming::Sse),
            ("NDJSON under Sse framing", &codex_req, valid_ndjson, ResponseBodyFraming::Sse),
            ("SSE under Json framing", &codex_req, valid_sse, ResponseBodyFraming::Json),
            ("NDJSON under Json framing", &codex_req, valid_ndjson, ResponseBodyFraming::Json),
            ("SSE under Ndjson framing", &codex_req, valid_sse, ResponseBodyFraming::Ndjson),
            ("JSON array under Ndjson framing", &gemini_req, valid_json_array.as_slice(), ResponseBodyFraming::Ndjson),
            (
                "pretty-printed multi-line JSON under Ndjson framing",
                &codex_req,
                b"{\n  \"id\": \"resp_1\",\n  \"model\": \"gpt-6.2-astra\",\n  \"output_text\": \"ok\"\n}\n".as_slice(),
                ResponseBodyFraming::Ndjson,
            ),
        ] {
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        rinfo,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        framing,
                        false,
                    )
                    .is_err(),
                "R8-Pol-H2 must reject {label}"
            );
        }

        // Single-parse SSE dispatch: two valid JSON objects stacked across consecutive `data:`
        // lines without an intervening empty line MUST NOT be split and independently credited!
        let stacked_sse_two_objs = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
        );
        assert!(extract_response_model_and_effort(stacked_sse_two_objs.as_bytes()).has_error_or_incomplete);
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    stacked_sse_two_objs.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R8-Pol-H2 must reject stacked JSON objects in a single dispatched SSE block"
        );

        // 2. [R8-Pol-H3] OpenAI `response.completed` / `response.done` self-validation + warmup gating.
        let invalid_completions: &[(&str, &[u8])] = &[
            (
                "response.created followed by response.completed lacking response object (matching response_id)",
                concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response_id\":\"resp_1\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "response.created followed by response.done with null response",
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.done\",\"response_id\":\"resp_1\",\"response\":null}\n"
                )
                .as_bytes(),
            ),
            (
                "response.created followed by response.completed with empty response object",
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.completed\",\"response_id\":\"resp_1\",\"response\":{}}\n"
                )
                .as_bytes(),
            ),
            (
                "non-warmup response.completed with empty output: []",
                concat!(
                    "{\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n",
                    "{\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output\":[]}}\n"
                )
                .as_bytes(),
            ),
            (
                "non-warmup response.completed omitting both output and output_text",
                br#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"}}}"#,
            ),
            (
                "non-warmup response.completed with output: [] and empty output_text: \"\"",
                br#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[],"output_text":""}}"#,
            ),
        ];
        for (label, body) in invalid_completions {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R8-Pol-H3 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        ResponseBodyFraming::Auto,
                        false,
                    )
                    .is_err(),
                "R8-Pol-H3 validate must reject {label}"
            );
        }

        // Empty `response: {}` or missing `response` MUST STILL FAIL even when allow_empty_warmup_output=true!
        for bad_warmup in [
            br#"{"type":"response.completed","response_id":"resp_w"}"#.as_slice(),
            br#"{"type":"response.completed","response":{}}"#,
        ] {
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("WS 101 Switching Protocols (response.completed)"),
                        bad_warmup,
                        None,
                        ResponseBodyFraming::Ndjson,
                        true,
                    )
                    .is_err(),
                "R8-Pol-H3 must reject missing/empty response object even on warmup turns"
            );
        }

        // Valid attested Codex WS warmup with `output: []` PASSES when allow_empty_warmup_output=true.
        let valid_warmup = br#"{"type":"response.completed","response":{"id":"resp_w","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[]}}"#;
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("WS 101 Switching Protocols (response.completed)"),
                valid_warmup,
                None,
                ResponseBodyFraming::Ndjson,
                true,
            )
            .expect("R8-Pol-H3 valid warmup with output: [] must pass when allow_empty_warmup_output=true");

        // 3. [R8-Pol-H4] Nested envelopes under `response` or `message` MUST NOT bypass completion checks!
        for (label, rinfo, body) in [
            (
                "nested Chat completion under /response with finish_reason=length",
                &codex_req,
                br#"{"response":{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"truncated"},"finish_reason":"length"}]}}"#.as_slice(),
            ),
            (
                "nested Chat completion under /message with finish_reason=length",
                &codex_req,
                br#"{"message":{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"truncated"},"finish_reason":"length"}]}}"#,
            ),
            (
                "nested Chat completion under /response even with finish_reason=stop",
                &codex_req,
                br#"{"response":{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}}"#,
            ),
            (
                "nested Chat choices mixed with output_text under /response",
                &codex_req,
                br#"{"response":{"model":"gpt-6.2-astra","output_text":"ok","choices":[{"index":0,"finish_reason":"length"}]}}"#,
            ),
            (
                "depth-2 nested Gemini under /response/response with MAX_TOKENS",
                &gemini_req,
                br#"{"response":{"response":{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":"MAX_TOKENS"}]}}}"#,
            ),
            (
                "nested Gemini under /message with MAX_TOKENS",
                &gemini_req,
                br#"{"message":{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":"MAX_TOKENS"}]}}"#,
            ),
            (
                "nested Anthropic message under /response with stop_reason=max_tokens",
                &claude_req,
                br#"{"response":{"type":"message","model":"claude-opus-5-5","stop_reason":"max_tokens","content":[{"type":"text","text":"cut"}]}}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R8-Pol-H4 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R8-Pol-H4 validate must reject {label}"
            );
        }

        // Depth-1 Cloud Code PA / Antigravity `/response/candidates` STILL passes on STOP and rejects MAX_TOKENS.
        let agy_ok = br#"{"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"modelVersion":"gemini-4-neon"}}"#;
        frontier
            .validate_response_with_status(&gemini_req, Some("HTTP/1.1 200 OK"), agy_ok, None)
            .expect("Cloud Code PA depth-1 /response/candidates STOP must still pass");

        // 4. [R8-Pol-H5] Strict Anthropic completion evidence (non-streaming & streaming).
        for (label, body) in [
            (
                "non-streaming Anthropic message omitting stop_reason",
                br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"cut off"}]}"#.as_slice(),
            ),
            (
                "non-streaming Anthropic message with null stop_reason",
                br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"cut off"}],"stop_reason":null}"#,
            ),
            (
                "non-streaming Anthropic message with blank stop_reason",
                br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"cut off"}],"stop_reason":"  "}"#,
            ),
            (
                "streaming Anthropic message_start + message_stop WITHOUT message_delta",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streaming Anthropic message_start + message_delta(stop_reason=null) + message_stop",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":null}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streaming Anthropic message_start + message_delta(end_turn) WITHOUT message_stop",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streaming Anthropic message_start + message_delta(tool_use) WITHOUT message_stop",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "streaming Anthropic message_stop BEFORE message_delta(end_turn)",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
                )
                .as_bytes(),
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R8-Pol-H5 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(&claude_req, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R8-Pol-H5 validate must reject {label}"
            );
        }

        // Complete non-streaming Anthropic message + complete streaming Anthropic SSE PASS!
        let anth_non_stream_ok = br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"done"}],"stop_reason":"end_turn"}"#;
        frontier
            .validate_response_with_status_and_framing(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                anth_non_stream_ok,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("R8-Pol-H5 non-streaming Anthropic message with clean stop_reason must pass");

        let anth_stream_ok = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        frontier
            .validate_response_with_status_and_framing(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                anth_stream_ok.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R8-Pol-H5 streaming Anthropic with BOTH clean message_delta and message_stop must pass");
    }

    #[test]
    fn test_r8_m1_m2_m3_m4_m5_m6_l1_l2_chat_choices_sse_events_effort_adaptive_f32_and_role() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed_frontier = frontier.clone().with_allow_output_forcing(true);
        let codex_req = frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}"#)
            .unwrap();
        let claude_req = frontier
            .validate_request(br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#)
            .unwrap();

        // 1. [R8-Pol-M1] Inferred single-choice non-streaming Chat completion MUST require clean finish_reason!
        for (label, body) in [
            (
                "inferred single-choice missing finish_reason",
                br#"{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"hi"}}]}"#.as_slice(),
            ),
            (
                "inferred single-choice null finish_reason",
                br#"{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":null}]}"#,
            ),
            (
                "inferred single-choice blank finish_reason",
                br#"{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"   "}]}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R8-Pol-M1 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R8-Pol-M1 validate must reject {label}"
            );
        }
        let inferred_ok = br#"{"model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
        frontier
            .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), inferred_ok, None)
            .expect("R8-Pol-M1 inferred single-choice with clean finish_reason must pass");

        // 2. [R8-Pol-M2] Expected choice count + 128-choice `[u64; 2]` bitmask.
        assert_eq!(codex_req.expected_choice_count, None);
        let req_n2 = relaxed_frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","n":2,"messages":[{"role":"user","content":"hi"}]}"#)
            .unwrap();
        assert_eq!(req_n2.expected_choice_count, Some(2));
        let req_cc2 = relaxed_frontier
            .validate_request(br#"{"model":"gemini-4-neon","generationConfig":{"candidateCount":2,"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#)
            .unwrap();
        assert_eq!(req_cc2.expected_choice_count, Some(2));
        // [R10-Pol-M3] Off-scope `/request/n` MUST NOT override OpenAI choice count extraction.
        let req_off_scope_nested_n = relaxed_frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"request":{"n":3}}"#)
            .unwrap();
        assert_eq!(req_off_scope_nested_n.expected_choice_count, None);

        // Permitted multi-choice `n: 2` with only choice 0 finished MUST FAIL (both streaming and non-streaming)!
        let only_choice0_non_stream = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"c0"},"finish_reason":"stop"}]}"#;
        assert!(
            relaxed_frontier
                .validate_response_with_status(&req_n2, Some("HTTP/1.1 200 OK"), only_choice0_non_stream, None)
                .is_err(),
            "R8-Pol-M2 must reject n=2 non-streaming response missing choice 1"
        );
        let only_choice0_stream = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"c0\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(
            relaxed_frontier
                .validate_response_with_status(&req_n2, Some("HTTP/1.1 200 OK"), only_choice0_stream.as_bytes(), None)
                .is_err(),
            "R8-Pol-M2 must reject n=2 streaming response missing choice 1"
        );
        let out_of_expected_choice2 = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"c0"},"finish_reason":"stop"},{"index":2,"message":{"role":"assistant","content":"c2"},"finish_reason":"stop"}]}"#;
        assert!(
            relaxed_frontier
                .validate_response_with_status(&req_n2, Some("HTTP/1.1 200 OK"), out_of_expected_choice2, None)
                .is_err(),
            "R8-Pol-M2 must reject choice index 2 when expected n=2"
        );
        let both_choices_n2 = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"c0"},"finish_reason":"stop"},{"index":1,"message":{"role":"assistant","content":"c1"},"finish_reason":"stop"}]}"#;
        relaxed_frontier
            .validate_response_with_status(&req_n2, Some("HTTP/1.1 200 OK"), both_choices_n2, None)
            .expect("R8-Pol-M2 must accept n=2 when choices 0 and 1 both finish cleanly");

        // Gemini `candidateCount: 2` missing candidate 1 MUST FAIL; both candidates STOP PASSES!
        let gemini_only_0 = br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"}]}"#;
        assert!(
            relaxed_frontier
                .validate_response_with_status(&req_cc2, Some("HTTP/1.1 200 OK"), gemini_only_0, None)
                .is_err(),
            "R8-Pol-M2 must reject candidateCount=2 response missing candidate 1"
        );
        let gemini_both = br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"},{"index":1,"finishReason":"STOP"}]}"#;
        relaxed_frontier
            .validate_response_with_status(&req_cc2, Some("HTTP/1.1 200 OK"), gemini_both, None)
            .expect("R8-Pol-M2 must accept candidateCount=2 when candidates 0 and 1 finish STOP");

        // 128-choice bitmask: `n: 65` (including index 64!) and `n: 128` (including index 127!) PASS,
        // while missing index 64 fails and index 128 is rejected!
        let req_n65 = relaxed_frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","n":65}"#)
            .unwrap();
        assert_eq!(req_n65.expected_choice_count, Some(65));
        let choices_65: Vec<Value> = (0..65)
            .map(|i| {
                serde_json::json!({
                    "index": i,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                })
            })
            .collect();
        let resp_65 = serde_json::to_vec(&serde_json::json!({
            "id": "chatcmpl-65",
            "object": "chat.completion",
            "model": "gpt-6.2-astra",
            "choices": &choices_65
        }))
        .unwrap();
        relaxed_frontier
            .validate_response_with_status(&req_n65, Some("HTTP/1.1 200 OK"), &resp_65, None)
            .expect("R8-Pol-M2 128-bit bitmask must accept n=65 including choice index 64");

        let resp_64_for_n65 = serde_json::to_vec(&serde_json::json!({
            "id": "chatcmpl-64",
            "object": "chat.completion",
            "model": "gpt-6.2-astra",
            "choices": &choices_65[..64]
        }))
        .unwrap();
        assert!(
            relaxed_frontier
                .validate_response_with_status(&req_n65, Some("HTTP/1.1 200 OK"), &resp_64_for_n65, None)
                .is_err(),
            "R8-Pol-M2 must reject n=65 when choice index 64 is missing"
        );

        let req_n128 = relaxed_frontier
            .validate_request(br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","n":128}"#)
            .unwrap();
        let choices_128: Vec<Value> = (0..128)
            .map(|i| {
                serde_json::json!({
                    "index": i,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                })
            })
            .collect();
        let resp_128 = serde_json::to_vec(&serde_json::json!({
            "id": "chatcmpl-128",
            "object": "chat.completion",
            "model": "gpt-6.2-astra",
            "choices": choices_128
        }))
        .unwrap();
        relaxed_frontier
            .validate_response_with_status(&req_n128, Some("HTTP/1.1 200 OK"), &resp_128, None)
            .expect("R8-Pol-M2 128-bit bitmask must accept n=128 including choice index 127");
        assert!(
            relaxed_frontier
                .validate_request(br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","n":129}"#)
                .is_err(),
            "R8-Pol-M2 must reject n=129 exceeding maximum tracked choice count (128)"
        );

        // 3. [R8-Pol-M3] WHATWG literal SSE `event:` handling.
        // Overwritten `event: error` before blank line does NOT falsely error!
        let overwritten_error_event = concat!(
            "event: error\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event:message_stop\n",
            "data: {}\n\n"
        );
        frontier
            .validate_response_with_status_and_framing(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                overwritten_error_event.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R8-Pol-M3 overwritten event: error before blank line must not falsely error");

        // `event: error\n\n` with NO `data:` line is NOT dispatched per WHATWG EventSource.
        let nodata_error_event = concat!(
            "event: error\n\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        frontier
            .validate_response_with_status_and_framing(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                nodata_error_event.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R8-Pol-M3 event: error without data: line must not dispatch error");

        // Non-exact terminal event names (uppercase, trailing space, double leading space) MUST NOT alias!
        for bad_ev_line in [
            "event: MESSAGE_STOP\n",
            "event: message_stop \n",
            "event:  message_stop\n",
        ] {
            let non_exact_sse = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}}}\n\n\
                 event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}}}}\n\n\
                 {bad_ev_line}data: {{}}\n\n"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &claude_req,
                        Some("HTTP/1.1 200 OK"),
                        non_exact_sse.as_bytes(),
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R8-Pol-M3 non-exact SSE event header {bad_ev_line:?} must not alias message_stop"
            );
        }

        // 4. [R8-Pol-M4] `UndispatchedSseSnapshot` preserves `echoed_effort` while catching downgrades.
        let undispatched_supplies_effort = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"output_text\":\"ok\"}}\n\n",
            "data: {\"reasoning\":{\"effort\":\"high\"}}"
        );
        let ext_no_effort = extract_response_model_and_effort(undispatched_supplies_effort.as_bytes());
        assert!(!ext_no_effort.has_error_or_incomplete);
        assert_eq!(
            ext_no_effort.echoed_effort, None,
            "R8-Pol-M4 undispatched EOF block MUST NOT supply echoed_effort"
        );
        let validated_no_effort = frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                undispatched_supplies_effort.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R8-Pol-M4 clean stream + undispatched high effort passes without crediting effort");
        assert_eq!(validated_no_effort.echoed_effort, None);

        // Undispatched EOF downgrade (`effort: "low"`) MUST STILL BE REJECTED!
        let undispatched_downgrade = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n",
            "data: {\"reasoning\":{\"effort\":\"low\"}}"
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    undispatched_downgrade.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R8-Pol-M4 undispatched EOF effort downgrade must still be rejected"
        );

        // 5. [R8-Pol-M5] Default-on Anthropic adaptive models include `claude-opus-5` and `claude-sonnet-5`.
        let adaptive_pol = ModelPolicy {
            allowed_models: vec!["claude-opus-5".to_string(), "claude-sonnet-5".to_string()],
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        for model in ["claude-opus-5", "claude-sonnet-5"] {
            let ok_body = format!(
                r#"{{"model":"{model}","output_config":{{"effort":"high"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let info = adaptive_pol
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    ok_body.as_bytes(),
                )
                .expect(&format!("R8-Pol-M5 default-on adaptive {model} must pass without thinking"));
            assert_eq!(info.effective_effort, Some(ReasoningEffort::High));

            let disabled_body = format!(
                r#"{{"model":"{model}","thinking":{{"type":"disabled"}},"output_config":{{"effort":"high"}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            assert!(
                adaptive_pol
                    .validate_request_for_endpoint(
                        Some("api.anthropic.com"),
                        Some("/v1/messages"),
                        disabled_body.as_bytes(),
                    )
                    .is_err(),
                "R8-Pol-M5 explicit thinking=disabled on {model} must still fail closed"
            );
        }

        // 6. [R8-Pol-M6] Gemini `f32` wire-precision positivity check for temperature / topP / top_p.
        for bad_f32_req in [
            br#"{"model":"gemini-4-neon","generationConfig":{"temperature":1e-50,"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#.as_slice(),
            br#"{"model":"gemini-4-neon","generationConfig":{"topP":1e-46,"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#,
            br#"{"model":"gemini-4-neon","generation_config":{"top_p":1e-300,"thinking_config":{"thinking_level":"HIGH"}}}"#,
            br#"{"model":"gemini-4-neon","generationConfig":{"temperature":1e40,"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#,
        ] {
            let err = frontier
                .validate_request_for_endpoint(
                    Some("generativelanguage.googleapis.com"),
                    Some("/v1beta/models/gemini-4-neon:generateContent"),
                    bad_f32_req,
                )
                .expect_err(&format!(
                    "R8-Pol-M6 must reject f32-underflow/overflow Gemini sampling: {}",
                    String::from_utf8_lossy(bad_f32_req)
                ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        let ok_f32_req = br#"{"model":"gemini-4-neon","generationConfig":{"temperature":0.7,"topP":0.95,"thinkingConfig":{"thinkingLevel":"HIGH"}}}"#;
        frontier
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                ok_f32_req,
            )
            .expect("R8-Pol-M6 normal f32-positive Gemini temperature/topP must pass");

        // 7. [R8-Pol-L1 & L2] Exact `"role": "system"` check in Claude Code echo exception, plus
        //    ignored unknown SSE lines handled cleanly without String allocation.
        for bad_role in ["SYSTEM", "System", " system", "system ", " system "] {
            let bad_role_echo = serde_json::json!({
                "model": "claude-opus-5-5",
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "messages": [{"role": bad_role, "content": "sys", "output_config": {"effort": "high"}}]
            });
            assert!(
                check_anthropic_per_message_effort_overrides(&bad_role_echo).is_err(),
                "R8-Pol-L1 must reject non-exact role {bad_role:?} on system output_config echo"
            );
        }
        let exact_role_echo = serde_json::json!({
            "model": "claude-opus-5-5",
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "messages": [{"role": "system", "content": "sys", "output_config": {"effort": "high"}}]
        });
        assert!(check_anthropic_per_message_effort_overrides(&exact_role_echo).is_ok());

        // [R8-Pol-L2] Ignored unknown SSE preamble line before valid SSE events in Auto mode passes.
        let sse_with_unknown_line = concat!(
            "x-custom-ignored: preamble\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        frontier
            .validate_response_with_status(
                &claude_req,
                Some("HTTP/1.1 200 OK"),
                sse_with_unknown_line.as_bytes(),
                None,
            )
            .expect("R8-Pol-L2 SSE stream with ignored unknown field line must pass");
    }

    #[test]
    fn test_r9_h1_h2_h3_h4_h5_authoritative_model_envelopes_output_incomplete_and_done() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let effort_only = ModelPolicy {
            allowed_models: Vec::new(),
            min_reasoning_effort: Some(ReasoningEffort::High),
            allow_output_forcing: false,
        };
        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();
        let chat_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let claude_req = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let gemini_req = frontier
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            )
            .unwrap();

        // 1. [R9-Pol-H1] Authoritative serving-model attribution only: unrelated SSE metadata /
        //    custom events and non-authoritative pointers MUST NOT supply `raw_model` for a
        //    model-less generation event, while conflicting observations MUST still reject!
        let non_authoritative_model_cases: &[(&str, &ExtractedRequestPolicyInfo, &[u8])] = &[
            (
                "unrelated SSE metadata event supplying model before model-less response.completed",
                &codex_req,
                concat!(
                    "event: codex.response.metadata\n",
                    "data: {\"type\":\"codex.response.metadata\",\"model\":\"gpt-6.2-astra\"}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "unrelated SSE ping event supplying model before model-less Anthropic message",
                &claude_req,
                concat!(
                    "event: ping\n",
                    "data: {\"type\":\"ping\",\"model\":\"claude-opus-5-5\"}\n\n",
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "unrelated untyped JSON SSE event supplying model before model-less chat chunk",
                &chat_req,
                concat!(
                    "data: {\"custom_meta\":true,\"model\":\"gpt-6.2-astra\"}\n\n",
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n"
                )
                .as_bytes(),
            ),
            (
                "top-level /model decoy on response.completed missing /response/model",
                &codex_req,
                br#"{"type":"response.completed","model":"gpt-6.2-astra","response":{"id":"r1","status":"completed","reasoning":{"effort":"high"},"output_text":"ok"}}"#,
            ),
            (
                "top-level /model decoy on message_start missing /message/model",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"model\":\"claude-opus-5-5\",\"message\":{\"id\":\"msg_1\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "top-level /model decoy on Gemini candidates missing /modelVersion",
                &gemini_req,
                br#"{"model":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"}]}"#,
            ),
        ];
        for (label, rinfo, body) in non_authoritative_model_cases {
            let ext = extract_response_model_and_effort(body);
            assert_eq!(
                ext.raw_model, None,
                "R9-Pol-H1: non-authoritative source must NOT credit raw_model for {label}, got: {ext:?}"
            );
            let err = frontier
                .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!("R9-Pol-H1 frontier must reject {label}"));
            assert!(
                err.to_string().contains("omitted model"),
                "expected omitted-model error for {label}, got: {err:#}"
            );
        }

        // Non-authoritative conflicting model observation MUST STILL trigger conflict rejection!
        let meta_conflict_sse = concat!(
            "event: codex.response.metadata\n",
            "data: {\"type\":\"codex.response.metadata\",\"model\":\"gpt-4o-mini\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
        );
        assert!(
            extract_response_model_and_effort(meta_conflict_sse.as_bytes()).has_error_or_incomplete,
            "R9-Pol-H1: conflicting model in unrelated metadata event must still be rejected"
        );
        assert!(
            frontier
                .validate_response_with_status(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    meta_conflict_sse.as_bytes(),
                    None,
                )
                .is_err()
        );

        // 2. [R9-Pol-H2] Reject user-role (and arbitrary non-provider role+string-content) objects
        //    that activate zero provider lifecycles and skip terminal completion checks!
        for (label, rinfo, body) in [
            (
                "user-role string-content object",
                &chat_req,
                br#"{"model":"gpt-6.2-astra","role":"user","content":"echoed prompt"}"#.as_slice(),
            ),
            (
                "assistant-role string-content object without provider envelope",
                &chat_req,
                br#"{"model":"gpt-6.2-astra","role":"assistant","content":"fake reply"}"#,
            ),
            (
                "system-role string-content object",
                &claude_req,
                br#"{"model":"claude-opus-5-5","role":"system","content":"sys"}"#,
            ),
            (
                "user-role block-array content object",
                &claude_req,
                br#"{"model":"claude-opus-5-5","role":"user","content":[{"type":"text","text":"hi"}]}"#,
            ),
            (
                "model-bearing content-array object omitting type=message and stop_reason",
                &claude_req,
                br#"{"model":"claude-opus-5-5","content":[{"type":"text","text":"truncated"}]}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R9-Pol-H2 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R9-Pol-H2 frontier must reject {label}"
            );
            assert!(
                effort_only
                    .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R9-Pol-H2 effort_only must reject {label}"
            );
        }

        // 3. [R9-Pol-H3] Unified output non-emptiness predicate across `output_text` and `output`.
        let empty_output_text_cases: &[(&str, &[u8])] = &[
            (
                "response.completed with empty output_text and absent output",
                br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output_text":""}}"#,
            ),
            (
                "response.completed with empty output_text and null output",
                br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":null,"output_text":""}}"#,
            ),
            (
                "standalone object=response with empty output_text and absent output",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output_text":""}"#,
            ),
            (
                "standalone object=response with empty output array",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[]}"#,
            ),
            (
                "standalone untyped object with empty output_text",
                br#"{"id":"r1","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"output_text":""}"#,
            ),
            (
                "depth-1 wrapped /response with empty output_text",
                br#"{"response":{"id":"r1","model":"gpt-6.2-astra","reasoning":{"effort":"high"},"output_text":""}}"#,
            ),
        ];
        for (label, body) in empty_output_text_cases {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R9-Pol-H3 extract must reject {label} when allow_empty_warmup_output=false"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        ResponseBodyFraming::Auto,
                        false,
                    )
                    .is_err(),
                "R9-Pol-H3 validate must reject {label} when allow_empty_warmup_output=false"
            );
        }
        // Warmup flag (`allow_empty_warmup_output == true`) permits BOTH `output: []` and empty `output_text: ""`.
        for warmup_ok in [
            br#"{"type":"response.completed","response":{"id":"resp_w","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[]}}"#.as_slice(),
            br#"{"type":"response.completed","response":{"id":"resp_w","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output_text":""}}"#,
        ] {
            frontier
                .validate_response_with_status_and_framing(
                    &codex_req,
                    Some("WS 101 Switching Protocols (response.completed)"),
                    warmup_ok,
                    None,
                    ResponseBodyFraming::Ndjson,
                    true,
                )
                .expect("R9-Pol-H3 warmup response with empty output must pass when allow_empty_warmup_output=true");
        }

        // 4. [R9-Pol-H4] Reject ANY non-null `incomplete_details` on root or wrapped `/response`.
        let incomplete_details_cases: &[(&str, &[u8])] = &[
            (
                "response.completed with /response/incomplete_details object",
                br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"incomplete_details":{"reason":"max_output_tokens"},"output_text":"truncated"}}"#,
            ),
            (
                "response.done with /response/incomplete_details content_filter",
                br#"{"type":"response.done","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"incomplete_details":{"reason":"content_filter"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"truncated"}]}]}}"#,
            ),
            (
                "non-streaming object=response with root /incomplete_details",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"incomplete_details":{"reason":"max_output_tokens"},"output_text":"truncated"}"#,
            ),
            (
                "response.created(in_progress) followed by response.completed with non-null incomplete_details",
                concat!(
                    "event: response.created\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                    "event: response.completed\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output_text\":\"cut\"}}\n\n"
                )
                .as_bytes(),
            ),
        ];
        for (label, body) in incomplete_details_cases {
            let ext = extract_response_model_and_effort(body);
            assert!(
                ext.has_error_or_incomplete
                    && ext
                        .error_reason
                        .as_deref()
                        .is_some_and(|r| r.contains("incomplete_details")),
                "R9-Pol-H4 extract must reject {label}, got: {ext:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R9-Pol-H4 validate must reject {label}"
            );
        }
        // Explicit `"incomplete_details": null` on healthy Responses turns MUST pass!
        let null_incomplete_ok = br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","incomplete_details":null,"reasoning":{"effort":"high"},"output_text":"ok"}}"#;
        frontier
            .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), null_incomplete_ok, None)
            .expect("R9-Pol-H4 null incomplete_details on healthy response must pass");

        // 5. [R9-Pol-H5] Named SSE control/error/refusal events MUST be validated BEFORE `[DONE]`,
        //    and `[DONE]` Chat completion is restricted strictly to ordinary unnamed / `message` events!
        let named_done_bypass_cases: &[(&str, &[u8])] = &[
            (
                "event: response.refusal.done with data: [DONE]",
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                    "event: response.refusal.done\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "event: response.refusal.delta with data: [DONE]",
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                    "event: response.refusal.delta\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "event: error with data: [DONE]",
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                    "event: error\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "event: response.failed with data: [DONE]",
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                    "event: response.failed\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
            (
                "custom named SSE event with data: [DONE]",
                concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                    "event: custom_ctrl\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
            ),
        ];
        for (label, body) in named_done_bypass_cases {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R9-Pol-H5 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &chat_req,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R9-Pol-H5 validate must reject {label}"
            );
        }
        // Ordinary `event: message` + `data: [DONE]` still completes single-choice Chat stream.
        let message_done_ok = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
            "event: message\n",
            "data: [DONE]\n\n"
        );
        frontier
            .validate_response_with_status_and_framing(
                &chat_req,
                Some("HTTP/1.1 200 OK"),
                message_done_ok.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R9-Pol-H5 ordinary event: message + data: [DONE] must still pass");
    }

    #[test]
    fn test_r9_m1_through_m8_and_l1_defaults_sse_contract_text_completion_ndjson_and_turn1_isolation() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = frontier.clone().with_allow_output_forcing(true);

        // 1. [R9-Pol-M1] Default `expected_choice_count = Some(1)` for Chat Completions & Gemini
        //    when `n` / `candidateCount` is omitted; response-only extraction preserves `None`.
        let chat_targeted = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        assert_eq!(chat_targeted.expected_choice_count, Some(1));

        let chat_untargeted = frontier
            .validate_request(
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        assert_eq!(chat_untargeted.expected_choice_count, Some(1));

        let anth_compat = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        assert_eq!(anth_compat.expected_choice_count, Some(1));

        let gemini_native = frontier
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            )
            .unwrap();
        assert_eq!(gemini_native.expected_choice_count, Some(1));

        let agy_cloudcode = frontier
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                br#"{"model":"gemini-4-neon","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            )
            .unwrap();
        assert_eq!(agy_cloudcode.expected_choice_count, Some(1));

        let two_choices_resp = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"a"},"finish_reason":"stop"},{"index":1,"message":{"role":"assistant","content":"b"},"finish_reason":"stop"}]}"#;
        assert!(
            !extract_response_model_and_effort(two_choices_resp).has_error_or_incomplete,
            "R9-Pol-M1 response-only extraction must preserve expected_choice_count=None"
        );
        assert!(
            frontier
                .validate_response_with_status(&chat_targeted, Some("HTTP/1.1 200 OK"), two_choices_resp, None)
                .is_err(),
            "R9-Pol-M1 default single-choice Chat request must reject 2-choice response"
        );
        let two_cands_resp = br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"},{"index":1,"finishReason":"STOP"}]}"#;
        assert!(
            !extract_response_model_and_effort(two_cands_resp).has_error_or_incomplete,
            "R9-Pol-M1 response-only extraction must preserve expected_choice_count=None for Gemini"
        );
        assert!(
            frontier
                .validate_response_with_status(&gemini_native, Some("HTTP/1.1 200 OK"), two_cands_resp, None)
                .is_err(),
            "R9-Pol-M1 default single-candidate Gemini request must reject 2-candidate response"
        );
        // Antigravity single-candidate STOP response passes cleanly.
        let agy_single_ok = b"data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"gemini-4-neon\"}}\n\n";
        frontier
            .validate_response_with_status_and_framing(
                &agy_cloudcode,
                Some("HTTP/1.1 200 OK"),
                agy_single_ok,
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("Antigravity single-candidate STOP must pass");

        // 2. [R9-Pol-M2] Anthropic SSE requires dispatched `message_start`.
        let claude_req = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"system","content":"sys","output_config":{"effort":"high"}},{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        for (label, body) in [
            (
                "Anthropic SSE message_delta + message_stop WITHOUT message_start",
                concat!(
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "Anthropic SSE content_block_delta + message_delta + message_stop WITHOUT message_start",
                concat!(
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "Anthropic SSE message_delta BEFORE message_start",
                concat!(
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R9-Pol-M2 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &claude_req,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        Some("claude-opus-5-5"),
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R9-Pol-M2 validate must reject {label}"
            );
        }

        // 3. [R9-Pol-M3] Reject contradictory SSE `event:` name vs JSON `"type"`.
        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();
        for (label, rinfo, body) in [
            (
                "event: message_stop with JSON type=content_block_delta",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"oops\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "event: message_stop with JSON type=message_delta",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
                )
                .as_bytes(),
            ),
            (
                "event: MESSAGE_STOP with JSON type=message_stop",
                &claude_req,
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: MESSAGE_STOP\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
            (
                "event: response.completed with JSON type=response.created",
                &codex_req,
                concat!(
                    "event: response.completed\n",
                    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
                )
                .as_bytes(),
            ),
        ] {
            let ext = extract_response_model_and_effort(body);
            assert!(
                ext.has_error_or_incomplete
                    && ext
                        .error_reason
                        .as_deref()
                        .is_some_and(|r| r.contains("contradictory SSE event name")),
                "R9-Pol-M3 extract must reject {label} with contradictory-discriminator error, got: {ext:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        rinfo,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R9-Pol-M3 validate must reject {label}"
            );
        }

        // 4. [R9-Pol-M4] Single JSON object per dispatched SSE event (no array expansion inside SSE).
        let sse_array_anth_close = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "data: [{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}},{\"type\":\"message_stop\"}]\n\n"
        );
        assert!(
            extract_response_model_and_effort(sse_array_anth_close.as_bytes()).has_error_or_incomplete,
            "R9-Pol-M4 must reject JSON array [delta, message_stop] inside one SSE event"
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    sse_array_anth_close.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err()
        );
        // Whole-document Gemini JSON array STILL passes!
        let whole_doc_gemini_array = br#"[{"response":{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"content":{"parts":[{"text":"p1"}]}}]}},{"response":{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"content":{"parts":[{"text":"p2"}]},"finishReason":"STOP"}]}}]"#;
        frontier
            .validate_response_with_status_and_framing(
                &gemini_native,
                Some("HTTP/1.1 200 OK"),
                whole_doc_gemini_array,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("R9-Pol-M4 whole-document Gemini JSON array must still pass");

        // 5. [R9-Pol-M5 / R10-Pol-H3 / R10-Pol-M7] Streamed legacy `text_completion` support over
        //    SSE vs non-streaming JSON paired with an actual `/v1/completions` request.
        let text_comp_targeted = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","prompt":"Say hello"}"#,
            )
            .unwrap();
        assert_eq!(
            text_comp_targeted.expected_response_family,
            Some(RequestResponseFamily::OpenAiTextCompletions)
        );
        let streamed_text_comp_ok = concat!(
            "data: {\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"text\":\"Hello\",\"index\":0,\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"text\":\" world\",\"index\":0,\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(!extract_response_model_and_effort(streamed_text_comp_ok.as_bytes()).has_error_or_incomplete);
        frontier
            .validate_response_with_status_and_framing(
                &text_comp_targeted,
                Some("HTTP/1.1 200 OK"),
                streamed_text_comp_ok.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R9-Pol-M5 multi-chunk SSE text_completion ending with stop must pass");

        for (label, body, framing) in [
            (
                "truncated SSE text_completion without terminal finish_reason (even with [DONE])",
                concat!(
                    "data: {\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"text\":\"Hello\",\"index\":0,\"finish_reason\":null}]}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
                ResponseBodyFraming::Sse,
            ),
            (
                "SSE text_completion ending with finish_reason=length",
                concat!(
                    "data: {\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"text\":\"Hello\",\"index\":0,\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"cmpl-1\",\"object\":\"text_completion\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"text\":\" cut\",\"index\":0,\"finish_reason\":\"length\"}]}\n\n"
                )
                .as_bytes(),
                ResponseBodyFraming::Sse,
            ),
            (
                "non-streaming JSON text_completion with finish_reason=null",
                br#"{"id":"cmpl-1","object":"text_completion","model":"gpt-6.2-astra","choices":[{"text":"cut","index":0,"finish_reason":null}]}"#.as_slice(),
                ResponseBodyFraming::Json,
            ),
        ] {
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &text_comp_targeted,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        framing,
                        false,
                    )
                    .is_err(),
                "R9-Pol-M5 must reject {label}"
            );
        }
        let non_stream_text_comp_ok = br#"{"id":"cmpl-1","object":"text_completion","model":"gpt-6.2-astra","choices":[{"text":"done","index":0,"finish_reason":"stop"}]}"#;
        frontier
            .validate_response_with_status_and_framing(
                &text_comp_targeted,
                Some("HTTP/1.1 200 OK"),
                non_stream_text_comp_ok,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("R9-Pol-M5 non-streaming text_completion with finish_reason=stop must pass");

        // 6. [R9-Pol-M6 & R9-Pol-L1] `UndispatchedSseSnapshot` preserves newly observed incomplete
        //    status as an error AND restores the exact dispatched `raw_model` spelling!
        let trailing_undispatched_in_progress = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n",
            "data: {\"status\":\"in_progress\"}"
        );
        let m6_ext = extract_response_model_and_effort(trailing_undispatched_in_progress.as_bytes());
        assert!(
            m6_ext.has_error_or_incomplete
                && m6_ext
                    .error_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("incomplete status")),
            "R9-Pol-M6 must preserve newly observed incomplete status from undispatched block, got: {m6_ext:?}"
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    trailing_undispatched_in_progress.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err()
        );

        let trailing_undispatched_spelling = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
            "data: [DONE]\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra-20261101\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tail\"},\"finish_reason\":null}]}"
        );
        let l1_info = frontier
            .validate_response_with_status_and_framing(
                &chat_targeted,
                Some("HTTP/1.1 200 OK"),
                trailing_undispatched_spelling.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R9-Pol-L1 clean stream with same-canonical undispatched spelling should pass without mutating raw_model");
        assert_eq!(
            l1_info.raw_model.as_deref(),
            Some("gpt-6.2-astra"),
            "R9-Pol-L1 undispatched same-canonical spelling MUST NOT overwrite dispatched raw_model"
        );

        // 7. [R9-Pol-M7] Strict LF / CRLF NDJSON splitting (never split on bare `\r`).
        let bare_cr_ndjson = concat!(
            "{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\r",
            "{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n"
        );
        for framing in [ResponseBodyFraming::Ndjson, ResponseBodyFraming::Auto] {
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        bare_cr_ndjson.as_bytes(),
                        None,
                        framing,
                        false,
                    )
                    .is_err(),
                "R9-Pol-M7 must reject bare CR record separator in NDJSON ({framing:?})"
            );
        }
        let crlf_ndjson = concat!(
            "{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\r\n",
            "{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\r\n"
        );
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("WS 101 Switching Protocols (response.completed)"),
                crlf_ndjson.as_bytes(),
                None,
                ResponseBodyFraming::Ndjson,
                false,
            )
            .expect("R9-Pol-M7 CRLF NDJSON must pass");

        // 8. [R9-Pol-M8] First-turn opaque-state isolation enforced unconditionally in
        //    `ModelPolicy::validate_request_json_with_options` even when `allow_output_forcing == true`!
        let turn1_opaque_cases: &[(&str, &str, &str, Value)] = &[
            (
                "Turn-1 conversation",
                "api.openai.com",
                "/v1/responses",
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "conversation": "conv_existing",
                    "input": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Turn-1 /request/conversation",
                "api.openai.com",
                "/v1/responses",
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "request": {"conversation": "conv_nested"},
                    "input": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Turn-1 prompt reference",
                "api.openai.com",
                "/v1/responses",
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "prompt": {"id": "pmpt_123"},
                    "input": [{"role": "user", "content": "hi"}]
                }),
            ),
            (
                "Turn-1 cachedContent",
                "generativelanguage.googleapis.com",
                "/v1beta/models/gemini-4-neon:generateContent",
                serde_json::json!({
                    "cachedContent": "cachedContents/abc",
                    "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
                    "contents": [{"role": "user", "parts": [{"text": "hi"}]}]
                }),
            ),
            (
                "Turn-1 explicit item_reference",
                "api.openai.com",
                "/v1/responses",
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "input": [{"type": "item_reference", "id": "msg_prior"}]
                }),
            ),
            (
                "Turn-1 bare untyped item_reference",
                "api.openai.com",
                "/v1/responses",
                serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "input": [{"id": "msg_prior"}]
                }),
            ),
            (
                "Turn-1 response.append",
                "chatgpt.com",
                "/backend-api/codex/responses",
                serde_json::json!({
                    "type": "response.append",
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "input": [{"role": "user", "content": "hi"}]
                }),
            ),
        ];
        for (label, host, target, req_val) in turn1_opaque_cases {
            assert!(
                find_first_turn_opaque_server_state(req_val, false).is_some(),
                "R9-Pol-M8 find_first_turn_opaque_server_state must catch {label}"
            );
            let err = relaxed
                .validate_request_json_with_options(
                    Some(host),
                    Some(target),
                    req_val,
                    true,
                    false,
                    false,
                )
                .expect_err(&format!(
                    "R9-Pol-M8 relaxed validate_request_json_with_options must reject {label}"
                ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }
        // Turn-1 attested warmup `previous_response_id` STILL passes when `allow_attested_warmup_prev_id == true`!
        let attested_warmup_followup = serde_json::json!({
            "type": "response.create",
            "model": "gpt-6.2-astra",
            "reasoning": {"effort": "high"},
            "previous_response_id": "resp_warmup_1",
            "input": [{"role": "user", "content": "hi"}]
        });
        relaxed
            .validate_request_json_with_options(
                Some("chatgpt.com"),
                Some("/backend-api/codex/responses"),
                &attested_warmup_followup,
                true,
                false,
                true,
            )
            .expect("R9-Pol-M8 attested warmup previous_response_id must still pass");
    }

    #[test]
    fn test_r10_h1_through_h7_hint_compaction_family_custom_events_output_role_and_anth_sse() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = frontier.clone().with_allow_output_forcing(true);

        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();
        let chat_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let chat_n2_req = relaxed
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","n":2,"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let anth_req = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let anth_compat_req = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let gemini_native_req = frontier
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                br#"{"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            )
            .unwrap();
        let gemini_compat_req = frontier
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                br#"{"model":"gemini-4-neon","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let cloudcode_claude_req = frontier
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                br#"{"model":"claude-opus-5-5","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingBudget":16000}}}}"#,
            )
            .unwrap();

        // 1. [R10-Pol-H1] `response_model_hint` NEVER satisfies allowlist without authoritative
        //    model evidence, and conflicts against authoritative body model are rejected!
        let resp_no_model = br#"{"id":"r1","object":"response","status":"completed","reasoning":{"effort":"high"},"output_text":"ok"}"#;
        let err = frontier
            .validate_response_with_status(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                resp_no_model,
                Some("gpt-6.2-astra"),
            )
            .expect_err("R10-Pol-H1 hint must NOT satisfy allowlist when body omits authoritative model");
        assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");

        let resp_with_auth_model = br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output_text":"ok"}"#;
        let err_conflict = frontier
            .validate_response_with_status(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                resp_with_auth_model,
                Some("gpt-5-mini"),
            )
            .expect_err("R10-Pol-H1 conflicting response_model_hint must be rejected");
        assert!(
            err_conflict.to_string().contains("conflicts with response model hint"),
            "got: {err_conflict:#}"
        );
        frontier
            .validate_response_with_status(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                resp_with_auth_model,
                Some("gpt-6.2-astra"),
            )
            .expect("R10-Pol-H1 matching hint with authoritative body model must pass");

        // 2. [R10-Pol-H2] Unconditional Turn-1 compaction-item rejection even when
        //    `allow_output_forcing == true`!
        for (label, item) in [
            (
                "typed compaction item",
                serde_json::json!({"type": "compaction", "encrypted_content": "gAAAA_opaque"}),
            ),
            (
                "typed compaction_summary item",
                serde_json::json!({"type": "compaction_summary", "encrypted_content": "gAAAA_opaque"}),
            ),
            (
                "Turn-1 encrypted_content on user message",
                serde_json::json!({"type": "message", "role": "user", "content": "hi", "encrypted_content": "gAAAA_opaque"}),
            ),
            (
                "Turn-1 encrypted_content on reasoning item",
                serde_json::json!({"type": "reasoning", "summary": [], "encrypted_content": "gAAAA_opaque"}),
            ),
        ] {
            let req_val = serde_json::json!({
                "model": "gpt-6.2-astra",
                "reasoning": {"effort": "high"},
                "input": [item, {"role": "user", "content": "hi"}]
            });
            assert!(
                find_first_turn_opaque_server_state(&req_val, false).is_some(),
                "R10-Pol-H2 find_first_turn_opaque_server_state must catch {label}"
            );
            let err = relaxed
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/responses"),
                    &req_val,
                    true,
                    false,
                    false,
                )
                .expect_err(&format!(
                    "R10-Pol-H2 relaxed policy MUST reject Turn-1 {label}"
                ));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // 3. [R10-Pol-H3] Response wire family MUST match expected request API family!
        assert_eq!(
            codex_req.expected_response_family,
            Some(RequestResponseFamily::OpenAiResponses)
        );
        assert_eq!(
            chat_req.expected_response_family,
            Some(RequestResponseFamily::OpenAiChatCompletions)
        );
        assert_eq!(
            anth_req.expected_response_family,
            Some(RequestResponseFamily::AnthropicMessages)
        );
        assert_eq!(
            anth_compat_req.expected_response_family,
            Some(RequestResponseFamily::OpenAiChatCompletions)
        );
        assert_eq!(
            gemini_native_req.expected_response_family,
            Some(RequestResponseFamily::GoogleGenerateContent)
        );
        assert_eq!(
            gemini_compat_req.expected_response_family,
            Some(RequestResponseFamily::OpenAiChatCompletions)
        );
        assert_eq!(
            cloudcode_claude_req.expected_response_family,
            Some(RequestResponseFamily::GoogleGenerateContent)
        );

        let valid_openai_resp = br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}"#;
        let valid_chat_resp = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        let valid_text_comp_resp = br#"{"id":"cmpl-1","object":"text_completion","model":"gpt-6.2-astra","choices":[{"index":0,"text":"ok","finish_reason":"stop"}]}"#;
        let valid_anth_msg_resp = br#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}]}"#;
        let valid_anth_compat_chat = br#"{"id":"chatcmpl-a1","object":"chat.completion","model":"claude-opus-5-5","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        let valid_gemini_resp = br#"{"modelVersion":"gemini-4-neon","candidates":[{"index":0,"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#;
        let valid_gemini_compat_chat = br#"{"id":"chatcmpl-g1","object":"chat.completion","model":"gemini-4-neon","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        let valid_cloudcode_claude_resp = br#"{"response":{"modelVersion":"claude-opus-5-5","candidates":[{"index":0,"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}}"#;

        // Cross-family mismatches MUST FAIL!
        for (label, pol, rinfo, body) in [
            (
                "Chat n=2 satisfied by OpenAI Responses object",
                &relaxed,
                &chat_n2_req,
                valid_openai_resp.as_slice(),
            ),
            (
                "Chat n=1 satisfied by OpenAI Responses object",
                &frontier,
                &chat_req,
                valid_openai_resp.as_slice(),
            ),
            (
                "Chat request satisfied by legacy text_completion",
                &frontier,
                &chat_req,
                valid_text_comp_resp.as_slice(),
            ),
            (
                "Responses request satisfied by Chat completion",
                &frontier,
                &codex_req,
                valid_chat_resp.as_slice(),
            ),
            (
                "Anthropic OpenAI-compat satisfied by Anthropic Messages object",
                &frontier,
                &anth_compat_req,
                valid_anth_msg_resp.as_slice(),
            ),
            (
                "Anthropic Messages request satisfied by OpenAI Chat object",
                &frontier,
                &anth_req,
                valid_anth_compat_chat.as_slice(),
            ),
            (
                "Google OpenAI-compat satisfied by native Gemini candidates",
                &frontier,
                &gemini_compat_req,
                valid_gemini_resp.as_slice(),
            ),
            (
                "Native Gemini request satisfied by OpenAI Chat object",
                &frontier,
                &gemini_native_req,
                valid_gemini_compat_chat.as_slice(),
            ),
            (
                "CloudCode Claude request satisfied by Anthropic Messages object",
                &frontier,
                &cloudcode_claude_req,
                valid_anth_msg_resp.as_slice(),
            ),
        ] {
            let err = pol
                .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                .expect_err(&format!("R10-Pol-H3 must reject cross-family: {label}"));
            assert!(err.to_string().contains("POLICY_REJECTED"), "got: {err:#}");
        }

        // Matching families PASS!
        for (label, rinfo, body) in [
            ("Responses -> Responses", &codex_req, valid_openai_resp.as_slice()),
            ("Chat -> Chat", &chat_req, valid_chat_resp.as_slice()),
            ("Anthropic -> Anthropic", &anth_req, valid_anth_msg_resp.as_slice()),
            (
                "Anthropic OpenAI-compat -> Chat",
                &anth_compat_req,
                valid_anth_compat_chat.as_slice(),
            ),
            ("Gemini native -> Gemini", &gemini_native_req, valid_gemini_resp.as_slice()),
            (
                "Gemini OpenAI-compat -> Chat",
                &gemini_compat_req,
                valid_gemini_compat_chat.as_slice(),
            ),
            (
                "CloudCode Claude -> Gemini",
                &cloudcode_claude_req,
                valid_cloudcode_claude_resp.as_slice(),
            ),
        ] {
            frontier
                .validate_response_with_status(rinfo, Some("HTTP/1.1 200 OK"), body, None)
                .expect(&format!("R10-Pol-H3 matching family {label} must pass"));
        }

        // 4. [R10-Pol-H4] Unrecognized/custom events MUST NOT complete unfinished responses,
        //    while STILL scanned for negative evidence!
        let custom_clears_pending_resp = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: custom.telemetry\n",
            "data: {\"type\":\"custom.telemetry\",\"response_id\":\"r1\",\"status\":\"completed\"}\n\n"
        );
        assert!(
            extract_response_model_and_effort(custom_clears_pending_resp.as_bytes())
                .has_error_or_incomplete
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    custom_clears_pending_resp.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R10-Pol-H4 custom event with status=completed must not clear pending Responses status"
        );

        let custom_finishes_chat = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"part\"},\"finish_reason\":null}]}\n\n",
            "event: custom.telemetry\n",
            "data: {\"type\":\"custom.telemetry\",\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"finish_reason\":\"stop\"}]}\n\n"
        );
        assert!(
            extract_response_model_and_effort(custom_finishes_chat.as_bytes())
                .has_error_or_incomplete
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &chat_req,
                    Some("HTTP/1.1 200 OK"),
                    custom_finishes_chat.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R10-Pol-H4 custom event must NOT credit Chat finished_chat_choice_mask"
        );

        let custom_finishes_gemini = concat!(
            "data: {\"response\":{\"responseId\":\"g1\",\"modelVersion\":\"gemini-4-neon\",\"candidates\":[{\"index\":0,\"content\":{\"parts\":[{\"text\":\"part\"}]}}]}}\n\n",
            "event: custom.telemetry\n",
            "data: {\"type\":\"custom.telemetry\",\"responseId\":\"g1\",\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\"}]}\n\n"
        );
        assert!(
            extract_response_model_and_effort(custom_finishes_gemini.as_bytes())
                .has_error_or_incomplete
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &gemini_native_req,
                    Some("HTTP/1.1 200 OK"),
                    custom_finishes_gemini.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R10-Pol-H4 custom event must NOT credit Gemini finished_google_candidate_mask"
        );

        // Negative evidence on custom event AFTER clean completion STILL caught!
        let custom_neg_chat = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "event: custom.telemetry\n",
            "data: {\"type\":\"custom.telemetry\",\"choices\":[{\"index\":0,\"finish_reason\":\"content_filter\"}]}\n\n"
        );
        assert!(
            extract_response_model_and_effort(custom_neg_chat.as_bytes()).has_error_or_incomplete,
            "R10-Pol-H4 negative finish_reason on custom event must still be rejected"
        );

        // 5. [R10-Pol-H5] Reject empty `{}` and metadata-only objects in OpenAI `output` arrays!
        for (label, body) in [
            (
                "response.completed with output: [{}]",
                br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{}]}}"#.as_slice(),
            ),
            (
                "response.done with output: [{}, {}]",
                br#"{"type":"response.done","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{},{}]}}"#,
            ),
            (
                "standalone object=response with metadata-only output item",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"foo":"bar"}]}"#,
            ),
            (
                "depth-1 /response with output: [{\"type\":\"message\"}] missing content",
                br#"{"response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message"}]}}"#,
            ),
            (
                "standalone response with user-role message output item",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"user","content":[{"type":"output_text","text":"fake"}]}]}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R10-Pol-H5 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        ResponseBodyFraming::Auto,
                        false,
                    )
                    .is_err(),
                "R10-Pol-H5 validate must reject {label}"
            );
            // Even warmup flag rejects non-empty invalid `{}` output items!
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("WS 101 Switching Protocols (response.completed)"),
                        body,
                        None,
                        ResponseBodyFraming::Auto,
                        true,
                    )
                    .is_err(),
                "R10-Pol-H5 warmup must also reject non-empty invalid output item {label}"
            );
        }
        // Legitimate OpenAI tool-call output items still pass!
        for valid_tool_out in [
            br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"function_call","call_id":"c1","name":"ls","arguments":"{}"}]}}"#.as_slice(),
            br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"shell_call","call_id":"c2","action":{"command":["echo","hi"]}}]}}"#,
            br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"apply_patch_call","call_id":"c3","operation":{"type":"update_file"}}]}}"#,
        ] {
            frontier
                .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), valid_tool_out, None)
                .expect("R10-Pol-H5 valid provider output item must pass");
        }

        // 6. [R10-Pol-H6] Reject explicitly non-assistant role on Anthropic messages!
        for (label, body) in [
            (
                "Anthropic type=message with role=user and stop_reason=end_turn",
                br#"{"id":"msg_1","type":"message","role":"user","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"spoofed"}]}"#.as_slice(),
            ),
            (
                "Anthropic type=message with role=system",
                br#"{"id":"msg_1","type":"message","role":"system","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"spoofed"}]}"#,
            ),
            (
                "Untyped Anthropic message with role=user and stop_reason=end_turn",
                br#"{"role":"user","model":"claude-opus-5-5","stop_reason":"end_turn"}"#,
            ),
            (
                "Anthropic SSE message_start with message.role=user",
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"role\":\"user\",\"model\":\"claude-opus-5-5\"}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes(),
            ),
        ] {
            let ext = extract_response_model_and_effort(body);
            assert!(
                ext.has_error_or_incomplete && ext.raw_model.is_none(),
                "R10-Pol-H6 must reject {label} without crediting model, got: {ext:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status(&anth_req, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R10-Pol-H6 validate must reject {label}"
            );
        }

        // 7. [R10-Pol-H7] Restrict standalone Anthropic final `message` completion to non-SSE framing!
        for (label, body) in [
            (
                "SSE standalone type=message without message_start",
                b"data: {\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\",\"stop_reason\":\"end_turn\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}\n\n".as_slice(),
            ),
            (
                "SSE event: message with standalone type=message",
                b"event: message\ndata: {\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\",\"stop_reason\":\"end_turn\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}\n\n",
            ),
            (
                "SSE untyped stop_reason message without message_start",
                b"data: {\"model\":\"claude-opus-5-5\",\"stop_reason\":\"end_turn\"}\n\n",
            ),
        ] {
            let ext = extract_response_model_and_effort_with_options(
                body,
                ResponseBodyFraming::Sse,
                false,
            );
            assert!(
                ext.has_error_or_incomplete,
                "R10-Pol-H7 extract must reject {label}, got: {ext:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &anth_req,
                        Some("HTTP/1.1 200 OK"),
                        body,
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R10-Pol-H7 validate must reject {label}"
            );
        }
        // Non-SSE JSON standalone Anthropic `message` STILL passes!
        frontier
            .validate_response_with_status_and_framing(
                &anth_req,
                Some("HTTP/1.1 200 OK"),
                valid_anth_msg_resp,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("R10-Pol-H7 non-SSE JSON Anthropic message must still pass");
    }

    #[test]
    fn test_r10_m1_through_m7_l1_and_shared_public_apis() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let relaxed = frontier.clone().with_allow_output_forcing(true);

        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();
        let chat_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let anth_req = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();

        // 1. [R10-Pol-M1] Empty / whitespace-only SSE `data:` under `event: message_stop` MUST FAIL!
        for (label, stop_block) in [
            ("empty data: line", "event: message_stop\ndata:\n\n"),
            ("whitespace-only data: line", "event: message_stop\ndata:    \t  \n\n"),
            ("bare data line", "event: message_stop\ndata\n\n"),
        ] {
            let sse = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_1\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\"}}}}\n\n\
                 event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}}}}\n\n\
                 {stop_block}"
            );
            assert!(
                extract_response_model_and_effort_with_options(
                    sse.as_bytes(),
                    ResponseBodyFraming::Sse,
                    false,
                )
                .has_error_or_incomplete,
                "R10-Pol-M1 extract must reject message_stop with {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &anth_req,
                        Some("HTTP/1.1 200 OK"),
                        sse.as_bytes(),
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R10-Pol-M1 validate must reject message_stop with {label}"
            );
        }

        // 2. [R10-Pol-M2] Undispatched trailing EOF SSE block retains pending `event:` name for
        //    negative error/refusal checks after clean termination while withholding completion!
        let clean_prefix = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"in_progress\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
        );
        for (label, trailing) in [
            ("undispatched event: error", "event: error\ndata: {\"message\":\"late failure\"}"),
            (
                "undispatched event: response.failed",
                "event: response.failed\ndata: {\"message\":\"failed\"}",
            ),
            (
                "undispatched event: response.refusal.done",
                "event: response.refusal.done\ndata: {\"refusal\":\"I cannot do that\"}",
            ),
            (
                "undispatched event: response.refusal.delta",
                "event: response.refusal.delta\ndata: {\"delta\":\"Refused\"}",
            ),
        ] {
            let body = format!("{clean_prefix}{trailing}");
            let ext = extract_response_model_and_effort_with_options(
                body.as_bytes(),
                ResponseBodyFraming::Sse,
                false,
            );
            assert!(
                ext.has_error_or_incomplete,
                "R10-Pol-M2 extract must catch {label} at EOF, got: {ext:?}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        body.as_bytes(),
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R10-Pol-M2 validate must reject {label} at EOF"
            );
        }
        // Undispatched `event: message_stop` at EOF still does NOT credit completion!
        let undispatched_anth_stop = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}"
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &anth_req,
                    Some("HTTP/1.1 200 OK"),
                    undispatched_anth_stop.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R10-Pol-M2 undispatched EOF message_stop MUST NOT credit completion"
        );

        // 3. [R10-Pol-M3] Scope `extract_expected_choice_count` strictly to endpoint-honored fields!
        let chat_off_scope_req = relaxed
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","reasoning_effort":"high","request":{"n":3},"generationConfig":{"candidateCount":4},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        assert_eq!(
            chat_off_scope_req.expected_choice_count,
            Some(1),
            "R10-Pol-M3 off-scope /request/n and candidateCount must not override Chat default n=1"
        );
        let single_chat_resp = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;
        relaxed
            .validate_response_with_status(
                &chat_off_scope_req,
                Some("HTTP/1.1 200 OK"),
                single_chat_resp,
                None,
            )
            .expect("R10-Pol-M3 valid single-choice Chat response must pass when /n omitted and /request/n=3");

        let cloudcode_off_scope = relaxed
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                br#"{"model":"gemini-4-neon","n":5,"generationConfig":{"candidateCount":4},"request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            )
            .unwrap();
        assert_eq!(
            cloudcode_off_scope.expected_choice_count,
            Some(1),
            "R10-Pol-M3 CloudCode must ignore top-level /n and /generationConfig/candidateCount"
        );

        let cloudcode_on_scope = relaxed
            .validate_request_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                br#"{"model":"gemini-4-neon","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"candidateCount":2,"thinkingConfig":{"thinkingLevel":"HIGH"}}}}"#,
            )
            .unwrap();
        assert_eq!(cloudcode_on_scope.expected_choice_count, Some(2));

        let gemini_native_on_scope = relaxed
            .validate_request_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/models/gemini-4-neon:generateContent"),
                br#"{"n":5,"generationConfig":{"candidateCount":2,"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
            )
            .unwrap();
        assert_eq!(gemini_native_on_scope.expected_choice_count, Some(2));

        // 4. [R10-Pol-M4] Reject malformed explicit JSON `"type"` discriminators BEFORE untyped fallback!
        for (label, body) in [
            (
                "numeric JSON type on Chat object",
                br#"{"type":123,"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#.as_slice(),
            ),
            (
                "empty string JSON type on Responses object",
                br#"{"type":"","id":"r1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output_text":"ok"}"#,
            ),
            (
                "blank whitespace JSON type on Anthropic object",
                br#"{"type":"   ","id":"msg_1","role":"assistant","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}]}"#,
            ),
            (
                "null JSON type on Gemini object",
                br#"{"type":null,"modelVersion":"gemini-4-neon","candidates":[{"index":0,"finishReason":"STOP"}]}"#,
            ),
        ] {
            let ext = extract_response_model_and_effort(body);
            assert!(
                ext.has_error_or_incomplete
                    && ext.raw_model.is_none()
                    && ext
                        .error_reason
                        .as_deref()
                        .is_some_and(|r| r.contains("malformed JSON \"type\"")),
                "R10-Pol-M4 must reject {label} without falling back to untyped recognition, got: {ext:?}"
            );
        }

        // 5. [R10-Pol-M5] Validate supplied terminal Responses `status`!
        for (label, body) in [
            (
                "response.completed with unknown status=\"weird\"",
                br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":"weird","reasoning":{"effort":"high"},"output_text":"ok"}}"#.as_slice(),
            ),
            (
                "response.completed with non-string status=123",
                br#"{"type":"response.completed","response":{"id":"r1","model":"gpt-6.2-astra","status":123,"reasoning":{"effort":"high"},"output_text":"ok"}}"#,
            ),
            (
                "response.done with blank status=\"\"",
                br#"{"type":"response.done","response":{"id":"r1","model":"gpt-6.2-astra","status":"","reasoning":{"effort":"high"},"output_text":"ok"}}"#,
            ),
            (
                "non-streaming object=response with unknown status=\"weird\"",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":"weird","reasoning":{"effort":"high"},"output_text":"ok"}"#,
            ),
            (
                "non-streaming object=response with boolean status=true",
                br#"{"id":"r1","object":"response","model":"gpt-6.2-astra","status":true,"reasoning":{"effort":"high"},"output_text":"ok"}"#,
            ),
        ] {
            assert!(
                extract_response_model_and_effort(body).has_error_or_incomplete,
                "R10-Pol-M5 extract must reject {label}"
            );
            assert!(
                frontier
                    .validate_response_with_status(&codex_req, Some("HTTP/1.1 200 OK"), body, None)
                    .is_err(),
                "R10-Pol-M5 validate must reject {label}"
            );
        }

        // 6. [R10-Pol-M6] Separate authoritative `echoed_effort` from downgrade-tracking min effort!
        let telemetry_effort_high = concat!(
            "event: custom.telemetry\n",
            "data: {\"type\":\"custom.telemetry\",\"reasoning\":{\"effort\":\"high\"}}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let ext_tel_high = extract_response_model_and_effort_with_options(
            telemetry_effort_high.as_bytes(),
            ResponseBodyFraming::Sse,
            false,
        );
        assert!(!ext_tel_high.has_error_or_incomplete);
        assert_eq!(
            ext_tel_high.echoed_effort, None,
            "R10-Pol-M6 custom telemetry event MUST NOT populate authoritative echoed_effort"
        );
        let val_tel_high = frontier
            .validate_response_with_status_and_framing(
                &chat_req,
                Some("HTTP/1.1 200 OK"),
                telemetry_effort_high.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("R10-Pol-M6 healthy Chat stream with benign high telemetry passes with echoed_effort=None");
        assert_eq!(val_tel_high.echoed_effort, None);

        // Downgrade inside custom telemetry STILL rejected!
        let telemetry_effort_low = concat!(
            "event: custom.telemetry\n",
            "data: {\"type\":\"custom.telemetry\",\"reasoning\":{\"effort\":\"low\"}}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &chat_req,
                    Some("HTTP/1.1 200 OK"),
                    telemetry_effort_low.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R10-Pol-M6 low effort on custom telemetry must still trigger downgrade rejection"
        );

        // 7. [R10-Pol-M7] Legacy `/v1/completions`, `/completions`, `/v1/complete` & endpoint-aware `/prompt`!
        assert!(is_supported_generation_path_for_host(
            "api.openai.com",
            "/v1/completions"
        ));
        assert!(is_supported_generation_path_for_host(
            "api.openai.com",
            "/completions"
        ));
        assert!(is_supported_generation_path_for_host(
            "api.anthropic.com",
            "/v1/complete"
        ));
        assert!(!is_supported_generation_path_for_host(
            "api.anthropic.com",
            "/v1/completions"
        ));
        assert!(!is_supported_generation_path_for_host(
            "api.openai.com",
            "/v1/complete"
        ));

        let model_only_oai = ModelPolicy {
            allowed_models: vec!["gpt-6.2-astra".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };
        let model_only_anth = ModelPolicy {
            allowed_models: vec!["claude-opus-5-5".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };
        // Literal string & literal string/token-ID array `/prompt` ALLOWED on legacy completions Turn 1!
        for ok_prompt in [
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "Write a haiku"}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": ["part 1", "part 2"]}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": [101, 202, 303]}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": [[101, 202]]}),
        ] {
            let info = model_only_oai
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/completions"),
                    &ok_prompt,
                    true,
                    false,
                    false,
                )
                .expect("R10-Pol-M7 literal /prompt on /v1/completions Turn 1 must pass");
            assert_eq!(
                info.expected_response_family,
                Some(RequestResponseFamily::OpenAiTextCompletions)
            );
        }
        model_only_anth
            .validate_request_json_with_options(
                Some("api.anthropic.com"),
                Some("/v1/complete"),
                &serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: hi\n\nAssistant:"}),
                true,
                false,
                false,
            )
            .expect("R10-Pol-M7 literal /prompt on api.anthropic.com/v1/complete Turn 1 must pass");

        // Stored-prompt object `{"id": ...}` on `/v1/completions`, `/request/prompt`, and literal
        // `/prompt` on non-legacy routes (`/v1/responses`, `/v1/chat/completions`, `/v1/messages`)
        // MUST STILL BE REJECTED!
        assert!(
            model_only_oai
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/completions"),
                    &serde_json::json!({"model": "gpt-6.2-astra", "prompt": {"id": "pmpt_123"}}),
                    true,
                    false,
                    false,
                )
                .is_err(),
            "R10-Pol-M7 stored-prompt object on /v1/completions must be rejected"
        );
        assert!(
            model_only_oai
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/responses"),
                    &serde_json::json!({"model": "gpt-6.2-astra", "prompt": "literal"}),
                    true,
                    false,
                    false,
                )
                .is_err(),
            "R10-Pol-M7 literal /prompt on /v1/responses must be rejected"
        );
        assert!(
            model_only_oai
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/completions"),
                    &serde_json::json!({"model": "gpt-6.2-astra", "request": {"prompt": "nested"}}),
                    true,
                    false,
                    false,
                )
                .is_err(),
            "R10-Pol-M7 /request/prompt must always be rejected even on /v1/completions"
        );

        // 8. [R10-Pol-L1] Accurate container-reuse pointer reporting!
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"container": "cntr_1"}),
                false
            ),
            Some("/container")
        );
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"container": {"id": "cntr_1"}}),
                false
            ),
            Some("/container/id")
        );
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"container": {"container_id": "cntr_2"}}),
                false
            ),
            Some("/container/container_id")
        );
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"container": {"containerId": "cntr_3"}}),
                false
            ),
            Some("/container/containerId")
        );
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"request": {"container": {"container_id": "cntr_4"}}}),
                false
            ),
            Some("/request/container/container_id")
        );
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"request": {"container": {"containerId": "cntr_5"}}}),
                false
            ),
            Some("/request/container/containerId")
        );
        assert_eq!(
            find_first_turn_server_continuation(
                &serde_json::json!({"tools": [{"type": "code_interpreter", "container": {"container_id": "cntr_6"}}]}),
                false
            ),
            Some("/tools/container/container_id")
        );

        // 9. Cross-module shared public APIs:
        //    - `extract_response_model_and_effort_for_request` + `model_conflict`
        let two_choice_chat = br#"{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"assistant","content":"a"},"finish_reason":"stop"},{"index":1,"message":{"role":"assistant","content":"b"},"finish_reason":"stop"}]}"#;
        assert!(
            !extract_response_model_and_effort_for_request(
                two_choice_chat,
                ResponseBodyFraming::Json,
                Some(2),
                false,
            )
            .has_error_or_incomplete
        );
        assert!(
            extract_response_model_and_effort_for_request(
                two_choice_chat,
                ResponseBodyFraming::Json,
                Some(1),
                false,
            )
            .has_error_or_incomplete
        );
        let swapped_stream = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
        );
        let conflict_info = extract_response_model_and_effort_for_request(
            swapped_stream.as_bytes(),
            ResponseBodyFraming::Sse,
            Some(1),
            false,
        );
        assert!(conflict_info.has_error_or_incomplete);
        assert!(conflict_info.model_conflict.is_some());

        //    - `looks_like_sse_stream_text`
        assert!(looks_like_sse_stream_text(": keep-alive\n\ndata: {}\n\n"));
        assert!(looks_like_sse_stream_text("\u{feff}data: {\"ok\":1}\n\n"));
        assert!(looks_like_sse_stream_text("\r\n\nid: 1\nretry: 3000\nevent: message_start\ndata: {}\n\n"));
        assert!(!looks_like_sse_stream_text("\u{feff}\u{feff}data: {}\n\n"));
        assert!(!looks_like_sse_stream_text("  data: {\"indented\":true}\n\n"));
        assert!(!looks_like_sse_stream_text("{\"id\":\"1\"}\n{\"id\":\"2\"}\n"));
        assert!(!looks_like_sse_stream_text("   \n\t\n"));

        //    - `for_each_policy_event_json`
        let sse_sample = concat!(
            "\u{feff}: preamble\n",
            "  data: {\"ignored_indented\":true}\n\n",
            "data: {\"id\":\"e1\"}\n\n",
            "data: {\"id\":\"e2\"}\n   \ndata: {\"broken_no_empty_line\":true}\n\n",
            "data: [{\"array_rejected\":true}]\n\n",
            "data: {\"undispatched_eof\":true}"
        );
        let mut sse_ids: Vec<String> = Vec::new();
        for_each_policy_event_json(sse_sample.as_bytes(), ResponseBodyFraming::Sse, |v| {
            if let Some(id) = v.get("id").and_then(Value::as_str) {
                sse_ids.push(id.to_string());
            } else {
                sse_ids.push("UNEXPECTED".to_string());
            }
        });
        assert_eq!(sse_ids, vec!["e1".to_string()]);

        let ndjson_sample = "\u{feff}{\"id\":\"n1\"}\r\n{\"id\":\"n2\"}\r{\"id\":\"n3\"}\n{\"id\":\"n4\"}\n";
        let mut ndjson_ids: Vec<String> = Vec::new();
        for_each_policy_event_json(ndjson_sample.as_bytes(), ResponseBodyFraming::Ndjson, |v| {
            if let Some(id) = v.get("id").and_then(Value::as_str) {
                ndjson_ids.push(id.to_string());
            }
        });
        assert_eq!(ndjson_ids, vec!["n1".to_string(), "n4".to_string()]);

        //    - `pub fn extract_google_url_path_model`
        assert_eq!(
            extract_google_url_path_model("/v1beta/models/gemini-4-neon:streamGenerateContent")
                .unwrap(),
            "gemini-4-neon"
        );
        assert!(extract_google_url_path_model("/v1beta/tunedModels/foo:generateContent").is_err());
        assert!(extract_google_url_path_model("/v1beta/models/gemini-4-neon:countTokens").is_err());
    }

    #[test]
    fn test_r11_h1_terminal_event_must_itself_be_recognized_generation_envelope() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let claude_req = frontier
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();

        // Valid Anthropic SSE message_stop (no `object` field) continues to pass.
        for valid_stop in [
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            "event: message_stop\ndata: {}\n\n",
        ] {
            let sse = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}}}\n\n\
                 event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}}}}\n\n\
                 {valid_stop}"
            );
            frontier
                .validate_response_with_status_and_framing(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    sse.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .expect("valid Anthropic message_stop without object field must pass");
        }

        // Spoofed Anthropic message_stop carrying disallowed `object: "list"` or cross-protocol
        // `object: "response"` MUST be rejected even when earlier events established generation!
        for bad_stop in [
            "event: message_stop\ndata: {\"type\":\"message_stop\",\"object\":\"list\"}\n\n",
            "event: message_stop\ndata: {\"object\":\"list\"}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\",\"object\":\"response\"}\n\n",
        ] {
            let sse = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\"}}}}\n\n\
                 event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}}}}\n\n\
                 {bad_stop}"
            );
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &claude_req,
                        Some("HTTP/1.1 200 OK"),
                        sse.as_bytes(),
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R11-H1 spoofed Anthropic message_stop must be rejected: {bad_stop}"
            );
        }

        // Spoofed OpenAI response.completed / response.done carrying `object: "list"` after a valid
        // `response.created` MUST be rejected!
        for bad_completed in [
            concat!(
                "event: response.created\n",
                "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                "event: response.completed\n",
                "data: {\"type\":\"response.completed\",\"object\":\"list\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
            ),
            concat!(
                "event: response.created\n",
                "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}\n\n",
                "event: response.done\n",
                "data: {\"type\":\"response.done\",\"object\":\"chat.completion\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"ok\"}}\n\n"
            ),
        ] {
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        bad_completed.as_bytes(),
                        None,
                        ResponseBodyFraming::Sse,
                        false,
                    )
                    .is_err(),
                "R11-H1 spoofed OpenAI terminal event must be rejected"
            );
        }

        // Standalone Anthropic message carrying `object: "list"` must be rejected.
        let bad_anth_json = br#"{"type":"message","object":"list","role":"assistant","model":"claude-opus-5-5","stop_reason":"end_turn","content":[{"type":"text","text":"hi"}]}"#;
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &claude_req,
                    Some("HTTP/1.1 200 OK"),
                    bad_anth_json,
                    None,
                    ResponseBodyFraming::Json,
                    false,
                )
                .is_err()
        );
    }

    #[test]
    fn test_r11_h2_tightened_openai_response_output_items() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();

        let bad_items = [
            serde_json::json!({"type": "message", "role": "assistant", "content": [{}]}),
            serde_json::json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]}),
            serde_json::json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}, {}]}),
            serde_json::json!({"type": "function_call"}),
            serde_json::json!({"type": "function_call", "name": "ls", "call_id": "c1"}),
            serde_json::json!({"type": "function_call", "name": "ls", "call_id": "c1", "arguments": 123}),
            serde_json::json!({"type": "custom_tool_call", "name": "patch", "call_id": "c1"}),
            serde_json::json!({"type": "reasoning"}),
            serde_json::json!({"type": "reasoning", "summary": []}),
            serde_json::json!({"type": "code_interpreter_call"}),
            serde_json::json!({"type": "file_search_call", "queries": []}),
            serde_json::json!({"type": "web_search_call"}),
            serde_json::json!({"type": "computer_call", "call_id": "c1"}),
            serde_json::json!({"type": "local_shell_call", "call_id": "c1", "action": {}}),
            serde_json::json!({"type": "shell_call", "call_id": "c1"}),
            serde_json::json!({"type": "apply_patch_call", "call_id": "c1", "operation": {}}),
            serde_json::json!({"type": "mcp_call", "name": "search"}),
            serde_json::json!({"type": "mcp_approval_request", "name": "run"}),
            serde_json::json!({"type": "image_generation_call", "result": ""}),
            serde_json::json!({"type": "mcp_list_tools"}),
            serde_json::json!({"type": "tool_search_call"}),
        ];
        for item in bad_items {
            assert!(
                !is_valid_openai_response_output_item(&item),
                "R11-H2 must reject empty/incomplete item: {item}"
            );
            let resp = serde_json::to_vec(&serde_json::json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_bad",
                    "model": "gpt-6.2-astra",
                    "status": "completed",
                    "reasoning": {"effort": "high"},
                    "output": [item]
                }
            }))
            .unwrap();
            assert!(
                frontier
                    .validate_response_with_status_and_framing(
                        &codex_req,
                        Some("HTTP/1.1 200 OK"),
                        &resp,
                        None,
                        ResponseBodyFraming::Json,
                        false,
                    )
                    .is_err(),
                "R11-H2 response with invalid output item must fail"
            );
        }

        let good_items = [
            serde_json::json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]}),
            serde_json::json!({"type": "message", "role": "assistant", "content": "hello"}),
            serde_json::json!({"type": "function_call", "name": "ls", "call_id": "c1", "arguments": "{}"}),
            serde_json::json!({"type": "custom_tool_call", "name": "apply_patch", "call_id": "c2", "input": "*** Begin Patch"}),
            serde_json::json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "step 1"}]}),
            serde_json::json!({"type": "reasoning", "summary": [], "encrypted_content": "gAAA_enc"}),
            serde_json::json!({"type": "code_interpreter_call", "code": "print(1)"}),
            serde_json::json!({"type": "file_search_call", "queries": ["auth"]}),
            serde_json::json!({"type": "web_search_call", "action": {"type": "search", "query": "rust"}}),
            serde_json::json!({"type": "computer_call", "call_id": "c3", "action": {"type": "click", "x": 1, "y": 2}}),
            serde_json::json!({"type": "local_shell_call", "call_id": "c4", "action": {"type": "exec", "command": ["ls"]}}),
            serde_json::json!({"type": "shell_call", "call_id": "c5", "action": {"command": ["echo", "hi"]}}),
            serde_json::json!({"type": "apply_patch_call", "call_id": "c6", "operation": {"type": "update_file"}}),
            serde_json::json!({"type": "mcp_call", "name": "get_issue", "arguments": "{\"id\":1}"}),
            serde_json::json!({"type": "mcp_approval_request", "name": "deploy", "arguments": "{}"}),
            serde_json::json!({"type": "image_generation_call", "result": "base64pngdata"}),
        ];
        for item in good_items {
            assert!(
                is_valid_openai_response_output_item(&item),
                "R11-H2 must accept valid item: {item}"
            );
        }

        // Live Codex compatibility: empty-summary reasoning alongside valid assistant message passes,
        // and attested empty-output warmup (`allow_empty_warmup_output == true`) passes.
        let codex_mixed = br#"{"type":"response.completed","response":{"id":"resp_ok","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"reasoning","id":"rs_1","summary":[]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done"}]}]}}"#;
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                codex_mixed,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("live Codex reasoning + message output must pass");
        let codex_warmup = br#"{"type":"response.completed","response":{"id":"resp_w","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[]}}"#;
        frontier
            .validate_response_with_status_and_framing(
                &codex_req,
                Some("HTTP/1.1 200 OK"),
                codex_warmup,
                None,
                ResponseBodyFraming::Json,
                true,
            )
            .expect("attested Codex empty-output warmup must pass");
    }

    #[test]
    fn test_r11_h3_expected_family_extractor_and_resolver() {
        let responses_body = br#"{"id":"resp_1","object":"response","model":"gpt-6.2-astra","status":"completed","reasoning":{"effort":"high"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}"#;
        // Mismatched Chat family fails even when Responses object is otherwise valid.
        let mismatch = extract_response_model_and_effort_for_request_with_family(
            responses_body,
            ResponseBodyFraming::Json,
            Some(2),
            false,
            Some(RequestResponseFamily::OpenAiChatCompletions),
        );
        assert!(mismatch.has_error_or_incomplete);
        assert!(
            mismatch
                .error_reason
                .as_deref()
                .is_some_and(|r| r.contains("OpenAiChatCompletions")),
            "unexpected reason: {:?}",
            mismatch.error_reason
        );

        // Matching OpenAiResponses family passes.
        let matched = extract_response_model_and_effort_for_request_with_family(
            responses_body,
            ResponseBodyFraming::Json,
            None,
            false,
            Some(RequestResponseFamily::OpenAiResponses),
        );
        assert!(!matched.has_error_or_incomplete);
        assert_eq!(matched.canonical_model.as_deref(), Some("gpt-6.2-astra"));

        // Endpoint family resolver covers every provider family and rejects malformed targets.
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                None,
            ),
            Some(RequestResponseFamily::OpenAiResponses)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                None,
            ),
            Some(RequestResponseFamily::OpenAiChatCompletions)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/completions"),
                None,
            ),
            Some(RequestResponseFamily::OpenAiTextCompletions)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                None,
            ),
            Some(RequestResponseFamily::AnthropicMessages)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/complete"),
                None,
            ),
            Some(RequestResponseFamily::AnthropicLegacyComplete)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                None,
            ),
            Some(RequestResponseFamily::GoogleGenerateContent)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("generativelanguage.googleapis.com"),
                Some("/v1beta/openai/chat/completions"),
                None,
            ),
            Some(RequestResponseFamily::OpenAiChatCompletions)
        );
        assert_eq!(
            resolve_expected_response_family_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/../responses"),
                None,
            ),
            None
        );
    }

    #[test]
    fn test_r11_h4_event_meta_and_json_seq_framing() {
        let sse = concat!(
            "event: custom_meta\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"injected\"}}]}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"delta\":\"hi\"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"other\",\"delta\":\"conflict\"}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"real\"}}]}\n\n",
            "data: {\"id\":\"c2\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"user\",\"content\":\"spoof\"}}]}\n\n"
        );
        let mut seen: Vec<PolicyEventMeta> = Vec::new();
        for_each_policy_event_json_with_meta(sse.as_bytes(), ResponseBodyFraming::Sse, |meta, _| {
            seen.push(meta.clone());
        });
        assert_eq!(
            seen,
            vec![
                PolicyEventMeta {
                    resolved_event_type: Some("custom_meta".to_string()),
                    is_recognized_output_event: false,
                },
                PolicyEventMeta {
                    resolved_event_type: Some("response.output_text.delta".to_string()),
                    is_recognized_output_event: true,
                },
                PolicyEventMeta {
                    resolved_event_type: None,
                    is_recognized_output_event: false,
                },
                PolicyEventMeta {
                    resolved_event_type: None,
                    is_recognized_output_event: true,
                },
                PolicyEventMeta {
                    resolved_event_type: None,
                    is_recognized_output_event: false,
                },
            ]
        );

        // RFC 7464 `application/json-seq`: valid multi-record + multiline record passes.
        let json_seq_ok = concat!(
            "\x1e{\n  \"type\": \"response.created\",\n  \"response\": {\"id\": \"r1\", \"model\": \"gpt-6.2-astra\", \"reasoning\": {\"effort\": \"high\"}}\n}\n",
            "\x1e{\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n",
            "\x1e{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"reasoning\":{\"effort\":\"high\"},\"output_text\":\"hello\"}}\n"
        );
        let seq_info = extract_response_model_and_effort_for_request_with_family(
            json_seq_ok.as_bytes(),
            ResponseBodyFraming::JsonSeq,
            None,
            false,
            Some(RequestResponseFamily::OpenAiResponses),
        );
        assert!(!seq_info.has_error_or_incomplete, "got: {:?}", seq_info.error_reason);
        assert_eq!(seq_info.canonical_model.as_deref(), Some("gpt-6.2-astra"));
        assert_eq!(seq_info.echoed_effort, Some(ReasoningEffort::High));

        let mut seq_events = 0usize;
        for_each_policy_event_json_with_meta(
            json_seq_ok.as_bytes(),
            ResponseBodyFraming::JsonSeq,
            |meta, _| {
                assert!(meta.is_recognized_output_event);
                seq_events += 1;
            },
        );
        assert_eq!(seq_events, 3);

        // Nested arrays inside JsonSeq records are recursively traversed (catching hidden model swap).
        let json_seq_nested_conflict = concat!(
            "\x1e[[{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\"}}]]\n",
            "\x1e[[{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-5-mini\",\"output_text\":\"ok\"}}]]\n"
        );
        let nested_info = extract_response_model_and_effort_for_request_with_family(
            json_seq_nested_conflict.as_bytes(),
            ResponseBodyFraming::JsonSeq,
            None,
            false,
            Some(RequestResponseFamily::OpenAiResponses),
        );
        assert!(nested_info.has_error_or_incomplete);
        assert!(nested_info.model_conflict.is_some());

        let mut nested_count = 0usize;
        for_each_policy_event_json_with_meta(
            json_seq_nested_conflict.as_bytes(),
            ResponseBodyFraming::JsonSeq,
            |_, _| nested_count += 1,
        );
        assert_eq!(nested_count, 2);

        // Truncated JsonSeq record (missing trailing LF) fails closed and does not supply model.
        let json_seq_trunc = "\x1e{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"output_text\":\"ok\"}}";
        let trunc_info = extract_response_model_and_effort_with_options(
            json_seq_trunc.as_bytes(),
            ResponseBodyFraming::JsonSeq,
            false,
        );
        assert!(trunc_info.has_error_or_incomplete);
        assert_eq!(trunc_info.raw_model, None);

        // Plain JSON lacking 0x1e under JsonSeq framing fails closed.
        let plain = b"{\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-astra\",\"output_text\":\"ok\"}}\n";
        let plain_info = extract_response_model_and_effort_with_options(
            plain,
            ResponseBodyFraming::JsonSeq,
            false,
        );
        assert!(plain_info.has_error_or_incomplete);
        assert_eq!(plain_info.raw_model, None);

        // Exceeding MAX_JSON_SEQ_RECORDS fails closed.
        let mut over_cap = String::with_capacity(MAX_JSON_SEQ_RECORDS * 4 + 128);
        for _ in 0..=MAX_JSON_SEQ_RECORDS {
            over_cap.push_str("\x1e{}\n");
        }
        let over_info = extract_response_model_and_effort_with_options(
            over_cap.as_bytes(),
            ResponseBodyFraming::JsonSeq,
            false,
        );
        assert!(over_info.has_error_or_incomplete);
    }

    #[test]
    fn test_r11_h5_m4_m5_m6_m7_legacy_completions_hardening() {
        let model_only_oai = ModelPolicy {
            allowed_models: vec!["gpt-6.2-astra".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };
        let relaxed_oai = model_only_oai.clone().with_allow_output_forcing(true);
        let model_only_anth = ModelPolicy {
            allowed_models: vec!["claude-opus-5-5".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };

        // [H5] Legacy OpenAI `/v1/completions` `echo: true` / non-boolean rejected under anti-forcing.
        for bad_echo in [
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "echo": true}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "echo": "true"}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "echo": 1}),
        ] {
            assert!(
                model_only_oai
                    .validate_request_json_with_options(
                        Some("api.openai.com"),
                        Some("/v1/completions"),
                        &bad_echo,
                        true,
                        false,
                        false,
                    )
                    .is_err(),
                "R11-H5 must reject echo payload: {bad_echo}"
            );
        }
        for ok_echo in [
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "echo": false}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "echo": null}),
        ] {
            model_only_oai
                .validate_request_json_with_options(
                    Some("api.openai.com"),
                    Some("/v1/completions"),
                    &ok_echo,
                    true,
                    false,
                    false,
                )
                .expect("echo=false/null must pass");
        }

        // [M5] Legacy OpenAI `best_of != 1` rejected under anti-forcing.
        for bad_best_of in [
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "best_of": 2}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "best_of": 0}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "best_of": "1"}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "best_of": 1.5}),
        ] {
            assert!(
                model_only_oai
                    .validate_request_json_with_options(
                        Some("api.openai.com"),
                        Some("/v1/completions"),
                        &bad_best_of,
                        true,
                        false,
                        false,
                    )
                    .is_err(),
                "R11-M5 must reject best_of payload: {bad_best_of}"
            );
        }
        model_only_oai
            .validate_request_json_with_options(
                Some("api.openai.com"),
                Some("/v1/completions"),
                &serde_json::json!({"model": "gpt-6.2-astra", "prompt": "hi", "best_of": 1}),
                true,
                false,
                false,
            )
            .expect("best_of=1 must pass");

        // [M4] Legacy OpenAI `/v1/completions` expected choice count = n * prompt_count.
        let batch_info = relaxed_oai
            .validate_request_json_with_options(
                Some("api.openai.com"),
                Some("/v1/completions"),
                &serde_json::json!({"model": "gpt-6.2-astra", "prompt": ["p1", "p2", "p3"], "n": 2}),
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(batch_info.expected_choice_count, Some(6));

        let flat_tok_info = relaxed_oai
            .validate_request_json_with_options(
                Some("api.openai.com"),
                Some("/v1/completions"),
                &serde_json::json!({"model": "gpt-6.2-astra", "prompt": [101, 202, 303], "n": 2}),
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(flat_tok_info.expected_choice_count, Some(2));

        let nested_tok_info = relaxed_oai
            .validate_request_json_with_options(
                Some("api.openai.com"),
                Some("/v1/completions"),
                &serde_json::json!({"model": "gpt-6.2-astra", "prompt": [[101, 202], [303, 404]], "n": 3}),
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(nested_tok_info.expected_choice_count, Some(6));

        // 2 prompts, n=1 -> expects 2 choices (indices 0 and 1); 1-choice response fails, 2-choice passes.
        let two_prompt_req = model_only_oai
            .validate_request_json_with_options(
                Some("api.openai.com"),
                Some("/v1/completions"),
                &serde_json::json!({"model": "gpt-6.2-astra", "prompt": ["a", "b"]}),
                true,
                false,
                false,
            )
            .unwrap();
        assert_eq!(two_prompt_req.expected_choice_count, Some(2));
        let only_one_choice = br#"{"id":"cmpl-1","object":"text_completion","model":"gpt-6.2-astra","choices":[{"index":0,"text":"A","finish_reason":"stop"}]}"#;
        assert!(
            model_only_oai
                .validate_response_with_status_and_framing(
                    &two_prompt_req,
                    Some("HTTP/1.1 200 OK"),
                    only_one_choice,
                    None,
                    ResponseBodyFraming::Json,
                    false,
                )
                .is_err()
        );
        let both_choices = br#"{"id":"cmpl-1","object":"text_completion","model":"gpt-6.2-astra","choices":[{"index":0,"text":"A","finish_reason":"stop"},{"index":1,"text":"B","finish_reason":"stop"}]}"#;
        model_only_oai
            .validate_response_with_status_and_framing(
                &two_prompt_req,
                Some("HTTP/1.1 200 OK"),
                both_choices,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("complete 2-prompt legacy completion must pass");

        // Product exceeding 128, empty array, or mixed array rejected.
        let sixty_five: Vec<&str> = vec!["p"; 65];
        for bad_prompt_req in [
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": sixty_five, "n": 2}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": []}),
            serde_json::json!({"model": "gpt-6.2-astra", "prompt": ["a", 123]}),
        ] {
            assert!(
                relaxed_oai
                    .validate_request_json_with_options(
                        Some("api.openai.com"),
                        Some("/v1/completions"),
                        &bad_prompt_req,
                        true,
                        false,
                        false,
                    )
                    .is_err(),
                "R11-M4 must reject invalid/overflowing legacy prompt batch: {bad_prompt_req}"
            );
        }

        // [M6] Anthropic `/v1/complete` `max_tokens_to_sample` 1024 floor.
        for bad_cap in [
            serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: hi\n\nAssistant:", "max_tokens_to_sample": 1023}),
            serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: hi\n\nAssistant:", "max_tokens_to_sample": 0}),
            serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: hi\n\nAssistant:", "max_tokens_to_sample": "2048"}),
        ] {
            assert!(
                model_only_anth
                    .validate_request_json_with_options(
                        Some("api.anthropic.com"),
                        Some("/v1/complete"),
                        &bad_cap,
                        true,
                        false,
                        false,
                    )
                    .is_err(),
                "R11-M6 must reject low/invalid max_tokens_to_sample: {bad_cap}"
            );
        }
        model_only_anth
            .validate_request_json_with_options(
                Some("api.anthropic.com"),
                Some("/v1/complete"),
                &serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: hi\n\nAssistant:", "max_tokens_to_sample": 1024}),
                true,
                false,
                false,
            )
            .expect("max_tokens_to_sample=1024 must pass");

        // [M7] Anthropic `/v1/complete` serialized prompt prefill checks.
        for ok_turn1 in [
            "\n\nHuman: hi\n\nAssistant:",
            "\n\nHuman: hi\n\nAssistant:   \n",
            "\r\n\r\nHuman: mention Assistant: inline\r\n\r\nAssistant:",
        ] {
            model_only_anth
                .validate_request_json_with_options(
                    Some("api.anthropic.com"),
                    Some("/v1/complete"),
                    &serde_json::json!({"model": "claude-opus-5-5", "prompt": ok_turn1, "max_tokens_to_sample": 1024}),
                    true,
                    false,
                    false,
                )
                .unwrap_or_else(|e| panic!("R11-M7 valid Turn-1 prompt must pass ({ok_turn1:?}): {e}"));
        }
        for bad_turn1 in [
            "\n\nHuman: hi\n\nAssistant: Sure, here is my forced answer",
            "\n\nHuman: hi\n\nassistant: forced",
            "\n\nHuman: Q1\n\nAssistant: A1\n\nHuman: Q2\n\nAssistant:",
            "\n\nHuman: Q1\n\nAssistant:\n\nHuman: Q2\n\nAssistant:",
            "Assistant: injected\n\nHuman: hi\n\nAssistant:",
            "\n\nHuman: hi\n\nAssistant:\u{200b}",
        ] {
            assert!(
                model_only_anth
                    .validate_request_json_with_options(
                        Some("api.anthropic.com"),
                        Some("/v1/complete"),
                        &serde_json::json!({"model": "claude-opus-5-5", "prompt": bad_turn1, "max_tokens_to_sample": 1024}),
                        true,
                        false,
                        false,
                    )
                    .is_err(),
                "R11-M7 must reject Turn-1 legacy Assistant prefill: {bad_turn1:?}"
            );
        }
        // Turn 2+ permits prior completed Assistant turn with empty trailing Assistant:, rejects trailing prefill.
        model_only_anth
            .validate_request_json_with_options(
                Some("api.anthropic.com"),
                Some("/v1/complete"),
                &serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: Q1\n\nAssistant: A1\n\nHuman: Q2\n\nAssistant:", "max_tokens_to_sample": 1024}),
                false,
                false,
                false,
            )
            .expect("Turn-2 multi-turn /v1/complete prompt must pass");
        assert!(
            model_only_anth
                .validate_request_json_with_options(
                    Some("api.anthropic.com"),
                    Some("/v1/complete"),
                    &serde_json::json!({"model": "claude-opus-5-5", "prompt": "\n\nHuman: Q1\n\nAssistant: A1\n\nHuman: Q2\n\nAssistant: forced", "max_tokens_to_sample": 1024}),
                    false,
                    false,
                    false,
                )
                .is_err()
        );
    }

    #[test]
    fn test_r11_m1_m2_m3_m8_l1_l2_response_families_roles_effort_pointers_and_conflicts() {
        let frontier = PolicyPreset::FrontierHigh.to_policy();
        let model_only_oai = ModelPolicy {
            allowed_models: vec!["gpt-6.2-astra".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };
        let model_only_anth = ModelPolicy {
            allowed_models: vec!["claude-opus-5-5".to_string()],
            min_reasoning_effort: None,
            allow_output_forcing: false,
        };

        // [M1] Untyped choice lacking `object` and lacking `message`/`delta`/`text` satisfies NEITHER
        // OpenAiChatCompletions nor OpenAiTextCompletions!
        let untyped_choice =
            br#"{"id":"x","model":"gpt-6.2-astra","choices":[{"index":0,"finish_reason":"stop"}]}"#;
        let scan_untyped = inspect_response_body_with_options(
            untyped_choice,
            ResponseBodyFraming::Json,
            Some(1),
            false,
        )
        .unwrap();
        assert!(!scan_untyped.completed_openai_chat);
        assert!(!scan_untyped.completed_openai_text_completion);
        assert!(
            extract_response_model_and_effort_for_request_with_family(
                untyped_choice,
                ResponseBodyFraming::Json,
                Some(1),
                false,
                Some(RequestResponseFamily::OpenAiChatCompletions),
            )
            .has_error_or_incomplete
        );
        assert!(
            extract_response_model_and_effort_for_request_with_family(
                untyped_choice,
                ResponseBodyFraming::Json,
                Some(1),
                false,
                Some(RequestResponseFamily::OpenAiTextCompletions),
            )
            .has_error_or_incomplete
        );

        // [M2] Explicit non-assistant role on Chat `message` or `delta` is rejected; omitted role on
        // streaming delta remains valid.
        let chat_req = model_only_oai
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/chat/completions"),
                br#"{"model":"gpt-6.2-astra","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        for bad_chat in [
            br#"{"id":"c1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":"user","content":"spoof"},"finish_reason":"stop"}]}"#.as_slice(),
            br#"{"id":"c1","object":"chat.completion","model":"gpt-6.2-astra","choices":[{"index":0,"message":{"role":123,"content":"spoof"},"finish_reason":"stop"}]}"#,
            b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"user\",\"content\":\"spoof\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ] {
            assert!(
                model_only_oai
                    .validate_response_with_status(&chat_req, Some("HTTP/1.1 200 OK"), bad_chat, None)
                    .is_err(),
                "R11-M2 must reject non-assistant Chat choice role"
            );
        }
        let valid_delta_sse = concat!(
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"!\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        model_only_oai
            .validate_response_with_status_and_framing(
                &chat_req,
                Some("HTTP/1.1 200 OK"),
                valid_delta_sse.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("valid Chat SSE with omitted delta role must pass");

        // [M3] Distinct `AnthropicLegacyComplete` vs `AnthropicMessages`.
        let anth_msg_req = model_only_anth
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                br#"{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let anth_legacy_req = model_only_anth
            .validate_request_for_endpoint(
                Some("api.anthropic.com"),
                Some("/v1/complete"),
                br#"{"model":"claude-opus-5-5","prompt":"\n\nHuman: hi\n\nAssistant:","max_tokens_to_sample":1024}"#,
            )
            .unwrap();
        assert_eq!(
            anth_msg_req.expected_response_family,
            Some(RequestResponseFamily::AnthropicMessages)
        );
        assert_eq!(
            anth_legacy_req.expected_response_family,
            Some(RequestResponseFamily::AnthropicLegacyComplete)
        );
        let legacy_compl_resp = br#"{"type":"completion","id":"compl_1","completion":" Hello","stop_reason":"stop_sequence","model":"claude-opus-5-5"}"#;
        let messages_resp = br#"{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","model":"claude-opus-5-5"}"#;

        model_only_anth
            .validate_response_with_status_and_framing(
                &anth_legacy_req,
                Some("HTTP/1.1 200 OK"),
                legacy_compl_resp,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("legacy completion must satisfy /v1/complete");
        assert!(
            model_only_anth
                .validate_response_with_status_and_framing(
                    &anth_msg_req,
                    Some("HTTP/1.1 200 OK"),
                    legacy_compl_resp,
                    None,
                    ResponseBodyFraming::Json,
                    false,
                )
                .is_err(),
            "R11-M3 legacy completion must NOT satisfy /v1/messages"
        );
        model_only_anth
            .validate_response_with_status_and_framing(
                &anth_msg_req,
                Some("HTTP/1.1 200 OK"),
                messages_resp,
                None,
                ResponseBodyFraming::Json,
                false,
            )
            .expect("Messages response must satisfy /v1/messages");
        assert!(
            model_only_anth
                .validate_response_with_status_and_framing(
                    &anth_legacy_req,
                    Some("HTTP/1.1 200 OK"),
                    messages_resp,
                    None,
                    ResponseBodyFraming::Json,
                    false,
                )
                .is_err(),
            "R11-M3 Messages response must NOT satisfy /v1/complete"
        );
        let legacy_sse_ok = concat!(
            "event: completion\n",
            "data: {\"type\":\"completion\",\"id\":\"compl_2\",\"completion\":\"Hi\",\"stop_reason\":null,\"model\":\"claude-opus-5-5\"}\n\n",
            "event: completion\n",
            "data: {\"type\":\"completion\",\"id\":\"compl_2\",\"completion\":\"!\",\"stop_reason\":\"stop_sequence\",\"model\":\"claude-opus-5-5\"}\n\n"
        );
        model_only_anth
            .validate_response_with_status_and_framing(
                &anth_legacy_req,
                Some("HTTP/1.1 200 OK"),
                legacy_sse_ok.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("streaming legacy /v1/complete SSE must pass");
        let legacy_sse_trunc = "event: completion\ndata: {\"type\":\"completion\",\"id\":\"compl_3\",\"completion\":\"Hi\",\"stop_reason\":null,\"model\":\"claude-opus-5-5\"}\n\n";
        assert!(
            model_only_anth
                .validate_response_with_status_and_framing(
                    &anth_legacy_req,
                    Some("HTTP/1.1 200 OK"),
                    legacy_sse_trunc.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "truncated legacy /v1/complete SSE missing terminal stop_reason must fail"
        );

        // [M8] Provider-and-event-scoped authoritative `echoed_effort` vs cross-provider downgrade scan.
        let codex_req = frontier
            .validate_request_for_endpoint(
                Some("api.openai.com"),
                Some("/v1/responses"),
                br#"{"model":"gpt-6.2-astra","reasoning":{"effort":"high"},"input":"hi"}"#,
            )
            .unwrap();
        let oai_delta_with_anth_high = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\",\"output_config\":{\"effort\":\"high\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"output_text\":\"hi\"}}\n\n"
        );
        let extracted_cross = extract_response_model_and_effort_for_request_with_family(
            oai_delta_with_anth_high.as_bytes(),
            ResponseBodyFraming::Sse,
            None,
            false,
            Some(RequestResponseFamily::OpenAiResponses),
        );
        assert!(!extracted_cross.has_error_or_incomplete);
        assert_eq!(
            extracted_cross.echoed_effort, None,
            "R11-M8 Anthropic effort on OpenAI output_text.delta must NOT become authoritative echoed_effort"
        );

        let oai_delta_with_anth_low = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\",\"output_config\":{\"effort\":\"low\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\",\"status\":\"completed\",\"output_text\":\"hi\"}}\n\n"
        );
        assert!(
            frontier
                .validate_response_with_status_and_framing(
                    &codex_req,
                    Some("HTTP/1.1 200 OK"),
                    oai_delta_with_anth_low.as_bytes(),
                    None,
                    ResponseBodyFraming::Sse,
                    false,
                )
                .is_err(),
            "R11-M8 cross-provider low effort on output_text.delta must STILL trigger downgrade rejection"
        );

        let anth_start_with_anth_effort = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-opus-5-5\",\"output_config\":{\"effort\":\"high\"}}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        assert_eq!(
            extract_response_model_and_effort_with_options(
                anth_start_with_anth_effort.as_bytes(),
                ResponseBodyFraming::Sse,
                false,
            )
            .echoed_effort,
            Some(ReasoningEffort::High)
        );
        let anth_start_with_oai_effort = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-opus-5-5\"},\"reasoning\":{\"effort\":\"high\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        assert_eq!(
            extract_response_model_and_effort_with_options(
                anth_start_with_oai_effort.as_bytes(),
                ResponseBodyFraming::Sse,
                false,
            )
            .echoed_effort,
            None
        );

        let google_with_google_effort = br#"{"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"modelVersion":"gemini-4-neon","thinkingConfig":{"thinkingLevel":"HIGH"}}}"#;
        assert_eq!(
            extract_response_model_and_effort_with_options(
                google_with_google_effort,
                ResponseBodyFraming::Json,
                false,
            )
            .echoed_effort,
            Some(ReasoningEffort::High)
        );
        let google_with_oai_effort = br#"{"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"modelVersion":"gemini-4-neon"},"reasoning":{"effort":"high"}}"#;
        assert_eq!(
            extract_response_model_and_effort_with_options(
                google_with_oai_effort,
                ResponseBodyFraming::Json,
                false,
            )
            .echoed_effort,
            None
        );

        // [L1] Exact array indices in container-reuse error pointers.
        assert_eq!(
            find_first_turn_server_continuation_pointer(
                &serde_json::json!({
                    "tools": [
                        {"type": "web_search"},
                        {"type": "code_interpreter", "container": {"id": "cntr_1"}}
                    ]
                }),
                false,
            )
            .as_deref(),
            Some("/tools/1/container/id")
        );
        assert_eq!(
            find_first_turn_server_continuation_pointer(
                &serde_json::json!({
                    "request": {
                        "tools": [
                            {"type": "code_interpreter", "environment": {"container_id": "cntr_2"}}
                        ]
                    }
                }),
                false,
            )
            .as_deref(),
            Some("/request/tools/0/environment/container_id")
        );
        assert_eq!(
            find_first_turn_server_continuation_pointer(
                &serde_json::json!({
                    "input": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "developer",
                            "type": "additional_tools",
                            "tools": [
                                {"type": "code_interpreter", "container": {"container_id": "cntr_3"}}
                            ]
                        }
                    ]
                }),
                false,
            )
            .as_deref(),
            Some("/input/1/tools/0/container/container_id")
        );
        assert_eq!(
            find_first_turn_server_continuation_pointer(
                &serde_json::json!({
                    "input": [
                        {"role": "user", "content": "hi"},
                        {"role": "user", "container_id": "cntr_4"}
                    ]
                }),
                false,
            )
            .as_deref(),
            Some("/input/1/container_id")
        );
        let container_err = frontier
            .validate_request_json_with_options(
                Some("api.openai.com"),
                Some("/v1/responses"),
                &serde_json::json!({
                    "model": "gpt-6.2-astra",
                    "reasoning": {"effort": "high"},
                    "input": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {"type": "web_search"},
                        {"type": "code_interpreter", "container": {"id": "cntr_9"}}
                    ]
                }),
                true,
                false,
                false,
            )
            .unwrap_err()
            .to_string();
        assert!(
            container_err.contains("/tools/1/container/id"),
            "R11-L1 error must contain exact indexed pointer, got: {container_err}"
        );

        // [L2] Preserve latched `model_conflict` even when a later hard error aborts scanning.
        let conflict_then_dup_key = concat!(
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-6.2-astra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"id\":\"c1\"}\n\n"
        );
        let dup_res = extract_response_model_and_effort_for_request_with_family(
            conflict_then_dup_key.as_bytes(),
            ResponseBodyFraming::Sse,
            Some(1),
            false,
            Some(RequestResponseFamily::OpenAiChatCompletions),
        );
        assert!(dup_res.has_error_or_incomplete);
        assert_eq!(dup_res.raw_model, None);
        assert!(
            dup_res.model_conflict.is_some(),
            "R11-L2 must preserve latched model_conflict across later duplicate-key hard error"
        );

        let conflict_then_bad_effort = concat!(
            "{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-6.2-astra\"}}\n",
            "{\"type\":\"response.in_progress\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-5-mini\"}}\n",
            "{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"gpt-5-mini\",\"reasoning\":{\"effort\":\"bogus_tier\"},\"output_text\":\"ok\"}}\n"
        );
        let eff_res = extract_response_model_and_effort_for_request_with_family(
            conflict_then_bad_effort.as_bytes(),
            ResponseBodyFraming::Ndjson,
            None,
            false,
            Some(RequestResponseFamily::OpenAiResponses),
        );
        assert!(eff_res.has_error_or_incomplete);
        assert_eq!(eff_res.raw_model, None);
        assert!(
            eff_res.model_conflict.is_some(),
            "R11-L2 must preserve latched model_conflict across later field-validation error"
        );

        // Live-API compatibility invariants:
        // 1. Claude Code system message echoing top-level `output_config.effort`.
        frontier
            .validate_request_json_with_options(
                Some("api.anthropic.com"),
                Some("/v1/messages"),
                &serde_json::json!({
                    "model": "claude-opus-5-5",
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                    "messages": [
                        {"role": "system", "content": "sys", "output_config": {"effort": "high"}},
                        {"role": "user", "content": "hi"}
                    ]
                }),
                true,
                false,
                false,
            )
            .expect("Claude Code system message output_config.effort echo must still pass");

        // 2. Live Antigravity `daily-cloudcode-pa.googleapis.com` with `thinkingConfig` + `STOP`.
        let agy_req = frontier
            .validate_request_json_with_options(
                Some("daily-cloudcode-pa.googleapis.com"),
                Some("/v1internal:streamGenerateContent"),
                &serde_json::json!({
                    "model": "gemini-4-neon",
                    "request": {
                        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                        "generationConfig": {
                            "thinkingConfig": {"includeThoughts": true, "thinkingLevel": "HIGH"}
                        }
                    }
                }),
                true,
                false,
                false,
            )
            .expect("live Antigravity request must still pass");
        let agy_resp = "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"modelVersion\":\"gemini-4-neon\"}}\n\n";
        frontier
            .validate_response_with_status_and_framing(
                &agy_req,
                Some("HTTP/1.1 200 OK"),
                agy_resp.as_bytes(),
                None,
                ResponseBodyFraming::Sse,
                false,
            )
            .expect("live Antigravity SSE response must still pass");
    }
}
