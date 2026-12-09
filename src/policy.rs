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
];

/// JSON pointers where upstream responses may echo Anthropic `thinking.type`.
const RESPONSE_THINKING_TYPE_POINTERS: &[&str] = &["/message/thinking/type", "/thinking/type"];

/// JSON pointers where upstream responses may echo Anthropic `thinking.budget_tokens`.
const RESPONSE_THINKING_BUDGET_POINTERS: &[&str] =
    &["/message/thinking/budget_tokens", "/thinking/budget_tokens"];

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

/// Strictly parses a JSON byte slice into a [`serde_json::Value`], rejecting duplicate object
/// keys at every nesting depth, trailing non-whitespace tokens, and documents exceeding
/// [`MAX_JSON_NODES`] visited values.
pub fn parse_json_value_no_duplicate_keys(bytes: &[u8]) -> Result<Value> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let mut nodes = 0usize;
    let value = StrictJsonValueSeed { nodes: &mut nodes }
        .deserialize(&mut de)
        .map_err(|err| anyhow::anyhow!("strict JSON parse error: {err}"))?;
    de.end()
        .map_err(|err| anyhow::anyhow!("trailing tokens after JSON value: {err}"))?;
    Ok(value)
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

/// Model and reasoning effort signals extracted from a decoded LLM API request body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedRequestPolicyInfo {
    pub raw_model: Option<String>,
    pub canonical_model: Option<String>,
    pub effective_effort: Option<ReasoningEffort>,
    pub effort_signals: Vec<(String, ReasoningEffort)>,
}

/// Model and echoed reasoning effort extracted from an attested upstream response body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtractedResponsePolicyInfo {
    pub raw_model: Option<String>,
    pub canonical_model: Option<String>,
    pub echoed_effort: Option<ReasoningEffort>,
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
    pub fn allows_canonical_model(&self, canonical: &str) -> bool {
        if self.allowed_models.is_empty() {
            return true;
        }
        if canonical.is_empty() {
            return false;
        }
        self.allowed_models.iter().any(|allowed| {
            let allowed_canonical = canonicalize_model_id(allowed).0;
            !allowed_canonical.is_empty() && allowed_canonical == canonical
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
                    "POLICY_REJECTED: request model {:?} (canonical {:?}) is not in allowed models {:?}",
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

        if let Some(min_eff) = self.min_reasoning_effort
            && !info.effective_effort.is_some_and(|e| e >= min_eff)
        {
            bail!(
                "POLICY_REJECTED: request reasoning effort {:?} (signals={:?}) is below required minimum {}",
                info.effective_effort,
                info.effort_signals,
                min_eff
            );
        }

        if !self.allow_output_forcing {
            validate_request_anti_forcing_with_options(
                host.unwrap_or(""),
                target.unwrap_or(""),
                req_val,
                is_first_turn,
                is_codex_ws_warmup,
                allow_attested_warmup_prev_id,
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
        if self.is_active()
            && let Some(status) = response_status
        {
            validate_response_status(status)?;
        }

        let mut scan = inspect_response_body(response_body)?;

        if scan.info.raw_model.is_none()
            && let Some(hint) = response_model_hint.map(str::trim).filter(|s| !s.is_empty())
        {
            let (canonical, tier) = canonicalize_model_id(hint);
            scan.info.raw_model = Some(hint.to_string());
            scan.info.canonical_model = (!canonical.is_empty()).then_some(canonical);
            scan.observed_raw_models.push(hint.to_string());
            if let Some(t) = tier {
                scan.observed_tier_efforts.push(t);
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
            if let Some(qm) = req_info.canonical_model.as_deref()
                && rm != qm
            {
                bail!(
                    "POLICY_REJECTED: upstream response model {:?} (canonical {:?}) does not match requested canonical model {:?}",
                    scan.info.raw_model,
                    rm,
                    qm
                );
            }

            // Ensure every model reported across multi-event SSE/NDJSON responses agrees and is allowed.
            for obs_raw in &scan.observed_raw_models {
                let (obs_canonical, _) = canonicalize_model_id(obs_raw);
                if obs_canonical.is_empty() || !self.allows_canonical_model(&obs_canonical) {
                    bail!(
                        "POLICY_REJECTED: upstream response stream reported disallowed model {:?} (canonical {:?}; allowed models: {:?})",
                        obs_raw,
                        obs_canonical,
                        self.allowed_models
                    );
                }
                if let Some(qm) = req_info.canonical_model.as_deref()
                    && obs_canonical != qm
                {
                    bail!(
                        "POLICY_REJECTED: upstream response stream substituted model {:?} (canonical {:?}) for requested canonical model {:?}",
                        obs_raw,
                        obs_canonical,
                        qm
                    );
                }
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
            if let Some(min_tier) = scan.observed_tier_efforts.into_iter().min()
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

fn is_valid_snapshot_date(date: &str) -> bool {
    let bytes = date.as_bytes();
    if bytes.len() != 8 || !bytes.iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if &bytes[0..2] != b"20" {
        return false;
    }
    let month = (bytes[4] - b'0') * 10 + (bytes[5] - b'0');
    let day = (bytes[6] - b'0') * 10 + (bytes[7] - b'0');
    (1..=12).contains(&month) && (1..=31).contains(&day)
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

fn parse_google_thinking_level(val: &Value, field_name: &str) -> Result<ReasoningEffort> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestProviderScope {
    Anthropic,
    OpenAiResponses,
    OpenAiChatCompletions,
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

fn is_vertex_aiplatform_host(normalized_host: &str) -> bool {
    const SUFFIX: &str = "-aiplatform.googleapis.com";
    let Some(prefix) = normalized_host.strip_suffix(SUFFIX) else {
        return false;
    };
    !prefix.is_empty()
        && !prefix.starts_with('-')
        && !prefix.ends_with('-')
        && prefix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Returns `true` iff `host` is a recognized first-party LLM API provider host
/// (Anthropic, OpenAI / ChatGPT Codex, Google Cloud Code PA / Generative Language / Vertex AI).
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
    ) || is_vertex_aiplatform_host(&h)
}

/// Returns `true` iff `host` is an authorized first-party provider endpoint for `canonical_model`.
///
/// Fails closed against attacker-controlled domains and cross-provider host/model mismatches:
/// - `claude-*` -> `api.anthropic.com`
/// - `gpt-*` / `o1*` / `o3*` / `o4*` / `codex-*` / `chatgpt-*` -> `api.openai.com` | `chatgpt.com`
/// - `gemini-*` -> `daily-cloudcode-pa.googleapis.com` | `cloudcode-pa.googleapis.com` |
///   `generativelanguage.googleapis.com` | `<region>-aiplatform.googleapis.com`
/// - Any other model prefix -> requires [`is_known_llm_host`].
pub fn host_matches_canonical_model_provider(host: &str, canonical_model: &str) -> bool {
    let h = normalize_host(host);
    let m = canonical_model.trim().to_ascii_lowercase();
    if m.starts_with("claude-") {
        h == "api.anthropic.com"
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
        ) || is_vertex_aiplatform_host(&h)
    } else {
        is_known_llm_host(&h)
    }
}

fn normalize_target_path(target: &str) -> String {
    let trimmed = target.trim();
    let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
    let lowered = without_query.to_ascii_lowercase();
    lowered.trim_end_matches('/').to_string()
}

fn openai_scope_for_target(target: Option<&str>) -> RequestProviderScope {
    let Some(raw_target) = target.map(str::trim).filter(|s| !s.is_empty()) else {
        return RequestProviderScope::OpenAiGeneric;
    };
    let path = normalize_target_path(raw_target);
    if path == "/responses" || path.ends_with("/responses") || path.contains("/responses/") {
        RequestProviderScope::OpenAiResponses
    } else if path == "/chat/completions"
        || path.ends_with("/chat/completions")
        || path.contains("/chat/completions/")
    {
        RequestProviderScope::OpenAiChatCompletions
    } else {
        RequestProviderScope::OpenAiGeneric
    }
}

fn resolve_request_provider_scope(
    host: Option<&str>,
    target: Option<&str>,
    canonical_model: Option<&str>,
) -> RequestProviderScope {
    if let Some(raw_host) = host.map(str::trim).filter(|s| !s.is_empty()) {
        let normalized = normalize_host(raw_host);
        if normalized == "api.anthropic.com" {
            return RequestProviderScope::Anthropic;
        }
        if normalized == "chatgpt.com" || normalized == "api.openai.com" {
            return openai_scope_for_target(target);
        }
        if normalized == "daily-cloudcode-pa.googleapis.com"
            || normalized == "cloudcode-pa.googleapis.com"
            || normalized.ends_with("-cloudcode-pa.googleapis.com")
            || normalized.ends_with(".cloudcode-pa.googleapis.com")
        {
            return RequestProviderScope::GoogleCloudCode;
        }
        if normalized == "generativelanguage.googleapis.com"
            || normalized.ends_with("-generativelanguage.googleapis.com")
            || normalized.ends_with(".generativelanguage.googleapis.com")
            || is_vertex_aiplatform_host(&normalized)
        {
            return RequestProviderScope::GoogleGeneric;
        }
    }

    if let Some(model) = canonical_model {
        if model.starts_with("claude-") {
            return RequestProviderScope::Anthropic;
        }
        if model.starts_with("gpt-")
            || model.starts_with("o1")
            || model.starts_with("o3")
            || model.starts_with("o4")
            || model.starts_with("codex-")
            || model.starts_with("chatgpt-")
        {
            return openai_scope_for_target(target);
        }
        if model.starts_with("gemini-") {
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

fn extract_anthropic_effort(
    val: &Value,
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
) -> Result<()> {
    let mut thinking_active = false;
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
                    }
                    "adaptive" => {
                        // Do NOT fabricate an effort level from `adaptive` alone;
                        // callers must supply an explicit `output_config.effort` (or equivalent).
                        thinking_active = true;
                    }
                    other => bail!("unknown thinking.type {:?}", other),
                }

                // Always inspect `thinking.budget_tokens` whenever present regardless of `thinking.type`.
                if let Some(budget_val) = map.get("budget_tokens") {
                    let tier = parse_budget_value(budget_val, "thinking.budget_tokens")?;
                    effort_signals.push(("thinking.budget_tokens".to_string(), tier));
                }
            }
            other => bail!("invalid thinking field: {other}"),
        }
    }

    if let Some(output_config) = val.get("output_config") {
        match output_config {
            Value::Null => {}
            Value::Object(oc_map) => {
                if let Some(oc_eff) = oc_map.get("effort") {
                    let eff = parse_effort_field(oc_eff, "output_config.effort")?;
                    effort_signals.push(("output_config.effort".to_string(), eff));
                    if !thinking_active && val.get("thinking").is_none() {
                        // `output_config.effort` alone (without a `thinking` object of type
                        // `"adaptive"` or `"enabled"`) MUST NOT satisfy `min_reasoning_effort >= Minimal`.
                        effort_signals
                            .push(("thinking.absent".to_string(), ReasoningEffort::None));
                    }
                }
            }
            other => bail!("invalid output_config field: {other}"),
        }
    }

    Ok(())
}

fn extract_google_thinking_config(
    val: &Value,
    pointers: &[&str],
    effort_signals: &mut Vec<(String, ReasoningEffort)>,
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

fn extract_request_model_and_effort_from_value(
    host: Option<&str>,
    target: Option<&str>,
    val: &Value,
) -> Result<ExtractedRequestPolicyInfo> {
    if !val.is_object() {
        bail!("request JSON body must be a JSON object");
    }

    let mut model_tier_signals: Vec<(String, ReasoningEffort)> = Vec::new();
    let mut effort_signals: Vec<(String, ReasoningEffort)> = Vec::new();

    // 1. Model extraction (top-level `model` and/or `/request/model`, rejecting conflicts).
    let top_model = extract_optional_model_str(val.get("model"), "model")?;
    let nested_model = extract_optional_model_str(val.pointer("/request/model"), "/request/model")?;

    let (raw_model, canonical_model) = match (top_model, nested_model) {
        (Some(m1), Some(m2)) => {
            let (c1, t1) = canonicalize_model_id(m1);
            let (c2, t2) = canonicalize_model_id(m2);
            if c1 != c2 {
                bail!(
                    "POLICY_REJECTED: conflicting request model fields: top-level {:?} (canonical {:?}) vs /request/model {:?} (canonical {:?})",
                    m1,
                    c1,
                    m2,
                    c2
                );
            }
            if let Some(e1) = t1 {
                model_tier_signals.push(("model_tier_suffix".to_string(), e1));
            }
            if let Some(e2) = t2
                && t2 != t1
            {
                model_tier_signals.push(("request.model_tier_suffix".to_string(), e2));
            }
            (Some(m1.to_string()), (!c1.is_empty()).then_some(c1))
        }
        (Some(m), None) | (None, Some(m)) => {
            let (c, tier) = canonicalize_model_id(m);
            if let Some(e) = tier {
                model_tier_signals.push(("model_tier_suffix".to_string(), e));
            }
            (Some(m.to_string()), (!c.is_empty()).then_some(c))
        }
        (None, None) => (None, None),
    };

    // 2. Provider/endpoint-scoped effort extraction.
    let scope = resolve_request_provider_scope(host, target, canonical_model.as_deref());
    match scope {
        RequestProviderScope::Anthropic => {
            extract_anthropic_effort(val, &mut effort_signals)?;
        }
        RequestProviderScope::OpenAiResponses => {
            extract_openai_reasoning(val, &mut effort_signals)?;
        }
        RequestProviderScope::OpenAiChatCompletions => {
            let has_re = extract_openai_reasoning_effort(val, &mut effort_signals)?;
            if has_re {
                extract_openai_reasoning(val, &mut effort_signals)?;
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
            )?;
        }
        RequestProviderScope::GoogleGeneric => {
            extract_google_thinking_config(
                val,
                GOOGLE_THINKING_CONFIG_POINTERS,
                &mut effort_signals,
            )?;
        }
        RequestProviderScope::Unknown => {
            extract_openai_reasoning(val, &mut effort_signals)?;
            extract_openai_reasoning_effort(val, &mut effort_signals)?;
            extract_anthropic_effort(val, &mut effort_signals)?;
            extract_google_thinking_config(
                val,
                GOOGLE_THINKING_CONFIG_POINTERS,
                &mut effort_signals,
            )?;
        }
    }

    // Only Google and Unknown scopes accept model tier suffixes as standalone effort proofs.
    // On OpenAI / Anthropic, tier suffixes can never fabricate effort on their own, but if a
    // provider-native signal is present, we still include any suffix so downgrades are caught.
    let tier_suffix_can_prove_effort = matches!(
        scope,
        RequestProviderScope::GoogleCloudCode
            | RequestProviderScope::GoogleGeneric
            | RequestProviderScope::Unknown
    );
    if tier_suffix_can_prove_effort || !effort_signals.is_empty() {
        effort_signals.extend(model_tier_signals);
    }

    // Anti-conflict rule: the minimum across all present signals wins.
    let effective_effort = effort_signals.iter().map(|(_, e)| *e).min();

    Ok(ExtractedRequestPolicyInfo {
        raw_model,
        canonical_model,
        effective_effort,
        effort_signals,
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

fn is_codex_ws_warmup_shape(host: Option<&str>, target: Option<&str>, req_val: &Value) -> bool {
    if !req_val.is_object() {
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
    let canonical_model = req_val
        .get("model")
        .and_then(Value::as_str)
        .map(|m| canonicalize_model_id(m).0)
        .filter(|m| !m.is_empty());
    let scope = resolve_request_provider_scope(host, target, canonical_model.as_deref());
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
        || ty == "reasoning"
        || ty == "tool_use"
        || ty == "function_call"
        || ty.ends_with("_call")
        || ty.ends_with("_tool_use")
}

fn check_turn_messages_prefill(
    req_val: &Value,
    ptr: &str,
    reject_anywhere: bool,
) -> Result<()> {
    let Some(items) = req_val.pointer(ptr).and_then(Value::as_array) else {
        return Ok(());
    };
    if reject_anywhere {
        for item in items {
            if let Some(role) = item_assistant_or_model_role(item) {
                bail!(
                    "POLICY_REJECTED: Turn-1 assistant/model prefill is forbidden (found role={role:?} in {ptr})"
                );
            }
        }
    } else if let Some(last) = items.last()
        && let Some(role) = item_assistant_or_model_role(last)
    {
        bail!(
            "POLICY_REJECTED: trailing assistant/model prefill is forbidden (found trailing role={role:?} in {ptr})"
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

    // Unconditionally on ALL turns (Turn 1 AND Turn 2+): reject any `item_reference`.
    for item in items {
        if item_type_lowercase(item).as_deref() == Some("item_reference") {
            bail!("POLICY_REJECTED: opaque item_reference in {ptr} is forbidden");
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
                    "POLICY_REJECTED: Turn-1 assistant/model prefill is forbidden (found role={role_str:?} in {ptr})"
                );
            }
        }
    } else if let Some(last) = items.last() {
        if let Some(role) = item_assistant_or_model_role(last) {
            bail!(
                "POLICY_REJECTED: trailing assistant/model prefill is forbidden (found trailing role={role:?} in {ptr})"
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
    if !req_val.is_object() {
        bail!("POLICY_REJECTED: request JSON body must be a JSON object");
    }

    // 1. `logit_bias`: reject if present, non-null, and non-empty object.
    for ptr in ["/logit_bias", "/request/logit_bias"] {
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

    // 2. `response_format`: reject if present and non-null except benign `{"type": "text"}`.
    for ptr in ["/response_format", "/request/response_format"] {
        if let Some(v) = req_val.pointer(ptr)
            && !is_benign_text_format(v)
        {
            bail!(
                "POLICY_REJECTED: deterministic output forcing via {ptr} is forbidden (only {{\"type\":\"text\"}} or omitted is permitted)"
            );
        }
    }

    // 3. `text.format` (OpenAI Responses / Codex): reject if present and non-null except benign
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

    // 4. `output_config.format` (Anthropic): reject if present and non-null.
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

    // 4b. Multi-candidate cherry-picking (`n != 1`).
    for ptr in ["/n", "/request/n"] {
        if let Some(v) = req_val.pointer(ptr)
            && !v.is_null()
            && v.as_u64() != Some(1)
        {
            bail!(
                "POLICY_REJECTED: multi-candidate sampling via {ptr} ({v}) is forbidden (only integer 1 or omitted is permitted)"
            );
        }
    }

    // 5. Google / Vertex / Antigravity `responseSchema` / `response_schema` (and JSON schema
    //    aliases), strict `responseMimeType` / `response_mime_type` allowlist (`"text/plain"`),
    //    `candidateCount` / `candidate_count` (`1` only), `stop*`, and `max_tokens*` floor.
    for prefix in SAMPLING_CONTAINER_PREFIXES {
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

        // 7. Reasoning starvation floor (`MIN_ANTI_FORCING_MAX_TOKENS = 1024`).
        for key in [
            "max_tokens",
            "max_output_tokens",
            "max_completion_tokens",
            "maxOutputTokens",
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

    // 8a. Turn-1 `previous_response_id`: reject any non-null value unless explicitly permitted as
    //     the real Turn 1 immediately following an attested Codex WS Turn-1 warm-up (in which case
    //     it must still be a valid non-empty string).
    if is_first_turn && has_any_non_null_previous_response_id(req_val) {
        if !allow_attested_warmup_prev_id {
            bail!(
                "POLICY_REJECTED: Turn-1 previous_response_id is forbidden (opaque prior state)"
            );
        }
        let all_non_null_valid = ["/previous_response_id", "/request/previous_response_id"]
            .iter()
            .filter_map(|&ptr| req_val.pointer(ptr))
            .filter(|v| !v.is_null())
            .all(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()));
        if !all_non_null_valid || !has_previous_response_id(req_val) {
            bail!("POLICY_REJECTED: malformed Turn-1 previous_response_id (must be a non-empty string)");
        }
    }

    // 8b. Turn-1 Assistant/Non-Message Prefill & Smuggling (NEVER relaxed by `previous_response_id`!).
    for ptr in [
        "/messages",
        "/request/messages",
        "/contents",
        "/request/contents",
    ] {
        check_turn_messages_prefill(req_val, ptr, is_first_turn)?;
    }
    for ptr in ["/input", "/request/input"] {
        check_openai_input_prefill(req_val, ptr, is_first_turn)?;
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

    // Even an empty object `{}` enables built-in web search in OpenAI Chat Completions.
    for ptr in ["/web_search_options", "/request/web_search_options"] {
        if req_val.pointer(ptr).is_some_and(|v| !v.is_null()) {
            return true;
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

    for ptr in ["/tool_choice", "/request/tool_choice"] {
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

    for ptr in ["/function_call", "/request/function_call"] {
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
                let ty_trimmed = ty.trim();
                if !ty_trimmed.eq_ignore_ascii_case("text")
                    && !ty_trimmed.eq_ignore_ascii_case("input_text")
                {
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

    if ["/generate", "/request/generate"]
        .iter()
        .any(|&ptr| matches!(req_val.pointer(ptr), Some(Value::Bool(false))))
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
        let sorted_models: BTreeSet<String> = p
            .allowed_models
            .iter()
            .map(|m| canonicalize_model_id(m).0)
            .filter(|m| !m.is_empty())
            .collect();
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

    if trimmed.starts_with("WS ") {
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("(error)")
            || lower.contains("(response.failed)")
            || lower.contains("(response.incomplete)")
        {
            bail!(
                "POLICY_REJECTED: unsuccessful upstream WebSocket response status {:?}",
                status
            );
        }
        if lower.ends_with("(response.completed)") || lower.ends_with("(response.done)") {
            return Ok(());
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

struct ResponseScan {
    info: ExtractedResponsePolicyInfo,
    observed_raw_models: Vec<String>,
    observed_tier_efforts: Vec<ReasoningEffort>,
}

fn record_echoed_effort(echoed_effort: &mut Option<ReasoningEffort>, eff: ReasoningEffort) {
    *echoed_effort = Some(match *echoed_effort {
        Some(prev) => prev.min(eff),
        None => eff,
    });
}

fn inspect_response_value(
    val: &Value,
    raw_model: &mut Option<String>,
    echoed_effort: &mut Option<ReasoningEffort>,
    observed_raw_models: &mut Vec<String>,
    observed_tier_efforts: &mut Vec<ReasoningEffort>,
) -> Result<()> {
    let mut picked_primary = false;
    for &ptr in RESPONSE_MODEL_POINTERS {
        if let Some(s) = val
            .pointer(ptr)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !picked_primary {
                *raw_model = Some(s.to_string());
                picked_primary = true;
            }
            if !observed_raw_models.iter().any(|existing| existing == s) {
                observed_raw_models.push(s.to_string());
            }
            if let (_, Some(tier)) = canonicalize_model_id(s) {
                observed_tier_efforts.push(tier);
            }
        }
    }

    for &ptr in RESPONSE_DISABLED_OBJECT_POINTERS {
        if matches!(val.pointer(ptr), Some(Value::Null | Value::Bool(false))) {
            record_echoed_effort(echoed_effort, ReasoningEffort::None);
        }
    }

    for &ptr in RESPONSE_THINKING_TYPE_POINTERS {
        let Some(type_val) = val.pointer(ptr) else {
            continue;
        };
        match type_val {
            Value::Null => record_echoed_effort(echoed_effort, ReasoningEffort::None),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "disabled" => record_echoed_effort(echoed_effort, ReasoningEffort::None),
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
        record_echoed_effort(echoed_effort, eff);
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
        record_echoed_effort(echoed_effort, eff);
    }

    Ok(())
}

fn inspect_response_value_or_array(
    val: &Value,
    raw_model: &mut Option<String>,
    echoed_effort: &mut Option<ReasoningEffort>,
    observed_raw_models: &mut Vec<String>,
    observed_tier_efforts: &mut Vec<ReasoningEffort>,
) -> Result<()> {
    match val {
        Value::Array(items) => {
            for item in items {
                inspect_response_value_or_array(
                    item,
                    raw_model,
                    echoed_effort,
                    observed_raw_models,
                    observed_tier_efforts,
                )?;
            }
        }
        _ => {
            inspect_response_value(
                val,
                raw_model,
                echoed_effort,
                observed_raw_models,
                observed_tier_efforts,
            )?;
        }
    }
    Ok(())
}

fn is_strict_json_security_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("duplicate JSON key") || msg.contains("maximum node limit")
}

fn inspect_response_body(response_body: &[u8]) -> Result<ResponseScan> {
    let mut raw_model: Option<String> = None;
    let mut echoed_effort: Option<ReasoningEffort> = None;
    let mut observed_raw_models: Vec<String> = Vec::new();
    let mut observed_tier_efforts: Vec<ReasoningEffort> = Vec::new();

    if response_body.is_empty() {
        return Ok(ResponseScan {
            info: ExtractedResponsePolicyInfo::default(),
            observed_raw_models,
            observed_tier_efforts,
        });
    }

    let text = String::from_utf8_lossy(response_body);
    let trimmed = text.trim_start_matches('\u{feff}').trim();

    match parse_json_str_no_duplicate_keys(trimmed) {
        Ok(val) => {
            inspect_response_value_or_array(
                &val,
                &mut raw_model,
                &mut echoed_effort,
                &mut observed_raw_models,
                &mut observed_tier_efforts,
            )?;
        }
        Err(err) if is_strict_json_security_error(&err) => {
            bail!("POLICY_REJECTED: {err:#}");
        }
        Err(_) => {
            // Parse SSE (`data: {...}` / `data: [{...}]`) and NDJSON (lines starting with `{` or `[`).
            for line in trimmed.lines() {
                let line = line.trim();
                let json_candidate = if let Some(rest) = line.strip_prefix("data:") {
                    let payload = rest.trim();
                    if payload.is_empty() || payload == "[DONE]" {
                        continue;
                    }
                    payload
                } else if line.starts_with('{') || line.starts_with('[') {
                    line
                } else {
                    continue;
                };

                match parse_json_str_no_duplicate_keys(json_candidate) {
                    Ok(val) => {
                        inspect_response_value_or_array(
                            &val,
                            &mut raw_model,
                            &mut echoed_effort,
                            &mut observed_raw_models,
                            &mut observed_tier_efforts,
                        )?;
                    }
                    Err(err) if is_strict_json_security_error(&err) => {
                        bail!("POLICY_REJECTED: {err:#}");
                    }
                    Err(_) => {}
                }
            }
        }
    }

    let canonical_model = raw_model
        .as_deref()
        .map(|m| canonicalize_model_id(m).0)
        .filter(|c| !c.is_empty());

    Ok(ResponseScan {
        info: ExtractedResponsePolicyInfo {
            raw_model,
            canonical_model,
            echoed_effort,
        },
        observed_raw_models,
        observed_tier_efforts,
    })
}

/// Best-effort extraction of served model and echoed reasoning effort from an attested upstream
/// response body (single JSON object/array, SSE `data: {...}`, or NDJSON `{...}` lines).
pub fn extract_response_model_and_effort(response_body: &[u8]) -> ExtractedResponsePolicyInfo {
    inspect_response_body(response_body)
        .map(|scan| scan.info)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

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
                 {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_1\",\"model\":\"gpt-6.2-astra\",\"reasoning\":{{\"effort\":\"{effort}\"}}}}}}\n"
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
            "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.2-sol\",\"reasoning\":{\"effort\":\"high\"}}}\n\n"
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

            let claude_sse = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5-20261101\"}}\n\n";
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

            let agy_sse = "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]}}],\"modelVersion\":\"gemini-4-neon\"}}\n\n";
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

        // 5. Hint fallback works ONLY when response body omitted model.
        let hint_ok = policy
            .validate_response(&codex_req_info, missing_model_resp, Some("gpt-6.2-astra"))
            .unwrap();
        assert_eq!(hint_ok.canonical_model.as_deref(), Some("gpt-6.2-astra"));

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

        // `output_config.effort: "high"` WITHOUT `thinking` MUST yield None and fail >= Minimal / FrontierHigh!
        let oc_without_thinking = br#"{"model":"claude-opus-5-5","output_config":{"effort":"high"},"messages":[]}"#;
        let info = extract_request_model_and_effort(oc_without_thinking).unwrap();
        assert_eq!(info.effective_effort, Some(ReasoningEffort::None));
        assert!(
            info.effort_signals
                .iter()
                .any(|(k, e)| k == "thinking.absent" && *e == ReasoningEffort::None)
        );
        assert!(policy.validate_request(oc_without_thinking).is_err());
        assert!(minimal_policy.validate_request(oc_without_thinking).is_err());
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("api.anthropic.com"),
                    Some("/v1/messages"),
                    oc_without_thinking,
                )
                .is_err()
        );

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

        // 5. SSE `data: [{...}]` array unwrapping catches both effort downgrades and model swaps!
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

        let sse_array_ok =
            "data: [{\"response\":{\"model\":\"gpt-6.2-astra\",\"reasoning\":{\"effort\":\"high\"}}}]\n\n";
        let ok = policy
            .validate_response(&codex_req_info, sse_array_ok.as_bytes(), None)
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
        let valid_resp = br#"{"type":"response.completed","response":{"model":"gpt-6.2-astra","reasoning":{"effort":"high"}}}"#;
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
        // Known LLM hosts (including case, whitespace, trailing FQDN dot, numeric port, Vertex AI regions).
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
            "us-central1-aiplatform.googleapis.com",
            "europe-west4-aiplatform.googleapis.com",
            "global-aiplatform.googleapis.com.",
        ] {
            assert!(
                is_known_llm_host(ok_host),
                "expected known LLM host {ok_host:?} to be accepted"
            );
        }

        // Unknown / attacker-controlled / malformed hosts MUST fail closed.
        for bad_host in [
            "",
            "   ",
            "evil.attacker.com",
            "localhost",
            "127.0.0.1",
            "api.openai.com.evil.com",
            "evil.api.anthropic.com",
            "-aiplatform.googleapis.com",
            "--aiplatform.googleapis.com",
            "aiplatform.googleapis.com",
            "evil.com-aiplatform.googleapis.com",
            "api.anthropic.com..",
            "api.anthropic.com:evil",
        ] {
            assert!(
                !is_known_llm_host(bad_host),
                "expected untrusted/malformed host {bad_host:?} to be rejected"
            );
        }

        // Host-to-model provider binding.
        assert!(host_matches_canonical_model_provider(
            "api.anthropic.com",
            "claude-opus-5-5"
        ));
        assert!(host_matches_canonical_model_provider(
            "API.ANTHROPIC.COM.",
            "CLAUDE-FABLE-5-2"
        ));
        assert!(!host_matches_canonical_model_provider(
            "api.openai.com",
            "claude-opus-5-5"
        ));
        assert!(!host_matches_canonical_model_provider(
            "evil.attacker.com",
            "claude-opus-5-5"
        ));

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
            "us-central1-aiplatform.googleapis.com",
        ] {
            assert!(host_matches_canonical_model_provider(
                google_host,
                "gemini-4-neon"
            ));
        }
        assert!(!host_matches_canonical_model_provider(
            "api.openai.com",
            "gemini-4-neon"
        ));
        assert!(!host_matches_canonical_model_provider(
            "api.anthropic.com",
            "gemini-4-neon"
        ));
        assert!(!host_matches_canonical_model_provider(
            "evil.attacker.com",
            "gemini-4-neon"
        ));

        // Unknown model prefix still requires a known LLM host (fails closed against self-hosted domains).
        assert!(host_matches_canonical_model_provider(
            "api.openai.com",
            "custom-frontier-1"
        ));
        assert!(!host_matches_canonical_model_provider(
            "evil.attacker.com",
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

        let vertex_gemini_req = br#"{"model":"gemini-4-neon","generationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#;
        assert!(
            policy
                .validate_request_for_endpoint(
                    Some("us-central1-aiplatform.googleapis.com"),
                    Some("/v1/projects/p/locations/us-central1/publishers/google/models/gemini-4-neon:streamGenerateContent"),
                    vertex_gemini_req,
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
}
