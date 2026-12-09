//! Anti-cheat Model + Minimum Reasoning Effort policy engine for `noldor`.
//!
//! Enforced both live on the Verifier (pre-send on every decoded request body AND
//! post-response on every attested upstream response) and offline during
//! `noldor verify`. Supports arbitrary user allowlists / minimum reasoning
//! floors as well as the built-in [`PolicyPreset::FrontierHigh`] preset covering
//! OpenAI (Astra, Sol), Anthropic (Fable, Opus), and Google (Neon) at `high` or
//! above reasoning effort.

use std::{fmt, str::FromStr};

use anyhow::{Context as _, Result, bail};
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum number of JSON values/nodes permitted in a single parsed JSON document to guard
/// against unbounded flat-array / flat-object memory exhaustion DoS.
pub const MAX_JSON_NODES: usize = 250_000;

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

/// Enforced model allowlist and minimum reasoning effort policy.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPolicy {
    pub allowed_models: Vec<String>,
    pub min_reasoning_effort: Option<ReasoningEffort>,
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
        let info = extract_request_model_and_effort_for_endpoint(host, target, decoded_req_body)
            .map_err(|err| {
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

        Ok(info)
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
    } else {
        trimmed
            .split_once(':')
            .map(|(h, _)| h)
            .unwrap_or(trimmed.as_str())
    };
    without_port.trim_end_matches('.').to_string()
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
            extract_anthropic_effort(&val, &mut effort_signals)?;
        }
        RequestProviderScope::OpenAiResponses => {
            extract_openai_reasoning(&val, &mut effort_signals)?;
        }
        RequestProviderScope::OpenAiChatCompletions => {
            let has_re = extract_openai_reasoning_effort(&val, &mut effort_signals)?;
            if has_re {
                extract_openai_reasoning(&val, &mut effort_signals)?;
            }
        }
        RequestProviderScope::OpenAiGeneric => {
            extract_openai_reasoning(&val, &mut effort_signals)?;
            extract_openai_reasoning_effort(&val, &mut effort_signals)?;
        }
        RequestProviderScope::GoogleCloudCode => {
            extract_google_thinking_config(
                &val,
                GOOGLE_CLOUDCODE_THINKING_CONFIG_POINTERS,
                &mut effort_signals,
            )?;
        }
        RequestProviderScope::GoogleGeneric => {
            extract_google_thinking_config(
                &val,
                GOOGLE_THINKING_CONFIG_POINTERS,
                &mut effort_signals,
            )?;
        }
        RequestProviderScope::Unknown => {
            extract_openai_reasoning(&val, &mut effort_signals)?;
            extract_openai_reasoning_effort(&val, &mut effort_signals)?;
            extract_anthropic_effort(&val, &mut effort_signals)?;
            extract_google_thinking_config(
                &val,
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
}
