//! Anti-cheat Model + Minimum Reasoning Effort policy engine for `attest-wire`.
//!
//! Enforced both live on the Verifier (pre-send on every decoded request body AND
//! post-response on every attested upstream response) and offline during
//! `attest-wire verify`. Supports arbitrary user allowlists / minimum reasoning
//! floors as well as the built-in [`PolicyPreset::FrontierHigh`] preset covering
//! OpenAI (Astra, Sol), Anthropic (Fable, Opus), and Google (Neon) at `high` or
//! above reasoning effort.

use std::{fmt, str::FromStr};

use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Latest frontier models across OpenAI (Astra, Sol), Anthropic (Fable, Opus),
/// and Google (Neon) enforced by [`PolicyPreset::FrontierHigh`].
pub const FRONTIER_HIGH_MODELS: &[&str] = &[
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "claude-fable-5-2",
    "claude-opus-5-5",
    "gemini-4-neon",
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
    "/output_config/effort",
];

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
        let info = extract_request_model_and_effort(decoded_req_body).map_err(|err| {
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
        let mut scan = inspect_response_body(response_body);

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
///    `"-high"`, `"-medium"`, `"-low"`, `"-minimal"`) ONLY when preceded by a non-empty base,
///    recording the stripped tier as `Some(ReasoningEffort)`.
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

/// Extracts model and ALL provider reasoning-effort signals from a decoded LLM API JSON request.
///
/// Uses a strict anti-conflict rule: `effective_effort` is the MINIMUM across all extracted
/// `effort_signals`, so mixing a high effort in one field with a downgrade or disabled thinking
/// in another field is always caught.
pub fn extract_request_model_and_effort(
    decoded_json_bytes: &[u8],
) -> Result<ExtractedRequestPolicyInfo> {
    let val: Value =
        serde_json::from_slice(decoded_json_bytes).context("parse request body as JSON")?;
    if !val.is_object() {
        bail!("request JSON body must be a JSON object");
    }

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
                effort_signals.push(("model_tier_suffix".to_string(), e1));
            }
            if let Some(e2) = t2
                && t2 != t1
            {
                effort_signals.push(("request.model_tier_suffix".to_string(), e2));
            }
            (Some(m1.to_string()), (!c1.is_empty()).then_some(c1))
        }
        (Some(m), None) | (None, Some(m)) => {
            let (c, tier) = canonicalize_model_id(m);
            if let Some(e) = tier {
                effort_signals.push(("model_tier_suffix".to_string(), e));
            }
            (Some(m.to_string()), (!c.is_empty()).then_some(c))
        }
        (None, None) => (None, None),
    };

    // 2. OpenAI / Codex (HTTP `/v1/responses` & WebSocket `response.create`).
    if let Some(reasoning) = val.get("reasoning") {
        match reasoning {
            Value::Null | Value::Bool(false) => {
                effort_signals.push(("reasoning".to_string(), ReasoningEffort::None));
            }
            Value::Object(map) => {
                if let Some(eff_val) = map.get("effort") {
                    let eff = parse_effort_field(eff_val, "reasoning.effort")?;
                    effort_signals.push(("reasoning.effort".to_string(), eff));
                }
            }
            other => bail!("invalid reasoning field: {other}"),
        }
    }
    if let Some(re_val) = val.get("reasoning_effort") {
        let eff = parse_effort_field(re_val, "reasoning_effort")?;
        effort_signals.push(("reasoning_effort".to_string(), eff));
    }

    // 3. Anthropic / Claude (`/v1/messages`).
    if let Some(oc_eff) = val.pointer("/output_config/effort") {
        let eff = parse_effort_field(oc_eff, "output_config.effort")?;
        effort_signals.push(("output_config.effort".to_string(), eff));
    }
    if let Some(top_eff) = val.get("effort") {
        let eff = parse_effort_field(top_eff, "effort")?;
        effort_signals.push(("effort".to_string(), eff));
    }
    if let Some(thinking) = val.get("thinking") {
        match thinking {
            Value::Null | Value::Bool(false) => {
                effort_signals.push(("thinking".to_string(), ReasoningEffort::None));
            }
            Value::Object(map) => {
                if let Some(type_val) = map.get("type") {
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
                            if let Some(budget_val) = map.get("budget_tokens") {
                                let tier =
                                    parse_budget_value(budget_val, "thinking.budget_tokens")?;
                                effort_signals.push(("thinking.budget_tokens".to_string(), tier));
                            }
                        }
                        "adaptive" => {
                            // Do NOT fabricate an effort level from `adaptive` alone;
                            // callers must supply an explicit `output_config.effort` (or equivalent).
                        }
                        other => bail!("unknown thinking.type {:?}", other),
                    }
                }
            }
            other => bail!("invalid thinking field: {other}"),
        }
    }

    // 4. Google / Antigravity (`streamGenerateContent` / `generateContent`).
    for &ptr in GOOGLE_THINKING_CONFIG_POINTERS {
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

                let include_thoughts = map
                    .get("includeThoughts")
                    .or_else(|| map.get("include_thoughts"))
                    .and_then(Value::as_bool);
                if !had_level_or_budget && include_thoughts == Some(false) {
                    effort_signals.push((
                        "thinkingConfig.includeThoughts=false".to_string(),
                        ReasoningEffort::None,
                    ));
                }
            }
            other => bail!("invalid thinkingConfig at {ptr}: {other}"),
        }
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

struct ResponseScan {
    info: ExtractedResponsePolicyInfo,
    observed_raw_models: Vec<String>,
    observed_tier_efforts: Vec<ReasoningEffort>,
}

fn inspect_response_value(
    val: &Value,
    raw_model: &mut Option<String>,
    echoed_effort: &mut Option<ReasoningEffort>,
    observed_raw_models: &mut Vec<String>,
    observed_tier_efforts: &mut Vec<ReasoningEffort>,
) {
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

    for &ptr in RESPONSE_EFFORT_POINTERS {
        let Some(eff_val) = val.pointer(ptr) else {
            continue;
        };
        let parsed = match eff_val {
            Value::Null => Some(ReasoningEffort::None),
            Value::String(s) => ReasoningEffort::from_str(s).ok(),
            _ => None,
        };
        if let Some(eff) = parsed {
            *echoed_effort = Some(match *echoed_effort {
                Some(prev) => prev.min(eff),
                None => eff,
            });
        }
    }
}

fn inspect_response_body(response_body: &[u8]) -> ResponseScan {
    let mut raw_model: Option<String> = None;
    let mut echoed_effort: Option<ReasoningEffort> = None;
    let mut observed_raw_models: Vec<String> = Vec::new();
    let mut observed_tier_efforts: Vec<ReasoningEffort> = Vec::new();

    if response_body.is_empty() {
        return ResponseScan {
            info: ExtractedResponsePolicyInfo::default(),
            observed_raw_models,
            observed_tier_efforts,
        };
    }

    let text = String::from_utf8_lossy(response_body);
    let trimmed = text.trim_start_matches('\u{feff}').trim();

    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        match &val {
            Value::Array(items) => {
                for item in items {
                    inspect_response_value(
                        item,
                        &mut raw_model,
                        &mut echoed_effort,
                        &mut observed_raw_models,
                        &mut observed_tier_efforts,
                    );
                }
            }
            _ => {
                inspect_response_value(
                    &val,
                    &mut raw_model,
                    &mut echoed_effort,
                    &mut observed_raw_models,
                    &mut observed_tier_efforts,
                );
            }
        }
    } else {
        // Parse SSE (`data: {...}`) and NDJSON (lines starting with `{`).
        for line in trimmed.lines() {
            let line = line.trim();
            let json_candidate = if let Some(rest) = line.strip_prefix("data:") {
                let payload = rest.trim();
                if payload.is_empty() || payload == "[DONE]" {
                    continue;
                }
                payload
            } else if line.starts_with('{') {
                line
            } else {
                continue;
            };

            if let Ok(val) = serde_json::from_str::<Value>(json_candidate) {
                inspect_response_value(
                    &val,
                    &mut raw_model,
                    &mut echoed_effort,
                    &mut observed_raw_models,
                    &mut observed_tier_efforts,
                );
            }
        }
    }

    let canonical_model = raw_model
        .as_deref()
        .map(|m| canonicalize_model_id(m).0)
        .filter(|c| !c.is_empty());

    ResponseScan {
        info: ExtractedResponsePolicyInfo {
            raw_model,
            canonical_model,
            echoed_effort,
        },
        observed_raw_models,
        observed_tier_efforts,
    }
}

/// Best-effort extraction of served model and echoed reasoning effort from an attested upstream
/// response body (single JSON object/array, SSE `data: {...}`, or NDJSON `{...}` lines).
pub fn extract_response_model_and_effort(response_body: &[u8]) -> ExtractedResponsePolicyInfo {
    inspect_response_body(response_body).info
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
}
