//! Shared HTTP response framing for policy inspection, receipt replay and previews.

use std::borrow::Cow;

use anyhow::{Result, bail};

/// Maximum number of `data:` lines buffered within a single SSE event block before failing closed.
pub const MAX_SSE_EVENT_DATA_LINES: usize = 4_096;

/// Maximum cumulative payload bytes buffered across `data:` lines within a single SSE event block
/// before failing closed (guards against memory exhaustion prior to joining/parsing).
pub const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of RFC 7464 `application/json-seq` records inspected in a single response body
/// before failing closed.
pub const MAX_JSON_SEQ_RECORDS: usize = 16_384;

/// Explicit wire framing of an upstream HTTP/WebSocket response body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseBodyFraming {
    Auto,
    Json,
    Sse,
    Ndjson,
    JsonSeq,
}

impl ResponseBodyFraming {
    /// Match the last nonempty media type. An explicit, unknown type selects Auto.
    pub(crate) fn from_headers(headers: &[(String, String)]) -> Self {
        let media = headers
            .iter()
            .rev()
            .filter(|(name, _)| name.trim().eq_ignore_ascii_case("content-type"))
            .filter_map(|(_, value)| value.split(';').next())
            .map(str::trim)
            .find(|media| !media.is_empty())
            .unwrap_or_default();
        if media.eq_ignore_ascii_case("text/event-stream") {
            Self::Sse
        } else if media.eq_ignore_ascii_case("application/json-seq") {
            Self::JsonSeq
        } else if media.eq_ignore_ascii_case("application/x-ndjson")
            || media.eq_ignore_ascii_case("application/ndjson")
            || media.eq_ignore_ascii_case("application/jsonl")
        {
            Self::Ndjson
        } else if media.eq_ignore_ascii_case("application/json")
            || media.to_ascii_lowercase().ends_with("+json")
        {
            Self::Json
        } else {
            Self::Auto
        }
    }
}

pub(crate) fn trim_json_whitespace(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r', '\n'])
}

/// WHATWG EventSource-compliant line splitter handling `\r\n`, `\n`, and lone `\r`
/// (consuming `\r\n` as a single line terminator).
pub(crate) struct SseLines<'a> {
    rest: &'a str,
}

impl<'a> SseLines<'a> {
    pub(crate) fn new(s: &'a str) -> Self {
        Self { rest: s }
    }

    fn next_with_ending(&mut self) -> Option<(&'a str, &'a str)> {
        if self.rest.is_empty() {
            return None;
        }
        let Some(end) = self.rest.find(['\r', '\n']) else {
            return Some((std::mem::take(&mut self.rest), ""));
        };
        let (line, rest) = self.rest.split_at(end);
        let (ending, tail) = rest.split_at(if rest.starts_with("\r\n") { 2 } else { 1 });
        self.rest = tail;
        Some((line, ending))
    }
}

impl<'a> Iterator for SseLines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_ending().map(|(line, _)| line)
    }
}

/// Receipt rewriting preserves every line's original delimiter.
pub(crate) fn sse_lines_with_endings(text: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut lines = SseLines::new(text);
    std::iter::from_fn(move || lines.next_with_ending())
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

pub(crate) enum StreamFrame<'a> {
    Sse {
        name: Option<&'a str>,
        data: Cow<'a, str>,
        dispatched: bool,
    },
    Ndjson {
        malformed_prefix: bool,
    },
}

/// WHATWG dispatch uses only empty lines. Auto selection becomes sticky at
/// the first SSE field, even a comment. EOF data is visible only to inspection.
pub(crate) struct SseFrames<'a> {
    lines: SseLines<'a>,
    data: Vec<&'a str>,
    pub(crate) saw_sse: bool,
}

impl<'a> SseFrames<'a> {
    pub(crate) fn new(text: &'a str, framing: ResponseBodyFraming) -> Self {
        Self {
            lines: SseLines::new(text),
            data: Vec::new(),
            saw_sse: framing == ResponseBodyFraming::Sse,
        }
    }
}

impl<'a> Iterator for SseFrames<'a> {
    type Item = Result<StreamFrame<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.data.clear();
        let mut bytes = 0;
        let mut name = None;
        let mut malformed_prefix = false;
        let mut dispatched = false;
        for line in self.lines.by_ref() {
            if line.is_empty() {
                if !self.data.is_empty() {
                    dispatched = true;
                    break;
                }
                name = None;
                continue;
            }
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "event" => name = (!value.is_empty()).then_some(value),
                "data" => {
                    self.saw_sse = true;
                    if let Err(err) = push_sse_data_line(&mut self.data, &mut bytes, value) {
                        return Some(Err(err));
                    }
                }
                "" | "id" | "retry" => {}
                _ => {
                    if !self.saw_sse {
                        let trimmed = trim_json_whitespace(line);
                        if trimmed.starts_with(['{', '[']) {
                            return Some(Ok(StreamFrame::Ndjson { malformed_prefix }));
                        }
                        malformed_prefix |= !trimmed.is_empty();
                    }
                    continue;
                }
            }
            self.saw_sse = true;
        }
        let data = match self.data.as_slice() {
            [] => return None,
            [one] => Cow::Borrowed(*one),
            lines => Cow::Owned(lines.join("\n")),
        };
        Some(Ok(StreamFrame::Sse {
            name,
            data,
            dispatched,
        }))
    }
}
