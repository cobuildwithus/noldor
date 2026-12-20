# Changelog

All notable changes to `noldor` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.36] - 2026-12-20

- Support Claude Code `2.1.352+` midnight UTC `date_change` system notifications (`"The date has changed. Today's date is now YYYY-MM-DD."` with strict Gregorian calendar date validation) in both standalone and 2-block prompt-cached `[date_change, slow_command_nudge]` trailing `role: "system"` updates so long Opus sessions crossing `00:00:00Z` never fail with `assistant_turn_mismatch`.

## [0.4.35] - 2026-12-19

- Support Claude Code `2.1.352+` 2-block prompt-cached trailing `role: "system"` updates (`blocks[0]` = cached persistent silence/cwd/edited-file/MCP updates, `blocks[1]` = uncached ephemeral slow-command reminder) in both live `TurnContinuityAnchor` and offline transcript comparison, allowing ONLY `blocks[1]` to be stripped on the subsequent turn while enforcing strict verbatim persistence of `blocks[0]`.
- Stage an isolated `PreToolUse` hook in AGY's ephemeral `<fake_home>/.gemini/config/hooks.json` when `--allow-tools` is enabled (matching Claude Code's `--disallowedTools=WebSearch,WebFetch,Monitor`) so built-in side-channel tools (`search_web`, subagents, workflows, swarms, cron schedules, browser subagent) are cleanly denied locally before they can invoke secondary non-frontier models over the attested proxy and fail long sessions with `model_not_allowed`.

## [0.4.34] - 2026-12-19

- Support Claude Code `2.1.352+` ephemeral trailing `role: "system"` slow-command reminders in both live streaming `TurnContinuityAnchor` and offline receipt chain verification (accepting the new allowlisted reminder, simultaneous distinct allowlisted nudges, and Claude Code's removal/re-insertion of the ephemeral trailing reminder across consecutive tool-calling turns).
- Route `oauth2.googleapis.com:443` through local inspected TLS termination in `agy_proxy` with strict SNI, `Host`, and OAuth2 token/cert path allowlisting, fixing `agy 1.6.1+` OAuth token refresh hangs caused by TLS 1.3 GREASE ECH (`0xfe0d`) rejection on raw passthrough tunnels while maintaining zero ECH inner-SNI smuggling exposure.
- Accept archived `paper-review-v3:<id>:recheck:<sha>` task IDs during read-only `review_tools_sha384` receipt verification in `noldor verify`.

## [0.4.33] - 2026-12-19

- Remove hand-rolled verifier-executed paper-review tools (`--review-tools`, `review-runner`, `--review-worker`, `scripts/review_math.py`, and `noldor-review-worker.service`). Paper audits now run directly with unrestricted multi-turn native tools (`noldor run --allow-tools --workdir <DIR>`) and reproduce offline in Docker CI.
- Add `--workdir <DIR>` to `noldor run` (requires `--allow-tools`) so Claude Code, Codex, and Antigravity can operate inside a caller-managed working directory without deleting it on exit while keeping credential and profile directories isolated and ephemeral.
- Retain read-only `review_tools_sha384` verification in `noldor verify` and keep daemon protocol v9 (`MIN = 6`) so archived 0.4.31–0.4.32 receipts and existing clients remain fully compatible.

## [0.4.32] - 2026-12-17

- Accept live Claude Code and Codex 0.177+ Turn-1 review envelopes.

## [0.4.31] - 2026-12-17

- Single-session verified paper-review tools (superseded in 0.4.33 by frontier Docker CI replay).

## [0.4.30] - 2026-12-16

- Keep Antigravity streaming requests active while the verifier checks slow responses. Local SSE comments contain no model output.
- Verify thought-only Gemini 4 Neon continuations in committed summary sessions. Each resumption must match the previous checkpoint and the full original request. The signed count and every segment can be checked with the encrypted archive. Deploy the v8 verifier before updating clients.

## [0.4.29] - 2026-12-16

- Check a local encrypted archive with `noldor verify --summary-receipt … --audit-log … --audit-key …`. Noldor verifies the signed root and every request and response in memory. It reports the count without writing a plaintext transcript. Selective reveals and local archive checks use the same checks for tools, audio and ordered inputs. Existing receipt formats and verifier services are unchanged.

## [0.4.28] - 2026-12-16

- Report a failed local HTTP or WebSocket response write or flush as `response_delivery_failed`. Managed runs stop before another retry can mask the interruption. Standalone relays continue serving other clients and report the failure at shutdown. Upstream receipts, the verifier service and the wire format are unchanged.

## [0.4.27] - 2026-12-16

- Evaluate dense numerical scripts within the existing 1,500-byte, 48-statement and 32-result limits. Counting Python syntax tree nodes could reject valid programs because operators and variable references introduce extra nodes. The worker and offline interpreter still accept only the restricted scalar language. Previously accepted programs produce identical bytes.

## [0.4.26] - 2026-12-16

- Stop a managed provider run as soon as a connection fails its audit. A later retry cannot repair the earlier connection. Keep the first failure reason and continue to allow retries after a clean audit. The verifier protocol, signed receipts and standalone relay are unchanged.
- Supply an isolated Codex app-server configuration for audio and single-use prompts. Preserve the requested effort, choose the transport from the task, allow time for proof setup and disable provider retries for recordings.
- Pass Neon’s effort explicitly to Antigravity as well as in the model suffix. Reject conflicting values before starting a session.
- Stream large Antigravity prompts over standard input. Accept up to 190,000 UTF-8 bytes per prompt, including follow-ups. Reserve room for provider metadata to avoid signing a truncated message. Report Antigravity sign-in timeouts separately from model policy errors.

## [0.4.25] - 2026-12-16

- Use streaming HTTP for isolated Codex runs with ChatGPT sign-in. Recognize passive response metadata across verified tasks and keep native tool sessions linked when Codex omits redundant turn metadata.
- Make Codex audio template hashes reproducible across fresh runs with typed message metadata. Accept typed reply metadata in two-turn handoffs only when the first answer matches. Keep developer instructions, provenance, and file order bound. Earlier single-turn receipts still verify.
- Give Claude Code and Antigravity time to receive the first byte of a verified response. Keep the shorter idle timeout after the stream starts.
- Stop on terminal verifier rejections and report the original cause even if a provider retries. Fail on incomplete connection audits or a started summary-only audio session missing its required proof. The signed receipt fields are unchanged.
- Upgrade verifiers before relays. The verifier also supports protocol v6 for clients that independently compute the earlier audio and tool summaries. New relays require protocol v7 and stop before dispatch on older verifiers.
- Support PostgreSQL Unix sockets when local plaintext is explicitly enabled. The default still requires TLS.

## [0.4.24] - 2026-12-16

- Allow one fresh WebSocket setup for an audio follow-up or ordered prompt when the TLS audit proves a clean close with no application bytes and no turns. A model request still gets one dispatch. The verifier protocol and signed fields stay unchanged.

## [0.4.23] - 2026-12-16

- Support one single-use WebSocket prompt with ordered MPEG attachments, a durable cross-account task check and an independently verifiable summary and reveal. Existing receipt fields and daemon messages retain their wire format.

## [0.4.21] - 2026-12-15

- Release large WebSocket request buffers earlier when signing deferred session summaries. Signed per-turn receipts retain the original bytes.
- Return exit status 6 when the verifier withholds an audio follow-up response. The relay still fails closed and preserves the generic refusal without revealing the response.

## [0.4.20] - 2026-12-15

- Add opt-in numerical review receipts with an isolated worker, a bounded interpreter and exact input and output hashes. Use `noldor review-runner` to reproduce the calculations offline.
- Count successful local calculations as signed artifacts even though they open no public HTTPS connections. Give them a separate queue so downloads cannot block calculations.
- Recognize linked paper review turns with the same limits on passive transport metadata as the initial reading.

## [0.4.19] - 2026-12-15

- Report tool activity for Westmarch paper reviews when Codex sends a tool catalog, an empty setup turn or passive moderation events. Unknown data still leaves the verdict undecided. A tool call still takes precedence. Receipt formats and verifier protocol v6 are unchanged.

## [0.4.18] - 2026-12-15

- Allow 64 concurrent direct loopback connections by default. Explicit limits and defaults for remote and proxied clients are unchanged.
- Use two Tokio workers for each audio handoff relay. This keeps a batch of relays from starting a separate pool sized to every CPU for each recording. No changes to the signed format or protocol.

## [0.4.17] - 2026-12-14

- Recognize empty moderation envelopes and paired prompt and answer checks on the active Codex audio response. Both variants are limited to WebSocket follow-ups. Populated checks must match the expected format and report no block. Unknown data and nonempty tool sections still prevent a clean verdict. Existing signatures and verifier protocol v6 are unchanged.
- Release the Unix output directory lock when its final guard drops, even if another process is starting at the same time.

## [0.4.16] - 2026-12-14

- Return exit status 5 when a relay request is blocked by the local privacy guard. Parallel listeners can distinguish this from a dropped connection without collecting relay logs. The verifier protocol, checks and receipts are unchanged.

## [0.4.15] - 2026-12-14

- Preserve tool activity verdicts across Codex audio follow-ups with empty setup requests, alternate completion frames, named usage windows and text progress events. Unknown frames still prevent a clean verdict. Diagnostics report only a fixed category and whether the request was a warm-up. Receipt formats and verifier protocol v6 are unchanged.

## [0.4.14] - 2026-12-14

- Add repeatable `noldor run --follow-up` text prompts for Claude Code and Antigravity CLI. Keep one conversation open and wait for each result before sending the next prompt. Return ordered `turn_outputs` and the final `cli_output` only after checking the complete chain and each answer. Existing signed receipt formats and the verifier protocol are unchanged.

## [0.4.13] - 2026-12-14

- Support two sequential text follow-ups after one audio upload with `audio-v4:`. The summary and selective proofs bind each answer and the next question. Existing audio proofs retain their original format.

## [0.4.12] - 2026-12-14

- Add optional `audio-v3:` proofs for a text follow-up after a single MP3 upload. The relay and verifier check all three turns on one Codex WebSocket. The signed summary binds the listening response and the follow-up to the recording. Existing audio modes and daemon protocol v6 remain compatible.

## [0.4.11] - 2026-12-14

- Add `noldor fetch` and `verify-artifact` for signed public HTTPS downloads. Bind the URL, task, policy, byte lengths, SHA-384 digests and time to the pinned verifier. Existing inference receipts and daemon v6 framing are unchanged.
- Add optional direct public YouTube stream resolution and isolated WebM-to-MP3 conversion. A missing link from the authenticated watch page stops the download.

## [0.4.10] - 2026-12-14

- Stream canonical Base64 audio into SHA-384 in the relay, verifier and offline proof checker. The decoder uses a 12 KiB scratch buffer and clears it on drop. Single-turn and two-turn digests, receipt layout and daemon protocol version 6 are unchanged.

## [0.4.9] - 2026-12-14

- Added opt-in two-turn Codex audio proofs. The verifier and relay check the opening instruction, first reply, audio and follow-up instruction, and final reply in one continuous session. Private audits can reveal either turn.
- Preserved the single-turn proof format and daemon protocol version 6. The new evidence covers the dedicated model session. The recording's origin and earlier conversations remain outside its scope.
- Added a second address family fallback when an upstream connection stalls.

## [0.4.8] - 2026-12-13

- Preserve single-turn audio evidence when Codex includes an instruction wrapper that privacy scrubbing fully removes. Additional user content still disqualifies the turn.
- Recognize passive prompt moderation metadata on the matching Codex audio stream. Ambiguous events still withhold the no-tool-call assertion. The wire protocol and signed receipt format are unchanged.

## [0.4.7] - 2026-12-12

- Added opt-in signed recording and request context digests for isolated Codex audio turns. The relay checks the same digests independently, and local reveal verification checks both against the recorded turn.
- Distinguished an inline Codex tool catalog and an audio input from tool execution. The daemon wire protocol remains at version 6.

## [0.4.6] - 2026-12-12

- Accelerate proof generation and verification on ARM64 with runtime checks for field arithmetic. The verifier image also enables hardware hashing on compatible ARM CPUs.
- Reuse TLS key schedules, reduce copying and serialization of proof and control messages, and avoid repeated parsing of verified HTTP and WebSocket responses.
- Pipeline PostgreSQL checks to reduce round trips during startup, admission and registration. Preserve transaction durability, cancellation and retry handling.
- Stabilize Linux loopback tests for mock database and proxy traffic. The signed receipt schemas and daemon protocol version 6 remain unchanged.

## [0.4.5] - 2026-12-12

- Fixed response previews that could echo user text, lose completed output or display output from a failed stream.
- Corrected WebSocket upgrade and startup byte counts and Linux peak memory reporting.
- Preserved context tags and provider-specific effort settings when building provider commands.
- Applied the same metadata limits to in-memory audit archives and exported bundles.
- Consolidated stream parsing, CLI options and reply handling. Signed receipt layouts and daemon protocol version 6 are unchanged.

## [0.4.4] - 2026-12-12

- Added `noldor run --westmarch <PUBLIC_KEY_FILE>` for hosted research. Tool access remains opt-in. Task-bound runs warn when the signer is local.
- Stopped provider retries when the verifier rejects a previously used task. The CLI explains how to recover the original receipt.
- Added Codex sign-in guidance for failed refreshes before the first turn and clearer diagnostics for unreadable Westmarch keys.
- Split summary file and turn counts in the run report while retaining the legacy count. Signed receipt formats and the daemon protocol are unchanged.
- Removed Linux build warnings and made two test fixtures independent of network timing and filesystem inode reuse.

## [0.4.3] - 2026-12-11

- **Frontier Policy Update (`src/policy.rs`):** Updated `PolicyPreset::FrontierHigh` (`FRONTIER_HIGH_MODELS`) from `gpt-6.2-astra` to `gpt-6.3-astra`.
- **Protocol & Continuity (`src/protocol.rs`, `src/protocol/window.rs`, `src/ws.rs`, `src/postgres_nullifier.rs`, `src/types.rs`):**
  - Handle Gemini empty-response SSE metadata trailers and Claude MCP disconnect system notices; support POSIX heredocs, herestrings, and read-only `$VAR` expansions on known non-`cd` Bash commands.
  - Preserve first local delivery I/O errors and disable keep-alive on partial write/flush failure without discarding valid verification/audit results; propagate negotiated `self-bench` window sizes and manage benchmark tasks via `JoinSet`; fix WS upgrade Ferret-reset metrics, WS receipt timer boundaries, and `WsStreamDecoder::has_pending_messages()` vs `has_buffered_incomplete()`.
  - Borrow transcript arrays (`Cow`), reuse validated prefix digests, consolidate 6-pass `TurnContinuityAnchor` response extraction into one pass, offload close-time audit replay to `spawn_blocking`, eliminate windowed `ServerRecord` payload clones, share zeroizing retained WS request buffers, combine PostgreSQL WS admission reads into one transaction, and unify HTTP/WS verifier turn finalization, Record-0 prep, post-handshake processing, streamed tool accumulation, continuity comparison, daemon recovery, and `Record0Layout` validation.
- **Crypto, ZK, PQ, TLS, TEE & Nullifier (`src/zk_engine.rs`, `src/cnsa2_circuits.rs`, `src/vole_ghash.rs`, `src/pq.rs`, `src/tls13.rs`, `src/tee.rs`, `src/jwt_nullifier.rs`):**
  - Enforce distinct `account_quota_counts` cardinality (`<= 250,000`) on nullifier persistence and canonical Base64URL padding validation; centralize channel poisoning and restrictive umask recovery; consolidate TLS 1.3 SHA-256/SHA-384 handshake/ClientHello/HKDF paths; cache XOR circuits & HMAC states, use `sha2::compress512`, hoist GHASH invariants, and add incremental TLS transcript hashing.
- **HTTP, Sandbox, AGY Proxy, Policy, Summary & CLI (`src/http.rs`, `src/http_sidecar.rs`, `src/sandbox.rs`, `src/agy_proxy.rs`, `src/policy.rs`, `src/summary.rs`, `src/main.rs`, `scripts/deploy-verifier.sh`, `Dockerfile`):**
  - Consolidate the two independent gzip/DEFLATE decoders into one shared bounded decoder in `src/http.rs`, unify shared HTTP lexical primitives and SSE framing, isolate `#[cfg(test)]` fault-injection hooks in `src/summary.rs`, unify generation-bundle readers and verified dirfd traversal, flatten `ModelPolicyOptions` across CLI subcommands, and unify HTTP/WS turn persistence & logging.
  - Response-scoped Aho-Corasick secret matcher reuse, digest-indexed candidate dedup, borrowed `Cow` body decoding, zero-copy `verify_next_policy_authenticated`, single Merkle tree build and single Dual-PQ signature verification on `cmd_verify`/`cmd_reveal`, single-pass capped reveal serialization, `BTreeMap` audit coverage lookup, and bounded blocking shutdown persistence.
  - Fix runner cancellation ordering, verifier forced-shutdown drain timeout reporting, `StopReason { Signal, Timeout }`, multipart Gemini previews, literal `"-"` Codex stdin transport, AWS `AutoRollback` target preservation and `--delay-secs` validation in `scripts/deploy-verifier.sh`, and BuildKit Cargo cache mounts in `Dockerfile`.

## [0.4.2] - 2026-12-10

- Six-domain defensive security hardening across Rounds 12–15 (`686/686` `--all-features` release tests, `20/20` live 3-lab smoke + forensic `0 leaks`):
  - **Protocol & Window (`src/protocol.rs`, `src/protocol/window.rs`):** Pre-write socket idle recheck and TLS 1.3 post-handshake record classification (`PreRequestPostHandshakeRecord` / `PreRequestPostHandshakeOk`, appended to Protocol v6); local WS `101` header attribution verification; connection-local HTTP provider-account continuity pinning; HTTP read-ahead EOF closing-turn audit before commit-before-decrypt plaintext release; `SummaryPins` verification of `pure_single_user_turn`, `zero_retention`, and `tool_calls_seen`; streaming WS Pong corroboration; validated `output_index` mixed tool merging; 3-state `ToolCallIdState` and `ws::observe_authoritative_lifecycle_response_id` conflict latching; out-of-order close eviction parity; warm-up proof pruning & turn-admission reservation; bounded TEE attestation semaphore concurrency; persistent WS Close latching; duplicate-key-rejecting Google `:loadCodeAssist` bootstrap; `EINTR`-safe socket probing.
  - **Policy (`src/policy.rs`):** Incremental SHA-256 `response.output_text.delta` vs `output_text.done` & terminal snapshot digest verification; unambiguous hostless generation route precedence (keeping numeric Cloud Code effort gated on verified host) and Cloud Code numeric-effort flag propagation into receipt extraction; standalone Responses error latching, nested foreign `/response` checks, `response.cancelled` latching, substantive non-reasoning compaction checks, strict `message_start` nested type checks, malformed Chat/Gemini ID rejection, doubly-dated model suffix guards, status-line and pre-trim target control-byte rejection.
  - **Crypto, ZK & PQ (`src/pq.rs`, `src/zk_engine.rs`):** Fail-closed rejection of Linux OverlayFS mounts for PQ signing keys; restrictive-`umask` mode-`0000` directory recovery; zeroized bitwise QS-2 keystream public input assignment (`alloc_pub_secret_array`); constant-time QS-1 debug assertions without leaking secret bytes in panic diagnostics; little-endian Linux POSIX ACL xattr decoding.
  - **Nullifier, Postgres & Summary (`src/postgres_nullifier.rs`, `src/jwt_nullifier.rs`, `src/summary.rs`):** Reject ordinary PostgreSQL table inheritance edges, deferrable unique arbiters, and `fsync=off`; cancellation-safe `PooledClientGuard`; reject volatile memory-backed filesystems (`tmpfs`/`ramfs`) on final persistent file nullifier storage; streaming Serde task-count bounds; explicit `LOCK_UN` on `HeldRegistryFlock::drop` eliminating concurrent `fork()+flock()` races; descriptor-anchored crash recovery, bind-mount-safe dir pinning, pre-journaled plaintext key backup/cleanup lifecycles, trusted root-anchored directory creation with ancestor `fsync`, conservative Linux ZFS case-sensitivity handling, non-blocking lock opens, and directory-form target rejection.
  - **HTTP, WS, Proxy & Sidecar (`src/http.rs`, `src/ws.rs`, `src/agy_proxy.rs`, `src/http_sidecar.rs`):** Boundary-independent response head/trailer credential capture with incomplete-capture latching; OAuth redirect `param_kind` preservation; WHATWG form-urlencoded credential decoding; outer `CONNECT` framing rejection (`Transfer-Encoding` / invalid `Content-Length`); absolute-form HTTP/1.x sidecar request routing; pre-reserved zeroizing trailer line buffers; SHA-256 cross-secret candidate deduplication with 1 MiB per-secret / 2 MiB aggregate encoded needle caps.
  - **Sandbox & CLI (`src/sandbox.rs`, `src/main.rs`):** Full forwarded-header `PiiGuard` auditing on inspected direct OAuth requests; strongly-typed `CredentialProvenance` preventing custom headers from acquiring OAuth tokeninfo exemptions; raw/percent/form email checks on tokeninfo values; seeding `RunCredentialTracker` from exact staged workspace credentials before child launch; retaining staged AGY PII hints & distinguishing empty staged profiles from host discovery; retained-dirfd Codex `config.toml` writes; folding `--deferred-summary-signing` into `summary_only` before ephemeral verifier setup; root-anchored private output directory creation; stripping stale body integrity headers on equal-length scrubs; absolute local-relay HTTP body completion deadline; RFC 6531 interior SMTPUTF8 punctuation redaction; recognizing live `claude -p` (`cc_entrypoint=sdk-cli;`) billing headers without `cch=`.

## [0.4.1] - 2026-12-10

- Retain daemon protocol 6 and the v0.4.0 handshake layout. Continuations bind Gemini function results to attested calls and Anthropic server tool results and paused turns to the preceding assistant content.
- Keep tool definitions committed across turns. Claude Code disables tool discovery, fast mode, background tasks and auto-memory. Antigravity passes Claude effort explicitly.
- Preserve healthy HTTP sessions on pre-send policy rejections. Authenticated transient upstream failures preserve the predecessor anchor. Under commit-before-decrypt the relay returns an empty 503 with a fixed two-second retry delay and withholds close-time key disclosure.
- Deduplicate typed secret candidates across rotating credentials with separate per-header and aggregate memory limits. Restrict tracking-field scrubbing to request envelopes and audit protected transcript and schema content before release.
- Signed JSON summaries can report observed tool calls separately from enabled tools. v0.4.1 verifies legacy summaries. Verifying a summary that signs the new `tool_calls_seen` field requires an updated reader. Codex prompt previews skip a standalone environment preamble when a user prompt follows.
- `run` accepts `--prompt-file`, `--prompt -` and `--timeout`, streams large Claude and Codex prompts over stdin, defaults effort from the configured policy and reports structured failure diagnostics. `reveal --turns all` selects the entire archive, and missing-index errors list available turns.

## [0.4.0] - 2026-12-10

- Relay and Verifier now require daemon wire protocol v6. The handshake negotiates release policy, streaming windows and both Ferret prewarm budgets. Both ends must be upgraded together.
- HTTP and WebSocket responses pipeline TLS records within record and byte limits. A turn-end fence preserves trailing records for the next turn or idle WebSocket exchange. Active WebSocket Pings can interrupt the pipeline for a Pong.
- Summary-only sessions default to deferred signing. Relay verifies each acknowledgement against the request, response and local Merkle leaf, then checks the final Dual-PQ summary against its session audit. Use `--signed-per-turn` to require per-turn signatures. The public summary receipt format is unchanged.
- Fast WebSocket turns transmit a four-byte mask key and ciphertext. Relay reconstructs the frame for the close-time audit. Link-owned Ferret pools use demand-sized QS-1 and QS-2 budgets and can be reset after a fast-body upgrade.
- Fleet deployments support a shared nullifier HMAC key, a feature-gated PostgreSQL nullifier store, separate PQ handshake and signing concurrency limits, trusted PROXY v2 ingress and an HTTP health and metadata sidecar.
- `self-bench` accepts `--summary-only`, `--simulated-rtt-ms` and `--window-records` and reports signature count, directional wire traffic, elapsed time and peak RSS.

## [0.3.0] - 2026-12-09

Daemon Wire Protocol v4, active-turn WebSocket keepalive `Ping → Pong`, long-SSE deflate & Google `thinkingLevel: 100` support, mandatory pre-`eps` MASCOT OLE-GHASH consistency checks, deferred 2xx anti-Sybil nullifier recording, and multi-pass security hardening across all modules (265/265 release tests).

### Breaking Changes
- **Daemon Wire Protocol bumped `2 -> 4` (`DAEMON_PROTOCOL_VERSION = 4`, `MIN_DAEMON_PROTOCOL_VERSION = 4`):** Relays and Verifiers must both run `v0.3.0+` because the pre-`eps` MASCOT OLE-GHASH consistency round is mandatory on the wire. Existing `noldor-cnsa2-v1` and `noldor-cnsa2-summary-v1` receipts remain verifiable offline.
- **Shared Google Consumer Project Nullifier Default (`--allow-shared-google-consumer-project`):** Under `--enforce-unique-task-nullifier`, shared Google `"aicode-consumers"` consumer projects are refused by default unless the Verifier explicitly opts in with `--allow-shared-google-consumer-project`.

### Added & Fixed
- **Active-Turn WebSocket `Ping → Pong` Keepalive (`src/protocol.rs`):** Added `ServerMsg::WsTurnPing` and strict exact-payload, Pong-only `ClientMsg::WsSendControl` negotiation mid-turn (capped at 128 Pongs/turn), unblocking multi-minute Codex WebSocket (`gpt-6.2-sol` / `gpt-6.2-astra` `xhigh`) turns under both `--commit-before-decrypt` (with full close-time Z-audit) and `--strict-body-zk` (QS-1 proofs).
- **Long Streaming SSE Deflate Limit (`src/http.rs`, `src/sandbox.rs`):** Raised `MAX_EMPTY_DEFLATE_BLOCKS` from `1,024` to `262,144` so long Claude SSE `Z_SYNC_FLUSH` streams succeed while still failing closed on empty-block deflate bombs.
- **Antigravity Numeric `thinkingLevel: 100` (`src/policy.rs`):** Mapped Antigravity's numeric `thinkingLevel: 100` to `ReasoningEffort::XHigh` (properly scoped to Google endpoints while continuing to reject all other numeric values).
- **Cryptography, Anti-Sybil & Protocol Hardening (`src/vole_ghash.rs`, `src/zk_engine.rs`, `src/pq.rs`, `src/tls13.rs`, `src/jwt_nullifier.rs`, `src/protocol.rs`, `src/summary.rs`, `src/agy_proxy.rs`, `src/sandbox.rs`, `src/main.rs`):**
  - Added mandatory pre-`eps` MASCOT OLE-GHASH consistency check round on the wire and PQ transport handshake concurrency/DoS limits.
  - Deferred anti-Sybil nullifier recording until a 2xx primary turn succeeds (preventing failed/rejected attempts from burning account nullifiers), added anti-DoS caps and atomic hardened I/O on `TaskNullifierRegistry`, and offloaded blocking registry I/O to Tokio's blocking pool.
  - Hardened OpenAI `ItemReference` rejection, `AgyLoopbackProxy` Route 1 keep-alive/write timeouts & `PiiGuard` enforcement, effort-only request-vs-response model binding, and `--summary-only` concurrent-turn tainting & warm-up metadata folding.

## [0.2.0] - 2026-12-08

Zero-retention summary receipts (`noldor-cnsa2-summary-v1`), SHA-384 Merkle selective reveal (`noldor reveal`), sampling anti-forcing & full tool-call continuity lockdowns, honest 3-tier `AssuranceTier`, and cloud-agnostic hardware TEE attestation readiness (Intel TDX / AMD SEV-SNP / AWS Nitro). Hardened with a 4-way pre-release adversarial audit (Claude Opus + 3 parallel security auditors) and live 3-lab smoke verification across Codex WS, Claude Code, and Antigravity CLI.

### Breaking Changes
- **Daemon Wire Protocol bumped `1 -> 2` (`DAEMON_PROTOCOL_VERSION = 2`):** Relays and Verifiers must both run `v0.2.0+` (`DaemonHello` rejects mismatched versions cleanly). Existing single-turn `noldor-cnsa2-v1` receipts remain verifiable offline.

### Added
- **Zero-Retention Verifier RAM & Dual-PQ Summary Receipts (`src/summary.rs`, `src/protocol.rs`, `src/main.rs`):**
  - Added `--summary-only` (Verifier/Relay/Run) and `--redact-summary-text` (hashes-only summaries) so the Verifier validates policy, continuity, anti-Sybil nullifiers, and SHA-384 Merkle leaves in RAM and immediately zeroizes & drops raw turn bodies after every turn (with a 256 KiB plaintext cap in unfinalized summaries).
  - Signed compact `NoldorSummaryReceipt` (`noldor-cnsa2-summary-v1`, distinct Dual-PQ signing domain `b"noldor-cnsa2-summary-v1\0"`) with RFC 6962-style domain-separated SHA-384 Merkle roots (odd-node promotion immune to CVE-2012-2459), `all_turns_completed_2xx`, `pure_single_user_turn`, `had_session_abort_or_error`, and `verifier_require_commit_before_decrypt`.
  - Added local `0o600` atomic `AES-256-GCM` + bounded `zstd` encrypted audit archives (`conn-NNN.audit.enc` / `conn-NNN.audit.key`, staged two-file commit with `fchmod` + `O_NOFOLLOW`) and the `noldor reveal` subcommand to export Merkle-verified `RevealedTurnsBundle` (`noldor-reveal-v1`) subsets for offline `noldor verify --summary-receipt --revealed`.
- **Honest 3-Tier `AssuranceTier` & Anti-Forcing Lockdowns (`src/policy.rs`, `src/summary.rs`, `src/protocol.rs`):**
  - Added `AssuranceTier` (`api-provenance < pinned-sandbox < pure-inference`) enforced via `noldor verify --require-tier` and `--expected-repo-commit-sha` (requiring valid 40/64-hex Git SHA or `sha256:`/`sha384:` OCI digest). `pure-inference` strictly requires 1 real 2xx turn on a known LLM host, zero tools (including `mcp_servers`/`web_search_options`/inline `additional_tools`), zero hidden `system`/`instructions`/`developer` prompt or non-text blocks, strict anti-forcing, and verified chain/anti-tamper flags.
  - Added sampling anti-forcing lockdowns under active model policies (opt-out via `--allow-output-forcing`): rejects `logit_bias`, structured-output forcing (`response_format`, `text.format`, `output_config.format`, `responseSchema`, non-`text/plain` `responseMimeType`), `stop`/`stop_sequences`/`stopSequences`, `max_tokens < 1024`, multi-candidate `n != 1` / `candidateCount != 1`, Turn-1 `previous_response_id` / assistant / `item_reference` / `reasoning` / tool-call smuggling, and non-warmup `generate: false` (while properly handling Codex WS Turn-1 warm-ups and `additional_tools` developer items).
  - Upgraded multi-turn continuity to verify full canonicalized tool-call arguments (`input`/`arguments`/`args`/`action` with duplicate-key rejection & float normalization) and `id`/`call_id` across Anthropic, OpenAI Responses (HTTP + WS), Chat Completions (including legacy `function_call`), and Google Gemini/Antigravity, plus link-level reconnect continuity across fresh TLS connections.
  - Added host-to-model provider binding (`is_known_llm_host`, `host_matches_canonical_model_provider`) enforced both live and offline in `verify_receipt_policy` and `verify_summary_receipt_policy`.
- **Cloud-Agnostic TEE Readiness & Operations (`src/tee.rs`, `src/pq.rs`, `src/jwt_nullifier.rs`, `Dockerfile`, `.dockerignore`):**
  - Added `TeeBackend` (`intel-tdx`, `amd-sev-snp`, `aws-nitro`), `TeeAttestationBundle`, `TeeAttester` trait, length-prefixed `compute_tee_key_binding_sha384`, `AWPQ` handshake extension bitflag (`0x02`) carrying optional TEE attestation bound into Dual-PQ handshake signatures and transcript hash, and fail-closed `--tee-measurement` / `--tee-backend` pinning (`TEE_ATTESTATION_MISSING` / `TEE_CRYPTO_VERIFY_UNSUPPORTED`).
  - Added Verifier `--ephemeral-key` RAM-only mode (printing `verifier ephemeral_pubkey_json=...` on stderr when `--pubkey-out` is omitted), pluggable `NullifierStore` trait, and cloud-agnostic multi-stage `Dockerfile` (`rust:1.97-bookworm` -> `distroless/cc-debian12:nonroot`, `EXPOSE 7443`) with strict allowlist `.dockerignore`.

### Security & Bug Fixes (Pre-Release Adversarial Audit)
- Made `SignedSummaryReceipt::verify()` and `verify_revealed_turns()` fail closed on `turns_count == 0`, `anti_body_tamper_ok == false`, `chain_verified == false`, and inconsistent `AssuranceTier` payloads.
- Added post-reassembly `PiiGuard` auditing on `initial_prompt_text` / `final_output_text` before persisting `conn-NNN.summary.receipt.json`, atomic `O_NOFOLLOW` `write_private_file_atomic` across all private outputs (`reveal --out`, `--request-body-out`, receipts), bounded `audit.enc` read/write caps, and `ActiveTurnGuard` serialization eliminating concurrent-HTTP `local_audit_turns` races.
- Preserved legitimate tool-call argument keys (`traceId`, `responseId`, `user`, `safety_identifier`) inside `sanitize_response_body_for_receipt` so multi-turn continuity does not break on tool schemas using those keys.

## [0.1.2] - 2026-12-08

Privacy, secret-leak, and sandbox-isolation hardening release following a 4-way parallel privacy and live-receipt forensic audit across real Claude Code, OpenAI Codex WebSockets, and Google Antigravity CLI sessions. No breaking receipt-schema (`noldor-cnsa2-v1`) or daemon wire-protocol (`1`) changes.

### Security & Privacy
- **Pre-Send & Post-Turn Secret-Leak Defense (`src/http.rs`, `src/ws.rs`, `src/protocol.rs`, `src/main.rs`):**
  - Added pre-send own-secret body & Record 0 scanning (`scan_pre_send_request_for_own_secrets`) on HTTP turns, WebSocket upgrades, WebSocket turns, and WebSocket control frames—failing closed (`403` / WS Close `1008`) before a single byte reaches the Verifier or upstream if a credential header value echoes into a payload.
  - Upgraded `scan_turn_for_secret_leaks_with_extra` to bounded-decompress `request_body_zstd_b64` (including inner `request_body_encoding`) and `response_body_zstd_b64`, decode Basic auth credentials and JWT payload claims, detect 12-byte API-key prefixes, and scan percent-decoded and JSON-unescaped haystacks, while scoping body scans via `SplitRequest::credential_secret_slices()` to avoid false positives on scrubbed ephemeral tracking IDs.
  - Added embedded-secret detection (`detect_embedded_secrets`) in `PiiGuard` failing closed even in `Scrub` mode on Anthropic/OpenAI/AWS/GitHub/Google/Slack/Stripe keys, PEM private keys, `Bearer` tokens, and credentialed database URLs (raw and percent-encoded).
  - Expanded `is_secret_request_header` (including `Sec-WebSocket-Protocol`, `oai-device-id`, `x-codex-*`, `thread-id`, `x-client-request-id`, `x-goog-request-params`, `x-anthropic-billing-header`, `x-stainless-*`, `traceparent`, `Origin`/`Referer`/`X-Forwarded-For`), allowed `Sec-WebSocket-Protocol` ZK masking in `src/ws.rs`, and unified hardened percent-decoded/semicolon/secret-value query parameter rejection across HTTP and WebSockets.
- **Zero-Leak Receipt & Response Sanitization (`src/protocol.rs`, `src/http.rs`, `src/sandbox.rs`, `src/main.rs`):**
  - Added deterministic `sanitize_response_body_for_receipt` (run identically on Verifier and Relay) stripping OpenAI `safety_identifier`, `codex.rate_limits`, `codex.response.metadata`, `responsesapi.websocket_timing`, `access_programs`, `user`, `prompt_cache_key`, and Google `traceId`/`responseId` while preserving verification/chain fields (`id`, `model`, `reasoning`, `output`).
  - Switched `redact_headers_for_receipt` to a strict 11-header benign allowlist with length-free `"<REDACTED>"` (removing `CF-RAY`, `anthropic-ratelimit-*`, `x-ratelimit-*`, `x-oai-request-id`, `traceresponse`, and `<REDACTED N B>` length leaks across both `http.rs` and `render_masked_headers`).
  - Added post-turn response PII & embedded-secret auditing (`audit_response_for_receipt`) before persisting `.receipt.json`, auto-seeded `PiiGuard` forbidden literals from local machine/profile hints (`collect_local_pii_hints`), enforced `0o700` output dirs and `0o600` `.receipt.json`/`.meta.json`/`.audit.json` permissions, and stored basename-only filenames in `TurnMeta.receipt`.
  - Bound `(host, task_id)` into QS-2 `nullifier_salt` (`derive_effective_qs2_salt`), replaced interpolated OS/DNS strings in `AbortOpen`/`AbortTurn` with static coarse reason codes, and tagged Google's shared consumer project `"aicode-consumers"` explicitly as `"google:cloudaicompanionProject(shared-consumer)"`.
- **Deep `PiiGuard`, Sandbox & `AgyLoopbackProxy` Isolation (`src/sandbox.rs`, `src/agy_proxy.rs`, `src/main.rs`):**
  - Unconditionally stripped `<skills>`, `<artifacts>`, `<user_rules>`, `<user_information>`, `<RULE[...]>`, `x-anthropic-billing-header:` lines (pruning newly emptied Anthropic `system`/`content` text blocks), local timezone/clock strings, macOS `/private/var/folders/` hashes (both slash and hyphen-slugified), generic `/Users/`/`/home/`/`C:\Users\` paths, top-level `labels`, `prompt_cache_key`, `requestId`/`trajectoryId`, and nested stringified `client_metadata["x-codex-turn-metadata"]`.
  - Moved sandbox roots to opaque `/tmp/w-<rand>`, stripped `mcpOAuth` in `prepare_claude`, switched child CLIs to strict `cmd.env_clear()` allowlists (`TZ=UTC`, isolated `XDG_*`, `<root>/bin` helper symlinks; zero `GH_TOKEN`/`AWS_*`/`SSH_AUTH_SOCK`/`TERM_PROGRAM`/`GHOSTTY_*`), and disabled child CLI built-in tools by default (`--tools ""`, `-s read-only`, `--sandbox`; opt in via `--allow-tools`).
  - Added `--extra-arg` safety validation (`validate_extra_args`, override via `--unsafe-extra-args`), unconditional child process-group kill after exit, `SIGHUP`/`SIGQUIT` handlers, browser `Origin` rejection & loopback-only `--listen` guard (`--allow-non-loopback-listen` opt-in) plus automatic provider telemetry refusal in standalone `noldor relay`.
  - Hardened `AgyLoopbackProxy`: narrowed `ALLOWED_PASSTHROUGH_HOSTS` strictly to `["oauth2.googleapis.com", "accounts.google.com", "www.googleapis.com"]` with TLS `ClientHello` SNI == `CONNECT` host enforcement (blocking GFE IP-coalescing bypasses), refused Antigravity telemetry RPCs locally (`:recordTrajectoryAnalytics`, `:recordCodeAssistMetrics`), and routed non-inference control-plane RPCs (`:listExperiments`, `:fetchAvailableModels`, `:fetchUserInfo`, `:retrieveUserQuotaSummary`, `:fetchAdminControls`, `:writeTrajectoryAcls`, `:countTokens`) directly over system-CA upstream TLS instead of attesting them through the Verifier.

## [0.1.1] - 2026-12-08

Security hardening release following a 4-way parallel audit (cryptography/PQ/TLS 1.3, model policy & anti-Sybil, protocol state machine & audit, and sandbox/`PiiGuard`/CLI systems). No breaking receipt-schema (`noldor-cnsa2-v1`) or daemon wire-protocol (`1`) changes.

### Security
- **Anti-Sybil & Keep-Alive Continuity (`src/protocol.rs`):**
  - Bound `task_id` per HTTP keep-alive session (`bound_task_id`) to block `task_id: None` interleaving, prompt-reset overwrites, and `require_commit_before_decrypt` bypasses.
  - Enforced strict no-duplicate-keys JSON parsing (`parse_json_value_no_duplicate_keys`, 250k-node DoS cap) across all untrusted request, policy, `:loadCodeAssist`, WebSocket, and receipt-chain parsers.
  - Hardened Google `:loadCodeAssist` override detection unconditionally across all nested keys (`cloudaicompanionProject`, `duetProject`, `project`), query params, and `x-goog-user-project` headers.
  - Rejected Turn-1 opaque server-side state (`previous_response_id`, `conversation`, `prompt`, `cachedContent`/`cached_content`), trailing forged assistant turns/tool calls, `system` injections, model swaps in `verify_receipt_chain`, and secondary auth headers (`Cookie`, `x-api-key`) / non-Codex paths on `chatgpt.com` anti-Sybil runs.
  - Redacted withheld response metadata from error strings when `commit_before_decrypt = true`.
- **Model & Reasoning Effort Policy (`src/policy.rs`, `src/protocol.rs`, `src/http.rs`):**
  - Required active `thinking` (`adaptive` or `enabled` with `budget_tokens`) alongside Anthropic `output_config.effort`, removed non-standard top-level `"effort"`, scoped effort fields strictly by provider/endpoint (`validate_request_for_endpoint`), added `-none` tier suffix, and rejected empty `reasoning: {}` / `thinking: {}` / `thinkingConfig: {}`.
  - Failed closed on response `"reasoning": null`, unrecognized echoed effort strings, SSE JSON arrays, non-2xx HTTP responses, WebSocket `response.failed`/`incomplete`/`error`, non-primary receipts in `verify_receipt_policy`, non-empty `GET`/`OPTIONS` bodies, and unsupported response `Content-Encoding` (e.g. `br`).
- **Protocol Audit, WebSocket Framing & DoS Hardening (`src/protocol.rs`, `src/ws.rs`):**
  - Tracked `sent_to_upstream` on fast-body turns so Byzantine Verifiers cannot evade close-time anti-body-tamper audits via mid-turn errors or `Ack`.
  - Added close-time server-record AEAD auditing (`ServerTrafficState` replay from `Z`), full Relay `SignedReceipt` ground-truth cross-checks (including WS 101 headers), unfragmented `ws_frame_bytes` enforcement, trailing WebSocket frame rejection after terminal events, and `TurnComplete` wire-size pre-checking before `commit_before_decrypt` plaintext release.
  - Cleared all 64 MiB session buffers in `ActiveTlsSession::close_for_turns()`, switched `recv_ctrl_*` to incremental 64 KiB chunked reads, bounded upstream TLS 1.3 handshake readers (30s overall deadline, strict CCS & byte/record caps), and rejected duplicate `ClientHello` extensions.
- **Cryptography & Side-Channel Hardening (`src/jwt_nullifier.rs`, `src/vole_ghash.rs`, `src/tls13.rs`, `src/pq.rs`, `src/zk_engine.rs`, `Cargo.toml`):**
  - Enabled `zeroize` on `aes` and upgraded `aes-gcm` to `0.10` with `zeroize`; added RAII / `Drop` zeroization for `HybridPqBaseOt*Inner`, HKDF outputs, and ZK engine transient secrets.
  - Eliminated secret-dependent choice-bit branching and conditional loads in MASCOT OLE-GHASH (`pack_rcot_block_receiver`, `mascot_ole_prover_round1`).
  - Enforced RFC 8446 §5.5 `MAX_TLS13_RECORDS_PER_KEY = 2^24` in TLS 1.3 AEAD primitives and strict `ClientHello` parsing/duplicate-extension rejection in `extract_offered_signature_algorithms`.
  - Hardened standalone `validate_unique_authorization_bearer_span` HTTP framing and enforced exact case-sensitive `"Bearer "` prefix.
- **Sandbox, `PiiGuard`, `AgyLoopbackProxy` & CLI Hardening (`src/sandbox.rs`, `src/agy_proxy.rs`, `src/main.rs`):**
  - Fixed `PiiGuard` multi-`Content-Encoding` (`gzip`/`x-gzip`/`zstd`, up to 4 layers + magic-byte sniffing) and failed closed on unsupported encodings, non-UTF-8 bodies, and malformed/>128-deep JSON.
  - Extended `PiiGuard` to full JSON tree scrubbing + JSON-escape residual auditing, unconditional `<user_rules>`/`<user_information>` stripping, case-insensitive `$HOME` matching, and HTTP head / WS upgrade / WS control-frame auditing.
  - Added `--` end-of-options guards and `--model` validation to block CLI arg injection; stripped inherited proxy/TLS/git/XDG/provider env vars and isolated Codex `HOME` when `auth.json` is present.
  - Replaced wildcard `AgyLoopbackProxy` passthrough with an exact 9-host Google auth allowlist, blocked RFC 6890 IPv6 6to4 (`2002::/16`) & Teredo (`2001::/23`), enforced `cert_dir` owner/mode checks, and added non-blocking 503 + idle tunnel timeouts.
  - Required `--verifier-pubkey` by default in `noldor verify` (unless `--allow-unpinned-verifier` is passed) with cross-key `--receipt`/`--chain` matching, added resilient `accept()` error handling, graceful `verifier` shutdown draining, bounded child stdout + process-group kill, full ASCII percent-decoding in `--refuse-path`, fail-closed secret-leak/PII recording in `cmd_run`, and local refusal of Antigravity `/v1internal:recordTrajectoryAnalytics` telemetry.

## [0.1.0] - 2026-12-08

Initial public MIT release of `noldor` (`protocol: "noldor-cnsa2-v1"`, daemon wire protocol `v1`).

### Added
- **NSA CNSA 2.0 Post-Quantum TLS 1.3 Attestation Engine:**
  - `X25519MLKEM768` (`0x11EC`) + `TLS_AES_256_GCM_SHA384` (`0x1302`) with Mozilla WebPKI verification (plus fallback `X25519` / `TLS_AES_128_GCM_SHA256`).
  - Persistent Dual-Ferret RCOT pool bootstrapped over `ML-KEM-1024 + ChouOrlandi` hybrid Base OT.
  - Incremental per-connection QS-1 (`22` SHA-384 compressions once per TLS connection, `0` on Turns 2..N) + post-commitment `Gf128QuadProof`.
  - QS-2 secret header validation + $\tau=3$ MASCOT Authenticated OLE-GHASH.
  - 4-flight `ML-KEM-1024 + X25519 -> AES-256-GCM` authenticated daemon tunnel and Dual `ML-DSA-87 + SLH-DSA-SHA2-256f` receipt signatures (`NoldorReceipt`).
  - Pre-send ML-DSA-87 body commitments with `Z`-bound close-time anti-body-tamper audit and optional `--strict-body-zk` preventive body record proofs.
- **Full RFC 6455 Codex WebSocket Support:**
  - Native `101 Switching Protocols` upgrade for `chatgpt.com/backend-api/codex/responses` with one-time JWT proof on upgrade (`~18.7 ms/turn` crypto across 50 live turns), `previous_response_id` chain verification, and close-time WS frame auditing.
- **Anti-Sybil Per-Task Nullifiers & `Commit-Before-Decrypt`:**
  - In-ZK QS-2 full-span Base64URL JWT `"chatgpt_user_id"` extraction for `chatgpt.com` (`24` ANDs/byte).
  - Verifier-RAM keyed `HMAC-SHA384` nullifiers for `api.anthropic.com`, `api.openai.com`, and `daily-cloudcode-pa.googleapis.com`.
  - Shared atomic `0o600` `TaskNullifierRegistry` (`--enforce-unique-task-nullifier`, `--nullifier-db`), multi-turn monotonic continuity checks, and `--commit-before-decrypt` / `--require-commit-before-decrypt` (with `Z`-disclosure lock on aborted/rejected turns).
- **Model & Minimum Reasoning Effort Policy Engine:**
  - Built-in `--policy-preset frontier-high` (`gpt-6.2-astra`, `gpt-6.2-sol`, `claude-fable-5-2`, `claude-opus-5-5`, `gemini-4-neon` at `high` or above) plus custom `--allow-model` / `--min-reasoning-effort` enforced live on Verifier and offline in `noldor verify`.
- **Isolated Sandbox Runner & Native Antigravity Proxy:**
  - `noldor run --provider claude|codex|agy` inside ephemeral `0o700` clean sandboxes with fail-closed `PiiGuard` and pure-Rust `rcgen` + `tokio-rustls` loopback CONNECT shim for `agy`.
