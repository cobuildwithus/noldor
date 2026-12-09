# Changelog

All notable changes to `noldor` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
