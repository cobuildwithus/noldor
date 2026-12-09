# Changelog

All notable changes to `noldor` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
