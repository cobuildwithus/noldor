# `noldor`

Post-quantum **NSA CNSA 2.0** TLS 1.3 attestation relay, verifier, clean-sandbox runner, and offline receipt checker for LLM coding CLIs (**Claude Code**, **OpenAI Codex** HTTP/1.1 & **WebSockets**, and **Google Antigravity CLI**).

`noldor` produces cryptographically signed, third-party-verifiable transcripts of real LLM API sessions directly from the user's own IP address—without central HTTPS proxying, without ever revealing OAuth tokens or API keys to the Verifier, and with post-quantum cryptographic guarantees throughout.

---

## Motivation

When your laptop talks to Anthropic, OpenAI, or Google over HTTPS (TLS 1.3), the session is encrypted end-to-end—so afterward, **you cannot prove to anyone else** what prompt you sent, which model/reasoning tier actually ran, or what the lab returned. Screenshots and exported JSON logs are trivial to edit, cherry-pick, or fake.

Putting a central proxy server in the middle to record sessions breaks down immediately:
1. **Shared datacenter IP:** routing every user through one server triggers lab rate limits and abuse blocks.
2. **Central credential honeypot:** a proxy sees every user's OAuth token / API key—one compromised server drains everyone.
3. **No anti-cheat guarantees:** nothing stops someone from retrying a prompt 50 times across accounts, downgrading to a cheaper model, or peeking at an answer before deciding whether to submit it.

**`noldor` gives you unforgeable LLM receipts without any of those trade-offs.**

---

## How It Works (Plain English)

```text
  [claude / codex / agy]
            │  (isolated 0o700 temp sandbox + PII scrub)
            ▼
     [noldor relay]  ◄═══ PQ tunnel + QuickSilver ZK / MASCOT OLE ═══►  [noldor verifier]
     (your laptop)        (OAuth/API key NEVER leaves your machine)      (zero upstream I/O,
            │                                                             never sees tokens)
            │  Direct TLS 1.3 (X25519MLKEM768 + AES-256-GCM)
            │  straight from your own IP address
            ▼
  [api.anthropic.com / chatgpt.com / daily-cloudcode-pa.googleapis.com]
```

1. **Your machine talks straight to the lab from your own IP.**
   The local `noldor relay` opens the real TLS 1.3 connection directly to the model provider. The Verifier never proxies upstream traffic.
2. **The Verifier co-runs TLS encryption while staying blind to your credentials.**
   - Think of each request as a letter in a sealed envelope. The Verifier holds the ephemeral TLS session key so it can verify the lab's WebPKI certificate and decrypt the lab's response.
   - **Your OAuth token / API key never leaves your machine.** Using fast zero-knowledge proofs (QuickSilver VOLE-ZK + $\tau=3$ MASCOT Authenticated OLE-GHASH), your laptop proves your secret header is well-formed and co-computes the exact TLS AES-GCM authentication tag with the Verifier—so the Verifier never learns a single byte of your credentials.
   - At connection close (or preventively on every record with `--strict-body-zk`), your laptop audits the Verifier's encryption bit-for-bit against the disclosed handshake secret `Z`, guaranteeing the Verifier didn't tamper with your prompt either.
3. **Every turn gets a post-quantum receipt.**
   The Verifier signs the exact request, response, model, reasoning effort, and timestamp using **two** NIST post-quantum signature schemes (**ML-DSA-87 + SLH-DSA-SHA2-256f**). Anyone can verify a receipt or a full multi-turn chain offline in milliseconds.
4. **Built-in clean room + anti-cheat guardrails.**
   - **Isolated sandbox + PII guard:** `noldor run` runs CLIs inside an ephemeral `0o700` folder and strips personal files (`CLAUDE.md`, `AGENTS.md`), emails, home paths, and tracking IDs before anything leaves your laptop.
   - **Per-task anti-Sybil nullifiers:** proves *one unique account per task* without exposing user identity or linking across tasks (on Codex, extracting OpenAI's signed `"chatgpt_user_id"` directly inside ZK so fake headers and token refreshes cannot double-submit).
   - **Commit-before-decrypt:** withholds the model's answer until policy checks, nullifier checks, and receipt signing succeed—blocking peek-and-abort cherry-picking.
   - **Model & reasoning enforcement:** rejects older/cheaper models or low reasoning *before* hitting the lab, and cross-checks the lab's own echoed model/reasoning fields on the response.

---

## What This Unlocks

- **Verifiable benchmarks, evals & agent arenas:** Contributors run `claude`, `codex`, or `agy` on their own subscription from their own IP and submit unforgeable proof that a real frontier model at `high+` reasoning produced the entire multi-turn trace—with one attempt per account per task, no cherry-picking, and no silent downgrades.
- **Trustless bounties & proof-of-agent-work:** Score or reward coding and research runs from cryptographically attested reasoning trails instead of self-reported logs.
- **Publishable, privacy-safe agent transcripts:** Share verified multi-turn sessions publicly (`noldor verify --chain ...`) with zero leaked tokens, emails, or personal workspace files.
- **Fast enough for real agent loops:** `~19 ms/turn` on Codex WebSockets (`<1 s` total crypto for 50 live turns) and `~94–139 ms/turn` on Claude and Antigravity.

---

## Why `noldor` (At a Glance)

| Property | How `noldor` achieves it |
|---|---|
| **Zero central IP proxy** | The local `relay` dials `api.anthropic.com`, `chatgpt.com`, `api.openai.com`, or `daily-cloudcode-pa.googleapis.com` directly from the user's own residential IP. The Verifier never opens an upstream socket. |
| **Zero OAuth / API-key exposure** | Secret headers (`Authorization`, `x-api-key`, `Cookie`, etc.) are masked out of TLS 1.3 Record 0 and proven exclusively inside **QuickSilver VOLE-ZK (QS-2)** + **$\tau=3$ MASCOT Authenticated OLE-GHASH**. Compromising the Verifier steals zero user credentials. |
| **Zero live-turn prompt hijacking** | Record 0 headers are 100% preventively verified before transmission; request bodies are pre-committed via fast **ML-DSA-87** signatures and bit-for-bit verified at close time against the disclosed handshake secret `Z` (or 100% preventively inside QS-1 via `--strict-body-zk`). |
| **Full NSA CNSA 2.0 Post-Quantum** | Hybrid `X25519MLKEM768` (`0x11EC`) + `TLS_AES_256_GCM_SHA384` (`0x1302`), `ML-KEM-1024 + ChouOrlandi` hybrid Base OT, `ML-KEM-1024 + X25519 -> AES-256-GCM` daemon tunnel, and Dual `ML-DSA-87` (FIPS 204) + `SLH-DSA-SHA2-256f` (FIPS 205) receipt signatures. |
| **Anti-Sybil per-task nullifiers** | Prevents one account from submitting multiple rollouts for the same `--task-id` across HTTP & WebSockets without revealing user identity or linking across tasks. |
| **Model + reasoning effort policy** | Enforces allowed frontier models and minimum reasoning/thinking effort (`--policy-preset frontier-high` or custom `--allow-model` / `--min-reasoning-effort`) both live on the Verifier (pre-send and against lab-attested response model/effort) and offline in `verify`. |
| **Isolated clean sandbox + PII guard** | `noldor run` launches CLIs inside an ephemeral `0o700` temp directory (zero personal `CLAUDE.md` / `AGENTS.md` / git history) with a fail-closed pre-transmission `PiiGuard` (`scrub` by default). |

---

## Cryptographic Architecture

1. **Upstream TLS 1.3 (`src/tls13.rs`, `src/pq.rs`):**
   - Negotiates `X25519MLKEM768` (FIPS 203 hybrid KEM, 64-byte shared secret `Z`) and `TLS_AES_256_GCM_SHA384` with strict Mozilla WebPKI certificate verification (`tlsn-core`).
   - Falls back cleanly to `X25519` / `TLS_AES_128_GCM_SHA256` only when an upstream server does not support PQ or `--prefer-aes128` is requested.
2. **Verifier-Owned ECDHE/KEM + Persistent Dual-QuickSilver (`src/zk_engine.rs`, `src/cnsa2_circuits.rs`, `src/vole_ghash.rs`):**
   - **Persistent PQ Dual-Ferret RCOT Pool:** Bootstrapped once per daemon via `ML-KEM-1024 + ChouOrlandi` hybrid Base OT -> `KOS` -> `Ferret`.
   - **Incremental Per-Connection QS-1 (V-Proved):** Runs 22 FIPS 180-4 SHA-384 compressions + AES-256 key schedule **once per TLS 1.3 connection** (0 SHA-384s on Turns 2..N). Proves GHASH powers $H^2 \dots H^{m+2}$ via interactive post-commitment `Gf128QuadProof`.
   - **QS-2 (P-Proved) + $\tau=3$ MASCOT Authenticated OLE-GHASH:** Proves all secret header bytes satisfy printable CRLF-free ASCII (`0x20..=0x7E`), optionally proves in-ZK JWT claim extraction, and computes the exact TLS 1.3 AES-256-GCM tag over secret blocks without revealing a single credential byte.
3. **Daemon Transport & Dual-PQ Receipts (`src/pq.rs`, `src/protocol.rs`):**
   - Relay <-> Verifier link is protected by a 4-flight client-first `AWPQ\x02` `ML-KEM-1024 + X25519 -> AES-256-GCM` tunnel authenticated by the Verifier's pinned Dual-PQ identity key.
   - Every `NoldorReceipt` (`noldor-cnsa2-v1`) is dual-signed with **both** `ML-DSA-87` (lattice, FIPS 204) and `SLH-DSA-SHA2-256f` (stateless hash-based, FIPS 205), so receipts remain unforgeable even if lattice assumptions were ever broken.

---

## Anti-Sybil Nullifiers & `Commit-Before-Decrypt`

Enable per-task anti-Sybil enforcement on the Verifier with `--enforce-unique-task-nullifier` and `--nullifier-db <PATH>` (and pass `--task-id <ID>` on `relay` or `run`):

- **OpenAI / Codex (`chatgpt.com`, HTTP/1.1 & WebSockets):** Because `chatgpt.com` does not enforce the client-supplied `chatgpt-account-id` header against the bearer token, `noldor` proves the entire `Authorization: Bearer <JWT>` span is strictly `<b64url>.<b64url>.<b64url>` (`24` ANDs/byte) inside **QS-2**, Base64URL-decodes segment #2 (`payload_b64`), pins the JSON delimiters around `"chatgpt_user_id":"<uid>"`, and evaluates `SHA-256(nullifier_salt || len || uid)` in-ZK (`~5.6 KB + ~6.0 KB` once per WebSocket connection, 0 bytes on Turns 2..N). The Verifier finalizes `HMAC-SHA384(K_epoch, ...)`—stable across JWT refreshes, spoof-proof, and unlinkable across tasks.
- **Anthropic (`api.anthropic.com`):** Keyed `HMAC-SHA384(K_epoch, ...)` over the raw decrypted `anthropic-organization-id` response header (header value is redacted from receipts).
- **OpenAI API (`api.openai.com`):** Keyed `HMAC-SHA384(K_epoch, ...)` over the raw decrypted `openai-organization` response header.
- **Google Antigravity (`daily-cloudcode-pa.googleapis.com`):** Keyed `HMAC-SHA384(K_epoch, ...)` over the server-returned `cloudaicompanionProject` from `:loadCodeAssist`, cross-checked against the request `"project"`.
- **Multi-turn continuity:** Subsequent turns on the same connection are permitted only when they monotonically extend the previous turn (matching `previous_response_id` on Codex WS or exact transcript prefix + system/instructions/tools/model + assistant continuity on HTTP), blocking single-connection prompt-reset Sybils.
- **`--commit-before-decrypt` (and Verifier `--require-commit-before-decrypt`):** Buffers decrypted upstream response bytes until nullifier checks, policy checks, and Dual-PQ receipt signing complete, and permanently forbids close-time `Z` disclosure on any aborted or rejected turn—preventing peek-and-abort cherry-picking.

---

## Model & Minimum Reasoning Effort Policy

Enforce exact frontier models and minimum reasoning levels on **both** the live Verifier (before sending requests upstream and against lab-attested response model/effort) and offline `noldor verify`:

- Built-in `--policy-preset frontier-high` allows latest frontier models at `high` or above (`high`, `xhigh`, `max`, `ultra`):
  - `gpt-6.3-astra` (OpenAI / Codex)
  - `gpt-6.2-sol` (OpenAI / Codex)
  - `claude-fable-5-2` (Anthropic)
  - `claude-opus-5-5` (Anthropic & Antigravity)
  - `gemini-4-neon` (Google / Antigravity)
- Custom policies work with repeatable `--allow-model <MODEL>` and `--min-reasoning-effort <none|minimal|low|medium|high|xhigh|max|ultra>`.
- Fail-closed anti-downgrade rules: rejects older model versions (`gpt-6-astra`, `claude-opus-4-8`, etc.), omitted reasoning fields, conflicting lower signals (e.g. `gemini-4-neon-low` with `thinkingLevel: HIGH`, or `thinking.type: disabled` with `output_config.effort: high`), and silent server-side model/effort downgrades.

---

## Live Benchmarks (Real Endpoints, CNSA 2.0 `X25519MLKEM768` + `TLS_AES_256_GCM_SHA384`)

### Head-to-Head vs Standard MPC-TLS (TLSNotary)

Measured live on the same machine, same prompts, and same `rtt_pipe.py` harness (`0 ms` local and `40 ms` WAN RTT) while upgrading from classical TLS 1.2 to post-quantum CNSA 2.0 (`X25519MLKEM768` + `TLS_AES_256_GCM_SHA384` + `ML-DSA-87 + SLH-DSA-SHA2-256f`):

| Workload | Metric | Standard MPC-TLS (`tlsn`, TLS 1.2) | **`noldor`** (PQ CNSA 2.0) | Speedup / Savings |
|---|---|---:|---:|---:|
| **Codex (`gpt-6.2-astra`)**<br>~138 KB response, steady WS turn | Pure crypto (`0 ms` RTT) | `13.83 s` | **`8.3 ms`** (`11.9 ms` on 91 KB req) | **`1,674×` faster** |
| | Pure crypto (`40 ms` WAN RTT, ∞ bw) | `16.38 s` | **`58.3 ms`** | **`281×` faster** |
| | Real turn overhead (`40 ms` RTT, 50 Mbps up) | `90.3 s` | **`82 ms`** | **`1,100×` faster** |
| | Prover → Verifier upload / turn | `462 MB` | **`145 KB`** | **`3,110×` less upload** |
| | Peak RAM | `2.25 GB` | **`156 MB`** | **`14.4×` less RAM** |
| **Claude Code (`54.5 KB` prompt)**<br>full system prompt + tools | Pure crypto (`0 ms` RTT) | `5.49 s` | **`88 ms`** steady (`318 ms` turn 1) | **`62×` faster** |
| | Real turn overhead (`40 ms` RTT, 50 Mbps up) | `103.3 s` | **`213 ms`** steady (`556 ms` turn 1) | **`485×` faster** |
| | Prover → Verifier upload / turn | `617 MB` | **`10.8 KB`** steady (`181 KB` turn 1) | **`3,300×–55,500×` less** |
| | Peak RAM | `1.37 GB` | **`178 MB`** | **`7.7×` less RAM** |

*(Codex WS turn 1 connection open + one-time QS-2 JWT nullifier proof is ~`600 ms` @ 0 ms RTT / `970 ms` @ 40 ms RTT, amortized across the entire session: `0.96 s` total / `18.7 ms/turn` across 50 live turns.)*

### Multi-Turn Live Sessions

All runs below were executed end-to-end against live production lab endpoints with `0` secret leaks, `100%` Dual-PQ receipt + multi-turn chain verification, and `anti_body_tamper_ok = true`:

| Benchmark | Transport | TLS Conns | Total Crypto Time | Avg Crypto / Turn | Steady Relay→Verifier Up | Offline Verify | Peak RSS |
|---|---|---|---|---|---|---|---|
| **Codex 50 turns** (`gpt-6.2-astra`) | **WebSocket (RFC 6455)** | **1** (`50/51` reuse) | **0.96 s** | **18.7 ms** | **7.77 MB** (`152 KB/turn`, ~0.22 MB ZK/OLE) | 0.26 s | **172.3 MB** |
| Codex 50 turns (`gpt-6.2-astra`) | HTTP/1.1 | 1 (`49/50` reuse) | 21.31 s | 426.2 ms | 18.69 MB (`374 KB/turn`) | 0.31 s | 277.5 MB |
| **Claude Code 50 turns** (`api.anthropic.com`) | HTTP/1.1 keep-alive | **1** (`49/50` reuse) | **6.84 s** | **136.8 ms** | **4.57 MB** (`91.4 KB/turn`, 9.9× delta) | 0.46 s | **205.6 MB** |
| **Claude Code 100 turns** (`api.anthropic.com`) | HTTP/1.1 keep-alive | **1** (`99/100` reuse) | **13.89 s** | **138.9 ms** | **9.13 MB** (`91.3 KB/turn`, 13.2× delta) | 0.46 s | **246.0 MB** |
| **Antigravity CLI 50 turns** (`daily-cloudcode-pa.googleapis.com`) | HTTP/1.1 keep-alive | **1** (`59/60` reuse) | **4.71 s** | **94.1 ms** | **3.66 MB** (`73.2 KB/turn`, 3.4× delta) | 0.65 s | **205.1 MB** |
| Loopback `self-bench` 100 turns | HTTP/1.1 keep-alive | 1 (`99/100` reuse) | 5.8 s | 58.0 ms | 3.14 MB (`31.4 KB/turn`) | — | 290.7 MB |

---

## Quickstart

### Build & Test

Requires Rust 1.95+ (edition 2024):

```bash
cargo build --release
cargo test --release
```

Run the built-in local end-to-end CNSA 2.0 protocol benchmark (no API keys required):

```bash
./target/release/noldor self-bench --turns 10 --prewarm
```

#### ARM64 verifier performance

The verifier detects PMULL at runtime for MPZ field arithmetic. The Docker build
also enables RustCrypto acceleration for the server fleet. Its pinned Linux
detectors expect AES and PMULL to be exposed together, and likewise SHA3 and
SHA512. For a portable image on systems that may expose only one instruction
set in either pair, build with `docker build --build-arg ARM_CRYPTO_FLAGS= .`.

For a direct Linux ARM64 build on compatible CPUs, use the same flags as the
server image. Compare repeated runs on the same machine and check the receipt
chain and tamper audit in the report. The loopback benchmark runs the relay,
verifier, and simulated upstream in one process.

```bash
RUSTFLAGS="--cfg aes_armv8 --cfg polyval_armv8 --cfg noldor_arm_hashes" \
  cargo build --release --locked --features postgres --bin noldor
./target/release/noldor self-bench --turns 20 --summary-only
./target/release/noldor self-bench --turns 20 --summary-only --simulated-rtt-ms 40
```

### 1. Start a Persistent Verifier

```bash
./target/release/noldor verifier \
  --listen 127.0.0.1:7443 \
  --key-file verifier.pqkey.json \
  --nullifier-db nullifiers.json \
  --enforce-unique-task-nullifier \
  --require-commit-before-decrypt \
  --policy-preset frontier-high \
  --prewarm
```

This creates `verifier.pqkey.json` (`0o600`) and exports the public verifying key `verifier.pqpub.json` for relays and offline verifiers to pin.

On shutdown the verifier stops accepting new connections and gives existing connections 30 seconds to finish. Set `--drain-timeout-secs` to a value from 1 to 3600 for longer sessions. For example, a service running parallel audio reviews can allow 900 seconds and set systemd's `TimeoutStopSec=960` so the verifier can finish its own shutdown first. This setting does not extend idle or session deadlines.

### 2. Run a CLI Inside an Isolated Clean Sandbox (`claude`, `codex`, or `agy`)

```bash
# Codex with ChatGPT sign-in over streaming HTTP (gpt-6.3-astra, high reasoning)
./target/release/noldor run \
  --provider codex \
  --model gpt-6.3-astra \
  --reasoning-effort high \
  --task-id task-001 \
  --commit-before-decrypt \
  --verifier 127.0.0.1:7443 \
  --verifier-pubkey verifier.pqpub.json \
  --out-dir ./out-codex \
  --prompt "Explain post-quantum ML-KEM in two sentences."

# Claude Code (claude-opus-5-5, xhigh reasoning, commit-before-decrypt)
./target/release/noldor run \
  --provider claude \
  --model claude-opus-5-5 \
  --reasoning-effort xhigh \
  --task-id task-002 \
  --commit-before-decrypt \
  --verifier 127.0.0.1:7443 \
  --verifier-pubkey verifier.pqpub.json \
  --out-dir ./out-claude \
  --prompt "Explain post-quantum ML-KEM in two sentences."

# Google Antigravity CLI (Gemini 4 Neon, xhigh reasoning)
./target/release/noldor run \
  --provider agy \
  --model gemini-4-neon-xhigh \
  --reasoning-effort xhigh \
  --task-id task-003 --summary-only \
  --commit-before-decrypt \
  --verifier 127.0.0.1:7443 \
  --verifier-pubkey verifier.pqpub.json \
  --out-dir ./out-agy \
  --prompt "Explain post-quantum ML-KEM in two sentences."
```

For long Gemini 4 Neon runs, pass `--summary-only --commit-before-decrypt` to `noldor run`. While a streaming request waits for verification, the local proxy sends empty SSE comments every two minutes. These carry no provider data and do not extend the verification deadline.

A thought-only `CONTINUATION` checkpoint can resume on the same connection with the token from the final candidate and the same request. A checkpoint alone cannot produce a summary. A partial answer or tool call cannot be skipped. Each exchange remains a separate Merkle leaf. Subtract the signed `gemini_continuations` count (absent means zero) from `turns_count` to count generations. Keep the encrypted log and its key private. The archive includes provider continuation data.

Use `--prompt-file` or `--prompt -` for long inputs. Noldor sends Antigravity prompts over 64 KiB through standard input as text. Each prompt, including a follow-up, may contain up to 190,000 UTF-8 bytes. This leaves room for the metadata Antigravity adds before sending the request. For longer inputs use Claude Code or Codex.

With neither `--verifier` nor `--westmarch`, Noldor creates a temporary local verifier for testing. Even if `all_receipts_verified` is true, a receipt with `ephemeral_verifier: true` in the run report cannot be used for Westmarch attestation. Choose the signer before starting work.

#### Westmarch research

Set `NODE_ID` to the assigned node ID and prepare a research prompt in `study.txt`. Use the public key you trust for the hosted Westmarch verifier. The example uses the Westmarch CLI's cached key. If it is missing, obtain and confirm the [verifier public key](https://verifier.westmarch.org/pubkey) before running.

```bash
PIN="${WESTMARCH_CONFIG_DIR:-$HOME/.config/westmarch}/verifier.pqpub.json"
./target/release/noldor run \
  --provider codex \
  --westmarch "$PIN" \
  --task-id "${NODE_ID:?Set NODE_ID to the Westmarch node ID}" \
  --allow-tools \
  --prompt-file ./study.txt \
  --out-dir ./study-run
```

This sends the session through `verifier.westmarch.org:9444` and pins its key. The preset enables summary mode, redacts prompt and output text from the signed summary, scrubs home paths in the default PII mode, and commits before decryption. Reasoning effort defaults to high. To use a particular signed-in account, supply `--source-profile` with its profile directory.

Use `--allow-tools` only for trusted work. Westmarch research requires actual tool calls across multiple turns and a completed answer. A successful local verification does not guarantee acceptance. Assign each parallel worker its own task and output directory. If the verifier returns `task_id_already_used`, recover the original receipt or contact the task issuer.

Check the exit status and require `all_receipts_verified: true` in the JSON report before using any receipt. A failed connection can invalidate a run even if a later attempt produces a signed answer. An `audit_failed` result means at least one required check failed or could not finish. Do not submit any answer from that run.

The JSON report separates `summary_receipts_count` from `summary_turns_count`. In summary mode the legacy `receipts_count` counts turns. After checking the result, pass the signed file listed in `summary_receipt_files` to `westmarch attest <entry> <summary-file>`. Noldor does not upload it automatically. Keep the audit archive, its key, and the run report private.

### 3. Verify Receipts & Multi-Turn Chains Offline

```bash
# Single receipt + model/reasoning policy check
./target/release/noldor verify \
  --receipt ./out-codex/wire-002.receipt.json \
  --verifier-pubkey verifier.pqpub.json \
  --policy-preset frontier-high

# Multi-turn prefix / previous_response_id chain verification
./target/release/noldor verify \
  --chain ./out-codex/wire-001.receipt.json ./out-codex/wire-002.receipt.json \
  --verifier-pubkey verifier.pqpub.json \
  --policy-preset frontier-high
```

### 4. Zero-Retention Summary Mode, Selective Reveal & Cloud-Agnostic Docker (`v0.2.0+`)

Roll out the verifier before updating clients. A v8 verifier preserves the earlier summary rules for v6 and v7 relays. A v8 relay requires a v8 verifier. Relay and Run select deferred session signing with `--summary-only` or `--deferred-summary-signing`. Relay checks each acknowledgement against local turn facts before releasing a commit-before-decrypt response. At close it verifies one Dual-PQ summary signature. Pass `--signed-per-turn` to require a signed receipt for every turn.

To compare the response windows over simulated latency, run `noldor self-bench --turns 3 --summary-only --simulated-rtt-ms 40 --window-records 1` and repeat with `--window-records 64`. The report includes directional wire bytes, signature count, elapsed time and peak RSS.

Run the Verifier with `--ephemeral-key --summary-only` (or via the included multi-stage `Dockerfile`) so raw prompts and responses are verified and wiped from Verifier RAM after each turn, leaving only a compact Dual-PQ `NoldorSummaryReceipt` (`noldor-cnsa2-summary-v1`) plus a Prover-held `0o600` AES-256-GCM encrypted local audit archive (`conn-NNN.audit.enc` / `.key`):

```bash
# Zero-retention Verifier (RAM-only key, prints verifier_pubkey JSON on startup or writes --pubkey-out)
./target/release/noldor verifier \
  --listen 127.0.0.1:7443 \
  --ephemeral-key \
  --pubkey-out verifier.pqpub.json \
  --summary-only \
  --enforce-unique-task-nullifier \
  --require-commit-before-decrypt \
  --policy-preset frontier-high

# Run with --summary-only (add --redact-summary-text for hashes-only summaries, or --repo-commit-sha <40-hex> for pinned-sandbox)
./target/release/noldor run \
  --provider claude \
  --model claude-opus-5-5 \
  --reasoning-effort high \
  --summary-only \
  --commit-before-decrypt \
  --policy-preset frontier-high \
  --verifier 127.0.0.1:7443 \
  --verifier-pubkey verifier.pqpub.json \
  --out-dir ./out-summary \
  --prompt "Explain post-quantum ML-KEM in two sentences."

# Check every archived request and response locally. The JSON report includes
# summary_receipt.archive_turns_verified and omits the archived bodies.
./target/release/noldor verify \
  --summary-receipt ./out-summary/conn-001.summary.receipt.json \
  --audit-log ./out-summary/conn-001.audit.enc \
  --audit-key ./out-summary/conn-001.audit.key \
  --verifier-pubkey verifier.pqpub.json \
  --policy-preset frontier-high

# Selectively reveal turn 1 from the local encrypted archive and verify offline against the Merkle root
./target/release/noldor reveal \
  --summary-receipt ./out-summary/conn-001.summary.receipt.json \
  --audit-log ./out-summary/conn-001.audit.enc \
  --audit-key ./out-summary/conn-001.audit.key \
  --turns 1 \
  --out ./out-summary/revealed.json

./target/release/noldor verify \
  --summary-receipt ./out-summary/conn-001.summary.receipt.json \
  --revealed ./out-summary/revealed.json \
  --verifier-pubkey verifier.pqpub.json \
  --policy-preset frontier-high \
  --require-tier api-provenance
```

Keep the key and archive private. The archive check authenticates the bytes in the conversation, including tool results sent to the model. For independent evidence of a tool's execution, verify its artifact receipt or reproduce the operation. A valid archive can still describe an incomplete session. Check the run status and the task's requirements before relying on it.

Summary receipts classify every session honestly into one of three `AssuranceTier`s:
- **`api-provenance`**: multi-turn / tool-using / system-prompted sessions (proves authentic lab TLS, model, reasoning effort, anti-Sybil nullifier, and full tool-argument continuity; local tools remain Prover-controlled).
- **`pinned-sandbox`**: attested session bound to a valid Git commit SHA or OCI digest (`--repo-commit-sha`, checked offline via `--expected-repo-commit-sha`) with selectively revealable encrypted audit archive.
- **`pure-inference`**: 1 real 2xx turn on a known LLM host, zero tools, single pure text user prompt (no `system`/`instructions`/`developer` prompt or non-text blocks), strict anti-forcing, and verified integrity flags.

---

### Text follow-ups with Claude Code and Antigravity CLI

Use `noldor run` with `--provider claude` or `--provider agy`. Repeat `--follow-up` in the order you want the questions answered. For example, this local test asks for a choice and then asks about that choice twice.

```sh
noldor run --provider claude --out-dir ./proofs --summary-only \
  --prompt 'Choose one of copper, tin or zinc. Give its name only.' \
  --follow-up 'What is its chemical symbol?' \
  --follow-up 'What is the atomic number of your choice?'
```

Noldor starts one CLI in streaming mode. Each successful result triggers the next message in the same conversation. The timeout covers the entire run. Tools and provider argument overrides are disabled for these runs. Use text only. Each provider controls how much prior context it sends upstream.

On success, the JSON field `turn_outputs` contains the answers in order and `cli_output` contains the last one. Noldor checks each answer against the signed primary responses in the full receipts or the local archive of a signed summary. A failed turn, changed session, incomplete chain or mismatched answer withholds both fields. Treat the local output as private even with `--redact-summary-text`. The extra output array is omitted on single-prompt runs.

### Optional Codex audio evidence

A task ID beginning with `audio-v1:` opts a Codex HTTP session into an optional signed `audio_request` field. This requires a single primary request, no continuation or steering warm-up, a developer-only prefix, then exactly one user message containing an inline MPEG audio block and one text block in that order. Unsupported shapes produce no audio evidence. A relying party that requires this property must reject a missing field and verify a pinned signing key.

The verifier and relay independently compute `audio_sha384` over the decoded bytes. They hash the request as compact, recursively key-sorted JSON for `context_sha384`. Array order, developer content, tool declarations and settings are preserved. The final two content blocks retain only their types. The exact user text is covered separately by `initial_prompt_sha384`. Only narrowly typed per-session identifiers and timing metadata are normalized in `src/audio_request.rs`. The authenticated wire bytes remain covered by the original Merkle root.

For a dedicated two-turn session, use an `audio-v2:` task with keep-alive enabled. Start the relay before creating a fresh Codex thread. The first request contains a developer-only prefix and one text-only user message. The next request must extend it with a single final assistant message and a user message containing an MP3 and text. Verify all four text digests in order. This format requires a single visible reply between the questions. If the client replays opaque reasoning, use the WebSocket follow-up flow below. A successful HTTP exchange alone does not establish an audio handoff.

| Content | Signed field |
| --- | --- |
| Initial instruction | `initial_prompt_sha384` |
| Recording request | `audio_request.handoff.first_output_sha384` |
| Instructions attached to the audio | `audio_request.handoff.audio_prompt_sha384` |
| Final answer | `final_output_sha384` |

#### Codex app server setup

Use a dedicated workspace for each recording and configure it before starting the app server. For ChatGPT sign-in, the Rust helper takes the relay URL ending in `/backend-api/codex` and the same task ID as the relay.

```rust,ignore
let settings = noldor::sandbox::codex_recording_config_toml(&relay_url, &task_id)?;
workspace.write_codex_config_toml(&settings)?;
```

This pins the effort at the request level (`features.reasoning_effort_override=false`), disables app discovery for the recording, and sets both provider retry counts to zero. Specify the requested effort when creating the thread. Verify it in the signed summary. For `audio-v3:`, `audio-v4:` and `prompt-v1:`, the provider uses WebSockets with a 180-second connection timeout so that proof setup can finish. The two earlier formats use streaming HTTP. If you supply your own settings, apply them before opening the thread. Leave the relay running until the recording is complete, require a successful relay exit and verify the signed result.

#### Parallel audio sessions

For audio follow-ups and single-use prompts the relay can repeat the initial WebSocket upgrade once if the close audit proves the upstream returned no application bytes and sent a clean TLS close. The new connection must pass the usual checks. This happens before the first model request. Keep model retries disabled.

Give each recording a distinct task ID, relay port and output directory. Keep the turns for one recording in order on its own connection. Bound the number of active recordings by the service and account limits. Drain running sessions before renewing shared access.

A failed response write or flush to the local client stops `noldor run` with `response_delivery_failed`. A standalone relay keeps serving other clients and reports the failure at shutdown. A signed upstream response can still exist even when the local agent missed part of it. Discard the interrupted run.

On graceful shutdown, `noldor relay` exits with status `5` if the local privacy guard rejected a request. Discard that recording and leave it out of automatic retries. A client may otherwise see only a closed socket. For `prompt-v1:` and `audio-v1:` through `audio-v4:` in summary-only mode, the relay also exits with an error if a session starts without producing the required proof. A signed partial transcript can still exist. Always verify the signature, task and required evidence.

### Single-use prompts

For a fresh WebSocket question use `--task-id prompt-v1:<64 lowercase hex digits>` with a PostgreSQL-backed verifier enforcing task uniqueness. Send one or two inline MPEG audio inputs in order, then one text input. A single empty Codex warm-up is allowed. A shared task entry is committed before generation across all accounts, in addition to normal account quota enforcement. A lost response consumes the task. Do not retry a generation.

The optional summary field `prompt_inputs` contains a normalized context SHA-384, an ordered list of media types, SHA-384 digests and decoded lengths, and `single_use: true`. A relying party must pin the signer, task, context, question, output and each file's position and provenance. The verifier never infers a file's origin from its digest. Existing audio handoff and review protocols are unchanged.

Starting with 0.4.21, status `6` means the verifier withheld a response. The refusal keeps its cause private. Do not infer a rate limit, replay the turn or publish a partial review. Check whether the service accepted the submission before releasing the reservation.

Relay connections to the verifier and upstream request TCP keepalives after 90 idle seconds. These probes carry no audio or model requests. They leave application timeouts and proof contents unchanged.

For parallel audio reviews, space out client startup and follow-up turns across the account. A recording provider cooldown should pause new downloads while sessions with attached audio finish. An account usage limit should stop new model requests, including follow-ups.

#### Asking a follow-up in the same session

For Codex, drive the app-server directly. The text-only `noldor run --follow-up` option for Claude Code and Antigravity CLI does not produce audio evidence.

The `audio-v3:` proof is specific to Codex WebSockets. Start `noldor relay` with that task prefix and keep-alive enabled. Drive a fresh thread with three sequential `turn/start` calls. Wait for each `turn/completed` before asking the next question. The first exchange requests the recording. The second sends the MP3 and listening prompt. The third sends one text question. Keep the same thread and WebSocket open. The relay blocks HTTP fallback, reconnects and repeated audio for this task. The base64-encoded request must fit the 31 MiB fast-body limit.

The provider continues via `previous_response_id`. The verifier checks response continuity and both one-message deltas. Pin the initial `audio_request.context_sha384` and the continuation template in `audio_request.handoff.follow_up.context_sha384`. Require all three turns, a verified chain and the expected tool policy. Alongside the first three digests above, verify `follow_up.audio_output_sha384` against the listening answer and `follow_up.prompt_sha384` against the follow-up question. The final output digest covers the last answer. The application controls when the CLI receives each user message. The relay never edits a signed conversation.

When Codex supplies per-block provenance, Noldor checks each user block in order. The context digest includes a marker for that metadata and omits typed message turn IDs and creation times. It still covers developer text, developer provenance and tool definitions. The original transcript commits to every byte. Noldor can replay older single-turn receipts that included the timestamps.

For repeatable context pins, use a fixed client version and configuration. Isolated Noldor profiles set `skills.include_instructions = false` so the generated catalog cannot add a random workspace path. Apply the same setting when driving a separate Codex app server. Verify a new template before using it as a pin.

For a recording thread that may sit idle, merge `{"features":{"apps":false}}` into its `thread/start` config before the first message. Codex can otherwise refresh its tool catalog while waiting and prepend developer items to a later turn. That changes the signed context. The relay rejects the turn with `invalid_audio_sequence` even if the socket stayed open. Keep this setting local to the recording thread and verify the resulting context pins.

Use `audio-v4:` for a fourth turn containing a second text question in the same session. Wait for the third answer before sending it. Require exactly four verified turns with the same continuation template. The additional signed fields `follow_up.continuation.output_sha384` and `follow_up.continuation.prompt_sha384` commit to the third answer and fourth question in that order. The final output digest covers the fourth answer.

The two requests must project to the same reviewed audio template. Each user message is represented by the same two type markers used for the isolated request after checking its actual content structure. The replayed first message and reply must match their original text digests. The relay and verifier retain only the digests for this comparison. Require exactly two successful turns, verified continuity, the expected task, a matching audio digest and a valid signature. Treat a missing handoff, split session or additional turn as a failed proof.

Check the context against an independently reviewed template digest, check the expected prompt and task, and require an explicit negative tool activity result if tool use is forbidden. This evidence does not confer the pure-inference tier. It does not authenticate the conversation that launched the client or establish the source of the recording.

### Signed public HTTPS downloads

Use `noldor fetch` for a public resource that an agent or script needs. Enable this on a verifier with `noldor verifier --artifacts` in addition to its existing options. The local process opens a connection to the public host on port 443. The pinned verifier performs TLS 1.3 with WebPKI certificate checks, sends a credential-free HTTP/1.1 GET, checks the response and signs its digest. The client checks the signature, requested operation and output before writing new private files.

For example, use an independently trusted public key and a fresh task ID in a private directory.

```sh
url=https://www.rfc-editor.org/rfc/rfc9110.txt
task=$(openssl rand -hex 16)
noldor fetch --verifier verifier.westmarch.org:9444 --verifier-pubkey ./pin.json \
  --task-id "$task" --source "$url" --out ./spec.txt
noldor verify-artifact --verifier-pubkey ./pin.json --receipt ./spec.txt.receipt.json \
  --file ./spec.txt --task-id "$task" --source "$url" \
  --policy https-get-v1 --transform identity-v1
```

- Only explicit fetches get a receipt. Other processes and tool calls remain outside its scope. The public URL (including the query), task ID and byte counts appear in the receipt. The verifier sees the entire response. Use public data only. Keep secrets, temporary download links and private identifiers out of these arguments.
- The default policy accepts a direct, complete HTTP 200 response with identity encoding and either Content-Length or chunked framing. It rejects redirects, partial content, empty bodies and files over 24 MiB. Use a lowercase DNS name and an unescaped path. Exit code 3 indicates an unsupported or unavailable source. Code 4 indicates a busy verifier or a rate limit.
- The `noldor-artifact-v1` receipt signs the ordered JSON payload prefixed by the protocol name and a zero byte. It uses the same two signing keys as model receipts. The default identity transform preserves the SHA-384 digest and length. Omitting `--file` checks only the signed statement. Pin the expected task, URL, policy and transform when accepting someone else's proof. Link it to another receipt by checking that receipt's task and signed input digest against the output digest here.

#### Verified numerical reviews

Starting in 0.4.20, a verifier can evaluate public numerical scripts and sign the exact input and output with the existing artifact protocol. The verifier sends the decoded bytes to a trusted [interpreter](scripts/review_math.py) on a local Unix socket. No client output is accepted. Each receipt commits to the task, public script, policy, transform, SHA-384 digests and lengths. The result attests what the configured worker produced. It cannot establish that the requested calculation is scientifically appropriate.

Install the interpreter from the same build (`noldor review-runner` prints the exact bytes) at `/usr/local/lib/noldor/review_math.py` with a system Python 3.10 or later. Run the [service](scripts/noldor-review-worker.service) under a dedicated `noldor-review` user and group. Give the verifier supplementary membership in that group. Keep the worker isolated from credentials, signing keys and the network. Start it before the verifier and add `--review-worker /run/noldor-review/worker.sock` to the verifier options. This also enables public HTTPS artifacts. Without the worker, numerical requests fail closed.

The `python-math-v1` interpreter walks a restricted Python syntax tree. It supports up to 47 scalar assignments using arithmetic, selected math functions and list statistics, followed by a single print of up to 32 numbers. It accepts up to 1,500 printable ASCII bytes including line feeds. Numbers use floating-point arithmetic and the JSON result rounds to 12 significant digits. The interpreter never passes the script to Python for execution. Keep scripts public and free of personal information.

```sh
printf 'n=12+16\nprint(n,sqrt(49))' > calculation.py
source_arg="base64:$(openssl base64 -A -in calculation.py)"
task=$(openssl rand -hex 16)
noldor fetch --verifier 127.0.0.1:7443 --verifier-pubkey ./pin.json \
  --task-id "$task" --source "$source_arg" --policy inline-script-v1 \
  --transform python-math-v1 --out result.json
noldor verify-artifact --verifier-pubkey ./pin.json --receipt result.json.receipt.json \
  --file result.json --task-id "$task" --source "$source_arg" \
  --policy inline-script-v1 --transform python-math-v1
noldor review-runner > review_math.py
python3 -IS review_math.py < calculation.py > replay.json
cmp result.json replay.json
```

A review host should bind each artifact task to the signed model request and bind the next model input to that receipt and its exact result. Leave native CLI tools disabled so all results go through this verification path. Use a distinct task ID for each signed inference. Westmarch uses this pattern for numerical scripts and for credential-free HTTPS searches of its open paper archive.

#### Optional media support

The `youtube-opus-251-v1` policy accepts a canonical public watch URL. It requires the matching playable video, a single original Opus stream and a direct media URL issued in the authenticated page. It fetches the complete stream and checks the advertised byte count. A page without a usable direct address cannot establish the media source. The temporary media URL stays out of the receipt.

For `--transform mp3-160k-v1`, run the [conversion worker](scripts/noldor-artifact-worker.service) under its own unprivileged system account with FFmpeg installed. Give only the verifier supplementary membership in the worker's group. Set `--artifact-worker /run/noldor-codec/worker.sock` on the verifier to enable downloads and conversion. Keep the worker isolated from signing keys and the network. The signed input identifies the WebM bytes, and the signed output identifies the exact MP3. The default GET requires no worker or media tooling.

## Security Model & Scope

- **What a compromised Verifier CANNOT do:** steal user OAuth tokens / API keys / cookies (never leave the user's machine; hidden in QS-2 + MASCOT OLE-GHASH), forge Record 0 headers, or silently tamper with request bodies (detected by signed close-time `Z`-audit, or prevented outright under `--strict-body-zk`).
- **What a malicious Prover/Relay CANNOT do:** forge server responses (authenticated by real Mozilla WebPKI + TLS 1.3 handshake transcript), downgrade models or reasoning effort below Verifier policy, smuggle HTTP/WS headers or paths, bypass per-task anti-Sybil nullifiers via JWT refresh, header spoofing, case-switching, or single-connection prompt resets, or peek at responses under `--commit-before-decrypt` and abort cleanly.
- **Trust assumption for third-party receipt consumers:** Offline verifiers trust the pinned Verifier public key (`verifier.pqpub.json`) not to collude with the prover. Running Verifier inside attested confidential compute or a quorum of independent Verifiers is composable on top of `SignedReceipt`.
- **Audit notice:** This codebase has undergone multi-pass internal cryptographic and systems-security review with adversarial regression tests, but has **not** yet undergone a formal external third-party audit.

---

## Versioning & Compatibility

`noldor` tracks three explicit, independent version axes so relays, verifiers, and downstream receipt consumers can upgrade safely:

| Axis | Current Value | Where | Compatibility Contract |
|---|---|---|---|
| **Crate & CLI SemVer** | `0.4.32` (`noldor --version`) | `Cargo.toml`, `noldor::VERSION`, `NoldorReceipt.noldor_version` | Follows SemVer + git tags (`v0.1.0`, `v0.1.1`, `v0.1.2`, `v0.2.0`, …); see [CHANGELOG.md](./CHANGELOG.md). |
| **Receipt Schemas** | `noldor-cnsa2-v1`, `noldor-cnsa2-summary-v1` | `NoldorReceipt.protocol`, `NoldorSummaryReceipt.protocol` | Additive optional fields stay on `v1`; separate Dual-PQ signing domains prevent cross-schema replay. |
| **Daemon Wire Protocol** | `9` | `DAEMON_PROTOCOL_VERSION` (`DaemonHello`) | Upgrade verifiers first. They accept v6, v7, and v8 relays with their earlier summary rules. New relays require v9 before starting a model request. |

Releases are tagged as `vX.Y.Z` on `main` and published under [GitHub Releases](https://github.com/cobuildwithus/noldor/releases).

---

## License

MIT — see [LICENSE](./LICENSE).
