# AGENTS.md

## Scope

Local rules for the `noldor` repository (Rust zkTLS/MPC verifier, relay, CLI, and sandbox proxy).

## Verification

Before committing or releasing changes:
- Run the full host release test suites (loopback tests require host socket binding, not a network-restricted sandbox):
  - `cargo test --release --locked`
  - `cargo test --release --locked --features postgres`
- Confirm `git diff --check` is clean and there are zero compiler warnings.

## ReviewGPT Requirement for Sensitive Changes

Run `cobuild-review-gpt` (GPT-6 Pro) on `noldor` before shipping any sensitive change, including edits to:
- Protocol state machine, wire framing, continuity anchors, anti-Sybil/nullifier enforcement, or CBD / `Z`-disclosure invariants (`src/protocol.rs`, `src/ws.rs`, `src/postgres_nullifier.rs`, `src/jwt_nullifier.rs`)
- Cryptography, ZK circuits, PQ transport/signatures, or TLS 1.3 handling (`src/zk_engine.rs`, `src/cnsa2_circuits.rs`, `src/vole_ghash.rs`, `src/pq.rs`, `src/tls13.rs`, `src/tee.rs`)
- Request/response policy, anti-forcing, or receipt signing/verification (`src/policy.rs`, `src/summary.rs`)
- HTTP/credential parsing, secret-leak scanning, `PiiGuard`, or the local loopback proxy (`src/http.rs`, `src/sandbox.rs`, `src/agy_proxy.rs`)

When running `cobuild-review-gpt` on this machine, use the managed **Mountain** browser lane (`managed_browser_user_data_dir="$HOME/Library/Application Support/MurphReviewGPT/Mountain"`, `managed_browser_port="9450"`, `managed_browser_profile="Default"`, Brave browser) unless another lane is explicitly requested, and remove any generated `audit-packages/` directory before committing.

## Cross-Repo Compatibility

- `NoldorSummaryReceipt` field order in `src/summary.rs` is part of the signed canonical JSON (`serde_json::to_vec`). Keep `westmarch/lib/mcp/noldor.ts` (`summaryPayload`) in exact field-order lockstep whenever adding optional trailing fields.
- `DaemonHello` / control messages use non-self-describing `bincode`; never change wire enum variants or struct layouts without bumping `DAEMON_PROTOCOL_VERSION`.
