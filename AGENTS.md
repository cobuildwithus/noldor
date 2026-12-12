# AGENTS.md

## Scope

Local rules for the `noldor` repository (Rust zkTLS/MPC verifier, relay, CLI, and sandbox proxy).

## Verification

Before committing or releasing changes:
- Run the full host release test suites (loopback tests require host socket binding, not a network-restricted sandbox):
  - `cargo test --release --locked`
  - `cargo test --release --locked --features postgres`
- Confirm `git diff --check` is clean and there are zero compiler warnings.

## Cross-Repo Compatibility

- `NoldorSummaryReceipt` field order in `src/summary.rs` is part of the signed canonical JSON (`serde_json::to_vec`). Keep `westmarch/lib/mcp/noldor.ts` (`summaryPayload`) in exact field-order lockstep whenever adding optional trailing fields.
- `DaemonHello` / control messages use non-self-describing `bincode`; never change wire enum variants or struct layouts without bumping `DAEMON_PROTOCOL_VERSION`.
