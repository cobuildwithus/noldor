/// Crate & CLI SemVer version sourced directly from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod agy_proxy;
pub mod artifact;
pub mod audio_request;
mod base64;
pub mod cnsa2_circuits;
mod gemini;
pub mod http;
pub mod http_sidecar;
pub mod jwt_nullifier;
pub mod policy;
#[cfg(feature = "postgres")]
pub mod postgres_nullifier;
pub mod pq;
pub mod proxy_protocol;
pub mod protocol;
mod response_stream;
pub mod review_tools;
pub mod sandbox;
pub mod summary;
pub mod tee;
pub mod tls13;
pub mod types;
pub mod vole_ghash;
pub mod ws;
pub mod zk_engine;
