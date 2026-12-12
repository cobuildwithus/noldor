/// Crate & CLI SemVer version sourced directly from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod agy_proxy;
mod base64;
pub mod cnsa2_circuits;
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
pub mod sandbox;
pub mod summary;
pub mod tee;
pub mod tls13;
pub mod types;
pub mod vole_ghash;
pub mod ws;
pub mod zk_engine;
