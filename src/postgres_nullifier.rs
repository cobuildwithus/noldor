//! Cluster-wide nullifier registration. Every data-path query uses an unnamed statement.

use anyhow::{Context, Result, anyhow, bail, ensure};
use deadpool_postgres::{
    Config, Manager, ManagerConfig, Pool, PoolConfig, RecyclingMethod, Runtime,
};
use rustls::{ClientConfig, RootCertStore};
use sha2::{Digest, Sha384};
use std::{fmt, fs::File, io::BufReader, path::PathBuf, time::Duration};
use tokio::time::timeout;
use tokio_postgres::{
    Row,
    config::SslMode,
    types::{ToSql, Type},
};
use tokio_postgres_rustls::MakeRustlsConnect;
use zeroize::{Zeroize, Zeroizing};

use crate::{
    jwt_nullifier::{AsyncNullifierStore, StoreBinding},
    summary::validate_task_id,
};

pub struct PostgresNullifierConfig {
    pub url: Zeroizing<String>,
    pub ca_cert_path: Option<PathBuf>,
    pub allow_insecure_tls: bool,
    pub max_conns: usize,
    pub max_account_tasks: i32,
    pub query_timeout: Duration,
}

impl fmt::Debug for PostgresNullifierConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostgresNullifierConfig")
            .field("url", &"[redacted]")
            .field("ca_cert_path", &self.ca_cert_path)
            .field("allow_insecure_tls", &self.allow_insecure_tls)
            .field("max_conns", &self.max_conns)
            .field("max_account_tasks", &self.max_account_tasks)
            .field("query_timeout", &self.query_timeout)
            .finish()
    }
}

impl PostgresNullifierConfig {
    fn pool(&self) -> Result<Pool> {
        ensure!(
            self.max_conns > 0 && self.max_conns <= tokio::sync::Semaphore::MAX_PERMITS,
            "invalid Postgres pool size"
        );
        ensure!(
            self.max_account_tasks > 0 && !self.query_timeout.is_zero(),
            "invalid Postgres quota or timeout"
        );
        ensure!(!self.url.trim().is_empty(), "empty nullifier Postgres URL");
        let mut config = Config::new();
        config.url = Some(self.url.to_string());
        let parsed = config.get_pg_config();
        config.url.zeroize();
        let mut pg_config = parsed.map_err(|_| anyhow!("invalid nullifier Postgres URL"))?;
        if self.allow_insecure_tls {
            tracing::warn!(
                "INSECURE Postgres TLS policy enabled: the nullifier connection may use plaintext"
            );
        } else {
            ensure!(
                pg_config.get_ssl_mode() != SslMode::Disable,
                "sslmode=disable requires --allow-insecure-nullifier-postgres-tls"
            );
            pg_config.ssl_mode(SslMode::Require);
        }
        let mut roots = RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        if let Some(path) = &self.ca_cert_path {
            let mut pem =
                BufReader::new(File::open(path).context("open nullifier Postgres CA file")?);
            let mut count = 0;
            for cert in rustls_pemfile::certs(&mut pem) {
                roots.add(cert?)?;
                count += 1;
            }
            ensure!(
                count > 0,
                "nullifier Postgres CA file contains no certificates"
            );
        }
        #[allow(deprecated)]
        let tls =
            ClientConfig::builder_with_provider(rustls::crypto::ring::default_provider().into())
                .with_safe_default_protocol_versions()?
                .with_root_certificates(roots)
                .with_no_client_auth();
        let mut pool = PoolConfig::new(self.max_conns);
        pool.timeouts.wait = Some(Duration::from_secs(5));
        pool.timeouts.create = Some(Duration::from_secs(5));
        let manager = Manager::from_config(
            pg_config,
            MakeRustlsConnect::new(tls),
            ManagerConfig {
                recycling_method: RecyclingMethod::Fast,
            },
        );
        Pool::builder(manager)
            .config(pool)
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|_| anyhow!("invalid nullifier Postgres pool configuration"))
    }
}

const SCHEMA: &str = r#"
SELECT pg_advisory_xact_lock(hashtext('noldor_nullifier_schema_v1'));
CREATE TABLE IF NOT EXISTS noldor_epochs (
    epoch TEXT COLLATE "C" PRIMARY KEY,
    domain_id BYTEA NOT NULL UNIQUE CHECK (octet_length(domain_id) = 48),
    max_account_tasks INTEGER NOT NULL CHECK (max_account_tasks > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS noldor_nullifiers (
    domain_id BYTEA NOT NULL REFERENCES noldor_epochs(domain_id),
    task_id TEXT COLLATE "C" NOT NULL,
    account_nullifier BYTEA NOT NULL CHECK (octet_length(account_nullifier) = 48),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (domain_id, task_id, account_nullifier)
);
CREATE TABLE IF NOT EXISTS noldor_account_quotas (
    domain_id BYTEA NOT NULL REFERENCES noldor_epochs(domain_id),
    account_quota_key BYTEA NOT NULL CHECK (octet_length(account_quota_key) = 48),
    task_count INTEGER NOT NULL CHECK (task_count > 0),
    PRIMARY KEY (domain_id, account_quota_key)
);
CREATE OR REPLACE FUNCTION noldor_check_and_record(
    p_domain_id BYTEA, p_task_id TEXT, p_nullifier BYTEA, p_quota_key BYTEA, p_max_tasks INTEGER
) RETURNS TEXT LANGUAGE plpgsql AS $$
DECLARE
    v_inserted INTEGER;
    v_count INTEGER;
BEGIN
    INSERT INTO noldor_nullifiers (domain_id, task_id, account_nullifier)
        VALUES (p_domain_id, p_task_id, p_nullifier)
        ON CONFLICT DO NOTHING RETURNING 1 INTO v_inserted;
    IF v_inserted IS NULL THEN RETURN 'duplicate'; END IF;
    IF p_quota_key IS NOT NULL THEN
        INSERT INTO noldor_account_quotas (domain_id, account_quota_key, task_count)
            VALUES (p_domain_id, p_quota_key, 1)
            ON CONFLICT (domain_id, account_quota_key) DO UPDATE
                SET task_count = noldor_account_quotas.task_count + 1
                WHERE noldor_account_quotas.task_count < p_max_tasks
            RETURNING task_count INTO v_count;
        IF v_count IS NULL THEN
            RAISE EXCEPTION 'NOLDOR_QUOTA_EXCEEDED' USING ERRCODE = 'P0001';
        END IF;
    END IF;
    RETURN 'inserted';
END;
$$;
"#;

pub struct PostgresNullifierStore {
    pool: Pool,
    binding: StoreBinding,
    domain: Vec<u8>,
    max_account_tasks: i32,
    query_timeout: Duration,
}

fn decode_digest(value: &str) -> Result<Vec<u8>> {
    ensure!(value.len() == 96, "expected a 48-byte hex digest");
    hex::decode(value).context("invalid SHA-384 digest")
}

fn domain_and_epoch(binding: &StoreBinding) -> Result<(Vec<u8>, &str)> {
    let (domain, epoch) = match binding {
        StoreBinding::ClusterDomain {
            domain_id_sha384,
            epoch,
        } => (decode_digest(domain_id_sha384)?, epoch),
        StoreBinding::LegacySigningKey {
            signing_key_fingerprint_sha384,
            epoch,
        } => {
            // A persistent signing key can serve several epochs, each with an independent quota.
            let mut hash = Sha384::new();
            hash.update(b"noldor/postgres-legacy-signing-key/v1\0");
            hash.update(decode_digest(signing_key_fingerprint_sha384)?);
            hash.update(epoch.as_bytes());
            (hash.finalize().to_vec(), epoch)
        }
    };
    ensure!(
        !epoch.trim().is_empty(),
        "nullifier epoch must not be empty"
    );
    Ok((domain, epoch))
}

impl PostgresNullifierStore {
    pub async fn connect_and_verify(
        cfg: PostgresNullifierConfig,
        binding: StoreBinding,
    ) -> Result<Self> {
        let (domain, epoch) = domain_and_epoch(&binding)?;
        let pool = cfg.pool()?;
        timeout(cfg.query_timeout, async {
            let mut client = pool.get().await?;
            let tx = client.transaction().await?;
            tx.batch_execute(SCHEMA).await?;
            tx.query_typed(
                "INSERT INTO noldor_epochs (epoch, domain_id, max_account_tasks) \
                 VALUES ($1, $2, $3) ON CONFLICT (epoch) DO NOTHING",
                &[
                    (&epoch, Type::TEXT),
                    (&domain, Type::BYTEA),
                    (&cfg.max_account_tasks, Type::INT4),
                ],
            )
            .await?;
            let row = tx
                .query_typed_one(
                    "SELECT domain_id, max_account_tasks FROM noldor_epochs WHERE epoch = $1",
                    &[(&epoch, Type::TEXT)],
                )
                .await?;
            ensure!(
                row.try_get::<_, Vec<u8>>(0)? == domain,
                "Postgres nullifier epoch domain mismatch"
            );
            ensure!(
                row.try_get::<_, i32>(1)? == cfg.max_account_tasks,
                "Postgres nullifier epoch quota mismatch"
            );
            tx.commit().await?;
            Ok::<(), anyhow::Error>(())
        })
        .await
        .context("Postgres nullifier initialization timed out")??;
        Ok(Self {
            pool,
            domain,
            binding,
            max_account_tasks: cfg.max_account_tasks,
            query_timeout: cfg.query_timeout,
        })
    }

    async fn query(&self, sql: &str, params: &[(&(dyn ToSql + Sync), Type)]) -> Result<Vec<Row>> {
        timeout(self.query_timeout, async {
            let client = self.pool.get().await?;
            Ok::<_, anyhow::Error>(client.query_typed(sql, params).await?)
        })
        .await
        .context("Postgres nullifier query timed out")?
    }
}

#[async_trait::async_trait]
impl AsyncNullifierStore for PostgresNullifierStore {
    async fn check_and_record(
        &self,
        task: &str,
        nullifier: &str,
        quota: Option<&str>,
    ) -> Result<bool> {
        validate_task_id(task)?;
        let nullifier = decode_digest(nullifier)?;
        let quota = quota.map(decode_digest).transpose()?;
        let rows = self
            .query(
                "SELECT noldor_check_and_record($1, $2, $3, $4, $5)",
                &[
                    (&self.domain, Type::BYTEA),
                    (&task, Type::TEXT),
                    (&nullifier, Type::BYTEA),
                    (&quota, Type::BYTEA),
                    (&self.max_account_tasks, Type::INT4),
                ],
            )
            .await
            .map_err(|err| {
                if err
                    .downcast_ref::<tokio_postgres::Error>()
                    .and_then(|e| e.as_db_error())
                    .is_some_and(|e| {
                        e.code().code() == "P0001" && e.message() == "NOLDOR_QUOTA_EXCEEDED"
                    })
                {
                    anyhow!("per-account task capacity reached")
                } else {
                    err
                }
            })?;
        let [row] = rows.as_slice() else {
            bail!("unexpected nullifier registration row count");
        };
        match row.try_get::<_, &str>(0)? {
            "inserted" => Ok(true),
            "duplicate" => Ok(false),
            _ => bail!("invalid nullifier registration result"),
        }
    }

    async fn contains(&self, task: &str, nullifier: &str) -> Result<bool> {
        validate_task_id(task)?;
        let nullifier = decode_digest(nullifier)?;
        let rows = self
            .query(
                "SELECT 1 FROM noldor_nullifiers \
             WHERE domain_id = $1 AND task_id = $2 AND account_nullifier = $3",
                &[
                    (&self.domain, Type::BYTEA),
                    (&task, Type::TEXT),
                    (&nullifier, Type::BYTEA),
                ],
            )
            .await?;
        Ok(!rows.is_empty())
    }

    async fn check_capacity_pre_auth(&self, task: &str) -> Result<()> {
        validate_task_id(task)
    }

    async fn check_capacity_for_new_entry(
        &self,
        _task: &str,
        _nullifier: &str,
        quota: Option<&str>,
    ) -> Result<()> {
        if let Some(key) = quota {
            let key = decode_digest(key)?;
            let rows = self
                .query(
                    "SELECT task_count FROM noldor_account_quotas \
                 WHERE domain_id = $1 AND account_quota_key = $2",
                    &[(&self.domain, Type::BYTEA), (&key, Type::BYTEA)],
                )
                .await?;
            if let Some(row) = rows.first() {
                ensure!(
                    row.try_get::<_, i32>(0)? < self.max_account_tasks,
                    "per-account task capacity reached"
                );
            }
        }
        Ok(())
    }

    async fn verify_binding(&self, binding: &StoreBinding) -> Result<()> {
        ensure!(
            &self.binding == binding,
            "Postgres nullifier binding mismatch"
        );
        Ok(())
    }

    async fn health_check(&self) -> Result<()> {
        timeout(Duration::from_secs(2), self.query("SELECT 1", &[]))
            .await
            .context("Postgres readiness timed out")??;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(url: &str) -> PostgresNullifierConfig {
        PostgresNullifierConfig {
            url: Zeroizing::new(url.into()),
            ca_cert_path: None,
            allow_insecure_tls: false,
            max_conns: 3,
            max_account_tasks: 2,
            query_timeout: Duration::from_secs(5),
        }
    }

    fn cluster(epoch: &str, digest: &str) -> StoreBinding {
        StoreBinding::ClusterDomain {
            domain_id_sha384: digest.into(),
            epoch: epoch.into(),
        }
    }

    #[test]
    fn fleet_postgres_tls_validation_and_credentials() -> Result<()> {
        let mut cfg = config("postgres://fixture:test-secret@localhost/fixture?sslmode=disable");
        assert!(!format!("{cfg:?}").contains("test-secret"));
        assert!(cfg.pool().is_err());
        cfg.allow_insecure_tls = true;
        assert_eq!(cfg.pool()?.status().max_size, 3);
        cfg.url = Zeroizing::new("postgres://fixture@localhost/fixture?sslmode=prefer".into());
        cfg.allow_insecure_tls = false;
        assert!(cfg.pool().is_ok());
        let path = std::env::temp_dir().join(format!(
            "noldor-fixture-ca-{:016x}.pem",
            rand::random::<u64>()
        ));
        cfg.ca_cert_path = Some(path.clone());
        assert!(cfg.pool().is_err());
        std::fs::write(&path, "not a certificate")?;
        assert!(cfg.pool().is_err());
        let issuer = rcgen::CertifiedIssuer::self_signed(
            rcgen::CertificateParams::default(),
            rcgen::KeyPair::generate()?,
        )?;
        std::fs::write(&path, issuer.pem())?;
        assert!(cfg.pool().is_ok());
        std::fs::remove_file(path)?;
        cfg.ca_cert_path = None;
        cfg.max_conns = 0;
        assert!(cfg.pool().is_err());
        Ok(())
    }

    #[tokio::test]
    async fn fleet_postgres_refuses_plaintext_fallback() -> Result<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let cfg = config(&format!(
            "postgres://fixture@{}/fixture?sslmode=prefer",
            listener.local_addr()?
        ));
        let pool = cfg.pool()?;
        let peer = async {
            let (mut socket, _) = listener.accept().await?;
            let mut ssl_request = [0; 8];
            socket.read_exact(&mut ssl_request).await?;
            assert_eq!(ssl_request, [0, 0, 0, 8, 4, 210, 22, 47]);
            socket.write_all(b"N").await?;
            assert_eq!(
                socket.read(&mut [0; 1]).await?,
                0,
                "credentials must never follow a refused TLS upgrade"
            );
            Ok::<_, anyhow::Error>(())
        };
        let result = timeout(Duration::from_secs(6), async {
            tokio::join!(pool.get(), peer)
        })
        .await?;
        assert!(result.0.is_err());
        result.1
    }

    #[tokio::test]
    async fn fleet_postgres_pre_auth_binding_and_unkeyed_capacity_are_offline() -> Result<()> {
        let cfg = config("postgres://fixture@127.0.0.1:1/fixture");
        let digest = "01".repeat(48);
        let binding = cluster("sample", &digest);
        let (domain, _) = domain_and_epoch(&binding)?;
        let store = PostgresNullifierStore {
            pool: cfg.pool()?,
            binding: binding.clone(),
            domain,
            max_account_tasks: cfg.max_account_tasks,
            query_timeout: cfg.query_timeout,
        };
        store.verify_binding(&binding).await?;
        assert!(
            store
                .verify_binding(&cluster("other", &digest))
                .await
                .is_err()
        );
        let legacy = StoreBinding::LegacySigningKey {
            signing_key_fingerprint_sha384: digest.clone(),
            epoch: "sample".into(),
        };
        assert_ne!(domain_and_epoch(&legacy)?.0, store.domain);
        assert!(store.verify_binding(&legacy).await.is_err());
        assert!(domain_and_epoch(&cluster("sample", "bad")).is_err());
        assert!(domain_and_epoch(&cluster(" ", &digest)).is_err());
        store.check_capacity_pre_auth(&"~".repeat(128)).await?;
        for task in ["", "a b", "a\0", "λ", &"a".repeat(129)] {
            assert!(store.check_capacity_pre_auth(task).await.is_err());
        }
        store
            .check_capacity_for_new_entry("a", &digest, None)
            .await?;
        assert!(store.contains("a", "xyz").await.is_err());
        assert!(
            store
                .check_and_record("a", &digest, Some("xyz"))
                .await
                .is_err()
        );
        assert_eq!(store.pool.status().size, 0);
        Ok(())
    }

    // Uses a dedicated test database. Concurrent clients exercise unique-index and quota row locks.
    #[tokio::test]
    #[ignore = "requires NOLDOR_TEST_POSTGRES_URL pointing to a disposable database"]
    async fn fleet_postgres_transactional_registration_and_binding() -> Result<()> {
        let url = Zeroizing::new(std::env::var("NOLDOR_TEST_POSTGRES_URL")?);
        let make_cfg = || {
            let mut cfg = config(&url);
            cfg.allow_insecure_tls = true;
            cfg
        };
        let epoch = format!("test-{:016x}", rand::random::<u64>());
        let digest = hex::encode(Sha384::digest(epoch.as_bytes()));
        let binding = cluster(&epoch, &digest);
        let (a, b) = tokio::try_join!(
            PostgresNullifierStore::connect_and_verify(make_cfg(), binding.clone()),
            PostgresNullifierStore::connect_and_verify(make_cfg(), binding.clone())
        )?;
        a.health_check().await?;
        b.verify_binding(&binding).await?;
        let write = |i| if i % 2 == 0 { &a } else { &b };
        let races = futures::future::try_join_all(
            (0..24).map(|i| write(i).check_and_record("First", &digest, Some(&digest))),
        )
        .await?;
        assert_eq!(races.iter().filter(|&&inserted| inserted).count(), 1);
        let tasks: Vec<_> = (0..24).map(|i| format!("candidate-{i}")).collect();
        let results = futures::future::join_all(
            tasks
                .iter()
                .enumerate()
                .map(|(i, task)| write(i).check_and_record(task, &digest, Some(&digest))),
        )
        .await;
        let mut inserted = 0;
        for (task, result) in tasks.iter().zip(results) {
            let exists = b.contains(task, &digest).await?;
            match result {
                Ok(true) => {
                    assert!(exists);
                    inserted += 1;
                }
                Err(e) => {
                    assert!(!exists);
                    assert!(e.to_string().contains("per-account task capacity"));
                }
                Ok(false) => panic!("distinct tasks must never collide"),
            }
        }
        assert_eq!(inserted, 1);
        assert!(!a.check_and_record("First", &digest, Some(&digest)).await?);
        assert!(
            a.check_capacity_for_new_entry("first", &digest, Some(&digest))
                .await
                .is_err()
        );
        assert!(a.check_and_record("first", &digest, None).await?);
        assert!(b.contains("first", &digest).await?);
        let mut wrong_quota = make_cfg();
        wrong_quota.max_account_tasks += 1;
        assert!(
            PostgresNullifierStore::connect_and_verify(wrong_quota, binding.clone())
                .await
                .is_err()
        );
        assert!(
            PostgresNullifierStore::connect_and_verify(
                make_cfg(),
                cluster(&epoch, &"ff".repeat(48))
            )
            .await
            .is_err()
        );
        let reopened = PostgresNullifierStore::connect_and_verify(make_cfg(), binding).await?;
        assert!(reopened.contains("First", &digest).await?);
        Ok(())
    }
}
