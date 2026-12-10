//! Cluster-wide nullifier registration. Every data-path query uses an unnamed statement.

use anyhow::{Context, Result, anyhow, bail, ensure};
use deadpool_postgres::{
    Config, Manager, ManagerConfig, Pool, PoolConfig, RecyclingMethod, Runtime,
};
use rustls::{ClientConfig, RootCertStore};
use sha2::{Digest, Sha384};
use std::{fmt, fs::File, io::BufReader, path::PathBuf, time::Duration};
use tokio::time::{Instant, timeout_at};
use tokio_postgres::{
    Row, Transaction,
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
SELECT pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtext('noldor_nullifier_schema_v1'));
CREATE TABLE IF NOT EXISTS public.noldor_epochs (
    epoch TEXT COLLATE "C" PRIMARY KEY,
    domain_id BYTEA NOT NULL UNIQUE CHECK (pg_catalog.octet_length(domain_id) = 48),
    max_account_tasks INTEGER NOT NULL CHECK (max_account_tasks > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT pg_catalog.now()
);
CREATE TABLE IF NOT EXISTS public.noldor_nullifiers (
    domain_id BYTEA NOT NULL REFERENCES public.noldor_epochs(domain_id),
    task_id TEXT COLLATE "C" NOT NULL,
    account_nullifier BYTEA NOT NULL CHECK (pg_catalog.octet_length(account_nullifier) = 48),
    created_at TIMESTAMPTZ NOT NULL DEFAULT pg_catalog.now(),
    PRIMARY KEY (domain_id, task_id, account_nullifier)
);
CREATE TABLE IF NOT EXISTS public.noldor_account_quotas (
    domain_id BYTEA NOT NULL REFERENCES public.noldor_epochs(domain_id),
    account_quota_key BYTEA NOT NULL CHECK (pg_catalog.octet_length(account_quota_key) = 48),
    task_count INTEGER NOT NULL CHECK (task_count > 0),
    PRIMARY KEY (domain_id, account_quota_key)
);
CREATE OR REPLACE FUNCTION public.noldor_check_and_record(
    p_domain_id BYTEA, p_task_id TEXT, p_nullifier BYTEA, p_quota_key BYTEA, p_max_tasks INTEGER
) RETURNS TEXT LANGUAGE plpgsql SET search_path = pg_catalog, public AS $$
DECLARE
    v_inserted INTEGER;
    v_count INTEGER;
BEGIN
    INSERT INTO public.noldor_nullifiers (domain_id, task_id, account_nullifier)
        VALUES (p_domain_id, p_task_id, p_nullifier)
        ON CONFLICT (domain_id, task_id, account_nullifier) DO NOTHING
        RETURNING 1 INTO v_inserted;
    IF v_inserted IS NULL THEN RETURN 'duplicate'; END IF;
    IF p_quota_key IS NOT NULL THEN
        INSERT INTO public.noldor_account_quotas AS q (domain_id, account_quota_key, task_count)
            VALUES (p_domain_id, p_quota_key, 1)
            ON CONFLICT (domain_id, account_quota_key) DO UPDATE
                SET task_count = q.task_count + 1
                WHERE q.task_count < p_max_tasks
            RETURNING task_count INTO v_count;
        IF v_count IS NULL THEN
            RAISE EXCEPTION 'NOLDOR_QUOTA_EXCEEDED' USING ERRCODE = 'P0001';
        END IF;
    END IF;
    RETURN 'inserted';
END;
$$;
"#;

const VERIFY_TABLE_PERSISTENCE_SQL: &str = r#"
WITH RECURSIVE rel_tree(oid, relkind, relpersistence, relispartition) AS (
    SELECT t.oid, t.relkind, t.relpersistence, t.relispartition
    FROM pg_catalog.pg_class t
    JOIN pg_catalog.pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = 'public'
      AND t.relname = $1
      AND t.relkind IN ('r', 'p')
    UNION
    SELECT child.oid, child.relkind, child.relpersistence, child.relispartition
    FROM rel_tree parent
    JOIN pg_catalog.pg_inherits inh ON inh.inhparent = parent.oid
    JOIN pg_catalog.pg_class child ON child.oid = inh.inhrelid
)
SELECT EXISTS (SELECT 1 FROM rel_tree)
   AND NOT EXISTS (
       SELECT 1
       FROM rel_tree
       WHERE relpersistence <> 'p'
          OR relkind NOT IN ('r', 'p')
   )
   AND NOT EXISTS (
       SELECT 1
       FROM rel_tree node
       JOIN pg_catalog.pg_inherits inh
         ON inh.inhparent = node.oid OR inh.inhrelid = node.oid
       JOIN pg_catalog.pg_class p ON p.oid = inh.inhparent
       JOIN pg_catalog.pg_class c ON c.oid = inh.inhrelid
       WHERE p.relkind <> 'p'
          OR NOT c.relispartition
   )
"#;

const VERIFY_UNIQUE_INDEX_SQL: &str = r#"
WITH RECURSIVE rel_tree(oid) AS (
    SELECT t.oid
    FROM pg_catalog.pg_class t
    JOIN pg_catalog.pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = 'public'
      AND t.relname = $1
      AND t.relkind IN ('r', 'p')
      AND t.relpersistence = 'p'
    UNION
    SELECT child.oid
    FROM rel_tree parent
    JOIN pg_catalog.pg_inherits inh ON inh.inhparent = parent.oid
    JOIN pg_catalog.pg_class child ON child.oid = inh.inhrelid
)
SELECT EXISTS (
    SELECT 1
    FROM pg_catalog.pg_class t
    JOIN pg_catalog.pg_namespace n ON n.oid = t.relnamespace
    JOIN pg_catalog.pg_index i ON i.indrelid = t.oid
    WHERE n.nspname = 'public'
      AND t.relname = $1
      AND t.relkind IN ('r', 'p')
      AND t.relpersistence = 'p'
      AND i.indisunique
      AND i.indisvalid
      AND i.indisready
      AND i.indimmediate
      AND i.indpred IS NULL
      AND i.indexprs IS NULL
      AND NOT EXISTS (
          SELECT 1
          FROM pg_catalog.pg_constraint con
          WHERE con.conindid = i.indexrelid
            AND con.condeferrable
      )
      AND i.indnkeyatts = pg_catalog.array_length($2::text[], 1)
      AND (
          SELECT pg_catalog.array_agg(a.attname::text ORDER BY a.attname::text COLLATE "C")
          FROM pg_catalog.unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
          JOIN pg_catalog.pg_attribute a
            ON a.attrelid = t.oid
           AND a.attnum = k.attnum
           AND NOT a.attisdropped
          WHERE k.ord <= i.indnkeyatts
            AND k.attnum > 0
            AND a.attnotnull
      ) = $2::text[]
)
   AND NOT EXISTS (
       SELECT 1
       FROM rel_tree node
       JOIN pg_catalog.pg_inherits inh
         ON inh.inhparent = node.oid OR inh.inhrelid = node.oid
       JOIN pg_catalog.pg_class p ON p.oid = inh.inhparent
       JOIN pg_catalog.pg_class c ON c.oid = inh.inhrelid
       WHERE p.relkind <> 'p'
          OR NOT c.relispartition
   )
   AND NOT EXISTS (
       SELECT 1
       FROM rel_tree rt
       JOIN pg_catalog.pg_index i ON i.indrelid = rt.oid
       LEFT JOIN pg_catalog.pg_constraint con ON con.conindid = i.indexrelid
       WHERE i.indisunique
         AND i.indpred IS NULL
         AND i.indexprs IS NULL
         AND (NOT i.indimmediate OR con.condeferrable IS TRUE)
         AND (
             SELECT pg_catalog.array_agg(attname ORDER BY attname COLLATE "C")
             FROM (
                 SELECT DISTINCT a.attname::text AS attname
                 FROM pg_catalog.unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
                 JOIN pg_catalog.pg_attribute a
                   ON a.attrelid = rt.oid
                  AND a.attnum = k.attnum
                  AND NOT a.attisdropped
                 WHERE k.ord <= i.indnkeyatts
                   AND k.attnum > 0
             ) cols
         ) = $2::text[]
   )
"#;

const ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL: &str = "SELECT CASE \
     WHEN pg_catalog.current_setting('synchronous_commit') IN ('local', 'on', 'remote_write', 'remote_apply') \
         THEN pg_catalog.current_setting('synchronous_commit') \
     ELSE pg_catalog.set_config('synchronous_commit', 'local', true) \
     END, \
     pg_catalog.current_setting('fsync')";

const UPSERT_EPOCH_SQL: &str = "INSERT INTO public.noldor_epochs (epoch, domain_id, max_account_tasks) \
     VALUES ($1, $2, $3) ON CONFLICT (epoch) DO NOTHING";
const SELECT_EPOCH_SQL: &str =
    "SELECT domain_id, max_account_tasks FROM public.noldor_epochs WHERE epoch = $1";
const CHECK_AND_RECORD_SQL: &str = "SELECT public.noldor_check_and_record($1, $2, $3, $4, $5)";
const CONTAINS_SQL: &str = "SELECT 1 FROM public.noldor_nullifiers \
     WHERE domain_id = $1 AND task_id = $2 AND account_nullifier = $3";
const QUOTA_COUNT_SQL: &str = "SELECT task_count FROM public.noldor_account_quotas \
     WHERE domain_id = $1 AND account_quota_key = $2";

pub struct PostgresNullifierStore {
    pool: Pool,
    binding: StoreBinding,
    domain: Vec<u8>,
    max_account_tasks: i32,
    query_timeout: Duration,
}

fn statement_timeout_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis())
        .unwrap_or(u64::MAX)
        .clamp(1, i32::MAX as u64)
}

fn set_local_statement_timeout_sql(duration: Duration) -> String {
    format!("SET LOCAL statement_timeout = '{}ms'", statement_timeout_ms(duration))
}

fn decode_digest(value: &str) -> Result<Vec<u8>> {
    ensure!(
        value.len() == 96 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "expected a canonical 96-character lowercase hex SHA-384 digest"
    );
    hex::decode(value).context("invalid SHA-384 digest")
}

fn is_durable_synchronous_commit(value: &str) -> bool {
    matches!(value, "local" | "on" | "remote_write" | "remote_apply")
}

fn is_durable_fsync(value: &str) -> bool {
    value == "on"
}

/// Discards a checked-out pool connection via `deadpool_postgres::Object::take` on `Drop` unless
/// explicitly marked reusable after the transaction reaches a known clean idle state (committed or
/// rolled back cleanly). Guarantees that caller future cancellation (e.g., an outer
/// `tokio::time::timeout` dropping the future mid-query or mid-commit) never recycles an
/// in-flight/dirty client under `RecyclingMethod::Fast`.
struct PooledClientGuard {
    client: Option<deadpool_postgres::Object>,
    reusable: bool,
}

impl PooledClientGuard {
    fn new(client: deadpool_postgres::Object) -> Self {
        Self {
            client: Some(client),
            reusable: false,
        }
    }

    fn client_mut(&mut self) -> &mut deadpool_postgres::Object {
        self.client
            .as_mut()
            .expect("pooled Postgres client present until drop")
    }

    fn mark_reusable(&mut self) {
        self.reusable = true;
    }
}

impl Drop for PooledClientGuard {
    fn drop(&mut self) {
        if !self.reusable
            && let Some(client) = self.client.take()
        {
            let _ = deadpool_postgres::Object::take(client);
        }
    }
}

async fn ensure_durable_synchronous_commit(tx: &Transaction<'_>) -> Result<()> {
    let row = tx
        .query_typed_one(ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL, &[])
        .await
        .context("failed to enforce durable Postgres synchronous_commit and fsync")?;
    let effective_sync: &str = row.try_get(0)?;
    let effective_fsync: &str = row.try_get(1)?;
    ensure!(
        is_durable_synchronous_commit(effective_sync),
        "Postgres transaction refused durable synchronous_commit (effective={effective_sync:?})"
    );
    ensure!(
        is_durable_fsync(effective_fsync),
        "Postgres server has fsync disabled (fsync={effective_fsync:?}); durable nullifier storage requires fsync=on"
    );
    Ok(())
}

async fn verify_permanent_table(tx: &Transaction<'_>, table: &str) -> Result<()> {
    let row = tx
        .query_typed_one(VERIFY_TABLE_PERSISTENCE_SQL, &[(&table, Type::TEXT)])
        .await
        .with_context(|| format!("failed to verify permanent logged storage for public.{table}"))?;
    let permanent: bool = row.try_get(0)?;
    ensure!(
        permanent,
        "Postgres nullifier schema drift: public.{table} (or an attached child/partition) is not a permanent WAL-logged table (relpersistence='p') or uses unsupported non-partition table inheritance"
    );
    Ok(())
}

async fn verify_unique_index(
    tx: &Transaction<'_>,
    table: &str,
    sorted_columns: &[&str],
) -> Result<()> {
    debug_assert!(sorted_columns.windows(2).all(|w| w[0] < w[1]));
    let row = tx
        .query_typed_one(
            VERIFY_UNIQUE_INDEX_SQL,
            &[(&table, Type::TEXT), (&sorted_columns, Type::TEXT_ARRAY)],
        )
        .await
        .with_context(|| {
            format!(
                "failed to verify unique index on public.{table} ({})",
                sorted_columns.join(", ")
            )
        })?;
    let valid: bool = row.try_get(0)?;
    ensure!(
        valid,
        "Postgres nullifier schema drift: missing valid ready immediate non-partial NOT NULL unique index (or found conflicting deferrable arbiter / non-partition inheritance) on permanent table public.{table} ({})",
        sorted_columns.join(", ")
    );
    Ok(())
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
        let deadline = Instant::now() + cfg.query_timeout;
        let client = timeout_at(deadline, pool.get())
            .await
            .context("Postgres nullifier initialization timed out")??;
        let mut guard = PooledClientGuard::new(client);
        let init_res: Result<()> = match timeout_at(deadline, async {
            let tx = guard.client_mut().transaction().await?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            tx.batch_execute(&set_local_statement_timeout_sql(remaining))
                .await?;
            ensure_durable_synchronous_commit(&tx).await?;
            tx.batch_execute(SCHEMA).await?;
            verify_permanent_table(&tx, "noldor_epochs").await?;
            verify_permanent_table(&tx, "noldor_nullifiers").await?;
            verify_permanent_table(&tx, "noldor_account_quotas").await?;
            verify_unique_index(&tx, "noldor_epochs", &["epoch"]).await?;
            verify_unique_index(&tx, "noldor_epochs", &["domain_id"]).await?;
            verify_unique_index(
                &tx,
                "noldor_nullifiers",
                &["account_nullifier", "domain_id", "task_id"],
            )
            .await?;
            verify_unique_index(&tx, "noldor_account_quotas", &["account_quota_key", "domain_id"])
                .await?;
            tx.query_typed(
                UPSERT_EPOCH_SQL,
                &[
                    (&epoch, Type::TEXT),
                    (&domain, Type::BYTEA),
                    (&cfg.max_account_tasks, Type::INT4),
                ],
            )
            .await?;
            let row = tx
                .query_typed_one(SELECT_EPOCH_SQL, &[(&epoch, Type::TEXT)])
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
        {
            Ok(inner) => inner,
            Err(_) => Err(anyhow!("Postgres nullifier initialization timed out")),
        };
        if init_res.is_ok() {
            guard.mark_reusable();
        }
        drop(guard);
        init_res?;
        Ok(Self {
            pool,
            domain,
            binding,
            max_account_tasks: cfg.max_account_tasks,
            query_timeout: cfg.query_timeout,
        })
    }

    async fn query_with_timeout(
        &self,
        sql: &str,
        params: &[(&(dyn ToSql + Sync), Type)],
        budget: Duration,
    ) -> Result<Vec<Row>> {
        let deadline = Instant::now() + budget;
        let client = timeout_at(deadline, self.pool.get())
            .await
            .context("Postgres nullifier query timed out")??;
        let mut guard = PooledClientGuard::new(client);
        let res = match timeout_at(deadline, async {
            let tx = guard.client_mut().transaction().await?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            tx.batch_execute(&format!(
                "SET LOCAL TRANSACTION READ ONLY; {}",
                set_local_statement_timeout_sql(remaining)
            ))
            .await?;
            let rows = tx.query_typed(sql, params).await?;
            tx.commit().await?;
            Ok::<_, anyhow::Error>(rows)
        })
        .await
        {
            Ok(inner) => inner,
            Err(_) => Err(anyhow!("Postgres nullifier query timed out")),
        };
        if res.is_ok() {
            guard.mark_reusable();
        }
        drop(guard);
        res
    }

    async fn query(&self, sql: &str, params: &[(&(dyn ToSql + Sync), Type)]) -> Result<Vec<Row>> {
        self.query_with_timeout(sql, params, self.query_timeout)
            .await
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
        let deadline = Instant::now() + self.query_timeout;
        let client = timeout_at(deadline, self.pool.get())
            .await
            .context("Postgres nullifier connection timed out")??;
        let mut guard = PooledClientGuard::new(client);
        let tx = match timeout_at(deadline, guard.client_mut().transaction()).await {
            Ok(Ok(tx)) => tx,
            Ok(Err(err)) => return Err(err.into()),
            Err(_) => bail!("Postgres nullifier transaction start timed out"),
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        match timeout_at(
            deadline,
            tx.batch_execute(&set_local_statement_timeout_sql(remaining)),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(err.into()),
            Err(_) => bail!("Postgres nullifier statement_timeout setup timed out"),
        }
        match timeout_at(deadline, ensure_durable_synchronous_commit(&tx)).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(err),
            Err(_) => bail!("Postgres nullifier synchronous_commit setup timed out"),
        }
        let rows = match timeout_at(
            deadline,
            tx.query_typed(
                CHECK_AND_RECORD_SQL,
                &[
                    (&self.domain, Type::BYTEA),
                    (&task, Type::TEXT),
                    (&nullifier, Type::BYTEA),
                    (&quota, Type::BYTEA),
                    (&self.max_account_tasks, Type::INT4),
                ],
            ),
        )
        .await
        {
            Ok(Ok(rows)) => rows,
            Ok(Err(err)) => {
                let is_quota = err.as_db_error().is_some_and(|e| {
                    e.code().code() == "P0001" && e.message() == "NOLDOR_QUOTA_EXCEEDED"
                });
                if is_quota {
                    if matches!(timeout_at(deadline, tx.rollback()).await, Ok(Ok(()))) {
                        guard.mark_reusable();
                    }
                    bail!("per-account task capacity reached");
                }
                return Err(err.into());
            }
            Err(_) => {
                // Explicit transaction was never committed; dropping `guard` discards
                // the connection and any uncommitted server work cleanly.
                bail!("Postgres nullifier query timed out");
            }
        };
        let [row] = rows.as_slice() else {
            bail!("unexpected nullifier registration row count");
        };
        let status = row.try_get::<_, &str>(0)?;
        let inserted = match status {
            "inserted" => true,
            "duplicate" => false,
            _ => bail!("invalid nullifier registration result"),
        };
        if !inserted {
            if matches!(timeout_at(deadline, tx.rollback()).await, Ok(Ok(()))) {
                guard.mark_reusable();
            }
            return Ok(false);
        }
        match timeout_at(deadline, tx.commit()).await {
            Ok(Ok(())) => {
                guard.mark_reusable();
                Ok(true)
            }
            Ok(Err(err)) => {
                bail!(
                    "NULLIFIER_PERSIST_INDETERMINATE: Postgres nullifier commit failed after registration (registration may already be committed): {err}"
                );
            }
            Err(_) => {
                bail!(
                    "NULLIFIER_PERSIST_INDETERMINATE: Postgres nullifier commit acknowledgement timed out (registration may already be committed)"
                );
            }
        }
    }

    async fn contains(&self, task: &str, nullifier: &str) -> Result<bool> {
        validate_task_id(task)?;
        let nullifier = decode_digest(nullifier)?;
        let rows = self
            .query(
                CONTAINS_SQL,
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
        task: &str,
        nullifier: &str,
        quota: Option<&str>,
    ) -> Result<()> {
        validate_task_id(task)?;
        let _ = decode_digest(nullifier)?;
        if let Some(key) = quota {
            let key = decode_digest(key)?;
            let rows = self
                .query(
                    QUOTA_COUNT_SQL,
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
        self.query_with_timeout("SELECT 1", &[], Duration::from_secs(2).min(self.query_timeout))
            .await
            .context("Postgres readiness check failed")?;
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
        let result = tokio::time::timeout(Duration::from_secs(6), async {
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

    #[test]
    fn r13_h1_h2_schema_qualification_conflict_target_and_index_verification_sql() {
        // [H1] Every DDL, DML, and PL/pgSQL object reference MUST be schema-qualified with `public.`
        // and the stored function MUST pin `SET search_path = pg_catalog, public`.
        assert!(SCHEMA.contains("CREATE TABLE IF NOT EXISTS public.noldor_epochs"));
        assert!(SCHEMA.contains("CREATE TABLE IF NOT EXISTS public.noldor_nullifiers"));
        assert!(SCHEMA.contains("REFERENCES public.noldor_epochs(domain_id)"));
        assert!(SCHEMA.contains("CREATE TABLE IF NOT EXISTS public.noldor_account_quotas"));
        assert!(SCHEMA.contains("CREATE OR REPLACE FUNCTION public.noldor_check_and_record("));
        assert!(SCHEMA.contains("SET search_path = pg_catalog, public"));
        assert!(SCHEMA.contains("INSERT INTO public.noldor_nullifiers"));
        assert!(SCHEMA.contains("INSERT INTO public.noldor_account_quotas"));
        assert!(UPSERT_EPOCH_SQL.contains("public.noldor_epochs"));
        assert!(SELECT_EPOCH_SQL.contains("public.noldor_epochs"));
        assert!(CHECK_AND_RECORD_SQL.contains("public.noldor_check_and_record("));
        assert!(CONTAINS_SQL.contains("public.noldor_nullifiers"));
        assert!(QUOTA_COUNT_SQL.contains("public.noldor_account_quotas"));

        // [H2] Explicit conflict target on `public.noldor_nullifiers` (NEVER untargeted
        // `ON CONFLICT DO NOTHING`) and catalog verification of valid, ready, non-partial unique index.
        assert!(
            SCHEMA.contains("ON CONFLICT (domain_id, task_id, account_nullifier) DO NOTHING"),
            "SCHEMA must name all three conflict columns explicitly"
        );
        assert!(
            !SCHEMA.contains("ON CONFLICT DO NOTHING"),
            "SCHEMA must never use untargeted ON CONFLICT DO NOTHING"
        );
        for required in [
            "pg_catalog.pg_class",
            "pg_catalog.pg_namespace",
            "pg_catalog.pg_index",
            "pg_catalog.pg_attribute",
            "n.nspname = 'public'",
            "i.indisunique",
            "i.indisvalid",
            "i.indisready",
            "i.indpred IS NULL",
            "i.indexprs IS NULL",
            "a.attnotnull",
        ] {
            assert!(
                VERIFY_UNIQUE_INDEX_SQL.contains(required),
                "VERIFY_UNIQUE_INDEX_SQL missing {required}"
            );
        }

        // [M1] Server-side statement_timeout clamping MUST never emit 0ms (which disables timeouts).
        assert_eq!(statement_timeout_ms(Duration::from_nanos(1)), 1);
        assert_eq!(statement_timeout_ms(Duration::from_micros(500)), 1);
        assert_eq!(statement_timeout_ms(Duration::from_millis(2500)), 2500);
        assert_eq!(statement_timeout_ms(Duration::from_secs(u64::MAX / 2)), i32::MAX as u64);
        assert_eq!(
            set_local_statement_timeout_sql(Duration::from_millis(1234)),
            "SET LOCAL statement_timeout = '1234ms'"
        );
    }

    #[tokio::test]
    async fn r13_l3_canonical_lowercase_96_hex_digest_validation() -> Result<()> {
        let lower = "ab".repeat(48);
        let upper = "AB".repeat(48);
        let mixed = format!("A{}", &lower[1..]);
        let short = "ab".repeat(47);
        let long = format!("{lower}00");

        assert_eq!(decode_digest(&lower)?.len(), 48);
        for bad in [&upper, &mixed, &short, &long, &"zz".repeat(48)] {
            assert!(
                decode_digest(bad).is_err(),
                "decode_digest MUST reject non-canonical digest {bad:?}"
            );
            assert!(
                domain_and_epoch(&cluster("ep", bad)).is_err(),
                "domain_and_epoch MUST reject non-canonical digest"
            );
        }

        let cfg = config("postgres://fixture@127.0.0.1:1/fixture");
        let binding = cluster("ep", &lower);
        let (domain, _) = domain_and_epoch(&binding)?;
        let store = PostgresNullifierStore {
            pool: cfg.pool()?,
            binding,
            domain,
            max_account_tasks: cfg.max_account_tasks,
            query_timeout: cfg.query_timeout,
        };
        assert!(store.check_and_record("task-1", &upper, None).await.is_err());
        assert!(store.check_and_record("task-1", &mixed, None).await.is_err());
        assert!(
            store
                .check_and_record("task-1", &lower, Some(&upper))
                .await
                .is_err()
        );
        assert!(store.contains("task-1", &upper).await.is_err());
        assert!(
            store
                .check_capacity_for_new_entry("task-1", &upper, None)
                .await
                .is_err()
        );
        assert!(
            store
                .check_capacity_for_new_entry("task-1", &lower, Some(&upper))
                .await
                .is_err()
        );
        assert_eq!(store.pool.status().size, 0);
        Ok(())
    }

    #[tokio::test]
    async fn r13_m1_explicit_tx_statement_timeout_and_indeterminate_commit() -> Result<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        #[derive(Clone, Copy)]
        enum MockBehavior {
            CommitOk,
            CommitDrop,
            CommitHang,
            SelectHang,
            DuplicateRollback,
        }

        async fn write_pg_msg(
            socket: &mut tokio::net::TcpStream,
            tag: u8,
            body: &[u8],
        ) -> Result<()> {
            let len = i32::try_from(body.len() + 4)?;
            let mut buf = Vec::with_capacity(5 + body.len());
            buf.push(tag);
            buf.extend_from_slice(&len.to_be_bytes());
            buf.extend_from_slice(body);
            socket.write_all(&buf).await?;
            Ok(())
        }

        async fn run_mock_case(
            behavior: MockBehavior,
            query_timeout: Duration,
        ) -> (Result<bool>, Vec<String>, usize) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            cfg.query_timeout = query_timeout;
            let digest = "cd".repeat(48);
            let binding = cluster("ep-m1", &digest);
            let (domain, _) = domain_and_epoch(&binding).unwrap();
            let store = PostgresNullifierStore {
                pool: cfg.pool().unwrap(),
                binding,
                domain,
                max_account_tasks: 2,
                query_timeout,
            };

            let server = tokio::spawn(async move {
                let mut observed_sql: Vec<String> = Vec::new();
                let (mut sock, _) = listener.accept().await.unwrap();
                // Read startup packet (length-prefixed, no tag).
                let mut len_buf = [0u8; 4];
                sock.read_exact(&mut len_buf).await.unwrap();
                let startup_len = u32::from_be_bytes(len_buf) as usize;
                let mut startup_body = vec![0u8; startup_len - 4];
                sock.read_exact(&mut startup_body).await.unwrap();
                // AuthenticationOk + ReadyForQuery('I')
                write_pg_msg(&mut sock, b'R', &0i32.to_be_bytes()).await.unwrap();
                write_pg_msg(&mut sock, b'Z', b"I").await.unwrap();

                let mut in_tx = false;
                let mut pending_query: Option<String> = None;
                loop {
                    let mut hdr = [0u8; 5];
                    if sock.read_exact(&mut hdr).await.is_err() {
                        break;
                    }
                    let tag = hdr[0];
                    let body_len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                    let mut body = vec![0u8; body_len];
                    if sock.read_exact(&mut body).await.is_err() {
                        break;
                    }
                    match tag {
                        b'Q' => {
                            let sql = String::from_utf8_lossy(
                                body.strip_suffix(&[0]).unwrap_or(&body),
                            )
                            .to_string();
                            observed_sql.push(sql.clone());
                            let upper = sql.to_ascii_uppercase();
                            if upper.starts_with("BEGIN") || upper.starts_with("START TRANSACTION") {
                                in_tx = true;
                                write_pg_msg(&mut sock, b'C', b"BEGIN\0").await.unwrap();
                                write_pg_msg(&mut sock, b'Z', b"T").await.unwrap();
                            } else if upper.starts_with("SET LOCAL STATEMENT_TIMEOUT") {
                                write_pg_msg(&mut sock, b'C', b"SET\0").await.unwrap();
                                write_pg_msg(&mut sock, b'Z', b"T").await.unwrap();
                            } else if upper.starts_with("COMMIT") {
                                match behavior {
                                    MockBehavior::CommitOk => {
                                        in_tx = false;
                                        write_pg_msg(&mut sock, b'C', b"COMMIT\0").await.unwrap();
                                        write_pg_msg(&mut sock, b'Z', b"I").await.unwrap();
                                    }
                                    MockBehavior::CommitDrop => {
                                        drop(sock);
                                        break;
                                    }
                                    MockBehavior::CommitHang => {
                                        tokio::time::sleep(Duration::from_secs(2)).await;
                                        break;
                                    }
                                    _ => {
                                        in_tx = false;
                                        write_pg_msg(&mut sock, b'C', b"COMMIT\0").await.unwrap();
                                        write_pg_msg(&mut sock, b'Z', b"I").await.unwrap();
                                    }
                                }
                            } else if upper.starts_with("ROLLBACK") {
                                in_tx = false;
                                write_pg_msg(&mut sock, b'C', b"ROLLBACK\0").await.unwrap();
                                write_pg_msg(&mut sock, b'Z', b"I").await.unwrap();
                            } else {
                                write_pg_msg(&mut sock, b'C', b"OK\0").await.unwrap();
                                write_pg_msg(&mut sock, b'Z', if in_tx { b"T" } else { b"I" })
                                    .await
                                    .unwrap();
                            }
                        }
                        b'P' => {
                            // Parse: stmt_name\0 query\0 ...
                            if let Some(first_nul) = body.iter().position(|&b| b == 0)
                                && let Some(q_end) =
                                    body[first_nul + 1..].iter().position(|&b| b == 0)
                            {
                                let q = String::from_utf8_lossy(
                                    &body[first_nul + 1..first_nul + 1 + q_end],
                                )
                                .to_string();
                                observed_sql.push(q.clone());
                                pending_query = Some(q);
                            }
                        }
                        b'S' => {
                            if let Some(q) = pending_query.take() {
                                if q == CHECK_AND_RECORD_SQL
                                    && matches!(behavior, MockBehavior::SelectHang)
                                {
                                    tokio::time::sleep(Duration::from_secs(2)).await;
                                    break;
                                }
                                // ParseComplete, BindComplete, RowDescription, DataRow, CommandComplete, ReadyForQuery
                                write_pg_msg(&mut sock, b'1', &[]).await.unwrap();
                                write_pg_msg(&mut sock, b'2', &[]).await.unwrap();
                                if q == ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL {
                                    // RowDescription: 2 TEXT cols (`sync`, `fsync`)
                                    let mut rd = Vec::new();
                                    rd.extend_from_slice(&2i16.to_be_bytes());
                                    for name in [b"sync\0".as_slice(), b"fsync\0".as_slice()] {
                                        rd.extend_from_slice(name);
                                        rd.extend_from_slice(&0i32.to_be_bytes());
                                        rd.extend_from_slice(&0i16.to_be_bytes());
                                        rd.extend_from_slice(&25i32.to_be_bytes());
                                        rd.extend_from_slice(&(-1i16).to_be_bytes());
                                        rd.extend_from_slice(&(-1i32).to_be_bytes());
                                        rd.extend_from_slice(&0i16.to_be_bytes());
                                    }
                                    write_pg_msg(&mut sock, b'T', &rd).await.unwrap();
                                    let mut dr = Vec::new();
                                    dr.extend_from_slice(&2i16.to_be_bytes());
                                    dr.extend_from_slice(&(5i32).to_be_bytes());
                                    dr.extend_from_slice(b"local");
                                    dr.extend_from_slice(&(2i32).to_be_bytes());
                                    dr.extend_from_slice(b"on");
                                    write_pg_msg(&mut sock, b'D', &dr).await.unwrap();
                                } else {
                                    // RowDescription: 1 col named "res", oid 25 (TEXT), format 0 (text)
                                    let mut rd = Vec::new();
                                    rd.extend_from_slice(&1i16.to_be_bytes());
                                    rd.extend_from_slice(b"res\0");
                                    rd.extend_from_slice(&0i32.to_be_bytes()); // table oid
                                    rd.extend_from_slice(&0i16.to_be_bytes()); // col attr
                                    rd.extend_from_slice(&25i32.to_be_bytes()); // TEXT oid
                                    rd.extend_from_slice(&(-1i16).to_be_bytes()); // typlen
                                    rd.extend_from_slice(&(-1i32).to_be_bytes()); // typmod
                                    rd.extend_from_slice(&0i16.to_be_bytes()); // text format
                                    write_pg_msg(&mut sock, b'T', &rd).await.unwrap();
                                    let val: &[u8] = if matches!(behavior, MockBehavior::DuplicateRollback) {
                                        b"duplicate"
                                    } else {
                                        b"inserted"
                                    };
                                    let mut dr = Vec::new();
                                    dr.extend_from_slice(&1i16.to_be_bytes());
                                    dr.extend_from_slice(&(val.len() as i32).to_be_bytes());
                                    dr.extend_from_slice(val);
                                    write_pg_msg(&mut sock, b'D', &dr).await.unwrap();
                                }
                                write_pg_msg(&mut sock, b'C', b"SELECT 1\0").await.unwrap();
                                write_pg_msg(&mut sock, b'Z', b"T").await.unwrap();
                            }
                        }
                        b'X' => break,
                        _ => {}
                    }
                }
                observed_sql
            });

            let res = store.check_and_record("task-m1", &digest, None).await;
            let pool_size = store.pool.status().size;
            drop(store);
            let observed = server.await.unwrap();
            (res, observed, pool_size)
        }

        // 1. Clean insert sends BEGIN -> SET LOCAL statement_timeout -> synchronous_commit floor -> SELECT public.noldor_check_and_record -> COMMIT.
        let (ok_res, ok_sql, ok_pool) =
            run_mock_case(MockBehavior::CommitOk, Duration::from_secs(2)).await;
        assert!(ok_res?);
        assert_eq!(ok_pool, 1, "healthy connection returns to pool");
        assert!(ok_sql.iter().any(|s| {
            let u = s.to_ascii_uppercase();
            u.starts_with("BEGIN") || u.starts_with("START TRANSACTION")
        }));
        assert!(ok_sql.iter().any(|s| s.starts_with("SET LOCAL statement_timeout = '") && s.ends_with("ms'")));
        assert!(ok_sql.iter().any(|s| s == ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL));
        assert!(ok_sql.iter().any(|s| s == CHECK_AND_RECORD_SQL));
        assert!(ok_sql.iter().any(|s| s.to_ascii_uppercase().starts_with("COMMIT")));

        // 2. Duplicate result rolls back explicitly and NEVER sends COMMIT.
        let (dup_res, dup_sql, _) =
            run_mock_case(MockBehavior::DuplicateRollback, Duration::from_secs(2)).await;
        assert!(!dup_res?);
        assert!(dup_sql.iter().any(|s| s.to_ascii_uppercase().starts_with("ROLLBACK")));
        assert!(!dup_sql.iter().any(|s| s.to_ascii_uppercase().starts_with("COMMIT")));

        // 3. Socket drop during COMMIT returns explicit NULLIFIER_PERSIST_INDETERMINATE and discards connection!
        let (drop_res, _, drop_pool) =
            run_mock_case(MockBehavior::CommitDrop, Duration::from_secs(2)).await;
        let drop_err = drop_res.expect_err("dropped commit must fail closed");
        assert!(
            format!("{drop_err:#}").contains("NULLIFIER_PERSIST_INDETERMINATE"),
            "unexpected commit drop error: {drop_err:#}"
        );
        assert_eq!(drop_pool, 0, "indeterminate connection must be discarded from pool");

        // 4. Timeout during COMMIT returns explicit NULLIFIER_PERSIST_INDETERMINATE and discards connection!
        let (hang_res, _, hang_pool) =
            run_mock_case(MockBehavior::CommitHang, Duration::from_millis(150)).await;
        let hang_err = hang_res.expect_err("timed-out commit must fail closed");
        assert!(
            format!("{hang_err:#}").contains("NULLIFIER_PERSIST_INDETERMINATE"),
            "unexpected commit timeout error: {hang_err:#}"
        );
        assert_eq!(hang_pool, 0, "timed-out commit connection must be discarded from pool");

        // 5. Timeout during SELECT (before COMMIT) NEVER sends COMMIT and does NOT report indeterminate!
        let (sel_res, sel_sql, sel_pool) =
            run_mock_case(MockBehavior::SelectHang, Duration::from_millis(150)).await;
        let sel_err = sel_res.expect_err("timed-out select must fail closed");
        assert!(
            !format!("{sel_err:#}").contains("NULLIFIER_PERSIST_INDETERMINATE"),
            "pre-commit timeout must not claim indeterminate commit: {sel_err:#}"
        );
        assert!(
            !sel_sql.iter().any(|s| s.to_ascii_uppercase().starts_with("COMMIT")),
            "pre-commit timeout must never send COMMIT"
        );
        assert_eq!(sel_pool, 0, "timed-out select connection must be discarded from pool");

        Ok(())
    }

    #[tokio::test]
    async fn r14_h1_h2_m5_m6_persistence_indimmediate_sync_commit_and_timeout_discard() -> Result<()>
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // 1. [R14-H1 + M5] Static catalog query assertions: permanent table + recursive partition
        //    persistence check + immediate non-deferrable unique index (`indimmediate`) +
        //    durable `synchronous_commit` floor preserving stronger settings.
        for required in [
            "WITH RECURSIVE rel_tree",
            "pg_catalog.pg_inherits",
            "relpersistence <> 'p'",
            "relkind NOT IN ('r', 'p')",
            "n.nspname = 'public'",
        ] {
            assert!(
                VERIFY_TABLE_PERSISTENCE_SQL.contains(required),
                "VERIFY_TABLE_PERSISTENCE_SQL missing {required}"
            );
        }
        for required in ["t.relpersistence = 'p'", "i.indimmediate"] {
            assert!(
                VERIFY_UNIQUE_INDEX_SQL.contains(required),
                "VERIFY_UNIQUE_INDEX_SQL missing {required}"
            );
        }
        for required in [
            "pg_catalog.current_setting('synchronous_commit')",
            "'local', 'on', 'remote_write', 'remote_apply'",
            "pg_catalog.set_config('synchronous_commit', 'local', true)",
        ] {
            assert!(
                ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL.contains(required),
                "ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL missing {required}"
            );
        }
        for ok in ["local", "on", "remote_write", "remote_apply"] {
            assert!(is_durable_synchronous_commit(ok));
        }
        for bad in ["off", "false", "0", "no", ""] {
            assert!(!is_durable_synchronous_commit(bad));
        }

        async fn write_pg_msg(
            socket: &mut tokio::net::TcpStream,
            tag: u8,
            body: &[u8],
        ) -> Result<()> {
            let len = i32::try_from(body.len() + 4)?;
            let mut buf = Vec::with_capacity(5 + body.len());
            buf.push(tag);
            buf.extend_from_slice(&len.to_be_bytes());
            buf.extend_from_slice(body);
            socket.write_all(&buf).await?;
            Ok(())
        }

        async fn pg_handshake(sock: &mut tokio::net::TcpStream) -> Result<()> {
            let mut len_buf = [0u8; 4];
            sock.read_exact(&mut len_buf).await?;
            let startup_len = u32::from_be_bytes(len_buf) as usize;
            let mut startup_body = vec![0u8; startup_len - 4];
            sock.read_exact(&mut startup_body).await?;
            write_pg_msg(sock, b'R', &0i32.to_be_bytes()).await?;
            write_pg_msg(sock, b'Z', b"I").await?;
            Ok(())
        }

        async fn send_single_col_row(
            sock: &mut tokio::net::TcpStream,
            type_oid: i32,
            format_code: i16,
            val: &[u8],
        ) -> Result<()> {
            write_pg_msg(sock, b'1', &[]).await?;
            write_pg_msg(sock, b'2', &[]).await?;
            let mut rd = Vec::new();
            rd.extend_from_slice(&1i16.to_be_bytes());
            rd.extend_from_slice(b"v\0");
            rd.extend_from_slice(&0i32.to_be_bytes());
            rd.extend_from_slice(&0i16.to_be_bytes());
            rd.extend_from_slice(&type_oid.to_be_bytes());
            rd.extend_from_slice(&(-1i16).to_be_bytes());
            rd.extend_from_slice(&(-1i32).to_be_bytes());
            rd.extend_from_slice(&format_code.to_be_bytes());
            write_pg_msg(sock, b'T', &rd).await?;
            let mut dr = Vec::new();
            dr.extend_from_slice(&1i16.to_be_bytes());
            dr.extend_from_slice(&(val.len() as i32).to_be_bytes());
            dr.extend_from_slice(val);
            write_pg_msg(sock, b'D', &dr).await?;
            write_pg_msg(sock, b'C', b"SELECT 1\0").await?;
            write_pg_msg(sock, b'Z', b"T").await?;
            Ok(())
        }

        async fn send_two_text_col_row(
            sock: &mut tokio::net::TcpStream,
            val1: &[u8],
            val2: &[u8],
        ) -> Result<()> {
            write_pg_msg(sock, b'1', &[]).await?;
            write_pg_msg(sock, b'2', &[]).await?;
            let mut rd = Vec::new();
            rd.extend_from_slice(&2i16.to_be_bytes());
            for name in [b"c1\0".as_slice(), b"c2\0".as_slice()] {
                rd.extend_from_slice(name);
                rd.extend_from_slice(&0i32.to_be_bytes());
                rd.extend_from_slice(&0i16.to_be_bytes());
                rd.extend_from_slice(&25i32.to_be_bytes());
                rd.extend_from_slice(&(-1i16).to_be_bytes());
                rd.extend_from_slice(&(-1i32).to_be_bytes());
                rd.extend_from_slice(&0i16.to_be_bytes());
            }
            write_pg_msg(sock, b'T', &rd).await?;
            let mut dr = Vec::new();
            dr.extend_from_slice(&2i16.to_be_bytes());
            dr.extend_from_slice(&(val1.len() as i32).to_be_bytes());
            dr.extend_from_slice(val1);
            dr.extend_from_slice(&(val2.len() as i32).to_be_bytes());
            dr.extend_from_slice(val2);
            write_pg_msg(sock, b'D', &dr).await?;
            write_pg_msg(sock, b'C', b"SELECT 1\0").await?;
            write_pg_msg(sock, b'Z', b"T").await?;
            Ok(())
        }

        // 2. [R14-H1 + M5] `connect_and_verify` fails closed when `VERIFY_TABLE_PERSISTENCE_SQL`
        //    returns false (e.g., UNLOGGED table or UNLOGGED partition), AND when
        //    `VERIFY_UNIQUE_INDEX_SQL` returns false (e.g., deferrable unique constraint).
        for fail_on_persistence in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            let digest = "ef".repeat(48);
            let binding = cluster("ep-r14-h1", &digest);

            let server = tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                pg_handshake(&mut sock).await.unwrap();
                let mut persistence_queries = 0usize;
                let mut unique_queries = 0usize;
                let mut pending_query: Option<String> = None;
                loop {
                    let mut hdr = [0u8; 5];
                    if sock.read_exact(&mut hdr).await.is_err() {
                        break;
                    }
                    let tag = hdr[0];
                    let body_len =
                        u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                    let mut body = vec![0u8; body_len];
                    if sock.read_exact(&mut body).await.is_err() {
                        break;
                    }
                    match tag {
                        b'Q' => {
                            let sql = String::from_utf8_lossy(
                                body.strip_suffix(&[0]).unwrap_or(&body),
                            )
                            .to_ascii_uppercase();
                            let z = if sql.starts_with("COMMIT") || sql.starts_with("ROLLBACK") {
                                b"I"
                            } else {
                                b"T"
                            };
                            write_pg_msg(&mut sock, b'C', b"OK\0").await.unwrap();
                            write_pg_msg(&mut sock, b'Z', z).await.unwrap();
                        }
                        b'P' => {
                            if let Some(first_nul) = body.iter().position(|&b| b == 0)
                                && let Some(q_end) =
                                    body[first_nul + 1..].iter().position(|&b| b == 0)
                            {
                                pending_query = Some(
                                    String::from_utf8_lossy(
                                        &body[first_nul + 1..first_nul + 1 + q_end],
                                    )
                                    .to_string(),
                                );
                            }
                        }
                        b'S' => {
                            if let Some(q) = pending_query.take() {
                                if q == ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL {
                                    send_two_text_col_row(&mut sock, b"on", b"on").await.unwrap();
                                } else if q == VERIFY_TABLE_PERSISTENCE_SQL {
                                    persistence_queries += 1;
                                    // Fail on the 2nd table (`noldor_nullifiers`) when testing H1.
                                    let ok = !(fail_on_persistence && persistence_queries == 2);
                                    let bval = if ok { b"\x01".as_slice() } else { b"\x00" };
                                    send_single_col_row(&mut sock, 16, 1, bval).await.unwrap();
                                } else if q == VERIFY_UNIQUE_INDEX_SQL {
                                    unique_queries += 1;
                                    let bval = if !fail_on_persistence && unique_queries == 3 {
                                        b"\x00".as_slice()
                                    } else {
                                        b"\x01"
                                    };
                                    send_single_col_row(&mut sock, 16, 1, bval).await.unwrap();
                                }
                            }
                        }
                        b'X' => break,
                        _ => {}
                    }
                }
                (persistence_queries, unique_queries)
            });

            let err = PostgresNullifierStore::connect_and_verify(cfg, binding)
                .await
                .err()
                .expect("unlogged table or deferrable unique index MUST fail startup");
            let (p_cnt, u_cnt) = server.await.unwrap();
            if fail_on_persistence {
                assert_eq!(p_cnt, 2, "must fail immediately on unlogged noldor_nullifiers");
                assert_eq!(u_cnt, 0);
                assert!(
                    format!("{err:#}").contains("relpersistence='p'"),
                    "unexpected error: {err:#}"
                );
            } else {
                assert_eq!(p_cnt, 3, "must verify permanence on all 3 tables first");
                assert_eq!(u_cnt, 3, "must fail on deferrable unique index for noldor_nullifiers");
                assert!(
                    format!("{err:#}").contains("immediate"),
                    "unexpected error: {err:#}"
                );
            }
        }

        // 3. [R14-H2] `check_and_record` fails closed and NEVER registers or commits if the
        //    server reports effective `synchronous_commit = 'off'`, and discards the connection.
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            let digest = "12".repeat(48);
            let binding = cluster("ep-r14-h2", &digest);
            let (domain, _) = domain_and_epoch(&binding)?;
            let store = PostgresNullifierStore {
                pool: cfg.pool()?,
                binding,
                domain,
                max_account_tasks: 2,
                query_timeout: Duration::from_secs(2),
            };
            let server = tokio::spawn(async move {
                let mut observed = Vec::new();
                let (mut sock, _) = listener.accept().await.unwrap();
                pg_handshake(&mut sock).await.unwrap();
                let mut pending_query: Option<String> = None;
                loop {
                    let mut hdr = [0u8; 5];
                    if sock.read_exact(&mut hdr).await.is_err() {
                        break;
                    }
                    let tag = hdr[0];
                    let body_len =
                        u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                    let mut body = vec![0u8; body_len];
                    if sock.read_exact(&mut body).await.is_err() {
                        break;
                    }
                    match tag {
                        b'Q' => {
                            let sql = String::from_utf8_lossy(
                                body.strip_suffix(&[0]).unwrap_or(&body),
                            )
                            .to_string();
                            observed.push(sql);
                            write_pg_msg(&mut sock, b'C', b"OK\0").await.unwrap();
                            write_pg_msg(&mut sock, b'Z', b"T").await.unwrap();
                        }
                        b'P' => {
                            if let Some(first_nul) = body.iter().position(|&b| b == 0)
                                && let Some(q_end) =
                                    body[first_nul + 1..].iter().position(|&b| b == 0)
                            {
                                let q = String::from_utf8_lossy(
                                    &body[first_nul + 1..first_nul + 1 + q_end],
                                )
                                .to_string();
                                observed.push(q.clone());
                                pending_query = Some(q);
                            }
                        }
                        b'S' => {
                            if let Some(q) = pending_query.take() {
                                assert_eq!(q, ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL);
                                send_two_text_col_row(&mut sock, b"off", b"on").await.unwrap();
                            }
                        }
                        b'X' => break,
                        _ => {}
                    }
                }
                observed
            });

            let err = store
                .check_and_record("task-h2", &digest, None)
                .await
                .expect_err("non-durable synchronous_commit='off' MUST fail closed");
            assert!(
                format!("{err:#}").contains("synchronous_commit"),
                "unexpected error: {err:#}"
            );
            assert_eq!(
                store.pool.status().size,
                0,
                "failed synchronous_commit connection MUST be discarded from pool"
            );
            drop(store);
            let observed = server.await.unwrap();
            assert!(!observed.iter().any(|s| s == CHECK_AND_RECORD_SQL));
            assert!(!observed.iter().any(|s| s.to_ascii_uppercase().starts_with("COMMIT")));
        }

        // 4. [R14-M6] Outer timeout in `query_with_timeout` (`contains` / `health_check`) MUST
        //    discard the stalled connection from the pool instead of recycling it!
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            cfg.max_conns = 1;
            cfg.query_timeout = Duration::from_millis(120);
            let digest = "34".repeat(48);
            let binding = cluster("ep-r14-m6", &digest);
            let (domain, _) = domain_and_epoch(&binding)?;
            let store = PostgresNullifierStore {
                pool: cfg.pool()?,
                binding,
                domain,
                max_account_tasks: 2,
                query_timeout: Duration::from_millis(120),
            };

            let server = tokio::spawn(async move {
                // Connection 1: accepts BEGIN + SET LOCAL + CONTAINS_SQL and stalls past timeout.
                let (mut sock1, _) = listener.accept().await.unwrap();
                let conn1_task = tokio::spawn(async move {
                    pg_handshake(&mut sock1).await.unwrap();
                    let mut saw_parse = false;
                    loop {
                        let mut hdr = [0u8; 5];
                        if sock1.read_exact(&mut hdr).await.is_err() {
                            break;
                        }
                        let tag = hdr[0];
                        let body_len =
                            u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                        let mut body = vec![0u8; body_len];
                        if sock1.read_exact(&mut body).await.is_err() {
                            break;
                        }
                        match tag {
                            b'Q' => {
                                write_pg_msg(&mut sock1, b'C', b"OK\0").await.unwrap();
                                write_pg_msg(&mut sock1, b'Z', b"T").await.unwrap();
                            }
                            b'P' => saw_parse = true,
                            b'S' if saw_parse => {
                                // Hang longer than client timeout so outer `timeout_at` expires!
                                tokio::time::sleep(Duration::from_millis(400)).await;
                                break;
                            }
                            b'X' => break,
                            _ => {}
                        }
                    }
                });

                // Connection 2: must be a FRESH TCP connection (proving conn 1 was discarded!).
                let (mut sock2, _) = listener.accept().await.unwrap();
                pg_handshake(&mut sock2).await.unwrap();
                let mut saw_parse2 = false;
                loop {
                    let mut hdr = [0u8; 5];
                    if sock2.read_exact(&mut hdr).await.is_err() {
                        break;
                    }
                    let tag = hdr[0];
                    let body_len =
                        u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                    let mut body = vec![0u8; body_len];
                    if sock2.read_exact(&mut body).await.is_err() {
                        break;
                    }
                    match tag {
                        b'Q' => {
                            let sql = String::from_utf8_lossy(
                                body.strip_suffix(&[0]).unwrap_or(&body),
                            )
                            .to_ascii_uppercase();
                            let z = if sql.starts_with("COMMIT") || sql.starts_with("ROLLBACK") {
                                b"I"
                            } else {
                                b"T"
                            };
                            write_pg_msg(&mut sock2, b'C', b"OK\0").await.unwrap();
                            write_pg_msg(&mut sock2, b'Z', z).await.unwrap();
                        }
                        b'P' => saw_parse2 = true,
                        b'S' if saw_parse2 => {
                            saw_parse2 = false;
                            // Return empty result set (`contains` -> Ok(false)).
                            write_pg_msg(&mut sock2, b'1', &[]).await.unwrap();
                            write_pg_msg(&mut sock2, b'2', &[]).await.unwrap();
                            write_pg_msg(&mut sock2, b'n', &[]).await.unwrap();
                            write_pg_msg(&mut sock2, b'C', b"SELECT 0\0").await.unwrap();
                            write_pg_msg(&mut sock2, b'Z', b"T").await.unwrap();
                        }
                        b'X' => break,
                        _ => {}
                    }
                }
                let _ = conn1_task.await;
                true
            });

            let err = store
                .contains("task-m6", &digest)
                .await
                .expect_err("stalled read query MUST time out");
            assert!(
                format!("{err:#}").contains("timed out"),
                "unexpected error: {err:#}"
            );
            assert_eq!(
                store.pool.status().size,
                0,
                "outer timeout in query_with_timeout MUST discard connection via Object::take"
            );
            // Subsequent read opens a fresh connection and succeeds cleanly.
            assert!(!store.contains("task-m6", &digest).await?);
            assert_eq!(store.pool.status().size, 1);
            drop(store);
            assert!(server.await.unwrap());
        }

        Ok(())
    }

    #[tokio::test]
    async fn r15_h1_m1_m2_m3_inheritance_fsync_deferrable_and_cancel_discard() -> Result<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // 1. [R15-H1] Ordinary PostgreSQL table inheritance edges (parent `relkind <> 'p'` or
        //    child `NOT relispartition`, covering both parent-to-child and ancestors) MUST be
        //    rejected across the verified table tree in both catalog checks.
        for required in [
            "relispartition",
            "inh.inhparent = node.oid OR inh.inhrelid = node.oid",
            "p.relkind <> 'p'",
            "NOT c.relispartition",
        ] {
            assert!(
                VERIFY_TABLE_PERSISTENCE_SQL.contains(required),
                "VERIFY_TABLE_PERSISTENCE_SQL missing R15-H1 clause {required}"
            );
            assert!(
                VERIFY_UNIQUE_INDEX_SQL.contains(required),
                "VERIFY_UNIQUE_INDEX_SQL missing R15-H1 defense-in-depth clause {required}"
            );
        }

        // 2. [R15-M2] Matching deferrable unique index/constraint (`NOT i.indimmediate` or
        //    `pg_constraint.condeferrable`) across the verified table/partition tree MUST be
        //    rejected so `ON CONFLICT (...)` cannot infer a deferrable arbiter at runtime.
        for required in [
            "WITH RECURSIVE rel_tree",
            "pg_catalog.pg_constraint",
            "con.condeferrable",
            "NOT i.indimmediate",
            "SELECT DISTINCT a.attname::text AS attname",
            "ORDER BY attname COLLATE \"C\"",
        ] {
            assert!(
                VERIFY_UNIQUE_INDEX_SQL.contains(required),
                "VERIFY_UNIQUE_INDEX_SQL missing R15-M2 deferrable-arbiter clause {required}"
            );
        }

        // 3. [R15-M1] `fsync = on` MUST be checked alongside `synchronous_commit` in
        //    `ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL` and fail closed on any non-`'on'` value.
        assert!(
            ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL.contains("pg_catalog.current_setting('fsync')"),
            "ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL must query fsync"
        );
        assert!(is_durable_fsync("on"));
        for bad_fsync in ["off", "false", "0", "no", "ON", ""] {
            assert!(!is_durable_fsync(bad_fsync));
        }

        async fn write_pg_msg(
            socket: &mut tokio::net::TcpStream,
            tag: u8,
            body: &[u8],
        ) -> Result<()> {
            let len = i32::try_from(body.len() + 4)?;
            let mut buf = Vec::with_capacity(5 + body.len());
            buf.push(tag);
            buf.extend_from_slice(&len.to_be_bytes());
            buf.extend_from_slice(body);
            socket.write_all(&buf).await?;
            Ok(())
        }

        async fn pg_handshake(sock: &mut tokio::net::TcpStream) -> Result<()> {
            let mut len_buf = [0u8; 4];
            sock.read_exact(&mut len_buf).await?;
            let startup_len = u32::from_be_bytes(len_buf) as usize;
            let mut startup_body = vec![0u8; startup_len - 4];
            sock.read_exact(&mut startup_body).await?;
            write_pg_msg(sock, b'R', &0i32.to_be_bytes()).await?;
            write_pg_msg(sock, b'Z', b"I").await?;
            Ok(())
        }

        async fn send_text_cols(sock: &mut tokio::net::TcpStream, vals: &[&[u8]]) -> Result<()> {
            write_pg_msg(sock, b'1', &[]).await?;
            write_pg_msg(sock, b'2', &[]).await?;
            let mut rd = Vec::new();
            rd.extend_from_slice(&(vals.len() as i16).to_be_bytes());
            for idx in 0..vals.len() {
                rd.extend_from_slice(format!("c{idx}\0").as_bytes());
                rd.extend_from_slice(&0i32.to_be_bytes());
                rd.extend_from_slice(&0i16.to_be_bytes());
                rd.extend_from_slice(&25i32.to_be_bytes());
                rd.extend_from_slice(&(-1i16).to_be_bytes());
                rd.extend_from_slice(&(-1i32).to_be_bytes());
                rd.extend_from_slice(&0i16.to_be_bytes());
            }
            write_pg_msg(sock, b'T', &rd).await?;
            let mut dr = Vec::new();
            dr.extend_from_slice(&(vals.len() as i16).to_be_bytes());
            for v in vals {
                dr.extend_from_slice(&(v.len() as i32).to_be_bytes());
                dr.extend_from_slice(v);
            }
            write_pg_msg(sock, b'D', &dr).await?;
            write_pg_msg(sock, b'C', b"SELECT 1\0").await?;
            write_pg_msg(sock, b'Z', b"T").await?;
            Ok(())
        }

        // 3a. [R15-M1] `connect_and_verify` and `check_and_record` MUST fail closed when
        //     `synchronous_commit = 'on'` but `fsync = 'off'`, NEVER executing registration or
        //     COMMIT, and discarding the connection from the pool.
        for test_startup in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            let digest = "56".repeat(48);
            let binding = cluster("ep-r15-m1", &digest);
            let (domain, _) = domain_and_epoch(&binding)?;

            let server = tokio::spawn(async move {
                let mut observed = Vec::new();
                let (mut sock, _) = listener.accept().await.unwrap();
                pg_handshake(&mut sock).await.unwrap();
                let mut pending: Option<String> = None;
                loop {
                    let mut hdr = [0u8; 5];
                    if sock.read_exact(&mut hdr).await.is_err() {
                        break;
                    }
                    let tag = hdr[0];
                    let body_len =
                        u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                    let mut body = vec![0u8; body_len];
                    if sock.read_exact(&mut body).await.is_err() {
                        break;
                    }
                    match tag {
                        b'Q' => {
                            let sql = String::from_utf8_lossy(
                                body.strip_suffix(&[0]).unwrap_or(&body),
                            )
                            .to_string();
                            observed.push(sql);
                            write_pg_msg(&mut sock, b'C', b"OK\0").await.unwrap();
                            write_pg_msg(&mut sock, b'Z', b"T").await.unwrap();
                        }
                        b'P' => {
                            if let Some(first_nul) = body.iter().position(|&b| b == 0)
                                && let Some(q_end) =
                                    body[first_nul + 1..].iter().position(|&b| b == 0)
                            {
                                let q = String::from_utf8_lossy(
                                    &body[first_nul + 1..first_nul + 1 + q_end],
                                )
                                .to_string();
                                observed.push(q.clone());
                                pending = Some(q);
                            }
                        }
                        b'S' => {
                            if let Some(q) = pending.take() {
                                assert_eq!(q, ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL);
                                send_text_cols(&mut sock, &[b"on", b"off"]).await.unwrap();
                            }
                        }
                        b'X' => break,
                        _ => {}
                    }
                }
                observed
            });

            if test_startup {
                let err = PostgresNullifierStore::connect_and_verify(cfg, binding)
                    .await
                    .err()
                    .expect("fsync=off MUST fail connect_and_verify");
                assert!(
                    format!("{err:#}").contains("fsync"),
                    "unexpected startup fsync error: {err:#}"
                );
            } else {
                let store = PostgresNullifierStore {
                    pool: cfg.pool()?,
                    binding,
                    domain,
                    max_account_tasks: 2,
                    query_timeout: Duration::from_secs(2),
                };
                let err = store
                    .check_and_record("task-fsync-off", &digest, None)
                    .await
                    .expect_err("fsync=off MUST fail check_and_record");
                assert!(
                    format!("{err:#}").contains("fsync"),
                    "unexpected runtime fsync error: {err:#}"
                );
                assert_eq!(
                    store.pool.status().size,
                    0,
                    "fsync=off connection MUST be discarded from pool"
                );
                drop(store);
            }
            let observed = server.await.unwrap();
            assert!(!observed.iter().any(|s| s == CHECK_AND_RECORD_SQL));
            assert!(!observed.iter().any(|s| s.to_ascii_uppercase().starts_with("COMMIT")));
        }

        // 4. [R15-M3] Outer caller cancellation (`tokio::time::timeout` dropping `check_and_record`
        //    mid-query AND mid-commit while internal `query_timeout` is still far away) MUST
        //    discard the in-flight connection via `PooledClientGuard` (`Object::take`), so the
        //    next borrower on a `max_conns = 1` pool gets a FRESH TCP connection instead of
        //    queueing behind the cancelled connection!
        for cancel_during_commit in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            cfg.max_conns = 1;
            cfg.query_timeout = Duration::from_secs(5);
            let digest = "78".repeat(48);
            let binding = cluster("ep-r15-m3", &digest);
            let (domain, _) = domain_and_epoch(&binding)?;
            let store = PostgresNullifierStore {
                pool: cfg.pool()?,
                binding,
                domain,
                max_account_tasks: 2,
                query_timeout: Duration::from_secs(5),
            };

            let server = tokio::spawn(async move {
                // Connection 1: stalls on CHECK_AND_RECORD_SQL or COMMIT until outer caller cancels.
                let (mut sock1, _) = listener.accept().await.unwrap();
                let conn1_task = tokio::spawn(async move {
                    pg_handshake(&mut sock1).await.unwrap();
                    let mut pending: Option<String> = None;
                    loop {
                        let mut hdr = [0u8; 5];
                        if sock1.read_exact(&mut hdr).await.is_err() {
                            break;
                        }
                        let tag = hdr[0];
                        let body_len =
                            u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                        let mut body = vec![0u8; body_len];
                        if sock1.read_exact(&mut body).await.is_err() {
                            break;
                        }
                        match tag {
                            b'Q' => {
                                let sql = String::from_utf8_lossy(
                                    body.strip_suffix(&[0]).unwrap_or(&body),
                                )
                                .to_ascii_uppercase();
                                if cancel_during_commit && sql.starts_with("COMMIT") {
                                    tokio::time::sleep(Duration::from_secs(2)).await;
                                    break;
                                }
                                write_pg_msg(&mut sock1, b'C', b"OK\0").await.unwrap();
                                write_pg_msg(&mut sock1, b'Z', b"T").await.unwrap();
                            }
                            b'P' => {
                                if let Some(first_nul) = body.iter().position(|&b| b == 0)
                                    && let Some(q_end) =
                                        body[first_nul + 1..].iter().position(|&b| b == 0)
                                {
                                    pending = Some(
                                        String::from_utf8_lossy(
                                            &body[first_nul + 1..first_nul + 1 + q_end],
                                        )
                                        .to_string(),
                                    );
                                }
                            }
                            b'S' => {
                                if let Some(q) = pending.take() {
                                    if q == ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL {
                                        send_text_cols(&mut sock1, &[b"local", b"on"])
                                            .await
                                            .unwrap();
                                    } else if q == CHECK_AND_RECORD_SQL {
                                        if !cancel_during_commit {
                                            tokio::time::sleep(Duration::from_secs(2)).await;
                                            break;
                                        }
                                        send_text_cols(&mut sock1, &[b"inserted"]).await.unwrap();
                                    }
                                }
                            }
                            b'X' => break,
                            _ => {}
                        }
                    }
                });

                // Connection 2: MUST be a fresh TCP connection proving conn1 was discarded on drop!
                let (mut sock2, _) = listener.accept().await.unwrap();
                pg_handshake(&mut sock2).await.unwrap();
                let mut pending2: Option<String> = None;
                loop {
                    let mut hdr = [0u8; 5];
                    if sock2.read_exact(&mut hdr).await.is_err() {
                        break;
                    }
                    let tag = hdr[0];
                    let body_len =
                        u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize - 4;
                    let mut body = vec![0u8; body_len];
                    if sock2.read_exact(&mut body).await.is_err() {
                        break;
                    }
                    match tag {
                        b'Q' => {
                            let sql = String::from_utf8_lossy(
                                body.strip_suffix(&[0]).unwrap_or(&body),
                            )
                            .to_ascii_uppercase();
                            let z = if sql.starts_with("COMMIT") || sql.starts_with("ROLLBACK") {
                                b"I"
                            } else {
                                b"T"
                            };
                            write_pg_msg(&mut sock2, b'C', b"OK\0").await.unwrap();
                            write_pg_msg(&mut sock2, b'Z', z).await.unwrap();
                        }
                        b'P' => {
                            if let Some(first_nul) = body.iter().position(|&b| b == 0)
                                && let Some(q_end) =
                                    body[first_nul + 1..].iter().position(|&b| b == 0)
                            {
                                pending2 = Some(
                                    String::from_utf8_lossy(
                                        &body[first_nul + 1..first_nul + 1 + q_end],
                                    )
                                    .to_string(),
                                );
                            }
                        }
                        b'S' => {
                            if let Some(q) = pending2.take() {
                                if q == ENSURE_DURABLE_SYNCHRONOUS_COMMIT_SQL {
                                    send_text_cols(&mut sock2, &[b"local", b"on"]).await.unwrap();
                                } else {
                                    send_text_cols(&mut sock2, &[b"inserted"]).await.unwrap();
                                }
                            }
                        }
                        b'X' => break,
                        _ => {}
                    }
                }
                conn1_task.abort();
                true
            });

            // Cancel via outer `tokio::time::timeout` MUCH shorter than `store.query_timeout` (5s).
            let cancelled = tokio::time::timeout(
                Duration::from_millis(120),
                store.check_and_record("task-cancel", &digest, None),
            )
            .await;
            assert!(
                cancelled.is_err(),
                "outer caller timeout must drop check_and_record future mid-flight"
            );
            assert_eq!(
                store.pool.status().size,
                0,
                "dropping check_and_record future (cancel_during_commit={cancel_during_commit}) MUST discard connection via PooledClientGuard"
            );

            // Subsequent borrower on `max_conns = 1` pool opens a fresh connection cleanly!
            let next_res = tokio::time::timeout(
                Duration::from_secs(2),
                store.check_and_record("task-after-cancel", &digest, None),
            )
            .await
            .expect("subsequent call must not queue behind cancelled connection")?;
            assert!(next_res);
            assert_eq!(store.pool.status().size, 1);
            drop(store);
            assert!(server.await.unwrap());
        }

        Ok(())
    }
}
