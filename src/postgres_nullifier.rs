//! Cluster-wide nullifier registration. Every data-path query uses an unnamed statement.

use anyhow::{Context, Result, anyhow, bail, ensure};
use deadpool_postgres::{
    Config, Hook, HookError, Manager, ManagerConfig, Pool, PoolConfig, PoolError, QueueMode,
    RecyclingMethod, Runtime, Timeouts,
};
use rustls::{ClientConfig, RootCertStore};
use sha2::{Digest, Sha384};
use std::{error::Error as _, fmt, fs::File, io::BufReader, path::PathBuf, time::Duration};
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

/// Idle duration before the OS sends TCP keepalive probes on pooled Postgres sockets.
const PG_KEEPALIVES_IDLE: Duration = Duration::from_secs(30);
/// Interval between consecutive TCP keepalive probes after `PG_KEEPALIVES_IDLE`.
const PG_KEEPALIVES_INTERVAL: Duration = Duration::from_secs(10);
/// Maximum unanswered TCP keepalive probes before the OS terminates a dead socket.
const PG_KEEPALIVES_RETRIES: u32 = 3;
/// Upper bound on `RecyclingMethod::Verified` probes and recycled-socket pre-write setup so
/// half-open TCP sockets (including a multi-zombie idle pool) fail quickly inside `deadpool`'s
/// recycle loop with budget left to dial a fresh connection, without blanket-evicting healthy
/// idle sockets.
const MAX_PG_RECYCLE_TIMEOUT: Duration = Duration::from_millis(500);
/// Minimum Linux `TCP_USER_TIMEOUT` floor so fast unit tests are unaffected while production
/// half-open sockets fail promptly at the TCP layer.
const MIN_PG_TCP_USER_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum idle age before `pre_recycle` discards an idle pooled connection without network I/O
/// (strictly below common NAT / serverless Postgres idle-suspend windows).
const MAX_PG_IDLE_AGE: Duration = Duration::from_secs(120);

fn recycle_timeout(budget: Duration) -> Duration {
    (budget / 8)
        .min(MAX_PG_RECYCLE_TIMEOUT)
        .max(Duration::from_millis(1))
        .min(budget)
}

fn is_stale_or_broken_pg_error(err: &tokio_postgres::Error) -> bool {
    if err.is_closed() {
        return true;
    }
    if let Some(db_err) = err.as_db_error() {
        let code = db_err.code().code();
        return code.starts_with("08") || matches!(code, "57P01" | "57P02" | "57P05");
    }
    err.source()
        .is_some_and(|src| src.is::<std::io::Error>())
}

impl PostgresNullifierConfig {
    fn build_pg_config(&self) -> Result<tokio_postgres::Config> {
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
        // Enforce active TCP keepalives and bounded connect/user timeouts so NAT gateways,
        // load balancers, and serverless Postgres suspend transitions cannot leave half-open
        // zombie sockets lingering in the pool.
        let keepalives_idle = pg_config
            .get_keepalives_idle()
            .min(PG_KEEPALIVES_IDLE)
            .max(Duration::from_secs(1));
        let keepalives_interval = pg_config
            .get_keepalives_interval()
            .map_or(PG_KEEPALIVES_INTERVAL, |d| {
                d.min(PG_KEEPALIVES_INTERVAL).max(Duration::from_secs(1))
            });
        let keepalives_retries = pg_config
            .get_keepalives_retries()
            .map_or(PG_KEEPALIVES_RETRIES, |n| n.clamp(1, PG_KEEPALIVES_RETRIES));
        let connect_timeout = pg_config
            .get_connect_timeout()
            .copied()
            .map_or(self.query_timeout, |d| d.min(self.query_timeout));
        let max_tcp_user_timeout = self.query_timeout.max(MIN_PG_TCP_USER_TIMEOUT);
        let tcp_user_timeout = pg_config
            .get_tcp_user_timeout()
            .copied()
            .map_or(max_tcp_user_timeout, |d| d.min(max_tcp_user_timeout));
        pg_config
            .keepalives(true)
            .keepalives_idle(keepalives_idle)
            .keepalives_interval(keepalives_interval)
            .keepalives_retries(keepalives_retries)
            .connect_timeout(connect_timeout)
            .tcp_user_timeout(tcp_user_timeout);
        Ok(pg_config)
    }

    fn build_pool_config(&self) -> PoolConfig {
        let mut pool = PoolConfig::new(self.max_conns);
        pool.queue_mode = QueueMode::Lifo;
        pool.timeouts.wait = Some(self.query_timeout);
        pool.timeouts.create = Some(self.query_timeout);
        pool.timeouts.recycle = Some(recycle_timeout(self.query_timeout));
        pool
    }

    fn manager_config() -> ManagerConfig {
        ManagerConfig {
            recycling_method: RecyclingMethod::Verified,
        }
    }

    fn pool(&self) -> Result<Pool> {
        let pg_config = self.build_pg_config()?;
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
        let pool = self.build_pool_config();
        let max_idle_age = MAX_PG_IDLE_AGE.max(self.query_timeout.saturating_mul(2));
        let manager = Manager::from_config(
            pg_config,
            MakeRustlsConnect::new(tls),
            Self::manager_config(),
        );
        Pool::builder(manager)
            .config(pool)
            .runtime(Runtime::Tokio1)
            .pre_recycle(Hook::sync_fn(move |_, metrics| {
                if metrics.last_used() > max_idle_age {
                    Err(HookError::message(
                        "idle Postgres nullifier connection exceeded max idle age",
                    ))
                } else {
                    Ok(())
                }
            }))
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

// After upstream authentication, observe both facts in one snapshot. Registration
// still takes the authoritative lock and rechecks the quota in the write path.
const WS_ADMISSION_SQL: &str = "SELECT EXISTS (SELECT 1 FROM public.noldor_nullifiers \
    WHERE domain_id = $1 AND task_id = $2 AND account_nullifier = $3), \
    (SELECT task_count FROM public.noldor_account_quotas \
    WHERE domain_id = $1 AND account_quota_key = $4)";

fn ws_admission_result(duplicate: bool, count: Option<i32>, limit: i32) -> Result<bool> {
    if !duplicate {
        ensure!(
            count.is_none_or(|n| n < limit),
            "per-account task capacity reached"
        );
    }
    Ok(duplicate)
}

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
/// `tokio::time::timeout` dropping the future mid-query or mid-commit) immediately evicts any
/// in-flight/dirty client instead of returning it to the pool, complementing
/// `RecyclingMethod::Verified`.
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

enum PreWriteError {
    /// Stale/broken transport failure or pre-write timeout where no state-mutating query was sent.
    Retryable(anyhow::Error),
    /// Non-retryable policy/durability rejection or database error — MUST fail closed immediately.
    Fatal(anyhow::Error),
}

struct TxSetup {
    deadline: Instant,
    setup_deadline: Instant,
    can_retry: bool,
    retry_timeout: bool,
}

impl TxSetup {
    fn new(deadline: Instant, budget: Duration, attempt: usize, recycled: bool) -> Self {
        let now = Instant::now();
        let can_retry = attempt == 0 && now < deadline;
        let retry_timeout = can_retry && recycled;
        let setup_deadline = if retry_timeout {
            (now + recycle_timeout(budget)).min(deadline)
        } else {
            deadline
        };
        Self {
            deadline,
            setup_deadline,
            can_retry,
            retry_timeout,
        }
    }

    fn statement_timeout(&self) -> String {
        set_local_statement_timeout_sql(self.deadline.saturating_duration_since(Instant::now()))
    }

    // This classification applies only before dispatching the registration query.
    async fn run<T, E: Into<anyhow::Error>>(
        &self,
        operation: impl Future<Output = Result<T, E>>,
        timeout_message: &'static str,
    ) -> Result<T, PreWriteError> {
        let (error, retry) = match timeout_at(self.setup_deadline, operation).await {
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(error)) => {
                let error = error.into();
                let stale = error.chain().any(|cause| {
                    cause
                        .downcast_ref::<tokio_postgres::Error>()
                        .is_some_and(is_stale_or_broken_pg_error)
                });
                (error, stale)
            }
            Err(_) => (anyhow!(timeout_message), self.retry_timeout),
        };
        Err(if retry && self.can_retry {
            PreWriteError::Retryable(error)
        } else {
            PreWriteError::Fatal(error)
        })
    }
}

async fn prepare_write_tx<'a>(
    guard: &'a mut PooledClientGuard,
    setup: &TxSetup,
) -> Result<deadpool_postgres::Transaction<'a>, PreWriteError> {
    let tx = setup
        .run(
            guard.client_mut().transaction(),
            "Postgres nullifier transaction start timed out",
        )
        .await?;
    setup
        .run(
            tx.batch_execute(&setup.statement_timeout()),
            "Postgres nullifier statement_timeout setup timed out",
        )
        .await?;
    setup
        .run(
            ensure_durable_synchronous_commit(&tx),
            "Postgres nullifier synchronous_commit setup timed out",
        )
        .await?;
    Ok(tx)
}

async fn prepare_readonly_tx<'a>(
    guard: &'a mut PooledClientGuard,
    setup: &TxSetup,
) -> Result<deadpool_postgres::Transaction<'a>, PreWriteError> {
    const TIMEOUT: &str = "Postgres nullifier query timed out";
    let tx = setup.run(guard.client_mut().transaction(), TIMEOUT).await?;
    let sql = format!(
        "SET LOCAL TRANSACTION READ ONLY; {}",
        setup.statement_timeout()
    );
    setup.run(tx.batch_execute(&sql), TIMEOUT).await?;
    Ok(tx)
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

    pub(crate) async fn check_ws_admission(
        &self,
        task: &str,
        nullifier: &str,
        quota: Option<&str>,
    ) -> Result<bool> {
        validate_task_id(task)?;
        let nullifier = decode_digest(nullifier)?;
        // An invalid quota key must not mask a duplicate. Bind NULL, then
        // surface the validation error only if membership was negative.
        let quota = quota.map(decode_digest).transpose();
        let key = quota.as_ref().ok().and_then(Option::as_deref);
        let rows = self
            .readonly_query_with_timeout(
                WS_ADMISSION_SQL,
                &[
                    (&self.domain, Type::BYTEA),
                    (&task, Type::TEXT),
                    (&nullifier, Type::BYTEA),
                    (&key, Type::BYTEA),
                ],
                self.query_timeout,
            )
            .await?;
        let [row] = rows.as_slice() else {
            bail!("unexpected WS admission row count");
        };
        let duplicate: bool = row.try_get(0)?;
        if !duplicate {
            quota?;
        }
        ws_admission_result(duplicate, row.try_get(1)?, self.max_account_tasks)
    }

    async fn checkout_client(
        &self,
        deadline: Instant,
        budget: Duration,
        timeout_msg: &'static str,
    ) -> Result<(PooledClientGuard, bool)> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            bail!("{timeout_msg}");
        }
        let timeouts = Timeouts {
            wait: Some(remaining),
            create: Some(remaining),
            recycle: Some(recycle_timeout(budget).min(remaining)),
        };
        match timeout_at(deadline, self.pool.timeout_get(&timeouts)).await {
            Ok(Ok(client)) => {
                let was_recycled = deadpool_postgres::Object::metrics(&client).recycle_count > 0;
                Ok((PooledClientGuard::new(client), was_recycled))
            }
            Ok(Err(PoolError::Timeout(_))) | Err(_) => bail!("{timeout_msg}"),
            Ok(Err(err)) => Err(err.into()),
        }
    }

    async fn readonly_query_with_timeout(
        &self,
        sql: &str,
        params: &[(&(dyn ToSql + Sync), Type)],
        budget: Duration,
    ) -> Result<Vec<Row>> {
        let deadline = Instant::now() + budget;
        let mut attempt = 0usize;
        loop {
            let (mut guard, was_recycled) = self
                .checkout_client(deadline, budget, "Postgres nullifier query timed out")
                .await?;
            let setup = TxSetup::new(deadline, budget, attempt, was_recycled);
            let tx = match prepare_readonly_tx(&mut guard, &setup).await {
                Ok(tx) => tx,
                Err(PreWriteError::Retryable(err)) => {
                    // `guard` remains unmarked and drops at `continue`/`return`, discarding only
                    // this broken/stale connection via `Object::take` without evicting healthy
                    // idle connections from the pool.
                    if Instant::now() >= deadline {
                        return Err(err);
                    }
                    tracing::warn!(
                        error = %err,
                        was_recycled,
                        "Postgres nullifier read-only setup failed on stale/broken connection; retrying once with a new checkout"
                    );
                    attempt += 1;
                    continue;
                }
                Err(PreWriteError::Fatal(err)) => {
                    return Err(err);
                }
            };
            match timeout_at(deadline, async {
                let rows = tx.query_typed(sql, params).await?;
                tx.commit().await?;
                Ok::<_, tokio_postgres::Error>(rows)
            })
            .await
            {
                Ok(Ok(rows)) => {
                    guard.mark_reusable();
                    drop(guard);
                    return Ok(rows);
                }
                Ok(Err(err)) => {
                    let retryable = setup.can_retry && is_stale_or_broken_pg_error(&err);
                    drop(guard);
                    if retryable && Instant::now() < deadline {
                        tracing::warn!(
                            error = %err,
                            was_recycled,
                            "Postgres nullifier read-only query failed on broken connection; retrying once with a new checkout"
                        );
                        attempt += 1;
                        continue;
                    }
                    return Err(err.into());
                }
                Err(_) => {
                    drop(guard);
                    bail!("Postgres nullifier query timed out");
                }
            }
        }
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
        let mut attempt = 0usize;
        loop {
            let (mut guard, was_recycled) = self
                .checkout_client(
                    deadline,
                    self.query_timeout,
                    "Postgres nullifier connection timed out",
                )
                .await?;
            let setup = TxSetup::new(deadline, self.query_timeout, attempt, was_recycled);
            let tx = match prepare_write_tx(&mut guard, &setup).await {
                Ok(tx) => tx,
                Err(PreWriteError::Retryable(err)) => {
                    // `guard` remains unmarked and drops at `continue`/`return`, discarding only
                    // this stale/broken socket via `Object::take` and releasing its pool permit
                    // without evicting healthy idle connections.
                    if Instant::now() >= deadline {
                        return Err(err);
                    }
                    tracing::warn!(
                        error = %err,
                        was_recycled,
                        "Postgres nullifier pre-write setup failed on stale/broken connection; retrying once with a new checkout"
                    );
                    attempt += 1;
                    continue;
                }
                Err(PreWriteError::Fatal(err)) => {
                    return Err(err);
                }
            };
            // Point of no return: NEVER `continue`/retry once `CHECK_AND_RECORD_SQL` is dispatched.
            if Instant::now() >= deadline {
                bail!("Postgres nullifier query timed out");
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
            return match timeout_at(deadline, tx.commit()).await {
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
            };
        }
    }

    async fn contains(&self, task: &str, nullifier: &str) -> Result<bool> {
        validate_task_id(task)?;
        let nullifier = decode_digest(nullifier)?;
        let rows = self
            .readonly_query_with_timeout(
                CONTAINS_SQL,
                &[
                    (&self.domain, Type::BYTEA),
                    (&task, Type::TEXT),
                    (&nullifier, Type::BYTEA),
                ],
                self.query_timeout,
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
                .readonly_query_with_timeout(
                    QUOTA_COUNT_SQL,
                    &[(&self.domain, Type::BYTEA), (&key, Type::BYTEA)],
                    self.query_timeout,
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
        self.readonly_query_with_timeout(
            "SELECT 1",
            &[],
            Duration::from_secs(2).min(self.query_timeout),
        )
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

    #[test]
    fn ws_admission_checks_membership_before_quota() -> Result<()> {
        assert!(ws_admission_result(true, Some(5), 5)?);
        assert!(!ws_admission_result(false, None, 5)?);
        assert!(!ws_admission_result(false, Some(4), 5)?);
        assert!(ws_admission_result(false, Some(5), 5).is_err());
        Ok(())
    }

    #[test]
    fn only_first_recycled_checkout_shortens_setup_deadline() {
        let budget = Duration::from_secs(8);
        let end = Instant::now() + budget;
        let first = TxSetup::new(end, budget, 0, true);
        assert!(first.retry_timeout && first.setup_deadline < end);
        for (attempt, recycled) in [(0, false), (1, true), (1, false)] {
            let setup = TxSetup::new(end, budget, attempt, recycled);
            assert!(!setup.retry_timeout);
            assert_eq!(setup.setup_deadline, end);
        }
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
        assert!(
            a.check_ws_admission("First", &digest, Some(&digest))
                .await?
        );
        assert!(
            a.check_ws_admission("first", &digest, Some(&digest))
                .await
                .is_err()
        );
        assert!(!a.check_ws_admission("first", &digest, None).await?);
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

        // 4. [R14-M6] Outer timeout in `readonly_query_with_timeout` (`contains` / `health_check`) MUST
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
                "outer timeout in readonly_query_with_timeout MUST discard connection via Object::take"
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

    #[test]
    fn postgres_pool_liveness_config_sets_verified_recycle_timeouts_and_keepalives() -> Result<()> {
        // 1. Manager MUST use `RecyclingMethod::Verified` (never `Fast`, which misses half-open sockets).
        assert_eq!(
            PostgresNullifierConfig::manager_config().recycling_method,
            RecyclingMethod::Verified
        );

        // 2. Default URL gets aggressive TCP keepalives + bounded connect & TCP user timeouts.
        let cfg = config("postgres://fixture@127.0.0.1:5432/fixture?sslmode=require");
        let pg_cfg = cfg.build_pg_config()?;
        assert!(pg_cfg.get_keepalives());
        assert_eq!(pg_cfg.get_keepalives_idle(), PG_KEEPALIVES_IDLE);
        assert_eq!(pg_cfg.get_keepalives_interval(), Some(PG_KEEPALIVES_INTERVAL));
        assert_eq!(pg_cfg.get_keepalives_retries(), Some(PG_KEEPALIVES_RETRIES));
        assert_eq!(pg_cfg.get_connect_timeout(), Some(&Duration::from_secs(5)));
        assert_eq!(pg_cfg.get_tcp_user_timeout(), Some(&Duration::from_secs(5)));

        // 3. Pool config uses LIFO queue mode and derives wait/create/recycle timeouts from `query_timeout`.
        let pool_cfg = cfg.build_pool_config();
        assert!(matches!(pool_cfg.queue_mode, QueueMode::Lifo));
        assert_eq!(pool_cfg.timeouts.wait, Some(Duration::from_secs(5)));
        assert_eq!(pool_cfg.timeouts.create, Some(Duration::from_secs(5)));
        assert_eq!(pool_cfg.timeouts.recycle, Some(MAX_PG_RECYCLE_TIMEOUT));

        let pool = cfg.pool()?;
        assert_eq!(pool.timeouts().wait, Some(Duration::from_secs(5)));
        assert_eq!(pool.timeouts().create, Some(Duration::from_secs(5)));
        assert_eq!(pool.timeouts().recycle, Some(MAX_PG_RECYCLE_TIMEOUT));

        // 4. `recycle_timeout` scales cleanly (`budget / 8`) and clamps between 1ms and MAX_PG_RECYCLE_TIMEOUT (500ms).
        assert_eq!(recycle_timeout(Duration::from_millis(120)), Duration::from_millis(15));
        assert_eq!(recycle_timeout(Duration::from_millis(800)), Duration::from_millis(100));
        assert_eq!(recycle_timeout(Duration::from_secs(2)), Duration::from_millis(250));
        assert_eq!(recycle_timeout(Duration::from_secs(5)), MAX_PG_RECYCLE_TIMEOUT);
        assert_eq!(recycle_timeout(Duration::from_secs(12)), MAX_PG_RECYCLE_TIMEOUT);
        assert_eq!(recycle_timeout(Duration::from_micros(500)), Duration::from_micros(500));

        // 5. Larger `query_timeout` propagates to pool timeouts while capping recycle at 500ms.
        let mut long_cfg = config("postgres://fixture@127.0.0.1:5432/fixture?sslmode=require");
        long_cfg.query_timeout = Duration::from_secs(12);
        let long_pool = long_cfg.pool()?;
        assert_eq!(long_pool.timeouts().wait, Some(Duration::from_secs(12)));
        assert_eq!(long_pool.timeouts().create, Some(Duration::from_secs(12)));
        assert_eq!(long_pool.timeouts().recycle, Some(MAX_PG_RECYCLE_TIMEOUT));

        // 6. URL keepalive/timeout overrides: disable/loose values are clamped to our liveness floor,
        //    while tighter explicit operator values are preserved.
        let loose_cfg = config(
            "postgres://fixture@127.0.0.1:5432/fixture?sslmode=require&keepalives=0&keepalives_idle=3600&keepalives_interval=60&keepalives_retries=9&connect_timeout=30&tcp_user_timeout=60000",
        );
        let loose_pg = loose_cfg.build_pg_config()?;
        assert!(loose_pg.get_keepalives());
        assert_eq!(loose_pg.get_keepalives_idle(), PG_KEEPALIVES_IDLE);
        assert_eq!(loose_pg.get_keepalives_interval(), Some(PG_KEEPALIVES_INTERVAL));
        assert_eq!(loose_pg.get_keepalives_retries(), Some(PG_KEEPALIVES_RETRIES));
        assert_eq!(loose_pg.get_connect_timeout(), Some(&Duration::from_secs(5)));
        assert_eq!(loose_pg.get_tcp_user_timeout(), Some(&Duration::from_secs(5)));

        let tight_cfg = config(
            "postgres://fixture@127.0.0.1:5432/fixture?sslmode=require&keepalives_idle=15&keepalives_interval=5&keepalives_retries=2&connect_timeout=2&tcp_user_timeout=3000",
        );
        let tight_pg = tight_cfg.build_pg_config()?;
        assert!(tight_pg.get_keepalives());
        assert_eq!(tight_pg.get_keepalives_idle(), Duration::from_secs(15));
        assert_eq!(tight_pg.get_keepalives_interval(), Some(Duration::from_secs(5)));
        assert_eq!(tight_pg.get_keepalives_retries(), Some(2));
        assert_eq!(tight_pg.get_connect_timeout(), Some(&Duration::from_secs(2)));
        assert_eq!(tight_pg.get_tcp_user_timeout(), Some(&Duration::from_secs(3)));

        let zero_retries_cfg = config(
            "postgres://fixture@127.0.0.1:5432/fixture?sslmode=require&keepalives_retries=0",
        );
        assert_eq!(zero_retries_cfg.build_pg_config()?.get_keepalives_retries(), Some(1));

        Ok(())
    }

    #[tokio::test]
    async fn postgres_stale_socket_recovery_and_strict_pre_write_retry_invariants() -> Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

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

        async fn write_pg_error(
            socket: &mut tokio::net::TcpStream,
            severity: &str,
            code: &str,
            message: &str,
            ready_status: Option<u8>,
        ) -> Result<()> {
            let mut body = Vec::new();
            body.push(b'S');
            body.extend_from_slice(severity.as_bytes());
            body.push(0);
            body.push(b'C');
            body.extend_from_slice(code.as_bytes());
            body.push(0);
            body.push(b'M');
            body.extend_from_slice(message.as_bytes());
            body.push(0);
            body.push(0);
            write_pg_msg(socket, b'E', &body).await?;
            if let Some(status) = ready_status {
                write_pg_msg(socket, b'Z', &[status]).await?;
            }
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

        async fn send_int4_row(sock: &mut tokio::net::TcpStream, val: i32) -> Result<()> {
            write_pg_msg(sock, b'1', &[]).await?;
            write_pg_msg(sock, b'2', &[]).await?;
            let mut rd = Vec::new();
            rd.extend_from_slice(&1i16.to_be_bytes());
            rd.extend_from_slice(b"v\0");
            rd.extend_from_slice(&0i32.to_be_bytes());
            rd.extend_from_slice(&0i16.to_be_bytes());
            rd.extend_from_slice(&23i32.to_be_bytes()); // INT4 oid
            rd.extend_from_slice(&4i16.to_be_bytes());
            rd.extend_from_slice(&(-1i32).to_be_bytes());
            rd.extend_from_slice(&1i16.to_be_bytes()); // binary format
            write_pg_msg(sock, b'T', &rd).await?;
            let mut dr = Vec::new();
            dr.extend_from_slice(&1i16.to_be_bytes());
            dr.extend_from_slice(&4i32.to_be_bytes());
            dr.extend_from_slice(&val.to_be_bytes());
            write_pg_msg(sock, b'D', &dr).await?;
            write_pg_msg(sock, b'C', b"SELECT 1\0").await?;
            write_pg_msg(sock, b'Z', b"T").await?;
            Ok(())
        }

        #[derive(Clone, Copy)]
        enum ConnScript {
            Healthy,
            HangOnEmptyRecycleQuery,
            DropOnSecondBegin,
            HangOnSecondBegin,
            AdminShutdownOnSecondBegin,
            DropOnSecondSelect,
            QuotaExceededOnWrite,
            DropOnWriteQuery,
            DropOnFirstBegin,
        }

        async fn serve_conn(
            mut sock: tokio::net::TcpStream,
            script: ConnScript,
            saw_empty_recycle: Arc<AtomicUsize>,
            saw_write_queries: Arc<AtomicUsize>,
        ) {
            if pg_handshake(&mut sock).await.is_err() {
                return;
            }
            let mut begin_count = 0usize;
            let mut select_count = 0usize;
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
                        if sql.is_empty() {
                            saw_empty_recycle.fetch_add(1, Ordering::SeqCst);
                            if matches!(script, ConnScript::HangOnEmptyRecycleQuery) {
                                tokio::time::sleep(Duration::from_secs(5)).await;
                                break;
                            }
                            let _ = write_pg_msg(&mut sock, b'I', &[]).await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"I").await;
                            continue;
                        }
                        let upper = sql.to_ascii_uppercase();
                        if upper.starts_with("BEGIN") || upper.starts_with("START TRANSACTION") {
                            begin_count += 1;
                            if matches!(script, ConnScript::DropOnFirstBegin) && begin_count == 1 {
                                drop(sock);
                                break;
                            }
                            if begin_count == 2 {
                                match script {
                                    ConnScript::DropOnSecondBegin => {
                                        drop(sock);
                                        break;
                                    }
                                    ConnScript::HangOnSecondBegin => {
                                        tokio::time::sleep(Duration::from_secs(5)).await;
                                        break;
                                    }
                                    ConnScript::AdminShutdownOnSecondBegin => {
                                        let _ = write_pg_error(
                                            &mut sock,
                                            "FATAL",
                                            "57P01",
                                            "terminating connection due to administrator command",
                                            None,
                                        )
                                        .await;
                                        drop(sock);
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                            in_tx = true;
                            let _ = write_pg_msg(&mut sock, b'C', b"BEGIN\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"T").await;
                        } else if upper.starts_with("COMMIT") {
                            in_tx = false;
                            let _ = write_pg_msg(&mut sock, b'C', b"COMMIT\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"I").await;
                        } else if upper.starts_with("ROLLBACK") {
                            in_tx = false;
                            let _ = write_pg_msg(&mut sock, b'C', b"ROLLBACK\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"I").await;
                        } else {
                            let _ = write_pg_msg(&mut sock, b'C', b"SET\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', if in_tx { b"T" } else { b"I" })
                                .await;
                        }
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
                                let _ = send_text_cols(&mut sock, &[b"local", b"on"]).await;
                            } else if q == CHECK_AND_RECORD_SQL {
                                saw_write_queries.fetch_add(1, Ordering::SeqCst);
                                match script {
                                    ConnScript::QuotaExceededOnWrite => {
                                        let _ = write_pg_error(
                                            &mut sock,
                                            "ERROR",
                                            "P0001",
                                            "NOLDOR_QUOTA_EXCEEDED",
                                            Some(b'E'),
                                        )
                                        .await;
                                    }
                                    ConnScript::DropOnWriteQuery => {
                                        drop(sock);
                                        break;
                                    }
                                    _ => {
                                        let _ = send_text_cols(&mut sock, &[b"inserted"]).await;
                                    }
                                }
                            } else {
                                select_count += 1;
                                if matches!(script, ConnScript::DropOnSecondSelect)
                                    && select_count == 2
                                {
                                    drop(sock);
                                    break;
                                }
                                let _ = send_int4_row(&mut sock, 1).await;
                            }
                        }
                    }
                    b'X' => break,
                    _ => {}
                }
            }
        }

        fn make_store(
            addr: std::net::SocketAddr,
            max_conns: usize,
            query_timeout: Duration,
            digest: &str,
        ) -> Result<PostgresNullifierStore> {
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            cfg.max_conns = max_conns;
            cfg.query_timeout = query_timeout;
            let binding = cluster("ep-stale", digest);
            let (domain, _) = domain_and_epoch(&binding)?;
            Ok(PostgresNullifierStore {
                pool: cfg.pool()?,
                binding,
                domain,
                max_account_tasks: 2,
                query_timeout,
            })
        }

        let digest = "aa".repeat(48);

        // A. Single half-open zombie socket: `RecyclingMethod::Verified` probes `Q ""`, times out
        //    at `recycle_timeout` (100ms), discards the zombie BEFORE `BEGIN`, dials a fresh
        //    connection, and succeeds on the very first `check_and_record` call!
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_millis(800), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let mut tasks = Vec::new();
                for script in [ConnScript::HangOnEmptyRecycleQuery, ConnScript::Healthy] {
                    let (sock, _) = listener.accept().await.unwrap();
                    acc_s.fetch_add(1, Ordering::SeqCst);
                    tasks.push(tokio::spawn(serve_conn(
                        sock,
                        script,
                        Arc::clone(&ep_s),
                        Arc::clone(&wq_s),
                    )));
                }
                tasks
            });

            // Warm Conn 1 cleanly, returning it idle to the pool.
            assert!(store.contains("warm-a", &digest).await?);
            assert_eq!(store.pool.status().size, 1);

            // Conn 1 now blackholes the `Q ""` recycle probe; `check_and_record` MUST recover!
            assert!(store.check_and_record("task-a", &digest, None).await?);
            assert_eq!(accepted.load(Ordering::SeqCst), 2);
            assert_eq!(empty_probes.load(Ordering::SeqCst), 1);
            assert_eq!(write_queries.load(Ordering::SeqCst), 1);
            assert_eq!(store.pool.status().size, 1);
            drop(store);
            for t in server.await.unwrap() {
                t.abort();
            }
        }

        // B. Multi-zombie pool storm (4 simultaneously blackholed sockets): reproduces the
        //    production failure where every pooled connection died together across NAT / Neon
        //    suspend. Tight `recycle_timeout` lets `deadpool`'s verified recycle loop discard
        //    all 4 blackholed sockets and dial fresh Connection #5 on Call #1 without blanket
        //    pool eviction!
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 4, Duration::from_millis(800), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let mut tasks = Vec::new();
                // 4 initial sockets that will all become silent zombies once idle, plus fresh #5.
                for script in [
                    ConnScript::HangOnEmptyRecycleQuery,
                    ConnScript::HangOnEmptyRecycleQuery,
                    ConnScript::HangOnEmptyRecycleQuery,
                    ConnScript::HangOnEmptyRecycleQuery,
                    ConnScript::Healthy,
                ] {
                    let (sock, _) = listener.accept().await.unwrap();
                    acc_s.fetch_add(1, Ordering::SeqCst);
                    tasks.push(tokio::spawn(serve_conn(
                        sock,
                        script,
                        Arc::clone(&ep_s),
                        Arc::clone(&wq_s),
                    )));
                }
                tasks
            });

            // Open 4 simultaneous connections into the pool by holding 4 checked-out objects
            // briefly, then returning them all idle so all 4 sit in `slots.vec`.
            let c1 = store.pool.get().await?;
            let c2 = store.pool.get().await?;
            let c3 = store.pool.get().await?;
            let c4 = store.pool.get().await?;
            drop((c1, c2, c3, c4));
            assert_eq!(store.pool.status().size, 4);
            assert_eq!(store.pool.status().available, 4);

            // All 4 idle sockets now hang forever on `Q ""`. One `check_and_record` call MUST
            // probe-discard all 4 zombies inside `deadpool`'s recycle loop and succeed on fresh
            // Connection #5 within `query_timeout`!
            assert!(store.check_and_record("task-storm", &digest, None).await?);
            assert_eq!(accepted.load(Ordering::SeqCst), 5);
            assert_eq!(empty_probes.load(Ordering::SeqCst), 4);
            assert_eq!(write_queries.load(Ordering::SeqCst), 1);
            assert_eq!(
                store.pool.status().size,
                1,
                "all 4 zombie sockets must be discarded, leaving only fresh healthy connection #5"
            );
            drop(store);
            for t in server.await.unwrap() {
                t.abort();
            }
        }

        // C. Pre-write `BEGIN` failures on a recycled connection (EOF drop, silent hang, and
        //    Postgres `57P01` admin shutdown) MUST discard the broken socket and retry ONCE!
        for script in [
            ConnScript::DropOnSecondBegin,
            ConnScript::HangOnSecondBegin,
            ConnScript::AdminShutdownOnSecondBegin,
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_millis(800), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let mut tasks = Vec::new();
                for s in [script, ConnScript::Healthy] {
                    let (sock, _) = listener.accept().await.unwrap();
                    acc_s.fetch_add(1, Ordering::SeqCst);
                    tasks.push(tokio::spawn(serve_conn(
                        sock,
                        s,
                        Arc::clone(&ep_s),
                        Arc::clone(&wq_s),
                    )));
                }
                tasks
            });

            // Warm Conn 1 cleanly so the next call gets a recycled connection.
            assert!(store.contains("warm-c", &digest).await?);
            assert_eq!(store.pool.status().size, 1);

            // Conn 1 passes `Q ""` then fails on `BEGIN`; MUST retry once on fresh Conn 2.
            assert!(store.check_and_record("task-c", &digest, None).await?);
            assert_eq!(accepted.load(Ordering::SeqCst), 2);
            assert_eq!(write_queries.load(Ordering::SeqCst), 1);
            assert_eq!(store.pool.status().size, 1);
            drop(store);
            for t in server.await.unwrap() {
                t.abort();
            }
        }

        // D. Read-only `health_check` and `contains` recover cleanly when a recycled socket drops
        //    mid-read-only query.
        for use_health_check in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_secs(2), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let mut tasks = Vec::new();
                for s in [ConnScript::DropOnSecondSelect, ConnScript::Healthy] {
                    let (sock, _) = listener.accept().await.unwrap();
                    acc_s.fetch_add(1, Ordering::SeqCst);
                    tasks.push(tokio::spawn(serve_conn(
                        sock,
                        s,
                        Arc::clone(&ep_s),
                        Arc::clone(&wq_s),
                    )));
                }
                tasks
            });

            store.health_check().await?;
            if use_health_check {
                store.health_check().await?;
            } else {
                assert!(store.contains("task-d", &digest).await?);
            }
            assert_eq!(accepted.load(Ordering::SeqCst), 2);
            assert_eq!(store.pool.status().size, 1);
            drop(store);
            for t in server.await.unwrap() {
                t.abort();
            }
        }

        // E1. SECURITY INVARIANT: Quota error (`P0001 / NOLDOR_QUOTA_EXCEEDED`) MUST NEVER retry!
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_secs(2), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let (sock, _) = listener.accept().await.unwrap();
                acc_s.fetch_add(1, Ordering::SeqCst);
                serve_conn(sock, ConnScript::QuotaExceededOnWrite, ep_s, wq_s).await;
            });

            let err = store
                .check_and_record("task-quota", &digest, Some(&digest))
                .await
                .expect_err("quota exceeded must fail closed");
            assert!(
                format!("{err:#}").contains("per-account task capacity reached"),
                "unexpected quota error: {err:#}"
            );
            assert_eq!(accepted.load(Ordering::SeqCst), 1, "quota error must never retry");
            assert_eq!(write_queries.load(Ordering::SeqCst), 1);
            assert_eq!(
                store.pool.status().size,
                1,
                "cleanly rolled-back quota connection returns to pool"
            );
            drop(store);
            server.await.unwrap();
        }

        // E2. SECURITY INVARIANT: Transport drop AFTER `CHECK_AND_RECORD_SQL` is sent MUST NEVER
        //     retry (fail closed and discard connection)!
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_secs(2), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let (sock, _) = listener.accept().await.unwrap();
                acc_s.fetch_add(1, Ordering::SeqCst);
                serve_conn(sock, ConnScript::DropOnWriteQuery, ep_s, wq_s).await;
            });

            assert!(
                store
                    .check_and_record("task-post-write-drop", &digest, None)
                    .await
                    .is_err()
            );
            assert_eq!(
                accepted.load(Ordering::SeqCst),
                1,
                "post-write transport drop must NEVER retry"
            );
            assert_eq!(write_queries.load(Ordering::SeqCst), 1);
            assert_eq!(store.pool.status().size, 0);
            drop(store);
            server.await.unwrap();
        }

        // E3. Bounded retry invariant: when BOTH initial attempt and retry fail on `BEGIN`, fail
        //     closed after at most 2 connections (no infinite retry loop).
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_secs(2), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let write_queries = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s, wq_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&write_queries),
            );
            let server = tokio::spawn(async move {
                let mut tasks = Vec::new();
                for _ in 0..2 {
                    let (sock, _) = listener.accept().await.unwrap();
                    acc_s.fetch_add(1, Ordering::SeqCst);
                    tasks.push(tokio::spawn(serve_conn(
                        sock,
                        ConnScript::DropOnFirstBegin,
                        Arc::clone(&ep_s),
                        Arc::clone(&wq_s),
                    )));
                }
                tasks
            });

            assert!(
                store
                    .check_and_record("task-double-fail", &digest, None)
                    .await
                    .is_err()
            );
            assert_eq!(
                accepted.load(Ordering::SeqCst),
                2,
                "pre-write retry must be strictly bounded to 1 retry (2 total connections)"
            );
            assert_eq!(write_queries.load(Ordering::SeqCst), 0);
            assert_eq!(store.pool.status().size, 0);
            drop(store);
            for t in server.await.unwrap() {
                t.abort();
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn postgres_transient_failures_do_not_evict_healthy_idle_connections() -> Result<()> {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            sync::Notify,
        };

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

        #[derive(Clone)]
        enum Mode {
            Healthy,
            HangOnFirstBegin,
            HangOnStartup(Arc<Notify>),
        }

        async fn serve(
            mut sock: tokio::net::TcpStream,
            mode: Mode,
            empty_probes: Arc<AtomicUsize>,
        ) {
            if let Mode::HangOnStartup(notify) = mode {
                notify.notify_one();
                tokio::time::sleep(Duration::from_secs(5)).await;
                return;
            }
            if pg_handshake(&mut sock).await.is_err() {
                return;
            }
            let mut in_tx = false;
            let mut pending: Option<String> = None;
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
                        if sql.is_empty() {
                            empty_probes.fetch_add(1, Ordering::SeqCst);
                            let _ = write_pg_msg(&mut sock, b'I', &[]).await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"I").await;
                            continue;
                        }
                        let upper = sql.to_ascii_uppercase();
                        if upper.starts_with("BEGIN") || upper.starts_with("START TRANSACTION") {
                            if matches!(mode, Mode::HangOnFirstBegin) {
                                tokio::time::sleep(Duration::from_secs(5)).await;
                                break;
                            }
                            in_tx = true;
                            let _ = write_pg_msg(&mut sock, b'C', b"BEGIN\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"T").await;
                        } else if upper.starts_with("COMMIT") {
                            in_tx = false;
                            let _ = write_pg_msg(&mut sock, b'C', b"COMMIT\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"I").await;
                        } else if upper.starts_with("ROLLBACK") {
                            in_tx = false;
                            let _ = write_pg_msg(&mut sock, b'C', b"ROLLBACK\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', b"I").await;
                        } else {
                            let _ = write_pg_msg(&mut sock, b'C', b"SET\0").await;
                            let _ = write_pg_msg(&mut sock, b'Z', if in_tx { b"T" } else { b"I" })
                                .await;
                        }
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
                                let _ = send_text_cols(&mut sock, &[b"local", b"on"]).await;
                            } else {
                                let _ = send_text_cols(&mut sock, &[b"inserted"]).await;
                            }
                        }
                    }
                    b'X' => break,
                    _ => {}
                }
            }
        }

        fn make_store(
            addr: std::net::SocketAddr,
            max_conns: usize,
            query_timeout: Duration,
            digest: &str,
        ) -> Result<PostgresNullifierStore> {
            let mut cfg = config(&format!("postgres://fixture@{addr}/fixture?sslmode=disable"));
            cfg.allow_insecure_tls = true;
            cfg.max_conns = max_conns;
            cfg.query_timeout = query_timeout;
            let binding = cluster("ep-keep-idle", digest);
            let (domain, _) = domain_and_epoch(&binding)?;
            Ok(PostgresNullifierStore {
                pool: cfg.pool()?,
                binding,
                domain,
                max_account_tasks: 2,
                query_timeout,
            })
        }

        let digest = "bb".repeat(48);

        // 1. Setup timeout on a single recycled connection discards ONLY that broken client and
        //    keeps other healthy idle connections alive for immediate reuse (no reconnect burst).
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = make_store(addr, 2, Duration::from_millis(800), &digest)?;
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let (acc_s, ep_s) = (Arc::clone(&accepted), Arc::clone(&empty_probes));
            let server = tokio::spawn(async move {
                let mut tasks = tokio::task::JoinSet::new();
                loop {
                    let Ok((sock, _)) = listener.accept().await else {
                        break;
                    };
                    let idx = acc_s.fetch_add(1, Ordering::SeqCst);
                    let mode = match idx {
                        0 => Mode::Healthy,
                        1 => Mode::HangOnFirstBegin,
                        _ => Mode::Healthy,
                    };
                    tasks.spawn(serve(sock, mode, Arc::clone(&ep_s)));
                }
            });

            // Open Conn 1 (healthy) and Conn 2 (hangs on BEGIN); drop Conn 1 then Conn 2 so LIFO
            // hands out Conn 2 first while Conn 1 stays idle in the pool.
            let c1 = store.pool.get().await?;
            let c2 = store.pool.get().await?;
            drop(c1);
            drop(c2);
            assert_eq!(store.pool.status().size, 2);
            assert_eq!(store.pool.status().available, 2);

            assert!(store.check_and_record("task-keep-idle-1", &digest, None).await?);
            assert_eq!(
                accepted.load(Ordering::SeqCst),
                2,
                "healthy idle Conn 1 must be reused on retry instead of evicted and re-dialed"
            );
            assert_eq!(
                empty_probes.load(Ordering::SeqCst),
                2,
                "both Conn 2 (before BEGIN hang) and healthy idle Conn 1 must be verified"
            );
            assert_eq!(store.pool.status().size, 1);
            assert_eq!(store.pool.status().available, 1);
            drop(store);
            server.abort();
        }

        // 2. A concurrent `create` checkout timeout under transient load MUST NOT evict
        //    unrelated healthy idle connections returned by other requests.
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let store = Arc::new(make_store(addr, 3, Duration::from_millis(250), &digest)?);
            let accepted = Arc::new(AtomicUsize::new(0));
            let empty_probes = Arc::new(AtomicUsize::new(0));
            let conn3_accepted = Arc::new(Notify::new());
            let (acc_s, ep_s, notify_s) = (
                Arc::clone(&accepted),
                Arc::clone(&empty_probes),
                Arc::clone(&conn3_accepted),
            );
            let server = tokio::spawn(async move {
                let mut tasks = tokio::task::JoinSet::new();
                loop {
                    let Ok((sock, _)) = listener.accept().await else {
                        break;
                    };
                    let idx = acc_s.fetch_add(1, Ordering::SeqCst);
                    let mode = match idx {
                        0 | 1 => Mode::Healthy,
                        2 => Mode::HangOnStartup(Arc::clone(&notify_s)),
                        _ => Mode::Healthy,
                    };
                    tasks.spawn(serve(sock, mode, Arc::clone(&ep_s)));
                }
            });

            // Hold healthy Conn 1 and Conn 2 checked out while a third request enters `try_create`
            // for Conn 3.
            let c1 = store.pool.get().await?;
            let c2 = store.pool.get().await?;
            let store_waiter = Arc::clone(&store);
            let digest_waiter = digest.clone();
            let slow_create = tokio::spawn(async move {
                store_waiter
                    .contains("task-slow-create", &digest_waiter)
                    .await
            });
            conn3_accepted.notified().await;

            // Return both healthy connections to the idle pool BEFORE the slow `create` times out.
            drop((c1, c2));
            assert_eq!(store.pool.status().size, 2);
            assert_eq!(store.pool.status().available, 1);

            let err = slow_create
                .await
                .unwrap()
                .expect_err("stalled connection create must time out");
            assert!(
                format!("{err:#}").contains("timed out"),
                "unexpected create timeout error: {err:#}"
            );
            assert_eq!(
                store.pool.status().size,
                2,
                "slow create timeout MUST NOT evict healthy idle connections"
            );
            assert_eq!(store.pool.status().available, 2);

            // Next write reuses a healthy idle connection with zero new TCP connections opened.
            assert!(store.check_and_record("task-keep-idle-2", &digest, None).await?);
            assert_eq!(
                accepted.load(Ordering::SeqCst),
                3,
                "healthy idle connections must survive slow create timeout without reconnect"
            );
            assert_eq!(
                empty_probes.load(Ordering::SeqCst),
                1,
                "an existing healthy idle connection must be recycled"
            );
            assert_eq!(store.pool.status().size, 2);
            assert_eq!(store.pool.status().available, 2);
            drop(store);
            server.abort();
        }

        Ok(())
    }
}
