//! Ephemeral clean workspace isolation and fail-closed pre-transmission PII guard
//! for `noldor` (`noldor run` launcher + `noldor relay` sanitizer).
//!
//! Ensures personal files (`CLAUDE.md`, `AGENTS.md`, `instructions.md`, `history.jsonl`,
//! `.claude.json` profile metadata, local `/Users/<user>` paths, git history) and
//! persistent account/device tracking identifiers (`userEmail`, `device_id`, `account_uuid`,
//! `x-codex-installation-id`) never leak into attested transcripts or reach the Verifier.

use std::{
    collections::BTreeMap,
    fmt, fs,
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    str::FromStr,
    sync::OnceLock,
};

#[cfg(unix)]
use std::os::unix::fs::{
    DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _,
};

use anyhow::{Context, Result, bail};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zeroize::{Zeroize as _, Zeroizing};

/// Maximum size (4 MiB) for copied or inspected credential files (`auth.json`,
/// `.credentials.json`, `oauth_creds.json`, `google_accounts.json`).
const MAX_CREDENTIAL_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum size (16 MiB) for local profile metadata files inspected for PII hints (`.claude.json`).
const MAX_PII_HINT_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum decompressed request body size (64 MiB) enforced during `zstd`/`gzip` decoding
/// to protect the relay against decompression bombs.
const MAX_DECOMPRESSED_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of stacked non-identity `Content-Encoding` decompression layers.
const MAX_CONTENT_ENCODING_LAYERS: usize = 4;

/// Maximum number of concatenated gzip members allowed in one request body.
const MAX_GZIP_MEMBERS: usize = 1024;

/// Maximum total DEFLATE blocks allowed per gzip member.
const MAX_DEFLATE_BLOCKS: usize = 1_000_000;

/// Maximum empty (zero-output) DEFLATE blocks allowed per gzip member.
/// Mirrors `src/http.rs` so long `Z_SYNC_FLUSH` streaming bodies pass local checks
/// while still bounding empty-block deflate bombs.
const MAX_EMPTY_DEFLATE_BLOCKS: usize = 262_144;

/// Maximum recursion depth when unwrapping stringified JSON inside metadata/audit passes.
const MAX_STRINGIFIED_JSON_DEPTH: usize = 4;

/// Zstd frame magic number (`0xFD2FB528` little-endian).
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// Gzip RFC 1952 magic bytes.
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Default replacement prefix for personal `$HOME` paths in `PiiMode::Scrub`.
const SANITIZED_WORKSPACE_PREFIX: &str = "/workspace";

/// Minimal onboarding-only `.claude.json` written into isolated `claude_home` directories
/// (contains ZERO `emailAddress`, `userID`, `accountUuid`, `projects`, or personal history).
const MINIMAL_CLAUDE_JSON: &str = "{\"hasCompletedOnboarding\":true}\n";

// ============================================================================
// 1. Ephemeral Clean Workspace (`CleanWorkspace`)
// ============================================================================

/// Ephemeral isolated workspace for launching `claude`, `codex`, or `agy` under `noldor run`.
///
/// Creates a private `0o700` temporary root directory containing an empty `0o700` `workdir/`
/// (zero personal files, zero `CLAUDE.md`, zero `AGENTS.md`, zero `.git`).
///
/// On [`Drop`], any copied credential files strictly inside `root` are best-effort wiped
/// with zeros before unlinking, and `root` is recursively removed unless `keep_on_drop` is set.
#[derive(Debug)]
pub struct CleanWorkspace {
    root: PathBuf,
    workdir: PathBuf,
    codex_home: Option<PathBuf>,
    claude_home: Option<PathBuf>,
    cert_dir: Option<PathBuf>,
    keep_on_drop: bool,
}

impl CleanWorkspace {
    /// Creates an empty isolated workspace without preparing Codex, Claude, or Antigravity
    /// subdirectories.
    pub fn prepare_empty() -> Result<Self> {
        let (root, workdir) = create_isolated_root()?;
        Ok(Self {
            root,
            workdir,
            codex_home: None,
            claude_home: None,
            cert_dir: None,
            keep_on_drop: false,
        })
    }

    /// Prepares an isolated workspace for Codex CLI (`codex exec`).
    ///
    /// - Creates `codex_home/` (`0o700`) inside the ephemeral sandbox root.
    /// - Copies **only** `auth.json` (`0o600`) from `source_codex_home` (defaulting to
    ///   `$CODEX_HOME` or `$HOME/.codex`) — **never** copies `AGENTS.md`, `instructions.md`,
    ///   `history.jsonl`, `sessions/`, `skills/`, or user `config.toml`.
    /// - Writes a clean minimal `config.toml` (`0o600`) pointing Codex to `relay_base_url`
    ///   with analytics, history persistence, feedback, and update checks disabled.
    pub fn prepare_codex(
        source_codex_home: Option<&Path>,
        relay_base_url: &str,
    ) -> Result<Self> {
        validate_relay_base_url(relay_base_url)?;

        let src_dir = resolve_codex_source_dir(source_codex_home)?;
        let mut ws = Self::prepare_empty()?;

        let codex_home = ws.root.join("codex_home");
        create_private_dir(&codex_home)
            .with_context(|| format!("create isolated codex_home at {}", codex_home.display()))?;
        ws.codex_home = Some(codex_home.clone());

        let src_auth = src_dir.join("auth.json");
        if src_auth.is_file() {
            copy_private_file(&src_auth, &codex_home.join("auth.json")).with_context(|| {
                format!(
                    "copy Codex auth.json from {} into isolated sandbox",
                    src_auth.display()
                )
            })?;
        } else if !env_var_non_empty("OPENAI_API_KEY") {
            bail!(
                "Codex auth.json not found at {} (and OPENAI_API_KEY is not set)",
                src_auth.display()
            );
        }

        let escaped_url = serde_json::to_string(relay_base_url)
            .context("escape relay_base_url for Codex config.toml")?;
        let config_toml = format!(
            "# Minimal isolated Codex config generated by noldor sandbox.\n\
             openai_base_url = {escaped_url}\n\
             check_for_update_on_startup = false\n\
             \n\
             [analytics]\n\
             enabled = false\n\
             \n\
             [history]\n\
             persistence = \"none\"\n\
             \n\
             [feedback]\n\
             enabled = false\n"
        );
        write_private_file(&codex_home.join("config.toml"), config_toml.as_bytes())
            .context("write minimal Codex config.toml")?;

        Ok(ws)
    }

    /// Prepares an isolated workspace for Claude Code (`claude`).
    ///
    /// - Always creates a clean empty `workdir/` (`0o700`).
    /// - **File-based OAuth mode** (Linux or any `source_claude_config_dir` containing
    ///   `.credentials.json`): creates an isolated `claude_home/` (`0o700`) inside the
    ///   ephemeral sandbox containing **only** `.credentials.json` (`0o600`) and a minimal
    ///   `.claude.json` (`{"hasCompletedOnboarding":true}`, `0o600`) — zero `emailAddress`,
    ///   zero `userID`, zero `accountUuid`, zero `projects`, zero `CLAUDE.md`.
    /// - **macOS Keychain mode** (no `.credentials.json` in `source_claude_config_dir`):
    ///   records `source_claude_config_dir` (when explicitly provided or set via
    ///   `CLAUDE_CONFIG_DIR`) so the launcher can reuse Keychain credentials while running
    ///   in the empty `workdir/` with `--setting-sources ""`, `--disable-slash-commands`,
    ///   `--no-session-persistence`, and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`
    ///   (and relying on the relay's [`PiiGuard`] to scrub `# userEmail`, `device_id`,
    ///   `account_uuid`, and block any `CLAUDE.md` leakage).
    pub fn prepare_claude(source_claude_config_dir: Option<&Path>) -> Result<Self> {
        let mut ws = Self::prepare_empty()?;

        let explicit_dir = source_claude_config_dir.map(Path::to_path_buf);
        let env_dir = std::env::var_os("CLAUDE_CONFIG_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let default_dir = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|h| PathBuf::from(h).join(".claude"));

        let candidate_dir = explicit_dir
            .clone()
            .or_else(|| env_dir.clone())
            .or(default_dir);

        if let Some(src_creds) = candidate_dir
            .as_ref()
            .map(|d| d.join(".credentials.json"))
            .filter(|p| p.is_file())
        {
            let claude_home = ws.root.join("claude_home");
            create_private_dir(&claude_home).with_context(|| {
                format!("create isolated claude_home at {}", claude_home.display())
            })?;
            copy_minimized_claude_credentials(&src_creds, &claude_home.join(".credentials.json"))
                .with_context(|| {
                    format!(
                        "copy minimized Claude .credentials.json from {} into isolated sandbox",
                        src_creds.display()
                    )
                })?;
            write_private_file(
                &claude_home.join(".claude.json"),
                MINIMAL_CLAUDE_JSON.as_bytes(),
            )
            .context("write minimal isolated .claude.json")?;
            ws.claude_home = Some(claude_home);
        } else {
            // macOS Keychain mode: preserve explicit `source_claude_config_dir` (or active
            // `CLAUDE_CONFIG_DIR`) so Claude Code resolves the matching Keychain service entry.
            // If neither was set, keep `None` so macOS default Keychain lookup stays intact.
            ws.claude_home = explicit_dir.or(env_dir);
        }

        Ok(ws)
    }

    /// Prepares an isolated workspace for Antigravity CLI (`agy`).
    ///
    /// - Creates a clean empty `workdir/` (`0o700`) inside the ephemeral sandbox root so
    ///   workspace `AGENTS.md` / `CLAUDE.md` / repository files never leak.
    /// - Creates a private `certs/` (`0o700`) directory inside `root` for the ephemeral
    ///   loopback CA bundle (`ca-bundle.pem`).
    /// - Prepares an isolated `fake_home/` (`0o700`) inside `root` containing **only** the
    ///   minimal OAuth/Keychain bootstrap artifacts needed by `agy` (e.g., macOS
    ///   `Library/Application Support/Antigravity/credential-user-scope` + symlink to
    ///   `Library/Keychains`, or file-based `.gemini/oauth_creds.json` /
    ///   `credential-user-scope` on Linux) — never copying personal `~/.gemini/GEMINI.md`,
    ///   `mcp_config.json`, `config.json`, skills, hooks, or conversation history.
    pub fn prepare_agy() -> Result<Self> {
        let mut ws = Self::prepare_empty()?;

        let certs_dir = ws.root.join("certs");
        create_private_dir(&certs_dir)
            .with_context(|| format!("create isolated certs dir at {}", certs_dir.display()))?;
        ws.cert_dir = Some(certs_dir);

        let fake_home = ws.root.join("fake_home");
        create_private_dir(&fake_home)
            .with_context(|| format!("create isolated agy fake_home at {}", fake_home.display()))?;
        let xdg_config = ws.root.join("xdg_config");
        create_private_dir(&xdg_config)
            .with_context(|| format!("create isolated agy xdg_config at {}", xdg_config.display()))?;

        let real_home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let real_xdg_config = std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        stage_minimal_agy_auth(
            real_home.as_deref(),
            real_xdg_config.as_deref(),
            &fake_home,
            &xdg_config,
        )?;

        Ok(ws)
    }

    /// Root temporary sandbox directory (`0o700`).
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Clean empty working directory (`0o700`) for running child CLIs.
    pub fn workdir(&self) -> &Path {
        &self.workdir
    }

    /// Isolated `CODEX_HOME` directory if prepared for Codex.
    pub fn codex_home(&self) -> Option<&Path> {
        self.codex_home.as_deref()
    }

    /// `CLAUDE_CONFIG_DIR` to pass to Claude Code (either isolated inside `root` for
    /// file-based OAuth, or the recorded source dir for macOS Keychain mode).
    pub fn claude_home(&self) -> Option<&Path> {
        self.claude_home.as_deref()
    }

    /// Isolated `certs/` directory (`0o700`) inside `root` if prepared for Antigravity (`agy`).
    pub fn cert_dir(&self) -> Option<&Path> {
        self.cert_dir.as_deref()
    }

    /// Private temporary directory (`<root>/tmp`, `0o700`) for child process `TMPDIR`.
    pub fn workspace_temp_dir(&self) -> PathBuf {
        let dir = self.root.join("tmp");
        ensure_private_dir_if_missing(&dir);
        dir
    }

    /// Returns `true` if `claude_home` is a freshly isolated directory inside `self.root`
    /// (file-based `.credentials.json` mode) rather than a host Keychain config directory.
    pub fn is_claude_isolated(&self) -> bool {
        self.claude_home
            .as_ref()
            .is_some_and(|p| p.starts_with(&self.root))
    }

    /// Configures whether the ephemeral sandbox root is preserved on drop (for debugging).
    pub fn keep_on_drop(mut self, keep: bool) -> Self {
        self.keep_on_drop = keep;
        self
    }

    /// Updates whether the ephemeral sandbox root is preserved on drop.
    pub fn set_keep_on_drop(&mut self, keep: bool) {
        self.keep_on_drop = keep;
    }
}

fn is_real_non_symlink_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| {
        let ft = meta.file_type();
        !ft.is_symlink() && ft.is_dir()
    })
}

impl Drop for CleanWorkspace {
    fn drop(&mut self) {
        if self.keep_on_drop {
            return;
        }
        // Unlink the macOS `Library/Keychains` symlink FIRST (verifying `fake_home` and
        // `fake_home/Library` are real non-symlink directories so a compromised child cannot
        // redirect `remove_file` outside `self.root`) before wiping regular files and
        // recursively deleting `self.root`.
        let fake_home = self.root.join("fake_home");
        let fake_library = fake_home.join("Library");
        if is_real_non_symlink_dir(&fake_home) && is_real_non_symlink_dir(&fake_library) {
            let keychains_link = fake_library.join("Keychains");
            if fs::symlink_metadata(&keychains_link)
                .is_ok_and(|meta| meta.file_type().is_symlink())
            {
                let _ = fs::remove_file(&keychains_link);
            }
        }
        // Best-effort zero-overwrite of ALL regular files inside isolated credential and
        // runtime state dirs strictly inside `self.root` before recursively deleting `self.root`.
        for subdir in [
            "codex_home",
            "claude_home",
            "fake_home",
            "xdg_config",
            "xdg_data",
            "xdg_state",
            "xdg_cache",
            "tmp",
        ] {
            best_effort_wipe_dir_files(&self.root.join(subdir), 0);
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn resolve_codex_source_dir(source_codex_home: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = source_codex_home {
        return Ok(dir.to_path_buf());
    }
    if let Some(env_dir) = std::env::var_os("CODEX_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(env_dir));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home).join(".codex"));
    }
    bail!("cannot locate Codex home: pass source_codex_home or set CODEX_HOME / HOME")
}

fn validate_relay_base_url(relay_base_url: &str) -> Result<()> {
    let trimmed = relay_base_url.trim();
    if trimmed.is_empty() {
        bail!("relay_base_url must not be empty");
    }
    if trimmed.chars().any(|c| c.is_control()) {
        bail!("relay_base_url must not contain control characters");
    }
    Ok(())
}

fn is_path_inside_home(candidate: &Path, home: &Path) -> bool {
    if home.as_os_str().is_empty() || home == Path::new("/") {
        return false;
    }
    if candidate.starts_with(home) {
        return true;
    }
    if let (Ok(canon_cand), Ok(canon_home)) = (fs::canonicalize(candidate), fs::canonicalize(home))
    {
        if canon_home != Path::new("/") && canon_cand.starts_with(&canon_home) {
            return true;
        }
    }
    false
}

fn select_isolated_temp_bases() -> Vec<PathBuf> {
    let default_tmp = std::env::temp_dir();
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let mut bases = Vec::with_capacity(2);
    // On Unix, prefer neutral `/tmp` first (eliminating macOS `/private/var/folders/<user-hash>/T/`
    // per-user temp hashes) unless `/tmp` somehow resolves inside `$HOME`.
    #[cfg(unix)]
    {
        let sys_tmp = PathBuf::from("/tmp");
        let inside_home = home
            .as_ref()
            .is_some_and(|home_dir| is_path_inside_home(&sys_tmp, home_dir));
        if sys_tmp.is_dir() && !inside_home {
            bases.push(sys_tmp);
        }
    }
    if !bases.iter().any(|b| b == &default_tmp) {
        bases.push(default_tmp);
    }
    bases
}

fn create_isolated_root() -> Result<(PathBuf, PathBuf)> {
    let bases = select_isolated_temp_bases();
    let mut last_err: Option<anyhow::Error> = None;

    for base_tmp in bases {
        for _ in 0..16 {
            let suffix = random_hex(8);
            let root = base_tmp.join(format!("w-{suffix}"));
            match create_private_dir_raw(&root) {
                Ok(()) => {
                    let workdir = root.join("workdir");
                    if let Err(err) = create_private_dir(&workdir) {
                        let _ = fs::remove_dir_all(&root);
                        return Err(err).with_context(|| {
                            format!("create clean workdir at {}", workdir.display())
                        });
                    }
                    return Ok((root, workdir));
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    last_err = Some(anyhow::Error::new(err).context(format!(
                        "create isolated sandbox root at {}",
                        root.display()
                    )));
                    break;
                }
            }
        }
    }

    if let Some(err) = last_err {
        return Err(err);
    }
    bail!("failed to allocate unique sandbox temp directory after 16 attempts")
}

fn create_private_dir(path: &Path) -> Result<()> {
    create_private_dir_raw(path)
        .with_context(|| format!("create private directory {}", path.display()))
}

fn create_private_dir_raw(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        fs::DirBuilder::new().mode(0o700).create(path)?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)?;
    }
    Ok(())
}

fn ensure_private_dir_if_missing(path: &Path) {
    if !path.exists() {
        let _ = create_private_dir_raw(path);
    }
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts
        .open(path)
        .with_context(|| format!("create private file {}", path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("write private file {}", path.display()))?;
    file.flush()
        .with_context(|| format!("flush private file {}", path.display()))?;
    #[cfg(unix)]
    {
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .with_context(|| format!("chmod 0600 {}", path.display()))?;
    }
    Ok(())
}

/// Safely reads a regular file (never following symlinks or blocking on FIFOs/devices)
/// up to `max_bytes` into a zeroizing buffer, verifying `symlink_metadata`, `O_NOFOLLOW | O_NONBLOCK`,
/// post-open `fstat`, `u64` length cap, and bounded `take(max_bytes + 1)`.
fn read_bounded_regular_file_nofollow_zeroizing(
    path: &Path,
    max_bytes: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("stat file {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!(
            "refusing to read non-regular file or symlink {}",
            path.display()
        );
    }
    let max_u64 = max_bytes as u64;
    if meta.len() > max_u64 {
        bail!(
            "file {} exceeds maximum allowed size ({} > {} bytes)",
            path.display(),
            meta.len(),
            max_bytes
        );
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("open file {}", path.display()))?;
    let fmeta = file
        .metadata()
        .with_context(|| format!("fstat file {}", path.display()))?;
    if !fmeta.file_type().is_file() {
        bail!("refusing to read non-regular file {}", path.display());
    }
    if fmeta.len() > max_u64 {
        bail!(
            "file {} exceeds maximum allowed size ({} > {} bytes)",
            path.display(),
            fmeta.len(),
            max_bytes
        );
    }
    let mut buf = Zeroizing::new(Vec::new());
    file.take(max_u64.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("read file {}", path.display()))?;
    if buf.len() > max_bytes {
        bail!(
            "file {} exceeded maximum allowed size ({} bytes) while reading",
            path.display(),
            max_bytes
        );
    }
    Ok(buf)
}

fn zeroize_json_value(val: &mut Value) {
    match val {
        Value::String(s) => s.zeroize(),
        Value::Array(items) => {
            for item in items {
                zeroize_json_value(item);
            }
        }
        Value::Object(map) => {
            let taken = std::mem::take(map);
            for (mut k, mut v) in taken {
                k.zeroize();
                zeroize_json_value(&mut v);
            }
        }
        _ => {}
    }
}

struct ZeroizingJsonValue(Value);

impl Drop for ZeroizingJsonValue {
    fn drop(&mut self) {
        zeroize_json_value(&mut self.0);
    }
}

fn copy_private_file(src: &Path, dst: &Path) -> Result<()> {
    let data = read_bounded_regular_file_nofollow_zeroizing(src, MAX_CREDENTIAL_FILE_BYTES)
        .with_context(|| format!("read credential file {}", src.display()))?;
    write_private_file(dst, &data)
}

fn ensure_private_dir_chain(base: &Path, rel_components: &[&str]) -> Result<PathBuf> {
    let mut cur = base.to_path_buf();
    for comp in rel_components {
        cur.push(comp);
        if !cur.exists() {
            create_private_dir(&cur)?;
        }
    }
    Ok(cur)
}

fn copy_optional_private_regular_file_bounded(
    src: &Path,
    dst: &Path,
    max_bytes: usize,
) -> Result<bool> {
    let meta = match fs::symlink_metadata(src) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(err).with_context(|| format!("stat auth file {}", src.display()));
        }
    };
    if !meta.file_type().is_file() {
        return Ok(false);
    }
    let buf = read_bounded_regular_file_nofollow_zeroizing(src, max_bytes)
        .with_context(|| format!("read auth file {}", src.display()))?;
    write_private_file(dst, &buf)?;
    Ok(true)
}

/// Stages ONLY the minimal credential bootstrap artifacts required for `agy` to authenticate
/// inside an isolated `fake_home` / `xdg_config` sandbox — never copying `GEMINI.md`,
/// `mcp_config.json`, `settings.json`, skills, hooks, or conversation history.
fn stage_minimal_agy_auth(
    real_home: Option<&Path>,
    real_xdg_config: Option<&Path>,
    fake_home: &Path,
    xdg_config: &Path,
) -> Result<()> {
    let Some(home) = real_home else {
        return Ok(());
    };

    #[cfg(target_os = "macos")]
    {
        let _ = real_xdg_config;
        let _ = xdg_config;
        let src_scope = home
            .join("Library")
            .join("Application Support")
            .join("Antigravity")
            .join("credential-user-scope");
        if fs::symlink_metadata(&src_scope).is_ok_and(|m| m.file_type().is_file()) {
            let dst_dir = ensure_private_dir_chain(
                fake_home,
                &["Library", "Application Support", "Antigravity"],
            )?;
            let _ = copy_optional_private_regular_file_bounded(
                &src_scope,
                &dst_dir.join("credential-user-scope"),
                64 * 1024,
            )?;
        }

        let src_keychains = home.join("Library").join("Keychains");
        if fs::metadata(&src_keychains).is_ok_and(|m| m.is_dir()) {
            let lib_dir = ensure_private_dir_chain(fake_home, &["Library"])?;
            let link_path = lib_dir.join("Keychains");
            if fs::symlink_metadata(&link_path).is_err() {
                std::os::unix::fs::symlink(&src_keychains, &link_path).with_context(|| {
                    format!(
                        "symlink macOS Keychains dir into isolated agy fake_home at {}",
                        link_path.display()
                    )
                })?;
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        let scope_candidates = [
            real_xdg_config.map(|p| p.join("Antigravity").join("credential-user-scope")),
            Some(
                home.join(".config")
                    .join("Antigravity")
                    .join("credential-user-scope"),
            ),
        ];
        for src_scope in scope_candidates.into_iter().flatten() {
            if fs::symlink_metadata(&src_scope).is_ok_and(|m| m.file_type().is_file()) {
                let dst_xdg = ensure_private_dir_chain(xdg_config, &["Antigravity"])?;
                let _ = copy_optional_private_regular_file_bounded(
                    &src_scope,
                    &dst_xdg.join("credential-user-scope"),
                    64 * 1024,
                )?;
                let dst_cfg = ensure_private_dir_chain(fake_home, &[".config", "Antigravity"])?;
                let _ = copy_optional_private_regular_file_bounded(
                    &src_scope,
                    &dst_cfg.join("credential-user-scope"),
                    64 * 1024,
                )?;
                break;
            }
        }
    }

    // Also support file-based Gemini OAuth credentials when present, copying strictly the
    // credential files and never `GEMINI.md`, `config/`, `antigravity/`, or `antigravity-cli/`.
    for (name, limit) in [
        ("oauth_creds.json", 1024 * 1024usize),
        ("google_accounts.json", 256 * 1024usize),
    ] {
        let src = home.join(".gemini").join(name);
        if fs::symlink_metadata(&src).is_ok_and(|m| m.file_type().is_file()) {
            let dst_dir = ensure_private_dir_chain(fake_home, &[".gemini"])?;
            let _ = copy_optional_private_regular_file_bounded(&src, &dst_dir.join(name), limit)?;
        }
    }

    Ok(())
}

/// Copies Claude Code `.credentials.json` while retaining ONLY the `claudeAiOauth` key
/// (stripping `mcpOAuth` third-party MCP server tokens and any extraneous keys).
/// Fails closed if the source file is not a bounded regular JSON object; recursively zeroizes
/// all parsed/minimized JSON strings and keys on drop.
fn copy_minimized_claude_credentials(src: &Path, dst: &Path) -> Result<()> {
    let raw = read_bounded_regular_file_nofollow_zeroizing(src, MAX_CREDENTIAL_FILE_BYTES)
        .with_context(|| format!("read Claude credentials at {}", src.display()))?;
    let mut parsed = ZeroizingJsonValue(
        serde_json::from_slice::<Value>(&raw)
            .with_context(|| format!("parse Claude credentials JSON at {}", src.display()))?,
    );
    let Some(obj) = parsed.0.as_object_mut() else {
        bail!(
            "Claude credentials file {} must contain a top-level JSON object",
            src.display()
        );
    };
    let mut minimized_map = serde_json::Map::new();
    if let Some(oauth) = obj.remove("claudeAiOauth") {
        minimized_map.insert("claudeAiOauth".to_string(), oauth);
    }
    let minimized = ZeroizingJsonValue(Value::Object(minimized_map));
    let encoded = Zeroizing::new(
        serde_json::to_vec(&minimized.0)
            .context("serialize minimized Claude credentials JSON")?,
    );
    write_private_file(dst, &encoded)
}

fn best_effort_wipe_dir_files(dir: &Path, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(entry_meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if entry_meta.file_type().is_file() {
            best_effort_wipe_file(&path);
        } else if !entry_meta.file_type().is_symlink() && entry_meta.file_type().is_dir() {
            best_effort_wipe_dir_files(&path, depth + 1);
        }
    }
}

fn best_effort_wipe_file(path: &Path) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if !meta.file_type().is_file() {
        return;
    }
    // Never zero-fill hardlinks (`nlink > 1`) so an isolated sandbox can never overwrite host files.
    #[cfg(unix)]
    let safe_to_overwrite = meta.nlink() == 1;
    #[cfg(not(unix))]
    let safe_to_overwrite = true;

    let len = meta.len();
    if safe_to_overwrite && len > 0 {
        let mut opts = fs::OpenOptions::new();
        opts.write(true);
        #[cfg(unix)]
        {
            opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        if let Ok(mut file) = opts.open(path) {
            let verified = match file.metadata() {
                Ok(fmeta) => {
                    #[cfg(unix)]
                    {
                        fmeta.file_type().is_file()
                            && fmeta.dev() == meta.dev()
                            && fmeta.ino() == meta.ino()
                            && fmeta.nlink() == 1
                    }
                    #[cfg(not(unix))]
                    {
                        fmeta.file_type().is_file()
                    }
                }
                Err(_) => false,
            };
            if verified {
                let zeros = vec![0u8; (len.min(64 * 1024)) as usize];
                let mut remaining = len;
                while remaining > 0 {
                    let n = (remaining.min(zeros.len() as u64)) as usize;
                    if file.write_all(&zeros[..n]).is_err() {
                        break;
                    }
                    remaining -= n as u64;
                }
                let _ = file.sync_all();
            }
        }
    }
    let _ = fs::remove_file(path);
}

fn env_var_non_empty(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

// ============================================================================
// 2. Pre-Transmission PII Scrubber & Fail-Closed Guard
// ============================================================================

/// Policy controlling how [`PiiGuard`] handles PII and instruction leaks before
/// transmitting or attesting an HTTP request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum)]
pub enum PiiMode {
    /// Anonymize tracking IDs, strip `# userEmail` / `CLAUDE.md` / `AGENTS.md` injections,
    /// rewrite personal `$HOME` prefixes to `/workspace`, and fail-closed if any
    /// `forbidden_literals` or `# userEmail` remain after scrubbing.
    #[default]
    Scrub,
    /// Fail-closed: refuse to transmit or attest if **any** PII, tracking ID, or personal
    /// instruction leak is detected (even before scrubbing).
    Block,
    /// Disable PII scrubbing and auditing (pass bytes and headers through untouched).
    Off,
}

impl fmt::Display for PiiMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scrub => f.write_str("scrub"),
            Self::Block => f.write_str("block"),
            Self::Off => f.write_str("off"),
        }
    }
}

impl FromStr for PiiMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scrub" => Ok(Self::Scrub),
            "block" => Ok(Self::Block),
            "off" => Ok(Self::Off),
            other => bail!("invalid PiiMode '{other}' (expected 'scrub', 'block', or 'off')"),
        }
    }
}

/// Summary of PII scrubbing actions and any remaining audit warnings for one request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiiAuditReport {
    pub scrubbed_fields: Vec<String>,
    pub remaining_warnings: Vec<String>,
    pub blocked: bool,
}

/// Stateful per-session PII sanitizer and fail-closed pre-transmission guard.
///
/// Generates fresh ephemeral identifiers (`ephemeral_device_id`, `ephemeral_account_uuid`,
/// `ephemeral_session_id`) once per session so multi-turn conversations remain internally
/// consistent while completely unlinked from the user's real device or account IDs.
#[derive(Debug, Clone)]
pub struct PiiGuard {
    mode: PiiMode,
    forbidden_literals: Vec<String>,
    ephemeral_device_id: String,
    ephemeral_account_uuid: String,
    ephemeral_session_id: String,
    ephemeral_installation_id: String,
    ephemeral_client_request_id: String,
    ephemeral_turn_id: String,
    home_dir_prefixes: Vec<String>,
}

impl PiiGuard {
    /// Creates a new [`PiiGuard`] with fresh per-run cryptographic random ephemeral IDs
    /// and auto-detected personal `$HOME` / canonicalized `$HOME` / `$USER` prefixes
    /// (ignoring `/tmp/` and `/var/folders/` sandbox paths).
    pub fn new(mode: PiiMode) -> Self {
        Self {
            mode,
            forbidden_literals: Vec::new(),
            ephemeral_device_id: random_hex(32),
            ephemeral_account_uuid: random_uuid_v4(),
            ephemeral_session_id: random_uuid_v4(),
            ephemeral_installation_id: random_uuid_v4(),
            ephemeral_client_request_id: random_uuid_v4(),
            ephemeral_turn_id: random_uuid_v4(),
            home_dir_prefixes: detect_personal_home_prefixes(),
        }
    }

    /// Registers exact case-insensitive forbidden literals (e.g. real email address,
    /// real `account_uuid`, real username) that must never appear in transmitted payloads.
    pub fn with_forbidden_literals(mut self, literals: Vec<String>) -> Self {
        for lit in literals {
            if !lit.trim().is_empty() && !self.forbidden_literals.iter().any(|x| x == &lit) {
                self.forbidden_literals.push(lit);
            }
        }
        self
    }

    /// Overrides the detected personal `$HOME` directory prefix (useful for deterministic
    /// testing or explicit sandbox configuration).
    pub fn with_home_dir_prefix(mut self, prefix: Option<String>) -> Self {
        self.home_dir_prefixes = match prefix {
            Some(p) => collect_home_prefix_and_canonical(&p),
            None => Vec::new(),
        };
        self
    }

    pub fn mode(&self) -> PiiMode {
        self.mode
    }

    pub fn ephemeral_device_id(&self) -> &str {
        &self.ephemeral_device_id
    }

    pub fn ephemeral_account_uuid(&self) -> &str {
        &self.ephemeral_account_uuid
    }

    pub fn ephemeral_session_id(&self) -> &str {
        &self.ephemeral_session_id
    }

    pub fn home_dir_prefix(&self) -> Option<&str> {
        self.home_dir_prefixes.first().map(String::as_str)
    }

    pub fn forbidden_literals(&self) -> &[String] {
        &self.forbidden_literals
    }

    /// Sanitizes and audits an HTTP request body before transmission and attestation.
    ///
    /// - In [`PiiMode::Off`], returns the original bytes and `content_encoding` untouched.
    /// - Transparently decodes `identity`, `zstd`, `gzip`, and `x-gzip` bodies (including
    ///   case-insensitive comma-separated stacked encodings up to 4 layers, with a strict
    ///   64 MiB cap across every layer, plus magic-byte sniffing for `zstd`/`gzip` when
    ///   `Content-Encoding` is empty or `identity`).
    /// - Fails closed (`Err`) on unsupported `Content-Encoding` tokens (e.g. `br`, `deflate`),
    ///   corrupted compressed streams, >4 compression layers, non-UTF-8/binary request bodies,
    ///   and malformed or excessively nested (>128-deep) JSON-looking bodies.
    /// - Scrubs the full JSON tree (values and keys), audits both wire text and decoded JSON
    ///   strings/keys for residual PII, and re-compresses with `zstd` only when the input
    ///   declared single `zstd` encoding (otherwise returning uncompressed UTF-8 JSON with
    ///   `None` encoding so callers strip `Content-Encoding` and update `Content-Length`).
    /// - In [`PiiMode::Block`], returns `Err` if **any** PII was detected (even before
    ///   scrubbing), refusing to transmit or attest.
    /// - In [`PiiMode::Scrub`], fails closed (`Err`) if any hard-fail residual PII still
    ///   remains after scrubbing.
    pub fn sanitize_request_body(
        &self,
        body: &[u8],
        content_encoding: Option<&str>,
    ) -> Result<(Vec<u8>, Option<String>, PiiAuditReport)> {
        let orig_encoding = content_encoding.map(str::to_string);
        if self.mode == PiiMode::Off || body.is_empty() {
            return Ok((body.to_vec(), orig_encoding, PiiAuditReport::default()));
        }

        let (decoded, is_single_zstd) = decode_request_body(body, content_encoding)?;

        let mut json_val = match serde_json::from_slice::<Value>(&decoded) {
            Ok(v) => v,
            Err(err) => {
                if looks_like_json(&decoded) {
                    bail!(
                        "PII guard ({} mode, fail-closed) refused malformed or excessively nested JSON request body: {err}",
                        self.mode
                    );
                }
                return self.audit_non_json_body(body, &decoded, orig_encoding);
            }
        };

        let original_text = std::str::from_utf8(&decoded)
            .context("valid JSON request body must be UTF-8")?;
        let mut pre_warnings = self.audit_plain_text_for_residual_pii(original_text);
        self.audit_json_value_for_residual_pii(&json_val, false, 0, &mut pre_warnings);

        let mut scrubbed_fields = Vec::new();
        let json_modified = self.scrub_json_root(&mut json_val, &mut scrubbed_fields);

        if self.mode == PiiMode::Block {
            if json_modified || !scrubbed_fields.is_empty() || !pre_warnings.is_empty() {
                bail!(
                    "PII guard (Block mode) refused request before transmission: detected fields={:?}, warnings={:?}",
                    scrubbed_fields,
                    pre_warnings
                );
            }
            return Ok((body.to_vec(), orig_encoding, PiiAuditReport::default()));
        }

        // PiiMode::Scrub
        let (final_plain_bytes, modified) = if !json_modified && scrubbed_fields.is_empty() {
            (decoded, false)
        } else {
            let encoded = serde_json::to_vec(&json_val)
                .context("re-serialize scrubbed JSON request body")?;
            (encoded, true)
        };

        let final_text = std::str::from_utf8(&final_plain_bytes)
            .context("scrubbed JSON request body must be UTF-8")?;
        let mut remaining_warnings = self.audit_plain_text_for_residual_pii(final_text);
        self.audit_json_value_for_residual_pii(&json_val, false, 0, &mut remaining_warnings);

        // Fail-closed in Scrub mode if any hard-fail residual PII still remains.
        if has_hard_fail_residual(&remaining_warnings) {
            bail!(
                "PII guard (Scrub mode, fail-closed) refused request: residual PII remains after scrubbing: {:?}",
                remaining_warnings
            );
        }

        let report = PiiAuditReport {
            scrubbed_fields,
            remaining_warnings,
            blocked: false,
        };

        if !modified {
            return Ok((body.to_vec(), orig_encoding, report));
        }

        if is_single_zstd {
            let recompressed = zstd::encode_all(final_plain_bytes.as_slice(), 3)
                .context("re-compress scrubbed request body with zstd")?;
            Ok((recompressed, Some("zstd".to_string()), report))
        } else {
            Ok((final_plain_bytes, None, report))
        }
    }

    fn audit_non_json_body(
        &self,
        original_wire_body: &[u8],
        decoded: &[u8],
        orig_encoding: Option<String>,
    ) -> Result<(Vec<u8>, Option<String>, PiiAuditReport)> {
        let Ok(text) = std::str::from_utf8(decoded) else {
            bail!(
                "PII guard ({} mode, fail-closed) refused non-UTF-8 / binary request body ({} bytes)",
                self.mode,
                decoded.len()
            );
        };

        let warnings = self.audit_for_residual_pii(text);
        if self.mode == PiiMode::Block && !warnings.is_empty() {
            bail!(
                "PII guard (Block mode) refused non-JSON request: warnings={:?}",
                warnings
            );
        }
        if self.mode == PiiMode::Scrub && has_hard_fail_residual(&warnings) {
            bail!(
                "PII guard (Scrub mode, fail-closed) refused non-JSON request: residual PII={:?}",
                warnings
            );
        }

        Ok((
            original_wire_body.to_vec(),
            orig_encoding,
            PiiAuditReport {
                scrubbed_fields: Vec::new(),
                remaining_warnings: warnings,
                blocked: false,
            },
        ))
    }

    /// Scans serialized request text (and, when valid JSON, its decoded string values and
    /// object keys) for any residual PII or personal instruction leaks.
    ///
    /// Returns machine-readable warning tags (never echoing raw secret values):
    /// - `"forbidden_literal[<i>]"` for any case-insensitive match in `forbidden_literals`
    /// - `"userEmail_marker"` for `# userEmail` or `userEmail:`
    /// - `"instruction_file_leak"` for `CLAUDE.md` / `AGENTS.md` instruction injection markers
    /// - `"user_rules_block"` for residual `<user_rules>` / `<user_information>` tags
    /// - `"personal_home_path"` for personal `$HOME` paths
    /// - `"email_in_metadata_or_system_reminder"` for email patterns inside metadata or
    ///   `<system-reminder>` / `<user_info>` / `<user_rules>` / `<user_information>` blocks
    pub fn audit_for_residual_pii(&self, text: &str) -> Vec<String> {
        let mut warnings = self.audit_plain_text_for_residual_pii(text);
        if let Ok(val) = serde_json::from_str::<Value>(text) {
            self.audit_json_value_for_residual_pii(&val, false, 0, &mut warnings);
        }
        warnings
    }

    fn audit_plain_text_for_residual_pii(&self, text: &str) -> Vec<String> {
        let mut warnings = Vec::new();
        self.audit_string_into(text, &mut warnings);
        warnings
    }

    fn audit_string_into(&self, text: &str, warnings: &mut Vec<String>) {
        // 1. Forbidden literals (full Unicode case-insensitive substring check).
        if !self.forbidden_literals.is_empty() {
            let lower_unicode = text.to_lowercase();
            for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                if !lit.is_empty() && lower_unicode.contains(&lit.to_lowercase()) {
                    push_unique(warnings, format!("forbidden_literal[{idx}]"));
                }
            }
        }

        // 2. `# userEmail` or `userEmail:` markers.
        if contains_user_email_marker(text) {
            push_unique(warnings, "userEmail_marker");
        }

        // 3. `CLAUDE.md` / `AGENTS.md` / `GEMINI.md` / `MEMORY.md` / `.cursorrules` / `<RULE[` markers.
        if contains_instruction_injection_marker(text) {
            push_unique(warnings, "instruction_file_leak");
        }

        // 4. Residual `<user_rules>` / `<user_information>` / `<skills>` / `<artifacts>` tags
        //    and `/.agents/skills/` paths.
        if contains_user_rules_or_info_tag(text) {
            push_unique(warnings, "user_rules_block");
        }
        if contains_skills_tag_or_path(text) {
            push_unique(warnings, "skills_block");
        }
        if contains_artifacts_tag(text) {
            push_unique(warnings, "artifacts_block");
        }

        // 5. Personal `$HOME` path (raw + canonicalized, case-insensitive, plain / JSON-escaped /
        //    URL-encoded) AND generic `/Users/<name>`, `/home/<name>`, `C:\Users\<name>` paths.
        if self
            .home_dir_prefixes
            .iter()
            .any(|home| contains_personal_home_path(text, home))
            || contains_generic_home_path(text)
        {
            push_unique(warnings, "personal_home_path");
        }

        // 5b. macOS `/private/var/folders/<2>/<hash>/T/...`, `/var/folders/...`, and
        //     hyphen-slugified `-private-var-folders-<2>-<hash>-T-...` per-user hashes.
        if contains_macos_temp_hash(text) {
            push_unique(warnings, "macos_temp_hash");
        }

        // 6. Email address inside tagged sensitive regions (`<system-reminder>`, `<user_info>`,
        //    `<user_rules>`, `<user_information>`, `<environment_context>`, `<user_instructions>`,
        //    `<instructions>`, `<developer_instructions>`) or git/config author/email lines.
        if contains_email_in_tagged_regions(text) || contains_git_or_config_email_line(text) {
            push_unique(warnings, "email_in_metadata_or_system_reminder");
        }

        // 7. Embedded secrets & credentials, plus percent-decoded forbidden literals & emails
        //    when `%` is present.
        for tag in detect_embedded_secrets(text) {
            push_unique(warnings, tag);
        }
        if text.contains('%') {
            let decoded = percent_decode_for_scan(text);
            if !self.forbidden_literals.is_empty() {
                let decoded_lower = decoded.to_lowercase();
                for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                    if !lit.is_empty() && decoded_lower.contains(&lit.to_lowercase()) {
                        push_unique(warnings, format!("forbidden_literal[{idx}]"));
                    }
                }
            }
            if contains_user_email_marker(&decoded) {
                push_unique(warnings, "userEmail_marker");
            }
            if contains_instruction_injection_marker(&decoded) {
                push_unique(warnings, "instruction_file_leak");
            }
            if contains_user_rules_or_info_tag(&decoded) {
                push_unique(warnings, "user_rules_block");
            }
            if contains_skills_tag_or_path(&decoded) {
                push_unique(warnings, "skills_block");
            }
            if contains_artifacts_tag(&decoded) {
                push_unique(warnings, "artifacts_block");
            }
            if self
                .home_dir_prefixes
                .iter()
                .any(|home| contains_personal_home_path(&decoded, home))
                || contains_generic_home_path(&decoded)
            {
                push_unique(warnings, "personal_home_path");
            }
            if contains_macos_temp_hash(&decoded) {
                push_unique(warnings, "macos_temp_hash");
            }
            if contains_email_in_tagged_regions(&decoded)
                || contains_git_or_config_email_line(&decoded)
            {
                push_unique(warnings, "email_in_metadata_or_system_reminder");
            }
            for tag in detect_embedded_secrets(&decoded) {
                push_unique(warnings, tag);
            }
        }
    }

    fn audit_json_value_for_residual_pii(
        &self,
        val: &Value,
        in_metadata: bool,
        string_json_depth: usize,
        warnings: &mut Vec<String>,
    ) {
        match val {
            Value::String(s) => {
                self.audit_string_into(s, warnings);
                if in_metadata && contains_email_address_or_percent_decoded(s) {
                    push_unique(warnings, "email_in_metadata_or_system_reminder");
                }
                if string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                    let trimmed = s.trim_start();
                    if trimmed.starts_with('{') || trimmed.starts_with('[') {
                        if let Ok(inner) = serde_json::from_str::<Value>(s) {
                            self.audit_json_value_for_residual_pii(
                                &inner,
                                in_metadata,
                                string_json_depth + 1,
                                warnings,
                            );
                        }
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.audit_json_value_for_residual_pii(
                        item,
                        in_metadata,
                        string_json_depth,
                        warnings,
                    );
                }
            }
            Value::Object(map) => {
                for (k, v) in map {
                    self.audit_string_into(k, warnings);
                    if in_metadata && contains_email_address_or_percent_decoded(k) {
                        push_unique(warnings, "email_in_metadata_or_system_reminder");
                    }
                    let kl = k.to_ascii_lowercase();
                    let email_key = is_email_key(&kl);
                    let child_in_metadata =
                        in_metadata || is_metadata_container_key(&kl) || email_key;
                    if email_key {
                        if let Value::String(s) = v {
                            if contains_email_address_or_percent_decoded(s) {
                                push_unique(warnings, "email_in_metadata_or_system_reminder");
                            }
                        }
                    }
                    if kl == "x-codex-turn-metadata" {
                        if let Value::String(s) = v {
                            match serde_json::from_str::<Value>(s) {
                                Ok(inner) => {
                                    if string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                                        self.audit_json_value_for_residual_pii(
                                            &inner,
                                            true,
                                            string_json_depth + 1,
                                            warnings,
                                        );
                                    }
                                }
                                Err(_) => {
                                    push_unique(warnings, "unparseable_turn_metadata");
                                }
                            }
                        }
                    }
                    self.audit_json_value_for_residual_pii(
                        v,
                        child_in_metadata,
                        string_json_depth,
                        warnings,
                    );
                }
            }
            _ => {}
        }
    }

    /// Audits an HTTP request line (target + query string) and all non-secret HTTP request
    /// headers for PII / forbidden literals / embedded secrets / residual leaks.
    ///
    /// - Skips secret credential headers classified by [`crate::http::is_secret_request_header`].
    /// - Checks request line, target, query string, and all non-secret headers (raw and
    ///   percent-decoded) for emails, `$HOME`, macOS temp hashes, forbidden literals, and
    ///   embedded secrets.
    /// - Validates `x-codex-turn-metadata`: fails closed on unparseable JSON in BOTH `Block`
    ///   and `Scrub` modes and recursively audits parsed JSON metadata values/keys.
    pub fn audit_request_head(
        &self,
        request_line: &str,
        headers: &[(String, String)],
    ) -> Result<Vec<String>> {
        if self.mode == PiiMode::Off {
            return Ok(Vec::new());
        }

        let mut warnings = Vec::new();

        // 1. Audit request line / target / query string (both raw and percent-decoded).
        self.audit_string_into(request_line, &mut warnings);
        if contains_email_address(request_line) {
            push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
        }
        if let Some(target) = request_line.split_whitespace().nth(1) {
            self.audit_string_into(target, &mut warnings);
            if contains_email_address(target) {
                push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
            }
            if target.contains('%') {
                let decoded_target = percent_decode_lossy(target);
                self.audit_string_into(&decoded_target, &mut warnings);
                if contains_email_address(&decoded_target) {
                    push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
                }
            }
        } else if request_line.contains('%') {
            let decoded_rl = percent_decode_lossy(request_line);
            self.audit_string_into(&decoded_rl, &mut warnings);
            if contains_email_address(&decoded_rl) {
                push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
            }
        }

        // 2. Audit all non-secret headers (names and values), plus always validate
        //    `x-codex-turn-metadata` JSON even though it is also ZK-masked on the wire.
        for (name, value) in headers {
            let lower = name.to_ascii_lowercase();
            if lower == "x-codex-turn-metadata" {
                match serde_json::from_str::<Value>(value) {
                    Ok(meta_val) => {
                        self.audit_json_value_for_residual_pii(&meta_val, true, 0, &mut warnings);
                    }
                    Err(err) => {
                        if self.mode == PiiMode::Block {
                            bail!(
                                "PII guard (Block mode) refused unparseable x-codex-turn-metadata header: {err}"
                            );
                        }
                        push_unique(&mut warnings, "unparseable_turn_metadata");
                    }
                }
                continue;
            }
            if is_skipped_secret_header_for_pii_audit(&lower) {
                continue;
            }

            self.audit_string_into(name, &mut warnings);
            self.audit_string_into(value, &mut warnings);
            if contains_email_address(name) || contains_email_address(value) {
                push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
            }
            if value.contains('%') {
                let decoded_val = percent_decode_lossy(value);
                self.audit_string_into(&decoded_val, &mut warnings);
                if contains_email_address(&decoded_val) {
                    push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
                }
            }
        }

        if self.mode == PiiMode::Block && !warnings.is_empty() {
            bail!(
                "PII guard (Block mode) refused HTTP request head: warnings={:?}",
                warnings
            );
        }
        if self.mode == PiiMode::Scrub && has_hard_fail_residual(&warnings) {
            bail!(
                "PII guard (Scrub mode, fail-closed) refused HTTP request head: residual PII={:?}",
                warnings
            );
        }

        Ok(warnings)
    }

    /// Audits a WebSocket control frame payload (Ping / Pong / Close) for `--forbid-pii`
    /// literals, embedded secrets, and residual PII before transmission.
    pub fn audit_ws_control_payload(&self, payload: &[u8]) -> Result<()> {
        if self.mode == PiiMode::Off || payload.is_empty() {
            return Ok(());
        }

        let mut warnings = Vec::new();

        // Direct byte-level ASCII case-insensitive check for forbidden literals so binary
        // prefix bytes (such as 2-byte WS Close status codes or Ping nonces) never hide them.
        for (idx, lit) in self.forbidden_literals.iter().enumerate() {
            if !lit.is_empty() && bytes_contain_ignore_ascii_case(payload, lit.as_bytes()) {
                push_unique(&mut warnings, format!("forbidden_literal[{idx}]"));
            }
        }

        if let Ok(text) = std::str::from_utf8(payload) {
            for w in self.audit_for_residual_pii(text) {
                push_unique(&mut warnings, w);
            }
        } else if payload.len() >= 2 {
            // WS Close frames begin with a 2-byte big-endian status code followed by UTF-8 reason.
            if let Ok(reason) = std::str::from_utf8(&payload[2..]) {
                for w in self.audit_for_residual_pii(reason) {
                    push_unique(&mut warnings, w);
                }
            }
            let lossy = String::from_utf8_lossy(payload);
            for w in self.audit_for_residual_pii(&lossy) {
                push_unique(&mut warnings, w);
            }
        } else {
            let lossy = String::from_utf8_lossy(payload);
            for w in self.audit_for_residual_pii(&lossy) {
                push_unique(&mut warnings, w);
            }
        }

        if self.mode == PiiMode::Block && !warnings.is_empty() {
            bail!(
                "PII guard (Block mode) refused WebSocket control frame payload: warnings={:?}",
                warnings
            );
        }
        if self.mode == PiiMode::Scrub && has_hard_fail_residual(&warnings) {
            bail!(
                "PII guard (Scrub mode, fail-closed) refused WebSocket control frame payload: residual PII={:?}",
                warnings
            );
        }

        Ok(())
    }

    /// Audits an HTTP response body and redacted response headers before writing receipts,
    /// returning machine-readable warning tags (never echoing secret bytes) for any
    /// `--forbid-pii` literals, personal `$HOME` / generic home paths, macOS temp hashes,
    /// or embedded secrets.
    pub fn audit_response_for_receipt(
        &self,
        response_body: &[u8],
        response_headers_redacted: &[(String, String)],
    ) -> Vec<String> {
        if self.mode == PiiMode::Off {
            return Vec::new();
        }

        let mut warnings = Vec::new();

        for (name, value) in response_headers_redacted {
            self.audit_response_text_into(name, &mut warnings);
            self.audit_response_text_into(value, &mut warnings);
            if value.contains('%') {
                let decoded = percent_decode_lossy(value);
                self.audit_response_text_into(&decoded, &mut warnings);
            }
        }

        if !response_body.is_empty() {
            let decoded_cow: Option<std::borrow::Cow<'_, [u8]>> =
                if response_body.starts_with(&ZSTD_MAGIC) {
                    match crate::http::zstd_decode_bounded(
                        response_body,
                        MAX_DECOMPRESSED_BODY_BYTES,
                    ) {
                        Ok(decoded) => Some(std::borrow::Cow::Owned(decoded)),
                        Err(_) => {
                            push_unique(&mut warnings, "response_body_decode_error");
                            None
                        }
                    }
                } else if response_body.starts_with(&GZIP_MAGIC) {
                    match gunzip_bounded(response_body, MAX_DECOMPRESSED_BODY_BYTES) {
                        Ok(decoded) => Some(std::borrow::Cow::Owned(decoded)),
                        Err(_) => {
                            push_unique(&mut warnings, "response_body_decode_error");
                            None
                        }
                    }
                } else {
                    Some(std::borrow::Cow::Borrowed(response_body))
                };

            if let Some(decoded_cow) = decoded_cow {
                let bytes = decoded_cow.as_ref();

                for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                    if !lit.is_empty() && bytes_contain_ignore_ascii_case(bytes, lit.as_bytes()) {
                        push_unique(&mut warnings, format!("forbidden_literal[{idx}]"));
                    }
                }

                let text = String::from_utf8_lossy(bytes);
                self.audit_response_text_into(&text, &mut warnings);
                let mut channels: BTreeMap<StreamDeltaChannel, String> = BTreeMap::new();
                if let Ok(val) = serde_json::from_str::<Value>(&text) {
                    self.audit_response_json_value(&val, 0, &mut warnings);
                    if matches!(&val, Value::Array(_) | Value::Object(_)) {
                        append_streamed_response_deltas(&val, &mut channels);
                    }
                } else {
                    // Multi-chunk SSE (`data: {...}`, including multi-line `data:` events and
                    // `data: [...]` arrays) or NDJSON (`{...}` / `[...]`) streaming response:
                    // audit every JSON event individually AND reassemble streamed deltas per
                    // keyed channel so interleaved choices/blocks/tool-calls never corrupt
                    // BPE-split tokens or JSON unescaping of `partial_json`/`arguments`.
                    let mut sse_data_lines: Vec<&str> = Vec::new();
                    let flush_sse_event = |data_lines: &mut Vec<&str>,
                                           channels: &mut BTreeMap<StreamDeltaChannel, String>,
                                           warnings: &mut Vec<String>| {
                        if data_lines.is_empty() {
                            return;
                        }
                        let joined = data_lines.join("\n");
                        let trimmed = joined.trim();
                        if !trimmed.is_empty() && trimmed != "[DONE]" {
                            if let Ok(event_val) = serde_json::from_str::<Value>(trimmed) {
                                self.audit_response_json_value(&event_val, 0, warnings);
                                append_streamed_response_deltas(&event_val, channels);
                            } else if data_lines.len() > 1 {
                                // Fallback for compact blank-line-free SSE streams where each
                                // `data:` line holds its own standalone JSON event.
                                for single in data_lines.iter() {
                                    let s = single.trim();
                                    if s.is_empty() || s == "[DONE]" {
                                        continue;
                                    }
                                    if let Ok(event_val) = serde_json::from_str::<Value>(s) {
                                        self.audit_response_json_value(&event_val, 0, warnings);
                                        append_streamed_response_deltas(&event_val, channels);
                                    }
                                }
                            }
                        }
                        data_lines.clear();
                    };

                    for raw_line in text.lines() {
                        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
                        if line.trim().is_empty() {
                            flush_sse_event(&mut sse_data_lines, &mut channels, &mut warnings);
                            continue;
                        }
                        let trimmed_start = line.trim_start();
                        if let Some(rest) = trimmed_start.strip_prefix("data:") {
                            let payload = rest.strip_prefix(' ').unwrap_or(rest);
                            sse_data_lines.push(payload);
                        } else if trimmed_start.starts_with('{') || trimmed_start.starts_with('[') {
                            flush_sse_event(&mut sse_data_lines, &mut channels, &mut warnings);
                            let candidate = trimmed_start.trim_end();
                            if let Ok(event_val) = serde_json::from_str::<Value>(candidate) {
                                self.audit_response_json_value(&event_val, 0, &mut warnings);
                                append_streamed_response_deltas(&event_val, &mut channels);
                            }
                        }
                    }
                    flush_sse_event(&mut sse_data_lines, &mut channels, &mut warnings);
                }

                for (channel, buf) in &channels {
                    if buf.is_empty() {
                        continue;
                    }
                    self.audit_response_text_into(buf, &mut warnings);
                    let trimmed = buf.trim_start();
                    if channel.is_json_channel()
                        || trimmed.starts_with('{')
                        || trimmed.starts_with('[')
                    {
                        if let Ok(inner) = serde_json::from_str::<Value>(buf) {
                            self.audit_response_json_value(&inner, 0, &mut warnings);
                        }
                    }
                }
            }
        }

        warnings
    }

    fn audit_response_text_into(&self, text: &str, warnings: &mut Vec<String>) {
        if !self.forbidden_literals.is_empty() {
            let lower_unicode = text.to_lowercase();
            for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                if !lit.is_empty() && lower_unicode.contains(&lit.to_lowercase()) {
                    push_unique(warnings, format!("forbidden_literal[{idx}]"));
                }
            }
        }
        if self
            .home_dir_prefixes
            .iter()
            .any(|home| contains_personal_home_path(text, home))
        {
            push_unique(warnings, "personal_home_path");
        } else if contains_generic_home_path(text) {
            push_unique(warnings, "generic_home_path");
        }
        if contains_macos_temp_hash(text) {
            push_unique(warnings, "macos_temp_hash");
        }
        for tag in detect_embedded_secrets(text) {
            push_unique(warnings, tag);
        }
        if text.contains('%') {
            let decoded = percent_decode_for_scan(text);
            if !self.forbidden_literals.is_empty() {
                let decoded_lower = decoded.to_lowercase();
                for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                    if !lit.is_empty() && decoded_lower.contains(&lit.to_lowercase()) {
                        push_unique(warnings, format!("forbidden_literal[{idx}]"));
                    }
                }
            }
            if self
                .home_dir_prefixes
                .iter()
                .any(|home| contains_personal_home_path(&decoded, home))
            {
                push_unique(warnings, "personal_home_path");
            } else if contains_generic_home_path(&decoded) {
                push_unique(warnings, "generic_home_path");
            }
            if contains_macos_temp_hash(&decoded) {
                push_unique(warnings, "macos_temp_hash");
            }
            for tag in detect_embedded_secrets(&decoded) {
                push_unique(warnings, tag);
            }
        }
    }

    fn audit_response_json_value(&self, val: &Value, depth: usize, warnings: &mut Vec<String>) {
        match val {
            Value::String(s) => {
                self.audit_response_text_into(s, warnings);
                if depth < MAX_STRINGIFIED_JSON_DEPTH {
                    let trimmed = s.trim_start();
                    if trimmed.starts_with('{') || trimmed.starts_with('[') {
                        if let Ok(inner) = serde_json::from_str::<Value>(s) {
                            self.audit_response_json_value(&inner, depth + 1, warnings);
                        }
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.audit_response_json_value(item, depth, warnings);
                }
            }
            Value::Object(map) => {
                for (k, v) in map {
                    self.audit_response_text_into(k, warnings);
                    self.audit_response_json_value(v, depth, warnings);
                }
            }
            _ => {}
        }
    }

    /// Anonymizes unique user-identifying tracking HTTP request headers in-place (and strips
    /// opaque state/trace/billing fingerprint headers) while keeping standard SDK/protocol
    /// headers (`User-Agent`, `x-stainless-*`, `anthropic-*`, `originator`, etc.) intact so
    /// TLS/HTTP fingerprints remain natural.
    ///
    /// Returns the list of sanitized header names.
    pub fn sanitize_request_headers(&self, headers: &mut Vec<(String, String)>) -> Vec<String> {
        if self.mode == PiiMode::Off {
            return Vec::new();
        }

        let mut sanitized = Vec::new();
        headers.retain_mut(|(name, value)| {
            let lower = name.to_ascii_lowercase();
            match lower.as_str() {
                "x-codex-turn-state"
                | "traceparent"
                | "sentry-trace"
                | "baggage"
                | "x-anthropic-billing-header" => {
                    push_unique(&mut sanitized, lower);
                    return false;
                }
                "x-codex-installation-id" | "x-installation-id" => {
                    if *value != self.ephemeral_installation_id {
                        *value = self.ephemeral_installation_id.clone();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "x-client-request-id" | "x-request-id" => {
                    if *value != self.ephemeral_client_request_id {
                        *value = self.ephemeral_client_request_id.clone();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "oai-device-id" | "x-device-id" | "device-id" | "x-machine-id" => {
                    if *value != self.ephemeral_device_id {
                        *value = self.ephemeral_device_id.clone();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "x-trace-id" => {
                    let trace_id = &self.ephemeral_device_id[..32];
                    if value.as_str() != trace_id {
                        *value = trace_id.to_string();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "x-codex-window-id" => {
                    let rep = format!("{}:0", self.ephemeral_turn_id);
                    if *value != rep {
                        *value = rep;
                        push_unique(&mut sanitized, lower);
                    }
                }
                "thread-id" | "x-codex-thread-id" => {
                    if *value != self.ephemeral_turn_id {
                        *value = self.ephemeral_turn_id.clone();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "x-claude-code-session-id"
                | "session_id"
                | "session-id"
                | "x-codex-session-id"
                | "conversation_id"
                | "conversation-id"
                | "x-conversation-id"
                | "x-user-id" => {
                    if *value != self.ephemeral_session_id {
                        *value = self.ephemeral_session_id.clone();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "x-codex-turn-metadata" => {
                    if let Ok(mut meta_val) = serde_json::from_str::<Value>(value) {
                        if self.scrub_turn_metadata_value(&mut meta_val, 0) {
                            if let Ok(re_encoded) = json_to_ascii_header_string(&meta_val) {
                                *value = re_encoded;
                                push_unique(&mut sanitized, lower);
                            }
                        }
                    }
                }
                _ => {}
            }
            true
        });
        sanitized
    }

    fn scrub_turn_metadata_value(&self, val: &mut Value, string_json_depth: usize) -> bool {
        match val {
            Value::String(s) => {
                if string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                    let trimmed = s.trim();
                    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                    {
                        if let Ok(mut inner) = serde_json::from_str::<Value>(s) {
                            if self.scrub_turn_metadata_value(&mut inner, string_json_depth + 1) {
                                if let Ok(re_encoded) = serde_json::to_string(&inner) {
                                    *s = re_encoded;
                                    return true;
                                }
                            }
                            return false;
                        }
                    }
                }
                let mut dummy = Vec::new();
                let (mut next, mut str_changed) = self.scrub_prompt_string(s, &mut dummy);
                let (no_email, email_changed) = redact_emails(&next);
                if email_changed {
                    next = no_email;
                    str_changed = true;
                }
                if str_changed {
                    *s = next;
                    true
                } else {
                    false
                }
            }
            Value::Array(items) => {
                let mut changed = false;
                for item in items.iter_mut() {
                    if self.scrub_turn_metadata_value(item, string_json_depth) {
                        changed = true;
                    }
                }
                changed
            }
            Value::Object(map) => {
                let mut changed = false;
                let mut keys_to_remove = Vec::new();
                for (k, v) in map.iter_mut() {
                    let kl = k.to_ascii_lowercase();
                    if is_email_key(&kl)
                        || matches!(
                            kl.as_str(),
                            "turn_started_at_unix_ms"
                                | "workspaces"
                                | "associated_remote_urls"
                                | "latest_git_commit_hash"
                                | "git_branch"
                                | "git_commit"
                                | "cwd"
                                | "working_directory"
                                | "hostname"
                                | "sandbox"
                        )
                    {
                        keys_to_remove.push(k.clone());
                        continue;
                    }
                    let owned_rep: Option<String> = match kl.as_str() {
                        "installation_id" | "installationid" | "x-codex-installation-id" => {
                            Some(self.ephemeral_installation_id.clone())
                        }
                        "window_id" | "x-codex-window-id" => {
                            Some(format!("{}:0", self.ephemeral_turn_id))
                        }
                        "session_id"
                        | "sessionid"
                        | "x-codex-session-id"
                        | "x-claude-code-session-id" => Some(self.ephemeral_session_id.clone()),
                        "thread_id"
                        | "threadid"
                        | "x-codex-thread-id"
                        | "turn_id"
                        | "root_turn_id"
                        | "context_window_id"
                        | "user_prompt_id"
                        | "userpromptid" => Some(self.ephemeral_turn_id.clone()),
                        "device_id" | "deviceid" => Some(self.ephemeral_device_id.clone()),
                        "account_id" | "accountid" | "account_uuid" | "accountuuid" => {
                            Some(self.ephemeral_account_uuid.clone())
                        }
                        "user_id" | "userid" => Some(self.ephemeral_session_id.clone()),
                        _ => self.tracking_key_replacement(&kl, false),
                    };
                    if let Some(rep) = owned_rep {
                        match v {
                            Value::String(s) if !s.is_empty() => {
                                if *s != rep {
                                    *v = Value::String(rep);
                                    changed = true;
                                }
                                continue;
                            }
                            Value::Number(_) => {
                                *v = Value::String(rep);
                                changed = true;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    if self.scrub_turn_metadata_value(v, string_json_depth) {
                        changed = true;
                    }
                }
                for k in keys_to_remove {
                    if map.remove(&k).is_some() {
                        changed = true;
                    }
                }
                // Also scrub any PII inside object keys themselves.
                let mut dummy = Vec::new();
                if self.scrub_map_keys(map, true, &mut dummy) {
                    changed = true;
                }
                changed
            }
            _ => false,
        }
    }

    fn scrub_json_root(&self, root: &mut Value, scrubbed: &mut Vec<String>) -> bool {
        self.scrub_json_value(root, true, false, 0, scrubbed)
    }

    fn scrub_json_value(
        &self,
        val: &mut Value,
        is_root_or_request: bool,
        in_metadata: bool,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> bool {
        match val {
            Value::String(s) => {
                if in_metadata && string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                    let trimmed = s.trim();
                    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                    {
                        if let Ok(mut inner) = serde_json::from_str::<Value>(s) {
                            if self.scrub_json_value(
                                &mut inner,
                                false,
                                true,
                                string_json_depth + 1,
                                scrubbed,
                            ) {
                                if let Ok(re_encoded) = serde_json::to_string(&inner) {
                                    *s = re_encoded;
                                    return true;
                                }
                            }
                            return false;
                        }
                    }
                }
                let (mut next, mut changed) = self.scrub_prompt_string(s, scrubbed);
                if in_metadata {
                    let (no_email, email_changed) = redact_emails(&next);
                    if email_changed {
                        next = no_email;
                        push_unique(scrubbed, "metadata.email");
                        changed = true;
                    }
                }
                if changed {
                    *s = next;
                }
                changed
            }
            Value::Array(items) => {
                let mut changed = false;
                for item in items.iter_mut() {
                    if self.scrub_json_value(item, false, in_metadata, string_json_depth, scrubbed)
                    {
                        changed = true;
                    }
                }
                changed
            }
            Value::Object(map) => self.scrub_json_object(
                map,
                is_root_or_request,
                in_metadata,
                string_json_depth,
                scrubbed,
            ),
            _ => false,
        }
    }

    fn scrub_json_object(
        &self,
        map: &mut serde_json::Map<String, Value>,
        is_root_or_request: bool,
        in_metadata: bool,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> bool {
        let mut changed = false;
        let mut keys_to_remove = Vec::new();

        for (k, v) in map.iter_mut() {
            let kl = k.to_ascii_lowercase();

            // 1. Metadata containers (root or nested, e.g. `request.metadata` / `request.client_metadata`).
            if kl == "metadata" {
                if self.scrub_anthropic_metadata(v, string_json_depth, scrubbed) {
                    changed = true;
                }
                continue;
            }
            if kl == "client_metadata" {
                if self.scrub_client_metadata(v, string_json_depth, scrubbed) {
                    changed = true;
                }
                continue;
            }
            if kl == "x-codex-turn-metadata" {
                if self.scrub_turn_metadata_entry(
                    v,
                    string_json_depth,
                    scrubbed,
                    if in_metadata {
                        "metadata.x-codex-turn-metadata"
                    } else {
                        "x-codex-turn-metadata"
                    },
                ) {
                    changed = true;
                }
                continue;
            }

            // 2. Email fields (case-insensitive).
            let email_key = is_email_key(&kl);
            if email_key {
                let should_remove = if in_metadata {
                    true
                } else if let Some(s) = v.as_str() {
                    contains_email_address(s) || (!s.is_empty() && kl != "email")
                } else {
                    false
                };
                if should_remove {
                    keys_to_remove.push(k.clone());
                    continue;
                }
            }

            // 3. Top-level / `request`-level tracking fields (`user`, `safety_identifier`, `labels`).
            if is_root_or_request && kl == "labels" && v.is_object() {
                keys_to_remove.push(k.clone());
                continue;
            }
            if is_root_or_request && matches!(kl.as_str(), "user" | "safety_identifier") {
                match v {
                    Value::String(s) => {
                        if !s.is_empty() && *s != self.ephemeral_session_id {
                            *v = Value::String(self.ephemeral_session_id.clone());
                            push_unique(scrubbed, kl);
                            changed = true;
                        }
                        continue;
                    }
                    Value::Number(_) => {
                        *v = Value::String(self.ephemeral_session_id.clone());
                        push_unique(scrubbed, kl);
                        changed = true;
                        continue;
                    }
                    _ => {}
                }
            }

            // 4. Case-insensitive tracking ID fields anywhere in the JSON tree (string OR numeric).
            if matches!(kl.as_str(), "user_id" | "userid") {
                if matches!(v, Value::String(_) | Value::Object(_) | Value::Number(_)) {
                    if self.scrub_user_id_value(
                        v,
                        string_json_depth,
                        scrubbed,
                        if in_metadata {
                            "metadata.user_id"
                        } else {
                            "user_id"
                        },
                    ) {
                        changed = true;
                    }
                    continue;
                }
            }
            if let Some(rep) = self.tracking_key_replacement(&kl, false) {
                match v {
                    Value::String(s) if !s.is_empty() => {
                        if *s != rep {
                            *v = Value::String(rep);
                            push_unique(
                                scrubbed,
                                if in_metadata {
                                    format!("metadata.{k}")
                                } else {
                                    kl
                                },
                            );
                            changed = true;
                        }
                        continue;
                    }
                    Value::Number(_) => {
                        *v = Value::String(rep);
                        push_unique(
                            scrubbed,
                            if in_metadata {
                                format!("metadata.{k}")
                            } else {
                                kl
                            },
                        );
                        changed = true;
                        continue;
                    }
                    _ => {}
                }
            }

            // 5. Recurse into all remaining fields (including `tools`, `functions`, `tool_choice`,
            //    `request`, `labels`, `system`, `messages`, `input`, `instructions`, `contents`, etc.).
            let child_is_request = kl == "request";
            let child_in_metadata =
                in_metadata || is_metadata_container_key(&kl) || email_key;
            let child_changed = self.scrub_json_value(
                v,
                child_is_request,
                child_in_metadata,
                string_json_depth,
                scrubbed,
            );
            if child_changed {
                changed = true;
                // Anthropic rejects empty `{"type": "text", "text": ""}` blocks inside `system`
                // or `content` arrays (e.g. after stripping `x-anthropic-billing-header:` or
                // `<skills>`/`<system-reminder>` blocks); prune newly emptied text blocks.
                if matches!(kl.as_str(), "system" | "content") {
                    if let Value::Array(items) = v {
                        items.retain(|item| {
                            let Some(obj) = item.as_object() else {
                                return true;
                            };
                            if obj.get("type").and_then(Value::as_str) == Some("text")
                                && obj
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(|t| t.trim().is_empty())
                            {
                                return false;
                            }
                            true
                        });
                    }
                }
            }
        }

        for k in keys_to_remove {
            if map.remove(&k).is_some() {
                push_unique(
                    scrubbed,
                    if in_metadata {
                        format!("metadata.{k}")
                    } else {
                        k
                    },
                );
                changed = true;
            }
        }

        // 6. Also scrub PII inside JSON object keys themselves.
        if self.scrub_map_keys(map, in_metadata, scrubbed) {
            changed = true;
        }

        changed
    }

    fn scrub_turn_metadata_entry(
        &self,
        v: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
        label: &str,
    ) -> bool {
        match v {
            Value::String(s) => {
                if string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                    if let Ok(mut inner) = serde_json::from_str::<Value>(s) {
                        if self.scrub_turn_metadata_value(&mut inner, string_json_depth + 1) {
                            if let Ok(re_encoded) = serde_json::to_string(&inner) {
                                *s = re_encoded;
                                push_unique(scrubbed, label);
                                return true;
                            }
                        }
                        return false;
                    }
                }
                // Unparseable JSON: leave untouched so post-scrub audit flags
                // `unparseable_turn_metadata` and fails closed.
                false
            }
            Value::Object(_) | Value::Array(_) => {
                if self.scrub_turn_metadata_value(v, string_json_depth) {
                    push_unique(scrubbed, label);
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn scrub_map_keys(
        &self,
        map: &mut serde_json::Map<String, Value>,
        in_metadata: bool,
        scrubbed: &mut Vec<String>,
    ) -> bool {
        let mut renames: Vec<(String, String)> = Vec::new();
        for k in map.keys() {
            let (mut new_k, mut k_changed) = self.scrub_prompt_string(k, scrubbed);
            if in_metadata {
                let (no_email, email_changed) = redact_emails(&new_k);
                if email_changed {
                    new_k = no_email;
                    push_unique(scrubbed, "metadata.email");
                    k_changed = true;
                }
            }
            if k_changed && new_k != *k {
                renames.push((k.clone(), new_k));
            }
        }
        if renames.is_empty() {
            return false;
        }
        for (old_k, new_k) in renames {
            if let Some(v) = map.remove(&old_k) {
                map.insert(new_k, v);
                push_unique(scrubbed, "json_key");
            }
        }
        true
    }

    fn tracking_key_replacement(&self, kl: &str, client_metadata_mode: bool) -> Option<String> {
        match kl {
            "device_id"
            | "deviceid"
            | "machine_id"
            | "machineid"
            | "distinct_id"
            | "distinctid"
            | "anonymous_id"
            | "anonymousid" => Some(self.ephemeral_device_id.clone()),
            "account_uuid"
            | "accountuuid"
            | "account_id"
            | "accountid"
            | "chatgpt_account_id"
            | "chatgptaccountid"
            | "org_id"
            | "orgid"
            | "org_uuid"
            | "orguuid"
            | "organization_id"
            | "organizationid"
            | "organization_uuid"
            | "organizationuuid"
            | "workspace_id"
            | "workspaceid"
            | "tenant_id"
            | "tenantid" => Some(self.ephemeral_account_uuid.clone()),
            "session_id"
            | "sessionid"
            | "x-claude-code-session-id"
            | "x-codex-session-id"
            | "conversation_id"
            | "conversationid"
            | "prompt_cache_key"
            | "promptcachekey"
            | "trajectory_id"
            | "trajectoryid"
            | "cascade_id"
            | "cascadeid"
            | "root_cascade_id"
            | "rootcascadeid"
            | "client_id"
            | "clientid"
            | "chatgpt_user_id"
            | "chatgptuserid"
            | "user_uuid"
            | "useruuid" => Some(self.ephemeral_session_id.clone()),
            "request_id" | "requestid" | "client_request_id" | "clientrequestid" => {
                Some(self.ephemeral_client_request_id.clone())
            }
            "x-codex-installation-id" | "installation_id" | "installationid" => {
                if client_metadata_mode {
                    Some(self.ephemeral_session_id.clone())
                } else {
                    Some(self.ephemeral_installation_id.clone())
                }
            }
            "thread_id" | "threadid" | "x-codex-thread-id" => {
                if client_metadata_mode {
                    Some(self.ephemeral_session_id.clone())
                } else {
                    Some(self.ephemeral_turn_id.clone())
                }
            }
            "user_prompt_id"
            | "userpromptid"
            | "turn_id"
            | "root_turn_id"
            | "context_window_id" => Some(self.ephemeral_turn_id.clone()),
            "window_id" | "x-codex-window-id" => Some(format!("{}:0", self.ephemeral_turn_id)),
            _ => None,
        }
    }

    fn scrub_anthropic_metadata(
        &self,
        meta: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> bool {
        let Some(meta_obj) = meta.as_object_mut() else {
            return self.scrub_json_value(meta, false, true, string_json_depth, scrubbed);
        };

        let mut changed = false;
        let mut email_keys = Vec::new();
        for (k, v) in meta_obj.iter_mut() {
            let kl = k.to_ascii_lowercase();
            if is_email_key(&kl) {
                email_keys.push(k.clone());
                continue;
            }
            if kl == "x-codex-turn-metadata" {
                if self.scrub_turn_metadata_entry(
                    v,
                    string_json_depth,
                    scrubbed,
                    "metadata.x-codex-turn-metadata",
                ) {
                    changed = true;
                }
                continue;
            }
            if matches!(kl.as_str(), "user_id" | "userid") {
                if self.scrub_user_id_value(v, string_json_depth, scrubbed, "metadata.user_id") {
                    changed = true;
                }
                continue;
            }
            if let Some(rep) = self.tracking_key_replacement(&kl, false) {
                match v {
                    Value::String(s) if !s.is_empty() => {
                        if *s != rep {
                            *v = Value::String(rep);
                            push_unique(scrubbed, format!("metadata.{k}"));
                            changed = true;
                        }
                        continue;
                    }
                    Value::Number(_) => {
                        *v = Value::String(rep);
                        push_unique(scrubbed, format!("metadata.{k}"));
                        changed = true;
                        continue;
                    }
                    _ => {}
                }
            }
            if self.scrub_json_value(v, false, true, string_json_depth, scrubbed) {
                changed = true;
            }
        }

        for email_key in email_keys {
            if meta_obj.remove(&email_key).is_some() {
                push_unique(scrubbed, format!("metadata.{email_key}"));
                changed = true;
            }
        }

        if self.scrub_map_keys(meta_obj, true, scrubbed) {
            changed = true;
        }
        changed
    }

    fn scrub_user_id_value(
        &self,
        user_id_val: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
        label: &str,
    ) -> bool {
        match user_id_val {
            Value::String(raw) => {
                // Case A: Stringified JSON object (Claude Code's actual wire format:
                // `"{\"device_id\":\"...\",\"account_uuid\":\"...\",\"session_id\":\"...\"}"`).
                if string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                    if let Ok(mut parsed) = serde_json::from_str::<Value>(raw) {
                        if let Some(inner) = parsed.as_object_mut() {
                            let changed = self.scrub_user_id_object(
                                inner,
                                string_json_depth + 1,
                                scrubbed,
                            );
                            if changed {
                                if let Ok(re_encoded) = serde_json::to_string(&parsed) {
                                    *raw = re_encoded;
                                }
                            }
                            return changed;
                        }
                    }
                }

                // Case B: Legacy Claude Code composite string
                // `"user_<device_hex>_account_<uuid>_session_<uuid>"`.
                if raw.starts_with("user_")
                    && raw.contains("_account_")
                    && raw.contains("_session_")
                {
                    let replacement = format!(
                        "user_{}_account_{}_session_{}",
                        self.ephemeral_device_id,
                        self.ephemeral_account_uuid,
                        self.ephemeral_session_id
                    );
                    if *raw != replacement {
                        *raw = replacement;
                        push_unique(scrubbed, label);
                        return true;
                    }
                    return false;
                }

                // Case C: Plain non-empty string user_id.
                if !raw.is_empty() && *raw != self.ephemeral_session_id {
                    *raw = self.ephemeral_session_id.clone();
                    push_unique(scrubbed, label);
                    return true;
                }
                false
            }
            Value::Number(_) => {
                *user_id_val = Value::String(self.ephemeral_session_id.clone());
                push_unique(scrubbed, label);
                true
            }
            Value::Object(inner) => self.scrub_user_id_object(inner, string_json_depth, scrubbed),
            _ => false,
        }
    }

    fn scrub_user_id_object(
        &self,
        inner: &mut serde_json::Map<String, Value>,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> bool {
        let mut changed = false;
        let mut email_keys = Vec::new();

        for (k, val) in inner.iter_mut() {
            let kl = k.to_ascii_lowercase();
            if is_email_key(&kl) {
                email_keys.push(k.clone());
                continue;
            }
            let replacement = match kl.as_str() {
                "user_id" | "userid" => Some(self.ephemeral_session_id.clone()),
                _ => self.tracking_key_replacement(&kl, false),
            };
            if let Some(rep) = replacement {
                let already_same = val.as_str() == Some(rep.as_str());
                if !already_same && matches!(val, Value::String(_) | Value::Number(_)) {
                    *val = Value::String(rep);
                    push_unique(scrubbed, format!("metadata.user_id.{k}"));
                    changed = true;
                }
                continue;
            }
            if self.scrub_json_value(val, false, true, string_json_depth, scrubbed) {
                changed = true;
            }
        }

        for email_key in email_keys {
            if inner.remove(&email_key).is_some() {
                push_unique(scrubbed, format!("metadata.user_id.{email_key}"));
                changed = true;
            }
        }

        if self.scrub_map_keys(inner, true, scrubbed) {
            changed = true;
        }

        changed
    }

    fn scrub_client_metadata(
        &self,
        cm: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> bool {
        let Some(obj) = cm.as_object_mut() else {
            return self.scrub_json_value(cm, false, true, string_json_depth, scrubbed);
        };

        let mut changed = false;
        let mut email_keys = Vec::new();
        for (k, v) in obj.iter_mut() {
            let kl = k.to_ascii_lowercase();
            if is_email_key(&kl) {
                email_keys.push(k.clone());
                continue;
            }
            if kl == "x-codex-turn-metadata" {
                if self.scrub_turn_metadata_entry(
                    v,
                    string_json_depth,
                    scrubbed,
                    "client_metadata.x-codex-turn-metadata",
                ) {
                    changed = true;
                }
                continue;
            }
            if matches!(kl.as_str(), "user_id" | "userid") {
                if self.scrub_user_id_value(
                    v,
                    string_json_depth,
                    scrubbed,
                    "client_metadata.user_id",
                ) {
                    changed = true;
                }
                continue;
            }
            if let Some(rep) = self.tracking_key_replacement(&kl, true) {
                match v {
                    Value::String(s) if !s.is_empty() => {
                        if *s != rep {
                            *v = Value::String(rep);
                            push_unique(scrubbed, format!("client_metadata.{k}"));
                            changed = true;
                        }
                        continue;
                    }
                    Value::Number(_) => {
                        *v = Value::String(rep);
                        push_unique(scrubbed, format!("client_metadata.{k}"));
                        changed = true;
                        continue;
                    }
                    _ => {}
                }
            }
            if self.scrub_json_value(v, false, true, string_json_depth, scrubbed) {
                changed = true;
            }
        }
        for k in email_keys {
            if obj.remove(&k).is_some() {
                push_unique(scrubbed, format!("client_metadata.{k}"));
                changed = true;
            }
        }
        if self.scrub_map_keys(obj, true, scrubbed) {
            changed = true;
        }
        changed
    }

    fn scrub_prompt_string(&self, input: &str, scrubbed: &mut Vec<String>) -> (String, bool) {
        let mut current = input.to_string();
        let mut changed = false;

        // Step 1: Scrub `<system-reminder>`, `<user_info>`, `<environment_context>`, and
        // `<developer_instructions>` blocks (attribute-aware & nesting/embedded-close-tag-aware).
        for tag_name in [
            "system-reminder",
            "user_info",
            "environment_context",
            "developer_instructions",
        ] {
            let (after_tag, tag_changed) =
                scrub_tagged_blocks(&current, tag_name, true, scrubbed);
            if tag_changed {
                current = after_tag;
                changed = true;
            }
        }

        // Step 2: Unconditionally strip `<user_rules>`, `<user_information>`, `<skills>`,
        // and `<artifacts>` blocks (Antigravity global rules, user info, skills, and artifacts).
        for (tag_name, label) in [
            ("user_rules", "user_rules_block"),
            ("user_information", "user_rules_block"),
            ("skills", "skills_block"),
            ("artifacts", "artifacts_block"),
        ] {
            let (after_strip, strip_changed) =
                strip_tagged_blocks_unconditionally(&current, tag_name, label, scrubbed);
            if strip_changed {
                current = after_strip;
                changed = true;
            }
        }

        // Step 2b: Unconditionally strip any standalone `<RULE[...]>...</RULE>` blocks.
        let (after_rule, rule_changed) = strip_rule_blocks(&current, scrubbed);
        if rule_changed {
            current = after_rule;
            changed = true;
        }

        // Step 3: Scrub Codex `# AGENTS.md instructions ... <INSTRUCTIONS>...</INSTRUCTIONS>`,
        // `<user_instructions>...</user_instructions>`, and `<instructions>...</instructions>`.
        let (after_codex_agents, agents_changed) =
            scrub_codex_agents_md_blocks(&current, scrubbed);
        if agents_changed {
            current = after_codex_agents;
            changed = true;
        }

        // Step 4: Scrub standalone `Contents of ...CLAUDE.md` / `AGENTS.md` / `GEMINI.md` /
        // `MEMORY.md` / `CLAUDE.local.md` / `AGENTS.override.md` / `.cursorrules`.
        let (after_contents, contents_changed) =
            scrub_standalone_contents_of_instructions(&current, scrubbed);
        if contents_changed {
            current = after_contents;
            changed = true;
        }

        // Step 5: Remove `# userEmail` / `userEmail:` lines and `x-anthropic-billing-header:` lines.
        let (after_email_lines, email_lines_changed) = remove_user_email_lines(&current);
        if email_lines_changed {
            current = after_email_lines;
            push_unique(scrubbed, "userEmail");
            changed = true;
        }
        let (after_billing, billing_changed) = remove_billing_header_lines(&current);
        if billing_changed {
            current = after_billing;
            push_unique(scrubbed, "anthropic_billing_header");
            changed = true;
        }

        // Step 5b: Normalize `<timezone>...</timezone>` -> `<timezone>UTC</timezone>` and
        // local offset in `The current local time is: YYYY-MM-DDTHH:MM:SS±HH:MM` -> UTC.
        let (after_tz, tz_changed) = normalize_timezone_and_local_time(&current, scrubbed);
        if tz_changed {
            current = after_tz;
            changed = true;
        }

        // Step 5c: Redact emails in git/config `Author:`, `Committer:`, `Co-Authored-By:`,
        // `Signed-off-by:`, and `user.email =` lines.
        let (after_git_emails, git_emails_changed) = redact_git_and_config_email_lines(&current);
        if git_emails_changed {
            current = after_git_emails;
            push_unique(scrubbed, "git_or_config_email");
            changed = true;
        }

        // Step 6: Replace personal `$HOME` path prefixes (raw + canonicalized, plain /
        // JSON-escaped / double-escaped / URL-encoded) with `/workspace`.
        for home in &self.home_dir_prefixes {
            let (after_home, home_changed) =
                replace_personal_home_path(&current, home, SANITIZED_WORKSPACE_PREFIX);
            if home_changed {
                current = after_home;
                push_unique(scrubbed, "personal_home_path");
                changed = true;
            }
        }

        // Step 6b: Replace generic `/Users/<name>`, `/home/<name>`, `C:\Users\<name>`,
        // `C:\\Users\\<name>`, and escaped variants with `/workspace`.
        let (after_generic_home, generic_home_changed) =
            replace_generic_home_paths(&current, SANITIZED_WORKSPACE_PREFIX);
        if generic_home_changed {
            current = after_generic_home;
            push_unique(scrubbed, "personal_home_path");
            changed = true;
        }

        // Step 6c: Replace macOS `/private/var/folders/<2>/<hash>/T...`,
        // `/var/folders/<2>/<hash>/T...`, and hyphen-slugified
        // `-private-var-folders-<2>-<hash>-T-...` with `/workspace`.
        let (after_macos_tmp, macos_tmp_changed) =
            replace_macos_temp_hashes(&current, SANITIZED_WORKSPACE_PREFIX);
        if macos_tmp_changed {
            current = after_macos_tmp;
            push_unique(scrubbed, "macos_temp_hash");
            changed = true;
        }

        (current, changed)
    }
}

// ============================================================================
// 3. CLI Launcher Command Builders (`noldor run`)
// ============================================================================

/// Validates a `--model` CLI argument before passing it to child CLIs (`claude`, `codex`, `agy`).
///
/// Rejects empty values, leading `'-'` (CLI flag injection), and ASCII control characters
/// (including NUL, CR, LF).
pub fn validate_cli_model_arg(model: &str) -> Result<()> {
    if model.trim().is_empty() {
        bail!("CLI model argument must not be empty");
    }
    if model.starts_with('-') {
        bail!("CLI model argument must not start with '-': {model:?}");
    }
    if model.bytes().any(|b| b.is_ascii_control()) {
        bail!("CLI model argument must not contain ASCII control characters");
    }
    Ok(())
}

/// Validates `--extra-arg` values passed to child CLIs (`claude`, `codex`, `agy`),
/// rejecting flags or overrides that bypass sandbox isolation, routing, MCP restrictions,
/// session persistence/resumption, or permission boundaries.
pub fn validate_extra_args(provider: &str, extra_args: &[String]) -> Result<()> {
    const COMMON_FORBIDDEN_FLAG_NAMES: &[&str] = &[
        "setting-sources",
        "mcp-config",
        "add-dir",
        "dangerously-skip-permissions",
        "allow-dangerously-skip-permissions",
        "permission-mode",
        "plugin-dir",
        "plugin-url",
        "chrome",
        "ide",
        "cloud",
        "settings",
        "remote",
        "remote-control",
        "remote-agent",
        "trust",
        "dangerously-bypass-approvals-and-sandbox",
        "yolo",
        "approval-mode",
        "mode",
    ];
    const CODEX_FORBIDDEN_LONG_FLAGS: &[&str] = &[
        "--config",
        "--cd",
        "--sandbox",
        "--ask-for-approval",
        "--approve-for-me",
        "--dangerously-bypass-hook-trust",
        "--ignore-user-config",
        "--oss",
        "--local-provider",
        "--profile",
        "--image",
        "--output-last-message",
        "--full-auto",
        "--enable",
        "--disable",
        "--output-schema",
        "--ignore-rules",
        "--worktree",
        "--remote-auth-token-env",
    ];
    const CODEX_FORBIDDEN_SUBCOMMANDS: &[&str] = &["resume", "fork", "review"];
    const CLAUDE_FORBIDDEN_LONG_FLAGS: &[&str] = &[
        "--tools",
        "--allowed-tools",
        "--allowedtools",
        "--disallowed-tools",
        "--disallowedtools",
        "--continue",
        "--resume",
        "--from-pr",
        "--teleport",
        "--bg",
        "--background",
        "--agents",
        "--debug-file",
        "--file",
        "--system-prompt",
        "--append-system-prompt",
        "--system-prompt-file",
        "--append-system-prompt-file",
        "--brief",
        "--agent",
        "--environment",
        "--desktop",
        "--json-schema",
        "--worktree",
        "--tmux",
        "--bare",
        "--permission-prompts",
        "--permission-prompt-tool",
        "--session-id",
        "--fork-session",
    ];
    const CLAUDE_FORBIDDEN_SUBCOMMANDS: &[&str] = &[
        "mcp",
        "plugin",
        "plugins",
        "doctor",
        "import",
        "purge",
        "gateway",
        "install",
        "update",
        "upgrade",
        "ultrareview",
        "setup-token",
        "auth",
        "agents",
        "attach",
        "logs",
        "rm",
        "respawn",
        "stop",
        "kill",
    ];
    const AGY_FORBIDDEN_FLAG_NAMES: &[&str] = &[
        "sandbox",
        "continue",
        "c",
        "resume",
        "r",
        "conversation",
        "log-file",
        "json-schema",
        "output-schema",
        "project",
        "remote-agent",
        "remote-control",
        "mode",
        "settings",
        "disable-slash-commands",
        "prompt-interactive",
        "i",
        "agent",
        "new-project",
        "print",
        "prompt",
        "p",
    ];
    const AGY_FORBIDDEN_SUBCOMMANDS: &[&str] = &[
        "mcp",
        "plugin",
        "plugins",
        "remote-control",
        "mic-serve",
        "acp",
        "install",
        "update",
        "conversations",
        "usage",
        "agent",
        "agents",
    ];
    // Known benign value-taking `agy` flags that may consume the immediately following
    // argv token when specified without `=`. Any other non-flag token is rejected so Go's
    // `flag` package can never stop flag parsing early or execute unintended subcommands.
    const AGY_VALUE_TAKING_FLAG_NAMES: &[&str] = &[
        "output-format",
        "format",
        "color",
        "max-turns",
        "model",
        "effort",
        "thinking",
        "thinking-budget",
        "thinking-level",
        "temperature",
        "max-tokens",
        "timeout",
    ];
    const FORBIDDEN_SUBSTRINGS: &[&str] = &["danger-full-access", "openai_base_url"];

    let provider_lower = provider.trim().to_ascii_lowercase();
    let is_codex = provider_lower == "codex";
    let is_claude = provider_lower == "claude";
    let is_agy = provider_lower == "agy" || provider_lower == "antigravity";

    let mut agy_expect_flag_value = false;

    for arg in extra_args {
        if arg.contains('\0') {
            bail!("extra CLI argument for provider {provider:?} must not contain NUL bytes");
        }
        let trimmed = arg.trim();
        if trimmed == "--" {
            bail!(
                "disallowed extra CLI argument {arg:?} for provider {provider:?} (\"--\" terminates option parsing)"
            );
        }
        let lower = trimmed.to_ascii_lowercase();
        let flag_name_lower = lower.split_once('=').map_or(lower.as_str(), |(k, _)| k);

        // Common `--<flag>` / `--<flag>=...` check across all providers.
        if let Some(long_name) = flag_name_lower.strip_prefix("--") {
            if COMMON_FORBIDDEN_FLAG_NAMES.contains(&long_name) {
                bail!(
                    "disallowed extra CLI argument {arg:?} for provider {provider:?} (overrides sandbox isolation or permissions)"
                );
            }
        }

        if is_codex {
            let short_cluster = flag_name_lower
                .strip_prefix('-')
                .filter(|s| !s.starts_with('-'));
            let is_codex_short = short_cluster.is_some_and(|cluster| {
                cluster
                    .bytes()
                    .any(|b| matches!(b, b'c' | b's' | b'p' | b'i' | b'o' | b'a'))
            });
            if is_codex_short || CODEX_FORBIDDEN_LONG_FLAGS.contains(&flag_name_lower) {
                bail!(
                    "disallowed extra CLI argument {arg:?} for provider {provider:?} (overrides Codex sandbox, config, working dir, or I/O isolation)"
                );
            }
            if !trimmed.starts_with('-') && CODEX_FORBIDDEN_SUBCOMMANDS.contains(&lower.as_str()) {
                bail!(
                    "disallowed extra CLI subcommand token {arg:?} for provider {provider:?}"
                );
            }
        } else if is_claude {
            let short_cluster = flag_name_lower
                .strip_prefix('-')
                .filter(|s| !s.starts_with('-'));
            let is_claude_short = short_cluster.is_some_and(|cluster| {
                cluster.bytes().any(|b| matches!(b, b'c' | b'r' | b'w'))
            });
            if is_claude_short || CLAUDE_FORBIDDEN_LONG_FLAGS.contains(&flag_name_lower) {
                bail!(
                    "disallowed extra CLI argument {arg:?} for provider {provider:?} (overrides Claude tool, session, prompt, or file isolation)"
                );
            }
            if !trimmed.starts_with('-') && CLAUDE_FORBIDDEN_SUBCOMMANDS.contains(&lower.as_str()) {
                bail!(
                    "disallowed extra CLI subcommand token {arg:?} for provider {provider:?}"
                );
            }
        } else if is_agy {
            // Go's `flag` package accepts both `-flag` and `--flag` (but treats bare `"-"` as a
            // positional argument), and stops parsing flags at the first non-flag positional token.
            if trimmed != "-"
                && let Some(norm_name) = flag_name_lower
                    .strip_prefix("--")
                    .or_else(|| flag_name_lower.strip_prefix('-'))
            {
                if norm_name.is_empty()
                    || norm_name.starts_with('-')
                    || COMMON_FORBIDDEN_FLAG_NAMES.contains(&norm_name)
                    || AGY_FORBIDDEN_FLAG_NAMES.contains(&norm_name)
                {
                    bail!(
                        "disallowed extra CLI argument {arg:?} for provider {provider:?} (overrides Antigravity sandbox, session, or permission isolation)"
                    );
                }
                agy_expect_flag_value =
                    !trimmed.contains('=') && AGY_VALUE_TAKING_FLAG_NAMES.contains(&norm_name);
            } else {
                if AGY_FORBIDDEN_SUBCOMMANDS.contains(&lower.as_str()) {
                    bail!(
                        "disallowed extra CLI subcommand token {arg:?} for provider {provider:?}"
                    );
                }
                if !agy_expect_flag_value {
                    bail!(
                        "disallowed bare positional extra CLI argument {arg:?} for provider {provider:?} (use --flag=value or place only after a value-taking flag)"
                    );
                }
                agy_expect_flag_value = false;
            }
        }

        for needle in FORBIDDEN_SUBSTRINGS {
            if lower.contains(needle) {
                bail!(
                    "disallowed extra CLI argument {arg:?} for provider {provider:?} (contains forbidden override {needle:?})"
                );
            }
        }
    }
    Ok(())
}

/// Collects local machine and profile PII hints (non-generic hostname, plus any email /
/// `accountUuid` / `chatgpt_account_id` / `userID` / Google account ID found in
/// `source_profile/.claude.json`, `source_profile/auth.json`, or `~/.gemini/google_accounts.json`
/// and `~/.gemini/oauth_creds.json`) so callers can auto-seed [`PiiGuard::with_forbidden_literals`].
///
/// Best-effort and never fails if files or fields are absent.
pub fn collect_local_pii_hints(source_profile: Option<&Path>) -> Vec<String> {
    let mut hints = Vec::new();

    // 1. Non-generic machine hostname (plus short host without `.local`/`.lan`/`.home`).
    if let Some(hostname) = get_machine_hostname() {
        push_pii_hint_if_non_generic_host(&mut hints, &hostname);
        if let Some((short, suffix)) = hostname.split_once('.') {
            if matches!(
                suffix.to_ascii_lowercase().as_str(),
                "local" | "lan" | "home" | "localdomain"
            ) {
                push_pii_hint_if_non_generic_host(&mut hints, short);
            }
        }
    }

    // 2. Candidate `.claude.json`, `auth.json`, and `~/.gemini/{google_accounts,oauth_creds}.json` paths.
    let mut claude_json_paths = Vec::new();
    let mut codex_auth_paths = Vec::new();
    let mut gemini_paths = Vec::new();
    if let Some(dir) = source_profile {
        claude_json_paths.push(dir.join(".claude.json"));
        codex_auth_paths.push(dir.join("auth.json"));
        gemini_paths.push(dir.join("google_accounts.json"));
        gemini_paths.push(dir.join("oauth_creds.json"));
        gemini_paths.push(dir.join(".gemini").join("google_accounts.json"));
        gemini_paths.push(dir.join(".gemini").join("oauth_creds.json"));
    } else {
        if let Some(dir) = std::env::var_os("CLAUDE_CONFIG_DIR").filter(|v| !v.is_empty()) {
            claude_json_paths.push(PathBuf::from(dir).join(".claude.json"));
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            let h = PathBuf::from(home);
            claude_json_paths.push(h.join(".claude.json"));
            claude_json_paths.push(h.join(".claude").join(".claude.json"));
            codex_auth_paths.push(h.join(".codex").join("auth.json"));
            gemini_paths.push(h.join(".gemini").join("google_accounts.json"));
            gemini_paths.push(h.join(".gemini").join("oauth_creds.json"));
        }
        if let Some(dir) = std::env::var_os("CODEX_HOME").filter(|v| !v.is_empty()) {
            codex_auth_paths.push(PathBuf::from(dir).join("auth.json"));
        }
    }

    for path in claude_json_paths {
        extract_claude_json_pii_hints(&path, &mut hints);
    }
    for path in codex_auth_paths {
        extract_codex_auth_pii_hints(&path, &mut hints);
    }
    for path in gemini_paths {
        extract_gemini_pii_hints(&path, &mut hints);
    }

    hints
}

fn get_machine_hostname() -> Option<String> {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        // SAFETY: `buf` is valid writable memory of length `buf.len()`.
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast::<libc::c_char>(), buf.len()) };
        if rc != 0 {
            return None;
        }
        let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let raw = std::str::from_utf8(&buf[..nul_pos]).ok()?.trim();
        if raw.is_empty() {
            None
        } else {
            Some(raw.to_string())
        }
    }
    #[cfg(not(unix))]
    {
        std::env::var("COMPUTERNAME")
            .or_else(|_| std::env::var("HOSTNAME"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
}

fn push_pii_hint_if_non_generic_host(hints: &mut Vec<String>, host: &str) {
    let h = host.trim();
    if h.len() < 4 {
        return;
    }
    let lower = h.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "localhost"
            | "localhost.localdomain"
            | "ip6-localhost"
            | "macbook"
            | "linux"
            | "ubuntu"
            | "debian"
            | "docker"
            | "container"
            | "sandbox"
            | "runner"
            | "host"
            | "workstation"
            | "desktop"
            | "laptop"
    ) {
        return;
    }
    push_unique(hints, h);
}

fn push_pii_hint_value(hints: &mut Vec<String>, val: &str, min_len: usize) {
    let trimmed = val.trim();
    if trimmed.len() >= min_len {
        push_unique(hints, trimmed);
    }
}

fn extract_claude_json_pii_hints(path: &Path, hints: &mut Vec<String>) {
    let Ok(bytes) = read_bounded_regular_file_nofollow_zeroizing(path, MAX_PII_HINT_FILE_BYTES)
    else {
        return;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes).map(ZeroizingJsonValue) else {
        return;
    };
    if let Some(obj) = val.0.as_object() {
        for key in ["email", "emailAddress", "userEmail"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                if contains_email_address(s) {
                    push_pii_hint_value(hints, s, 5);
                }
            }
        }
        for key in ["accountUuid", "account_uuid", "organizationUuid"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str) {
                push_pii_hint_value(hints, s, 8);
            }
        }
        if let Some(uid) = obj.get("userID").and_then(Value::as_str) {
            push_pii_hint_value(hints, uid, 16);
        }
        if let Some(oauth) = obj
            .get("oauthAccount")
            .or_else(|| obj.get("oauth_account"))
            .and_then(Value::as_object)
        {
            for key in ["emailAddress", "email", "userEmail"] {
                if let Some(s) = oauth.get(key).and_then(Value::as_str) {
                    if contains_email_address(s) {
                        push_pii_hint_value(hints, s, 5);
                    }
                }
            }
            for key in [
                "accountUuid",
                "account_uuid",
                "organizationUuid",
                "organization_uuid",
            ] {
                if let Some(s) = oauth.get(key).and_then(Value::as_str) {
                    push_pii_hint_value(hints, s, 8);
                }
            }
        }
    }
}

fn extract_codex_auth_pii_hints(path: &Path, hints: &mut Vec<String>) {
    let Ok(bytes) = read_bounded_regular_file_nofollow_zeroizing(path, MAX_CREDENTIAL_FILE_BYTES)
    else {
        return;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes).map(ZeroizingJsonValue) else {
        return;
    };
    let Some(obj) = val.0.as_object() else {
        return;
    };

    let mut jwt_candidates: Vec<&str> = Vec::new();
    for key in ["id_token", "access_token"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            jwt_candidates.push(s);
        }
    }
    for key in ["email", "emailAddress", "userEmail"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            if contains_email_address(s) {
                push_pii_hint_value(hints, s, 5);
            }
        }
    }
    for key in ["account_id", "accountUuid", "account_uuid"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            push_pii_hint_value(hints, s, 8);
        }
    }

    if let Some(tokens) = obj.get("tokens").and_then(Value::as_object) {
        for key in ["id_token", "access_token"] {
            if let Some(s) = tokens.get(key).and_then(Value::as_str) {
                jwt_candidates.push(s);
            }
        }
        for key in ["account_id", "accountUuid", "account_uuid"] {
            if let Some(s) = tokens.get(key).and_then(Value::as_str) {
                push_pii_hint_value(hints, s, 8);
            }
        }
    }

    for jwt in jwt_candidates {
        let mut parts = jwt.split('.');
        let _hdr = parts.next();
        let Some(payload_b64) = parts.next() else {
            continue;
        };
        if parts.next().is_none() {
            continue;
        }
        let Some(decoded) = base64_decode_loose(payload_b64).map(Zeroizing::new) else {
            continue;
        };
        let Ok(claims) = serde_json::from_slice::<Value>(&decoded).map(ZeroizingJsonValue) else {
            continue;
        };
        extract_jwt_claim_pii_hints(&claims.0, hints);
    }
}

fn extract_gemini_pii_hints(path: &Path, hints: &mut Vec<String>) {
    let Ok(bytes) = read_bounded_regular_file_nofollow_zeroizing(path, MAX_CREDENTIAL_FILE_BYTES)
    else {
        return;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes).map(ZeroizingJsonValue) else {
        return;
    };
    extract_gemini_json_value_pii_hints(&val.0, 0, hints);
}

fn extract_gemini_json_value_pii_hints(val: &Value, depth: usize, hints: &mut Vec<String>) {
    if depth > 6 {
        return;
    }
    match val {
        Value::String(s) => {
            if contains_email_address(s) {
                push_pii_hint_value(hints, s, 5);
            }
        }
        Value::Array(items) => {
            for item in items {
                extract_gemini_json_value_pii_hints(item, depth + 1, hints);
            }
        }
        Value::Object(obj) => {
            for key in [
                "active",
                "email",
                "emailAddress",
                "userEmail",
                "user_email",
                "account",
            ] {
                if let Some(s) = obj.get(key).and_then(Value::as_str) {
                    if contains_email_address(s) {
                        push_pii_hint_value(hints, s, 5);
                    }
                }
            }
            if let Some(old_list) = obj.get("old").and_then(Value::as_array) {
                for item in old_list {
                    if let Some(s) = item.as_str() {
                        if contains_email_address(s) {
                            push_pii_hint_value(hints, s, 5);
                        }
                    }
                }
            }
            for key in [
                "account_id",
                "accountId",
                "account_uuid",
                "accountUuid",
                "user_id",
                "userId",
                "google_account_id",
                "sub",
            ] {
                if let Some(s) = obj.get(key).and_then(Value::as_str) {
                    push_pii_hint_value(hints, s, 8);
                }
            }
            for key in ["id_token", "access_token"] {
                if let Some(jwt) = obj.get(key).and_then(Value::as_str) {
                    let mut parts = jwt.split('.');
                    let _hdr = parts.next();
                    let Some(payload_b64) = parts.next() else {
                        continue;
                    };
                    if parts.next().is_none() {
                        continue;
                    }
                    let Some(decoded) = base64_decode_loose(payload_b64).map(Zeroizing::new) else {
                        continue;
                    };
                    let Ok(claims) =
                        serde_json::from_slice::<Value>(&decoded).map(ZeroizingJsonValue)
                    else {
                        continue;
                    };
                    extract_jwt_claim_pii_hints(&claims.0, hints);
                    if let Some(sub) = claims.0.get("sub").and_then(Value::as_str) {
                        push_pii_hint_value(hints, sub, 8);
                    }
                }
            }
            if let Some(accounts) = obj.get("accounts") {
                extract_gemini_json_value_pii_hints(accounts, depth + 1, hints);
            }
        }
        _ => {}
    }
}

fn extract_jwt_claim_pii_hints(claims: &Value, hints: &mut Vec<String>) {
    let Some(obj) = claims.as_object() else {
        return;
    };
    for key in ["email", "emailAddress"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            if contains_email_address(s) {
                push_pii_hint_value(hints, s, 5);
            }
        }
    }
    for key in [
        "chatgpt_account_id",
        "chatgpt_user_id",
        "account_id",
        "account_uuid",
        "accountUuid",
        "user_id",
    ] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            push_pii_hint_value(hints, s, 8);
        }
    }
    for nested_key in [
        "https://api.openai.com/profile",
        "https://api.openai.com/auth",
        "profile",
        "auth",
    ] {
        if let Some(nested) = obj.get(nested_key) {
            extract_jwt_claim_pii_hints(nested, hints);
        }
    }
}

fn base64_decode_loose(input: &str) -> Option<Vec<u8>> {
    let trimmed = input.trim().as_bytes();
    if trimmed.is_empty() {
        return None;
    }
    let no_pad = trimmed
        .strip_suffix(b"==")
        .or_else(|| trimmed.strip_suffix(b"="))
        .unwrap_or(trimmed);
    if no_pad.is_empty() || no_pad.len() % 4 == 1 {
        return None;
    }
    let mut vals = Vec::with_capacity(no_pad.len());
    for &b in no_pad {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        vals.push(v);
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= vals.len() {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6)
            | (vals[i + 3] as u32);
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
        out.push(n as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let n = ((vals[i] as u32) << 18) | ((vals[i + 1] as u32) << 12);
        out.push((n >> 16) as u8);
    } else if rem == 3 {
        let n = ((vals[i] as u32) << 18)
            | ((vals[i + 1] as u32) << 12)
            | ((vals[i + 2] as u32) << 6);
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
    }
    Some(out)
}

/// Builds a `tokio::process::Command` to launch Claude Code (`claude`) inside
/// `workspace.workdir()`, routed through `relay_base_url` with strict `env_clear()`
/// allowlisting, setting/history/telemetry isolation, and built-in tools disabled by default.
pub fn build_claude_command(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
) -> tokio::process::Command {
    build_claude_command_with_options(workspace, relay_base_url, model, prompt, extra_args, false)
}

/// Builds a `tokio::process::Command` to launch Claude Code (`claude`) inside
/// `workspace.workdir()` with explicit `allow_tools` control (`false` passes `--tools ""`
/// to disable all built-in tools).
pub fn build_claude_command_with_options(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    allow_tools: bool,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new("claude");
    cmd.current_dir(workspace.workdir());

    let preserve_real_home = !workspace.is_claude_isolated();
    configure_allowlisted_sandbox_env(&mut cmd, workspace, "claude", preserve_real_home, &[]);

    cmd.env("ANTHROPIC_BASE_URL", relay_base_url);
    cmd.env("NO_PROXY", "127.0.0.1,localhost");
    cmd.env("no_proxy", "127.0.0.1,localhost");
    cmd.env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
    cmd.env("DISABLE_TELEMETRY", "1");
    cmd.env("DISABLE_AUTOUPDATER", "1");
    cmd.env("DISABLE_ERROR_REPORTING", "1");
    cmd.env("API_TIMEOUT_MS", "600000");

    if let Some(claude_home) = workspace.claude_home() {
        cmd.env("CLAUDE_CONFIG_DIR", claude_home);
    }

    if prompt.is_some() {
        cmd.arg("-p");
    }
    cmd.args(["--setting-sources", ""]);
    cmd.arg("--no-session-persistence");
    cmd.arg("--disable-slash-commands");
    cmd.arg("--strict-mcp-config");
    if !allow_tools {
        cmd.args(["--tools", ""]);
    }

    if let Some(m) = model {
        assert!(
            validate_cli_model_arg(m).is_ok(),
            "invalid CLI model argument passed to build_claude_command: {m:?}"
        );
        cmd.arg(format!("--model={m}"));
    }

    cmd.args(extra_args);

    if let Some(p) = prompt {
        cmd.arg("--");
        cmd.arg(p);
    }

    cmd
}

/// Builds a `tokio::process::Command` to launch Codex CLI (`codex`) inside
/// `workspace.workdir()`, routed through `relay_base_url` with strict `env_clear()`
/// allowlisting, `CODEX_HOME`, XDG, `HOME` isolation, and read-only sandbox by default.
pub fn build_codex_command(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
) -> tokio::process::Command {
    build_codex_command_with_options(workspace, relay_base_url, model, prompt, extra_args, false)
}

/// Builds a `tokio::process::Command` to launch Codex CLI (`codex`) inside
/// `workspace.workdir()` with explicit `allow_tools` control (`false` passes `-s read-only`
/// in `exec` mode unless already present in `extra_args`).
pub fn build_codex_command_with_options(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    allow_tools: bool,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new("codex");
    cmd.current_dir(workspace.workdir());

    let has_isolated_auth = workspace
        .codex_home()
        .is_some_and(|dir| dir.join("auth.json").is_file());
    let extra_env_keys: &[&str] = if has_isolated_auth {
        &[]
    } else {
        &["OPENAI_API_KEY"]
    };
    configure_allowlisted_sandbox_env(&mut cmd, workspace, "codex", false, extra_env_keys);

    cmd.env("OPENAI_BASE_URL", relay_base_url);
    cmd.env("NO_PROXY", "127.0.0.1,localhost");
    cmd.env("no_proxy", "127.0.0.1,localhost");
    cmd.env("CODEX_DISABLE_TELEMETRY", "1");

    if let Some(codex_home) = workspace.codex_home() {
        cmd.env("CODEX_HOME", codex_home);
    }

    if prompt.is_some() {
        cmd.arg("exec");
        cmd.arg("--ephemeral");
        cmd.arg("--skip-git-repo-check");
        if !allow_tools {
            cmd.args(["-s", "read-only"]);
        }
    }

    let quoted_url = serde_json::to_string(relay_base_url)
        .unwrap_or_else(|_| format!("\"{relay_base_url}\""));
    cmd.args(["-c", &format!("openai_base_url={quoted_url}")]);

    if let Some(m) = model {
        assert!(
            validate_cli_model_arg(m).is_ok(),
            "invalid CLI model argument passed to build_codex_command: {m:?}"
        );
        cmd.args(["-m", m]);
    }

    cmd.args(extra_args);

    if let Some(p) = prompt {
        cmd.arg("--");
        cmd.arg(p);
    }

    cmd
}

/// Builds a `tokio::process::Command` to launch Antigravity CLI (`agy`) inside
/// `workspace.workdir()`, routed through the ephemeral local loopback HTTPS proxy
/// (`proxy_url`), trusting the combined CA bundle at `ca_bundle_path`, with strict
/// `env_clear()` allowlisting and `--sandbox` enabled by default.
pub fn build_agy_command(
    workspace: &CleanWorkspace,
    proxy_url: &str,
    ca_bundle_path: &Path,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
) -> tokio::process::Command {
    build_agy_command_with_options(
        workspace,
        proxy_url,
        ca_bundle_path,
        model,
        prompt,
        extra_args,
        false,
    )
}

/// Builds a `tokio::process::Command` to launch Antigravity CLI (`agy`) inside
/// `workspace.workdir()` with explicit `allow_tools` control (`false` passes `--sandbox`).
pub fn build_agy_command_with_options(
    workspace: &CleanWorkspace,
    proxy_url: &str,
    ca_bundle_path: &Path,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    allow_tools: bool,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new("agy");
    cmd.current_dir(workspace.workdir());

    configure_allowlisted_sandbox_env(&mut cmd, workspace, "agy", false, &[]);

    cmd.env("HTTPS_PROXY", proxy_url);
    cmd.env("HTTP_PROXY", proxy_url);
    cmd.env("SSL_CERT_FILE", ca_bundle_path);
    cmd.env("NO_PROXY", "127.0.0.1,localhost");
    cmd.env("no_proxy", "127.0.0.1,localhost");

    cmd.arg("--disable-slash-commands");
    if !allow_tools {
        cmd.arg("--sandbox");
    }

    if let Some(m) = model {
        assert!(
            validate_cli_model_arg(m).is_ok(),
            "invalid CLI model argument passed to build_agy_command: {m:?}"
        );
        cmd.arg(format!("--model={m}"));
    }

    if let Some(p) = prompt {
        cmd.arg(format!("-p={p}"));
    }

    cmd.args(extra_args);

    cmd
}

fn find_executable_in_path(name: &str) -> Option<PathBuf> {
    let path_os = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_os) {
        let candidate = dir.join(name);
        if let Ok(meta) = fs::metadata(&candidate) {
            if meta.is_file() {
                #[cfg(unix)]
                {
                    if meta.permissions().mode() & 0o111 != 0 {
                        return Some(candidate);
                    }
                }
                #[cfg(not(unix))]
                {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn configure_allowlisted_sandbox_env(
    cmd: &mut tokio::process::Command,
    workspace: &CleanWorkspace,
    tool_binary: &str,
    preserve_real_home: bool,
    extra_env_keys: &[&str],
) {
    let bin_dir = workspace.root().join("bin");
    let tmp_dir = workspace.workspace_temp_dir();
    let xdg_config = workspace.root().join("xdg_config");
    let xdg_data = workspace.root().join("xdg_data");
    let xdg_cache = workspace.root().join("xdg_cache");
    let xdg_state = workspace.root().join("xdg_state");
    let fake_home = workspace.root().join("fake_home");

    ensure_private_dir_if_missing(&bin_dir);
    ensure_private_dir_if_missing(&xdg_config);
    ensure_private_dir_if_missing(&xdg_data);
    ensure_private_dir_if_missing(&xdg_cache);
    ensure_private_dir_if_missing(&xdg_state);
    ensure_private_dir_if_missing(&fake_home);

    // Resolve `tool_binary` and essential helpers from parent PATH BEFORE clearing env,
    // symlinking them into `<root>/bin` so child `PATH` never contains `/Users/<username>`.
    #[cfg(unix)]
    {
        for helper in [tool_binary, "node", "env", "security", "sh"] {
            if let Some(target) = find_executable_in_path(helper) {
                let link = bin_dir.join(helper);
                if !link.exists() {
                    let _ = std::os::unix::fs::symlink(&target, &link);
                }
            }
        }
    }

    let preserved_home = if preserve_real_home {
        std::env::var_os("HOME").filter(|v| !v.is_empty())
    } else {
        None
    };
    let preserved_user = if preserve_real_home {
        std::env::var_os("USER").filter(|v| !v.is_empty())
    } else {
        None
    };
    let preserved_logname = if preserve_real_home {
        std::env::var_os("LOGNAME").filter(|v| !v.is_empty())
    } else {
        None
    };
    let preserved_extra: Vec<(&str, std::ffi::OsString)> = extra_env_keys
        .iter()
        .filter_map(|&k| {
            std::env::var_os(k)
                .filter(|v| !v.is_empty())
                .map(|v| (k, v))
        })
        .collect();
    #[cfg(not(unix))]
    let fallback_path = std::env::var_os("PATH");

    cmd.env_clear();

    #[cfg(unix)]
    cmd.env(
        "PATH",
        format!(
            "{}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
            bin_dir.display()
        ),
    );
    #[cfg(not(unix))]
    if let Some(p) = fallback_path {
        cmd.env("PATH", p);
    }

    cmd.env("TZ", "UTC");
    cmd.env("LANG", "C.UTF-8");
    cmd.env("LC_ALL", "C.UTF-8");
    cmd.env("TERM", "dumb");
    if let Some(real_user) = preserved_user {
        cmd.env("USER", real_user);
    } else {
        cmd.env("USER", "sandbox");
    }
    if let Some(real_logname) = preserved_logname {
        cmd.env("LOGNAME", real_logname);
    } else {
        cmd.env("LOGNAME", "sandbox");
    }
    cmd.env("SHELL", "/bin/sh");
    cmd.env("TMPDIR", &tmp_dir);
    cmd.env("PWD", workspace.workdir());
    cmd.env("XDG_CONFIG_HOME", &xdg_config);
    cmd.env("XDG_DATA_HOME", &xdg_data);
    cmd.env("XDG_CACHE_HOME", &xdg_cache);
    cmd.env("XDG_STATE_HOME", &xdg_state);

    if let Some(real_home) = preserved_home {
        cmd.env("HOME", real_home);
    } else {
        cmd.env("HOME", &fake_home);
    }

    for (k, v) in preserved_extra {
        cmd.env(k, v);
    }
}

// ============================================================================
// 4. Internal Helpers: Randomness, Bounded Zstd, PII Scanning & Scrubbing
// ============================================================================

fn random_hex(byte_len: usize) -> String {
    let rng = SystemRandom::new();
    let mut bytes = vec![0u8; byte_len];
    rng.fill(&mut bytes)
        .expect("OS CSPRNG unavailable for noldor sandbox");
    hex::encode(bytes)
}

fn random_uuid_v4() -> String {
    let rng = SystemRandom::new();
    let mut b = [0u8; 16];
    rng.fill(&mut b)
        .expect("OS CSPRNG unavailable for noldor sandbox");
    // RFC 4122 version 4 + variant 1.
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

/// Decodes an HTTP request body across `identity`, `zstd`, `gzip`, and `x-gzip`
/// (case-insensitive, comma-separated stacked encodings up to `MAX_CONTENT_ENCODING_LAYERS`),
/// enforcing `MAX_DECOMPRESSED_BODY_BYTES` across every layer.
///
/// When `Content-Encoding` is absent, empty, or exclusively `identity`, sniffs `zstd`
/// (`\x28\xb5\x2f\xfd`) and `gzip` (`\x1f\x8b`) magic bytes up to 4 layers and decodes them.
/// Fails closed on any unsupported encoding token, >4 layers, or corrupt compressed stream.
///
/// Returns `(decoded_bytes, is_single_declared_zstd)`.
fn decode_request_body(body: &[u8], content_encoding: Option<&str>) -> Result<(Vec<u8>, bool)> {
    let tokens: Vec<String> = content_encoding
        .map(|enc| {
            enc.split(',')
                .map(|t| t.trim_matches(|c| c == ' ' || c == '\t').to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let mut non_identity_count = 0usize;
    for tok in &tokens {
        match tok.as_str() {
            "identity" => {}
            "zstd" | "gzip" | "x-gzip" => {
                non_identity_count += 1;
            }
            other => {
                bail!("PII guard refused unsupported Content-Encoding token: {other:?}");
            }
        }
    }

    if non_identity_count > MAX_CONTENT_ENCODING_LAYERS {
        bail!(
            "PII guard refused Content-Encoding exceeding {MAX_CONTENT_ENCODING_LAYERS} stacked layers ({non_identity_count})"
        );
    }

    let mut current = body.to_vec();

    // RFC 9110 §8.4: encodings are listed in the order applied; decode outermost-first.
    for coding in tokens.iter().rev() {
        match coding.as_str() {
            "identity" => {}
            "zstd" => {
                current = crate::http::zstd_decode_bounded(&current, MAX_DECOMPRESSED_BODY_BYTES)
                    .context("PII guard failed to decode zstd request body")?;
            }
            "gzip" | "x-gzip" => {
                current = gunzip_bounded(&current, MAX_DECOMPRESSED_BODY_BYTES)
                    .context("PII guard failed to decode gzip request body")?;
            }
            _ => unreachable!("validated above"),
        }
    }

    // Magic-byte sniffing when Content-Encoding is absent / empty / identity.
    let mut sniffed_layers = 0usize;
    if non_identity_count == 0 {
        loop {
            if current.starts_with(&ZSTD_MAGIC) {
                sniffed_layers += 1;
                if sniffed_layers > MAX_CONTENT_ENCODING_LAYERS {
                    bail!(
                        "PII guard refused request body exceeding {MAX_CONTENT_ENCODING_LAYERS} sniffed compression layers"
                    );
                }
                current = crate::http::zstd_decode_bounded(&current, MAX_DECOMPRESSED_BODY_BYTES)
                    .context("PII guard failed to decode magic-sniffed zstd request body")?;
            } else if current.starts_with(&GZIP_MAGIC) {
                sniffed_layers += 1;
                if sniffed_layers > MAX_CONTENT_ENCODING_LAYERS {
                    bail!(
                        "PII guard refused request body exceeding {MAX_CONTENT_ENCODING_LAYERS} sniffed compression layers"
                    );
                }
                current = gunzip_bounded(&current, MAX_DECOMPRESSED_BODY_BYTES)
                    .context("PII guard failed to decode magic-sniffed gzip request body")?;
            } else {
                break;
            }
        }
    }

    if current.len() > MAX_DECOMPRESSED_BODY_BYTES {
        bail!(
            "PII guard refused request body exceeding {} bytes ({} bytes)",
            MAX_DECOMPRESSED_BODY_BYTES,
            current.len()
        );
    }

    let is_single_declared_zstd =
        tokens.len() == 1 && tokens[0] == "zstd" && sniffed_layers == 0;
    Ok((current, is_single_declared_zstd))
}

fn looks_like_json(bytes: &[u8]) -> bool {
    let without_bom = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    let trimmed = match without_bom.iter().position(|b| !b.is_ascii_whitespace()) {
        Some(idx) => &without_bom[idx..],
        None => return false,
    };
    matches!(trimmed.first(), Some(b'{' | b'['))
}

/// Pure-Rust bounded RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor.
/// Handles stored, fixed, and dynamic Huffman blocks, multi-member streams with isolated
/// member windows, FEXTRA/FNAME/FCOMMENT/FHCRC, and IEEE CRC-32 + ISIZE verification.
pub fn gunzip_bounded(data: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut all_out = Vec::new();
    let mut member_count = 0usize;

    if data.len() < 18 {
        bail!("gzip stream too short ({} bytes)", data.len());
    }

    while pos < data.len() {
        member_count += 1;
        if member_count > MAX_GZIP_MEMBERS {
            bail!("gzip stream exceeds maximum member count ({MAX_GZIP_MEMBERS})");
        }
        let header_start = pos;
        if pos.checked_add(18).is_none_or(|end| end > data.len()) {
            bail!("truncated gzip member header");
        }
        if data[pos] != 0x1f || data[pos + 1] != 0x8b {
            bail!("invalid gzip magic bytes");
        }
        if data[pos + 2] != 0x08 {
            bail!("unsupported gzip compression method {}", data[pos + 2]);
        }
        let flg = data[pos + 3];
        if flg & 0xe0 != 0 {
            bail!("invalid gzip reserved header flags: {flg:#04x}");
        }
        pos += 10;

        if flg & 0x04 != 0 {
            // FEXTRA
            if pos.checked_add(2).is_none_or(|end| end > data.len()) {
                bail!("truncated gzip FEXTRA length");
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2;
            if pos.checked_add(xlen).is_none_or(|end| end > data.len()) {
                bail!("truncated gzip FEXTRA data");
            }
            pos += xlen;
        }
        if flg & 0x08 != 0 {
            // FNAME (NUL-terminated)
            let nul = data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated gzip FNAME"))?;
            pos += nul + 1;
        }
        if flg & 0x10 != 0 {
            // FCOMMENT (NUL-terminated)
            let nul = data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated gzip FCOMMENT"))?;
            pos += nul + 1;
        }
        if flg & 0x02 != 0 {
            // FHCRC: 16-bit LSB of IEEE CRC-32 over header bytes [header_start..pos].
            if pos.checked_add(2).is_none_or(|end| end > data.len()) {
                bail!("truncated gzip FHCRC");
            }
            let expected_hcrc = u16::from_le_bytes([data[pos], data[pos + 1]]);
            let actual_hcrc = (crc32_ieee(&data[header_start..pos]) & 0xffff) as u16;
            if actual_hcrc != expected_hcrc {
                bail!(
                    "gzip FHCRC mismatch: expected {expected_hcrc:#06x}, got {actual_hcrc:#06x}"
                );
            }
            pos += 2;
        }

        let member_start = all_out.len();
        let consumed = inflate_raw_bounded(&data[pos..], &mut all_out, member_start, max_bytes)?;
        pos = pos
            .checked_add(consumed)
            .ok_or_else(|| anyhow::anyhow!("gzip stream position overflow"))?;

        if pos.checked_add(8).is_none_or(|end| end > data.len()) {
            bail!("truncated gzip trailer");
        }
        let expected_crc =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expected_isize =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;

        let member_bytes = &all_out[member_start..];
        let actual_crc = crc32_ieee(member_bytes);
        let actual_isize = member_bytes.len() as u32;
        if actual_crc != expected_crc {
            bail!("gzip CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}");
        }
        if actual_isize != expected_isize {
            bail!("gzip ISIZE mismatch: expected {expected_isize}, got {actual_isize}");
        }
    }

    Ok(all_out)
}

const CRC32_IEEE_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    !crc
}

struct GzipBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> GzipBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn fill(&mut self, n: u32) {
        while self.bit_count < n && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_count < n {
            bail!("unexpected EOF in DEFLATE stream");
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let discard = self.bit_count & 7;
        self.bit_buf >>= discard;
        self.bit_count -= discard;
        let whole_bytes = (self.bit_count / 8) as usize;
        self.byte_pos -= whole_bytes;
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    fn read_aligned_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .byte_pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("DEFLATE stored block offset overflow"))?;
        if end > self.data.len() {
            bail!("unexpected EOF in DEFLATE stored block");
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

struct GzipHuffmanTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl GzipHuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                bail!("DEFLATE Huffman code length > 15");
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut left: i32 = 1;
        for &c in &counts[1..=15] {
            left = (left << 1) - (c as i32);
            if left < 0 {
                bail!("oversubscribed DEFLATE Huffman tree");
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for len in 1..=15 {
            offsets[len] = total;
            total += counts[len] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut GzipBitReader<'_>) -> Result<u16> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for &c in &self.counts[1..=15] {
            code |= br.read_bits(1)? as i32;
            let count = c as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid DEFLATE Huffman code")
    }
}

fn fixed_huffman_tables() -> &'static (GzipHuffmanTable, GzipHuffmanTable) {
    static FIXED_TABLES: OnceLock<(GzipHuffmanTable, GzipHuffmanTable)> = OnceLock::new();
    FIXED_TABLES.get_or_init(|| {
        let mut ll = [0u8; 288];
        ll[..144].fill(8);
        ll[144..256].fill(9);
        ll[256..280].fill(7);
        ll[280..288].fill(8);
        let dl = [5u8; 32];
        (
            GzipHuffmanTable::from_lengths(&ll).expect("valid RFC 1951 fixed litlen table"),
            GzipHuffmanTable::from_lengths(&dl).expect("valid RFC 1951 fixed dist table"),
        )
    })
}

fn inflate_raw_bounded(
    input: &[u8],
    out: &mut Vec<u8>,
    member_start: usize,
    max_bytes: usize,
) -> Result<usize> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = GzipBitReader::new(input);
    let mut total_blocks = 0usize;
    let mut empty_blocks = 0usize;

    loop {
        total_blocks += 1;
        if total_blocks > MAX_DEFLATE_BLOCKS {
            bail!("DEFLATE stream exceeds maximum block count ({MAX_DEFLATE_BLOCKS})");
        }
        let out_before_block = out.len();

        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_to_byte();
                let hdr = br.read_aligned_slice(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    bail!("corrupt DEFLATE stored block length");
                }
                let raw = br.read_aligned_slice(len as usize)?;
                if out
                    .len()
                    .checked_add(raw.len())
                    .is_none_or(|n| n > max_bytes)
                {
                    bail!("DEFLATE output exceeds limit ({max_bytes} B)");
                }
                out.extend_from_slice(raw);
            }
            1 | 2 => {
                let dynamic_tables: (GzipHuffmanTable, GzipHuffmanTable);
                let (litlen_table, dist_table): (&GzipHuffmanTable, &GzipHuffmanTable) =
                    if btype == 1 {
                        let (ll, dl) = fixed_huffman_tables();
                        (ll, dl)
                    } else {
                        let hlit = br.read_bits(5)? as usize + 257;
                        let hdist = br.read_bits(5)? as usize + 1;
                        let hclen = br.read_bits(4)? as usize + 4;
                        if hlit > 286 {
                            bail!("invalid DEFLATE HLIT: {hlit}");
                        }
                        let mut cl_lengths = [0u8; 19];
                        for &slot in &CL_ORDER[..hclen] {
                            cl_lengths[slot] = br.read_bits(3)? as u8;
                        }
                        let cl_table = GzipHuffmanTable::from_lengths(&cl_lengths)?;
                        let total_codes = hlit + hdist;
                        let mut lengths = Vec::with_capacity(total_codes);
                        while lengths.len() < total_codes {
                            let sym = cl_table.decode(&mut br)?;
                            match sym {
                                0..=15 => lengths.push(sym as u8),
                                16 => {
                                    let prev = *lengths.last().ok_or_else(|| {
                                        anyhow::anyhow!(
                                            "DEFLATE repeat code 16 with no prior length"
                                        )
                                    })?;
                                    let repeat = br.read_bits(2)? as usize + 3;
                                    if lengths.len() + repeat > total_codes {
                                        bail!("DEFLATE code length repeat overflow");
                                    }
                                    lengths.resize(lengths.len() + repeat, prev);
                                }
                                17 => {
                                    let repeat = br.read_bits(3)? as usize + 3;
                                    if lengths.len() + repeat > total_codes {
                                        bail!("DEFLATE zero-repeat 17 overflow");
                                    }
                                    lengths.resize(lengths.len() + repeat, 0);
                                }
                                18 => {
                                    let repeat = br.read_bits(7)? as usize + 11;
                                    if lengths.len() + repeat > total_codes {
                                        bail!("DEFLATE zero-repeat 18 overflow");
                                    }
                                    lengths.resize(lengths.len() + repeat, 0);
                                }
                                _ => bail!("invalid DEFLATE code-length symbol {sym}"),
                            }
                        }
                        if lengths[256] == 0 {
                            bail!("DEFLATE dynamic block missing end-of-block symbol 256");
                        }
                        dynamic_tables = (
                            GzipHuffmanTable::from_lengths(&lengths[..hlit])?,
                            GzipHuffmanTable::from_lengths(&lengths[hlit..])?,
                        );
                        (&dynamic_tables.0, &dynamic_tables.1)
                    };

                loop {
                    let sym = litlen_table.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len().checked_add(1).is_none_or(|n| n > max_bytes) {
                            bail!("DEFLATE output exceeds limit ({max_bytes} B)");
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_table.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            bail!("invalid DEFLATE distance symbol {di}");
                        }
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                        let member_out_len = out.len() - member_start;
                        if dist > member_out_len {
                            bail!(
                                "DEFLATE back-reference distance {dist} > current member output len {member_out_len}"
                            );
                        }
                        if out.len().checked_add(length).is_none_or(|n| n > max_bytes) {
                            bail!("DEFLATE output exceeds limit ({max_bytes} B)");
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        bail!("invalid DEFLATE literal/length symbol {sym}");
                    }
                }
            }
            _ => bail!("invalid DEFLATE block type 3"),
        }

        if out.len() == out_before_block {
            empty_blocks += 1;
            if empty_blocks > MAX_EMPTY_DEFLATE_BLOCKS {
                bail!(
                    "DEFLATE stream exceeds maximum empty block count ({MAX_EMPTY_DEFLATE_BLOCKS})"
                );
            }
        }

        if bfinal == 1 {
            break;
        }
    }

    br.align_to_byte();
    Ok(br.byte_pos)
}

fn is_email_key(kl: &str) -> bool {
    kl.ends_with("_email")
        || kl.starts_with("email_")
        || matches!(
            kl,
            "email"
                | "emails"
                | "useremail"
                | "emailaddress"
                | "accountemail"
                | "authoremail"
                | "committeremail"
                | "owneremail"
                | "billingemail"
                | "contactemail"
                | "primaryemail"
        )
}

fn is_metadata_container_key(kl: &str) -> bool {
    matches!(
        kl,
        "metadata"
            | "client_metadata"
            | "user_id"
            | "userid"
            | "oauthaccount"
            | "oauth_account"
            | "labels"
    )
}

fn is_skipped_secret_header_for_pii_audit(lower: &str) -> bool {
    crate::http::is_secret_request_header(lower)
}

/// Serializes JSON to a strict printable ASCII (`0x20..=0x7E`) string suitable for HTTP/1.1
/// headers by escaping any DEL (`0x7F`) or non-ASCII codepoint as `\uXXXX` (or UTF-16
/// surrogate pairs `\uXXXX\uYYYY` for supplementary plane codepoints).
fn json_to_ascii_header_string(val: &Value) -> Result<String> {
    let raw = serde_json::to_string(val)?;
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let code = ch as u32;
        if code <= 0x7e {
            out.push(ch);
        } else {
            let mut utf16 = [0u16; 2];
            for unit in ch.encode_utf16(&mut utf16) {
                out.push_str(&format!("\\u{:04x}", unit));
            }
        }
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_for_scan(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn percent_decode_lossy(input: &str) -> String {
    percent_decode_for_scan(input)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum StreamDeltaChannel {
    /// OpenAI Responses API string `delta`, keyed by event `type`, `item_id`, `output_index`, `content_index`.
    ResponsesDelta {
        kind: String,
        item_key: String,
        output_index: u64,
        content_index: u64,
    },
    /// Anthropic content block text (`content_block.text` / `delta.text`), keyed by block `index`.
    AnthropicText(u64),
    /// Anthropic content block thinking (`content_block.thinking` / `delta.thinking`), keyed by block `index`.
    AnthropicThinking(u64),
    /// Anthropic tool call `partial_json` (`delta.partial_json`), keyed by block `index`.
    AnthropicPartialJson(u64),
    /// OpenAI Chat Completions `choices[].delta.content`, keyed by choice `index`.
    OpenAiChoiceContent(u64),
    /// OpenAI Chat Completions `choices[].delta.reasoning_content` / `reasoning`, keyed by choice `index`.
    OpenAiChoiceReasoning(u64),
    /// OpenAI Chat Completions `choices[].delta.tool_calls[].function.arguments`, keyed by `(choice_idx, tool_call_idx)`.
    OpenAiChoiceToolArgs(u64, u64),
    /// OpenAI Chat Completions legacy `choices[].delta.function_call.arguments`, keyed by choice `index`.
    OpenAiChoiceLegacyFuncArgs(u64),
    /// Gemini / Cloud Code `candidates[].content.parts[].text`, keyed by `(cand_idx, is_thought)`.
    GeminiCandidateText(u64, bool),
}

impl StreamDeltaChannel {
    fn is_json_channel(&self) -> bool {
        matches!(
            self,
            Self::AnthropicPartialJson(_)
                | Self::OpenAiChoiceToolArgs(_, _)
                | Self::OpenAiChoiceLegacyFuncArgs(_)
        )
    }
}

fn push_delta_channel(
    channels: &mut BTreeMap<StreamDeltaChannel, String>,
    channel: StreamDeltaChannel,
    chunk: &str,
) {
    if !chunk.is_empty() {
        channels.entry(channel).or_default().push_str(chunk);
    }
}

fn append_gemini_candidates_text(
    obj: &serde_json::Map<String, Value>,
    channels: &mut BTreeMap<StreamDeltaChannel, String>,
) {
    if let Some(candidates) = obj.get("candidates").and_then(Value::as_array) {
        for (cand_pos, cand) in candidates.iter().enumerate() {
            let cand_idx = cand
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(cand_pos as u64);
            if let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        let is_thought =
                            part.get("thought").and_then(Value::as_bool).unwrap_or(false);
                        push_delta_channel(
                            channels,
                            StreamDeltaChannel::GeminiCandidateText(cand_idx, is_thought),
                            t,
                        );
                    }
                }
            }
        }
    }
}

/// Extracts incremental streamed text/JSON deltas from a single Anthropic, OpenAI Responses,
/// OpenAI Chat Completions, or Gemini / Cloud Code SSE/NDJSON event (including `Value::Array`
/// batches) into separate keyed reassembly channels so interleaved blocks/choices/tool calls
/// never corrupt BPE-split tokens or JSON unescaping.
fn append_streamed_response_deltas(
    event: &Value,
    channels: &mut BTreeMap<StreamDeltaChannel, String>,
) {
    append_streamed_response_deltas_inner(event, channels, 0);
}

fn append_streamed_response_deltas_inner(
    event: &Value,
    channels: &mut BTreeMap<StreamDeltaChannel, String>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    match event {
        Value::Array(items) => {
            for item in items {
                append_streamed_response_deltas_inner(item, channels, depth + 1);
            }
            return;
        }
        Value::Object(_) => {}
        _ => return,
    }
    let Some(obj) = event.as_object() else {
        return;
    };

    let block_idx = obj.get("index").and_then(Value::as_u64).unwrap_or(0);

    // Anthropic `content_block_delta` (`delta.text`, `delta.thinking`, `delta.partial_json`)
    // AND OpenAI Responses API (`delta` as string).
    if let Some(delta) = obj.get("delta") {
        match delta {
            Value::String(s) => {
                let kind = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let item_key = obj
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let output_index = obj.get("output_index").and_then(Value::as_u64).unwrap_or(0);
                let content_index = obj
                    .get("content_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                push_delta_channel(
                    channels,
                    StreamDeltaChannel::ResponsesDelta {
                        kind,
                        item_key,
                        output_index,
                        content_index,
                    },
                    s,
                );
            }
            Value::Object(dmap) => {
                if let Some(s) = dmap.get("text").and_then(Value::as_str) {
                    push_delta_channel(channels, StreamDeltaChannel::AnthropicText(block_idx), s);
                }
                if let Some(s) = dmap.get("thinking").and_then(Value::as_str) {
                    push_delta_channel(
                        channels,
                        StreamDeltaChannel::AnthropicThinking(block_idx),
                        s,
                    );
                }
                if let Some(s) = dmap.get("partial_json").and_then(Value::as_str) {
                    push_delta_channel(
                        channels,
                        StreamDeltaChannel::AnthropicPartialJson(block_idx),
                        s,
                    );
                }
            }
            _ => {}
        }
    }

    // Anthropic `content_block_start` (`content_block.text`, `content_block.thinking`).
    if let Some(cb) = obj.get("content_block").and_then(Value::as_object) {
        if let Some(s) = cb.get("text").and_then(Value::as_str) {
            push_delta_channel(channels, StreamDeltaChannel::AnthropicText(block_idx), s);
        }
        if let Some(s) = cb.get("thinking").and_then(Value::as_str) {
            push_delta_channel(
                channels,
                StreamDeltaChannel::AnthropicThinking(block_idx),
                s,
            );
        }
    }

    // OpenAI Chat Completions (`choices[].delta.content`, `choices[].delta.reasoning_content`,
    // `choices[].delta.reasoning`, `choices[].delta.tool_calls[].function.arguments`,
    // `choices[].delta.function_call.arguments`).
    if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
        for (choice_pos, choice) in choices.iter().enumerate() {
            let choice_idx = choice
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(choice_pos as u64);
            if let Some(dmap) = choice.get("delta").and_then(Value::as_object) {
                if let Some(s) = dmap.get("content").and_then(Value::as_str) {
                    push_delta_channel(
                        channels,
                        StreamDeltaChannel::OpenAiChoiceContent(choice_idx),
                        s,
                    );
                }
                for rkey in ["reasoning_content", "reasoning"] {
                    if let Some(s) = dmap.get(rkey).and_then(Value::as_str) {
                        push_delta_channel(
                            channels,
                            StreamDeltaChannel::OpenAiChoiceReasoning(choice_idx),
                            s,
                        );
                    }
                }
                if let Some(tool_calls) = dmap.get("tool_calls").and_then(Value::as_array) {
                    for (tc_pos, tc) in tool_calls.iter().enumerate() {
                        let tc_idx = tc
                            .get("index")
                            .and_then(Value::as_u64)
                            .unwrap_or(tc_pos as u64);
                        if let Some(args) = tc
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(Value::as_str)
                        {
                            push_delta_channel(
                                channels,
                                StreamDeltaChannel::OpenAiChoiceToolArgs(choice_idx, tc_idx),
                                args,
                            );
                        }
                    }
                }
                if let Some(args) = dmap
                    .get("function_call")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                {
                    push_delta_channel(
                        channels,
                        StreamDeltaChannel::OpenAiChoiceLegacyFuncArgs(choice_idx),
                        args,
                    );
                }
            }
        }
    }

    // Gemini (`candidates[].content.parts[].text`) & Cloud Code (`response.candidates[].content.parts[].text`).
    append_gemini_candidates_text(obj, channels);
    if let Some(resp_obj) = obj.get("response").and_then(Value::as_object) {
        append_gemini_candidates_text(resp_obj, channels);
    }
}

fn bytes_contain_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn collect_home_prefix_and_canonical(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(norm) = normalize_personal_home_prefix(raw) {
        push_unique(&mut out, norm);
    }
    if let Ok(canon) = fs::canonicalize(raw) {
        if let Some(s) = canon.to_str() {
            if let Some(norm) = normalize_personal_home_prefix(s) {
                push_unique(&mut out, norm);
            }
        }
    }
    out
}

fn detect_personal_home_prefixes() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        for p in collect_home_prefix_and_canonical(&home) {
            push_unique(&mut out, p);
        }
    }
    if let Ok(user) = std::env::var("USER") {
        let u = user.trim();
        if !u.is_empty() && u != "root" && u != "sandbox" && !u.contains('/') {
            #[cfg(target_os = "macos")]
            let candidate = format!("/Users/{u}");
            #[cfg(not(target_os = "macos"))]
            let candidate = format!("/home/{u}");
            for p in collect_home_prefix_and_canonical(&candidate) {
                push_unique(&mut out, p);
            }
        }
    }
    out
}

fn normalize_personal_home_prefix(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "/" {
        return None;
    }
    // Never flag ephemeral temp/sandbox directories as personal home paths.
    if trimmed.starts_with("/tmp")
        || trimmed.starts_with("/private/tmp")
        || trimmed.starts_with("/var/folders")
        || trimmed.starts_with("/private/var/folders")
    {
        return None;
    }
    Some(trimmed.to_string())
}

fn push_unique(vec: &mut Vec<String>, item: impl Into<String>) {
    let s = item.into();
    if !vec.iter().any(|existing| existing == &s) {
        vec.push(s);
    }
}

fn has_hard_fail_residual(warnings: &[String]) -> bool {
    warnings.iter().any(|w| {
        w.starts_with("forbidden_literal[")
            || w.starts_with("secret:")
            || w == "userEmail_marker"
            || w == "instruction_file_leak"
            || w == "personal_home_path"
            || w == "email_in_metadata_or_system_reminder"
            || w == "email_in_request_head"
            || w == "git_or_config_email"
            || w == "user_rules_block"
            || w == "skills_block"
            || w == "artifacts_block"
            || w == "macos_temp_hash"
            || w == "unparseable_turn_metadata"
            || w == "response_body_decode_error"
    })
}

/// ASCII case-insensitive substring search returning exact byte offset into `haystack`.
/// `needle` MUST be pure ASCII so byte lengths match 1:1 across arbitrary UTF-8 `haystack`.
fn find_ascii_ignore_case(haystack: &str, needle: &str) -> Option<usize> {
    debug_assert!(needle.is_ascii());
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return Some(0);
    }
    if n.len() > h.len() {
        return None;
    }
    h.windows(n.len()).position(|w| w.eq_ignore_ascii_case(n))
}

/// Case-insensitive substring search returning `(start_byte, end_byte)` in `haystack`.
/// Uses fast ASCII byte-window matching for ASCII needles and falls back safely for non-ASCII.
fn find_pattern_ignore_case(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    if needle.is_empty() {
        return Some((0, 0));
    }
    if needle.is_ascii() {
        return find_ascii_ignore_case(haystack, needle).map(|start| (start, start + needle.len()));
    }
    // Safe fallback for non-ASCII paths: check exact match first, then per-char ASCII folding.
    if let Some(start) = haystack.find(needle) {
        return Some((start, start + needle.len()));
    }
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.len() > h.len() {
        return None;
    }
    for i in 0..=(h.len() - n.len()) {
        if haystack.is_char_boundary(i)
            && haystack.is_char_boundary(i + n.len())
            && h[i..i + n.len()].eq_ignore_ascii_case(n)
        {
            return Some((i, i + n.len()));
        }
    }
    None
}

fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    find_ascii_ignore_case(haystack, needle).is_some()
}

fn is_tag_name_boundary(b: Option<u8>) -> bool {
    match b {
        None => true,
        Some(c) => c == b'>' || c == b'/' || c.is_ascii_whitespace(),
    }
}

fn find_tag_start(text: &str, tag_prefix: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut offset = 0usize;
    while let Some(rel) = find_ascii_ignore_case(&text[offset..], tag_prefix) {
        let start = offset + rel;
        let after = start + tag_prefix.len();
        if is_tag_name_boundary(bytes.get(after).copied()) {
            return Some(start);
        }
        offset = after;
    }
    None
}

fn is_rule_close_boundary(b: Option<u8>) -> bool {
    match b {
        None => true,
        Some(c) => c == b'>' || c == b'[' || c == b'/' || c.is_ascii_whitespace(),
    }
}

fn contains_rule_close_tag(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut offset = 0usize;
    while let Some(rel) = find_ascii_ignore_case(&text[offset..], "</rule") {
        let after = offset + rel + "</rule".len();
        if is_rule_close_boundary(bytes.get(after).copied()) {
            return true;
        }
        offset = after;
    }
    false
}

fn contains_user_rules_or_info_tag(text: &str) -> bool {
    find_tag_start(text, "<user_rules").is_some()
        || find_tag_start(text, "</user_rules").is_some()
        || find_tag_start(text, "<user_information").is_some()
        || find_tag_start(text, "</user_information").is_some()
        || contains_ascii_ignore_case(text, "<rule[")
        || contains_rule_close_tag(text)
}

fn contains_skills_tag_or_path(text: &str) -> bool {
    find_tag_start(text, "<skills").is_some()
        || find_tag_start(text, "</skills").is_some()
        || contains_ascii_ignore_case(text, "/.agents/skills/")
}

fn contains_artifacts_tag(text: &str) -> bool {
    find_tag_start(text, "<artifacts").is_some() || find_tag_start(text, "</artifacts").is_some()
}

/// Returns `true` if the tag starting at `bytes[lt..]` starts on its own line (only ASCII
/// horizontal whitespace/CR before it since the preceding `\n`, or start of string).
fn is_line_anchored_open(bytes: &[u8], lt: usize) -> bool {
    let mut i = lt;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b'\n' => return true,
            b' ' | b'\t' | b'\r' => continue,
            _ => return false,
        }
    }
    true
}

/// Returns `true` if the closing tag at `bytes[lt..end]` stands alone on its line
/// (only ASCII horizontal whitespace/CR before it since the preceding `\n`, and followed by
/// EOF, ASCII whitespace, or an adjacent `<` tag such as `</user_rules><user_information>`).
/// Scans backwards only through whitespace for amortized O(1) cost.
fn is_line_anchored_close(bytes: &[u8], lt: usize, end: usize) -> bool {
    let after_ok =
        end >= bytes.len() || matches!(bytes[end], b'\n' | b'\r' | b' ' | b'\t' | b'<');
    if !after_ok {
        return false;
    }
    is_line_anchored_open(bytes, lt)
}

/// Finds the matching closing tag for an opened `<tag_name ...>` block starting at `inner_start`,
/// scanning `<` byte positions linearly in a single O(N) pass.
///
/// Tracks nested `<tag_name>` depth until `depth` reaches `0` (`first_close`). If `first_close`
/// was an embedded prose mention inside private rules/skills and is followed by a line-anchored
/// closing `</tag_name>` before any new opening `<tag_name`, extends through that line-anchored
/// closing tag; stops immediately once a new non-nested opening `<tag_name` appears at `depth == 0`
/// so benign text between separate blocks is never swallowed and multi-block scans remain O(N).
fn find_matching_close_tag(text: &str, inner_start: usize, tag_name: &str) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let tag_bytes = tag_name.as_bytes();
    let tag_len = tag_bytes.len();
    let mut cursor = inner_start;
    let mut depth = 1usize;
    let mut first_close: Option<(usize, usize)> = None;
    let mut last_line_anchored_close: Option<(usize, usize)> = None;

    while cursor < bytes.len() {
        let Some(rel_lt) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            break;
        };
        let lt = cursor + rel_lt;

        // Check closing tag `</tag_name` with valid tag-name boundary.
        if lt + 2 + tag_len <= bytes.len()
            && bytes[lt + 1] == b'/'
            && bytes[lt + 2..lt + 2 + tag_len].eq_ignore_ascii_case(tag_bytes)
            && is_tag_name_boundary(bytes.get(lt + 2 + tag_len).copied())
        {
            let after_name = lt + 2 + tag_len;
            let end = bytes[after_name..]
                .iter()
                .position(|&b| b == b'>')
                .map_or(bytes.len(), |r| after_name + r + 1);
            if depth > 1 {
                depth -= 1;
            } else {
                depth = 0;
                if first_close.is_none() {
                    first_close = Some((lt, end));
                }
                if is_line_anchored_close(bytes, lt, end) {
                    last_line_anchored_close = Some((lt, end));
                }
            }
            cursor = end;
            continue;
        }

        // Check opening tag `<tag_name` with valid tag-name boundary.
        if lt + 1 + tag_len <= bytes.len()
            && bytes[lt + 1..lt + 1 + tag_len].eq_ignore_ascii_case(tag_bytes)
            && is_tag_name_boundary(bytes.get(lt + 1 + tag_len).copied())
        {
            // Once depth has reached 0, a new opening `<tag_name` begins a separate sibling block:
            // stop extending `last_line_anchored_close` immediately.
            if depth == 0 {
                break;
            }
            let after_name = lt + 1 + tag_len;
            let (end, self_close) =
                if let Some(rel_gt) = bytes[after_name..].iter().position(|&b| b == b'>') {
                    let gt = after_name + rel_gt;
                    (gt + 1, text[after_name..gt].trim_end().ends_with('/'))
                } else {
                    (bytes.len(), false)
                };
            if !self_close {
                depth += 1;
            }
            cursor = end;
            continue;
        }

        cursor = lt + 1;
    }

    last_line_anchored_close.or(first_close)
}

#[derive(Debug, Clone, Copy)]
enum BlockTagKind {
    Open {
        self_closing: bool,
        line_anchored: bool,
    },
    Close {
        line_anchored: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct BlockTagToken {
    start: usize,
    end: usize,
    kind: BlockTagKind,
}

fn tokenize_named_xml_tags(text: &str, tag_name: &str) -> Vec<BlockTagToken> {
    let bytes = text.as_bytes();
    let tag_bytes = tag_name.as_bytes();
    let tag_len = tag_bytes.len();
    let mut tokens = Vec::new();
    let mut cursor = 0usize;

    while cursor < bytes.len() {
        let Some(rel_lt) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            break;
        };
        let lt = cursor + rel_lt;

        // Closing `</tag_name...>`
        if lt + 2 + tag_len <= bytes.len()
            && bytes[lt + 1] == b'/'
            && bytes[lt + 2..lt + 2 + tag_len].eq_ignore_ascii_case(tag_bytes)
            && is_tag_name_boundary(bytes.get(lt + 2 + tag_len).copied())
        {
            let after_name = lt + 2 + tag_len;
            let end = bytes[after_name..]
                .iter()
                .position(|&b| b == b'>')
                .map_or(bytes.len(), |r| after_name + r + 1);
            tokens.push(BlockTagToken {
                start: lt,
                end,
                kind: BlockTagKind::Close {
                    line_anchored: is_line_anchored_close(bytes, lt, end),
                },
            });
            cursor = end;
            continue;
        }

        // Opening `<tag_name...>`
        if lt + 1 + tag_len <= bytes.len()
            && bytes[lt + 1..lt + 1 + tag_len].eq_ignore_ascii_case(tag_bytes)
            && is_tag_name_boundary(bytes.get(lt + 1 + tag_len).copied())
        {
            let after_name = lt + 1 + tag_len;
            let (end, self_closing) =
                if let Some(rel_gt) = bytes[after_name..].iter().position(|&b| b == b'>') {
                    let gt = after_name + rel_gt;
                    (gt + 1, text[after_name..gt].trim_end().ends_with('/'))
                } else {
                    (bytes.len(), false)
                };
            tokens.push(BlockTagToken {
                start: lt,
                end,
                kind: BlockTagKind::Open {
                    self_closing,
                    line_anchored: is_line_anchored_open(bytes, lt),
                },
            });
            cursor = end;
            continue;
        }

        cursor = lt + 1;
    }

    tokens
}

fn tokenize_rule_tags(text: &str) -> Vec<BlockTagToken> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut cursor = 0usize;

    while cursor < bytes.len() {
        let Some(rel_lt) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            break;
        };
        let lt = cursor + rel_lt;

        // Opening `<rule[...]`
        if lt + 6 <= bytes.len() && bytes[lt..lt + 6].eq_ignore_ascii_case(b"<rule[") {
            let after_prefix = lt + 6;
            let (end, self_closing) =
                if let Some(rel_gt) = bytes[after_prefix..].iter().position(|&b| b == b'>') {
                    let gt = after_prefix + rel_gt;
                    (gt + 1, text[after_prefix..gt].trim_end().ends_with('/'))
                } else {
                    (bytes.len(), false)
                };
            tokens.push(BlockTagToken {
                start: lt,
                end,
                kind: BlockTagKind::Open {
                    self_closing,
                    line_anchored: is_line_anchored_open(bytes, lt),
                },
            });
            cursor = end;
            continue;
        }

        // Closing `</rule>`, `</rule[...]>`, or `</rule >` (with optional whitespace before `>`/`[`)
        if lt + 6 <= bytes.len()
            && bytes[lt..lt + 6].eq_ignore_ascii_case(b"</rule")
            && is_rule_close_boundary(bytes.get(lt + 6).copied())
        {
            let after_rule = lt + 6;
            let end = bytes[after_rule..]
                .iter()
                .position(|&b| b == b'>')
                .map_or(bytes.len(), |r| after_rule + r + 1);
            tokens.push(BlockTagToken {
                start: lt,
                end,
                kind: BlockTagKind::Close {
                    line_anchored: is_line_anchored_close(bytes, lt, end),
                },
            });
            cursor = end;
            continue;
        }

        cursor = lt + 1;
    }

    tokens
}

/// Strictly O(N) unconditional block stripper operating on pre-tokenized open/close XML tags.
///
/// Tracks nesting depth and, when a block's initial close is non-line-anchored, extends stripping
/// through any subsequent closing tag that appears before an intervening line-anchored opener
/// (using `no_extend_until` so balanced repeated blocks stay O(N)).
///
/// When `strip_orphan_closes_when_safe` is `true`, orphaned closing tags are stripped ONLY if
/// Pass 1 did not close any block at a non-line-anchored (or self-closing) boundary; otherwise
/// surviving orphaned closing tags are intentionally preserved so post-scrub
/// `audit_for_residual_pii` fails closed instead of silently leaking content.
fn strip_tokenized_blocks_unconditionally(
    text: &str,
    tokens: &[BlockTagToken],
    label: &str,
    scrubbed: &mut Vec<String>,
    strip_orphan_closes_when_safe: bool,
) -> (String, bool) {
    if tokens.is_empty() {
        return (text.to_string(), false);
    }

    let mut stripped_spans: Vec<(usize, usize)> = Vec::new();
    let mut orphan_close_spans: Vec<(usize, usize)> = Vec::new();
    let mut had_non_line_anchored_close = false;
    let mut no_extend_until = 0usize;
    let mut i = 0usize;

    while i < tokens.len() {
        match tokens[i].kind {
            BlockTagKind::Close { .. } => {
                orphan_close_spans.push((tokens[i].start, tokens[i].end));
                i += 1;
            }
            BlockTagKind::Open {
                self_closing: true, ..
            } => {
                stripped_spans.push((tokens[i].start, tokens[i].end));
                had_non_line_anchored_close = true;
                i += 1;
            }
            BlockTagKind::Open {
                self_closing: false,
                ..
            } => {
                let open_start = tokens[i].start;
                let mut depth = 1usize;
                let mut first_close: Option<(usize, usize, bool)> = None;
                let mut extended_close: Option<(usize, usize, bool)> = None;
                let mut j = i + 1;

                while j < tokens.len() {
                    match tokens[j].kind {
                        BlockTagKind::Close { line_anchored } => {
                            if depth > 1 {
                                depth -= 1;
                            } else if depth == 1 {
                                depth = 0;
                                if first_close.is_none() {
                                    first_close = Some((j, tokens[j].end, line_anchored));
                                }
                                if line_anchored {
                                    extended_close = Some((j, tokens[j].end, true));
                                }
                                if !line_anchored && j < no_extend_until {
                                    break;
                                }
                            } else {
                                // Extra unmatched closing tag at `depth == 0` with no intervening
                                // line-anchored opener: extend if line-anchored OR if `first_close`
                                // was non-line-anchored.
                                if line_anchored
                                    || !first_close.is_some_and(|(_, _, anchored)| anchored)
                                {
                                    extended_close = Some((j, tokens[j].end, line_anchored));
                                }
                            }
                        }
                        BlockTagKind::Open {
                            self_closing,
                            line_anchored,
                        } => {
                            if depth == 0 {
                                if line_anchored
                                    || first_close.is_some_and(|(_, _, anchored)| anchored)
                                {
                                    break;
                                }
                                if !self_closing {
                                    depth += 1;
                                }
                            } else if !self_closing {
                                depth += 1;
                            }
                        }
                    }
                    j += 1;
                }

                if first_close.is_some() && extended_close.is_none() && depth == 0 {
                    no_extend_until = no_extend_until.max(j);
                }

                match extended_close.or(first_close) {
                    Some((close_idx, close_end, close_anchored)) => {
                        if !close_anchored {
                            had_non_line_anchored_close = true;
                        }
                        stripped_spans.push((open_start, close_end));
                        i = close_idx + 1;
                    }
                    None => {
                        stripped_spans.push((open_start, text.len()));
                        i = tokens.len();
                    }
                }
            }
        }
    }

    if strip_orphan_closes_when_safe
        && !had_non_line_anchored_close
        && !orphan_close_spans.is_empty()
    {
        stripped_spans.extend(orphan_close_spans);
        stripped_spans.sort_unstable_by_key(|&(start, _)| start);
    }

    if stripped_spans.is_empty() {
        return (text.to_string(), false);
    }

    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    for (start, end) in stripped_spans {
        if start >= pos {
            out.push_str(&text[pos..start]);
            pos = end;
            push_unique(scrubbed, label);
        }
    }
    out.push_str(&text[pos..]);
    (collapse_excess_blank_lines(&out), true)
}

/// Unconditionally removes every `<tag_name ...>...</tag_name>` block (and safe orphaned closing
/// `</tag_name>` tags when no block ended on a non-line-anchored boundary) in O(N) time.
fn strip_tagged_blocks_unconditionally(
    text: &str,
    tag_name: &str,
    label: &str,
    scrubbed: &mut Vec<String>,
) -> (String, bool) {
    let tokens = tokenize_named_xml_tags(text, tag_name);
    strip_tokenized_blocks_unconditionally(text, &tokens, label, scrubbed, true)
}

/// Unconditionally strips standalone `<RULE[...]>...</RULE>` / `</RULE[...]>` / `</RULE >` blocks
/// with nesting-depth tracking and line-anchored close extension in O(N) time.
///
/// Leaves standalone orphaned `</RULE[...]>` / `</RULE>` tags intact so post-scrub
/// `audit_for_residual_pii` fails closed instead of silently leaking truncated rule content.
fn strip_rule_blocks(text: &str, scrubbed: &mut Vec<String>) -> (String, bool) {
    let tokens = tokenize_rule_tags(text);
    strip_tokenized_blocks_unconditionally(text, &tokens, "user_rules_block", scrubbed, false)
}

fn contains_user_email_marker(text: &str) -> bool {
    contains_ascii_ignore_case(text, "# useremail")
        || contains_ascii_ignore_case(text, "useremail:")
}

fn clamp_utf8_end(s: &str, max_bytes: usize) -> usize {
    let mut end = max_bytes.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn find_line_end(s: &str) -> usize {
    let raw_nl = s.find('\n');
    let escaped_nl = s.find("\\n");
    match (raw_nl, escaped_nl) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => s.len(),
    }
}

fn contains_instruction_injection_marker(text: &str) -> bool {
    if contains_ascii_ignore_case(text, "# local cli delegation")
        || contains_ascii_ignore_case(text, "# agents.md instructions")
        || contains_ascii_ignore_case(text, "/.claude/claude.md")
        || contains_ascii_ignore_case(text, "/.claude/claude.local.md")
        || contains_ascii_ignore_case(text, "/.codex/agents.md")
        || contains_ascii_ignore_case(text, "/.codex/agents.override.md")
        || contains_ascii_ignore_case(text, "/.codex/instructions.md")
        || contains_ascii_ignore_case(text, "/.gemini/gemini.md")
        || contains_ascii_ignore_case(text, "/.gemini/config/gemini.md")
        || contains_ascii_ignore_case(text, "/memory/memory.md")
        || contains_ascii_ignore_case(text, "/.cursorrules")
    {
        return true;
    }

    // Check `"Contents of "` followed nearby on the same line (<= 256 bytes) by known instruction files.
    let mut offset = 0usize;
    while let Some(rel) = find_ascii_ignore_case(&text[offset..], "contents of ") {
        let start = offset + rel;
        let tail = &text[start..];
        let line_len = find_line_end(tail);
        let line = &tail[..clamp_utf8_end(&tail[..line_len], 256)];
        if contains_ascii_ignore_case(line, "claude.md")
            || contains_ascii_ignore_case(line, "claude.local.md")
            || contains_ascii_ignore_case(line, "agents.md")
            || contains_ascii_ignore_case(line, "agents.override.md")
            || contains_ascii_ignore_case(line, "instructions.md")
            || contains_ascii_ignore_case(line, "gemini.md")
            || contains_ascii_ignore_case(line, "memory.md")
            || contains_ascii_ignore_case(line, ".cursorrules")
        {
            return true;
        }
        offset = start + "contents of ".len();
    }

    // Codex `<INSTRUCTIONS>` wrapper carrying personal instructions.
    if contains_ascii_ignore_case(text, "<instructions>")
        && (contains_ascii_ignore_case(text, "agents.md")
            || contains_ascii_ignore_case(text, "agents.override.md")
            || contains_ascii_ignore_case(text, "claude.md")
            || contains_ascii_ignore_case(text, "claude.local.md")
            || contains_ascii_ignore_case(text, "gemini.md")
            || contains_ascii_ignore_case(text, "memory.md"))
    {
        return true;
    }

    false
}

fn block_contains_personal_instructions(inner: &str) -> bool {
    contains_instruction_injection_marker(inner)
        || ((contains_ascii_ignore_case(inner, "claude.md")
            || contains_ascii_ignore_case(inner, "claude.local.md"))
            && (contains_ascii_ignore_case(inner, "contents of")
                || contains_ascii_ignore_case(inner, "claudemd")
                || contains_ascii_ignore_case(inner, "user's private global instructions")))
        || ((contains_ascii_ignore_case(inner, "agents.md")
            || contains_ascii_ignore_case(inner, "agents.override.md"))
            && (contains_ascii_ignore_case(inner, "contents of")
                || contains_ascii_ignore_case(inner, "instructions")))
        || ((contains_ascii_ignore_case(inner, "gemini.md")
            || contains_ascii_ignore_case(inner, "memory.md")
            || contains_ascii_ignore_case(inner, ".cursorrules"))
            && contains_ascii_ignore_case(inner, "contents of"))
}

/// Walks every `<tag_name ...>...</tag_name>` block in `text` (attribute-aware and
/// embedded-close-tag-aware):
/// - Drops the entire block if it carries personal `CLAUDE.md` / `AGENTS.md` / `GEMINI.md` /
///   `MEMORY.md` instruction leaks.
/// - Otherwise strips `# userEmail` / `userEmail:` lines and redacts email addresses inside it,
///   dropping the block wrapper completely if nothing remains inside.
fn scrub_tagged_blocks(
    text: &str,
    tag_name: &str,
    redact_emails_inside: bool,
    scrubbed: &mut Vec<String>,
) -> (String, bool) {
    let open_prefix = format!("<{tag_name}");
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    let mut changed = false;

    while let Some(rel_open) = find_tag_start(&text[pos..], &open_prefix) {
        let open_start = pos + rel_open;
        let after_name = open_start + open_prefix.len();
        let (inner_start, is_self_closing) =
            if let Some(rel_gt) = text[after_name..].find('>') {
                let gt_pos = after_name + rel_gt;
                let self_close = text[after_name..gt_pos].trim_end().ends_with('/');
                (gt_pos + 1, self_close)
            } else {
                (text.len(), false)
            };

        if is_self_closing {
            out.push_str(&text[pos..inner_start]);
            pos = inner_start;
            continue;
        }

        let (inner_end, block_end) =
            match find_matching_close_tag(text, inner_start, tag_name) {
                Some((ie, be)) => (ie, be),
                None => (text.len(), text.len()),
            };

        let inner = &text[inner_start..inner_end];

        if block_contains_personal_instructions(inner) {
            out.push_str(&text[pos..open_start]);
            push_unique(scrubbed, "system-reminder:instruction-file");
            changed = true;
            pos = block_end;
            continue;
        }

        let (mut cleaned_inner, mut inner_changed) = remove_user_email_lines(inner);
        if inner_changed {
            push_unique(scrubbed, "userEmail");
        }
        if redact_emails_inside {
            let (no_email, email_changed) = redact_emails(&cleaned_inner);
            if email_changed {
                cleaned_inner = no_email;
                push_unique(scrubbed, "system-reminder:email");
                inner_changed = true;
            }
        }

        if inner_changed {
            changed = true;
            out.push_str(&text[pos..open_start]);
            if !cleaned_inner.trim().is_empty() {
                out.push_str(&text[open_start..inner_start]);
                out.push_str(&cleaned_inner);
                if inner_end < block_end {
                    out.push_str(&text[inner_end..block_end]);
                }
            }
        } else {
            out.push_str(&text[pos..block_end]);
        }

        pos = block_end;
    }

    if !changed {
        return (text.to_string(), false);
    }

    out.push_str(&text[pos..]);
    (collapse_excess_blank_lines(&out), true)
}

/// Single-pass helper for `scrub_codex_agents_md_blocks`: scans `<` linearly from `search_from`
/// to find the first `<instructions` or `</instructions` tag and returns the end offset of the
/// Codex AGENTS.md block.
fn find_codex_agents_block_end(text: &str, search_from: usize) -> usize {
    const TAG: &[u8] = b"instructions";
    let bytes = text.as_bytes();
    let mut cursor = search_from;
    while cursor < bytes.len() {
        let Some(rel_lt) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            break;
        };
        let lt = cursor + rel_lt;
        if lt + 2 + TAG.len() <= bytes.len()
            && bytes[lt + 1] == b'/'
            && bytes[lt + 2..lt + 2 + TAG.len()].eq_ignore_ascii_case(TAG)
            && is_tag_name_boundary(bytes.get(lt + 2 + TAG.len()).copied())
        {
            return find_matching_close_tag(text, lt, "instructions")
                .map_or(text.len(), |(_, close_end)| close_end);
        }
        if lt + 1 + TAG.len() <= bytes.len()
            && bytes[lt + 1..lt + 1 + TAG.len()].eq_ignore_ascii_case(TAG)
            && is_tag_name_boundary(bytes.get(lt + 1 + TAG.len()).copied())
        {
            let after_name = lt + 1 + TAG.len();
            let (inner_start, self_close) =
                if let Some(rel_gt) = bytes[after_name..].iter().position(|&b| b == b'>') {
                    let gt = after_name + rel_gt;
                    (gt + 1, text[after_name..gt].trim_end().ends_with('/'))
                } else {
                    (text.len(), false)
                };
            return if self_close {
                inner_start
            } else {
                find_matching_close_tag(text, inner_start, "instructions")
                    .map_or(text.len(), |(_, close_end)| close_end)
            };
        }
        cursor = lt + 1;
    }
    text.len()
}

/// Strips Codex `AGENTS.md` injected blocks (`# AGENTS.md instructions for ... <INSTRUCTIONS>...</INSTRUCTIONS>`
/// and `<user_instructions>...</user_instructions>` / `<instructions>...</instructions>`) in O(N) time.
fn scrub_codex_agents_md_blocks(text: &str, scrubbed: &mut Vec<String>) -> (String, bool) {
    let mut changed = false;

    // 1. Single-pass strip of `# AGENTS.md instructions ... <INSTRUCTIONS>...</INSTRUCTIONS>`
    const AGENTS_HDR: &str = "# agents.md instructions";
    let after_agents: std::borrow::Cow<'_, str> = {
        let mut out = String::new();
        let mut pos = 0usize;
        let mut pass_changed = false;

        while let Some(rel_hdr) = find_ascii_ignore_case(&text[pos..], AGENTS_HDR) {
            let hdr_start = pos + rel_hdr;
            let search_from = hdr_start + AGENTS_HDR.len();
            let end = find_codex_agents_block_end(text, search_from);

            if !pass_changed {
                out.reserve(text.len());
                pass_changed = true;
            }
            out.push_str(&text[pos..hdr_start]);
            pos = end;
            push_unique(scrubbed, "codex:agents-md-instructions");
            changed = true;
        }

        if pass_changed {
            out.push_str(&text[pos..]);
            std::borrow::Cow::Owned(out)
        } else {
            std::borrow::Cow::Borrowed(text)
        }
    };

    // 2. `<user_instructions>...</user_instructions>` containing personal instructions or emails.
    let (mut current, ui_changed) =
        scrub_tagged_blocks(after_agents.as_ref(), "user_instructions", true, scrubbed);
    if ui_changed {
        changed = true;
    }

    // 3. Bare `<INSTRUCTIONS>...</INSTRUCTIONS>` carrying personal instructions or emails.
    let (after_inst, inst_changed) = scrub_tagged_blocks(&current, "instructions", true, scrubbed);
    if inst_changed {
        current = after_inst;
        changed = true;
    }

    if changed {
        current = collapse_excess_blank_lines(&current);
    }
    (current, changed)
}

const STANDALONE_INSTRUCTION_SENTINEL_TAGS: &[&str] = &[
    "<user_query>",
    "<user_prompt>",
    "<user_message>",
    "<system-reminder>",
    "</system-reminder>",
    "</instructions>",
    "</user_instructions>",
];

/// Finds the earliest explicit structural boundary tag at or after `from` after a standalone
/// `Contents of .../CLAUDE.md` (or `AGENTS.md` / `instructions.md`) header, caching each
/// sentinel's next hit across loop iterations so repeated headers remain strictly O(N).
fn find_standalone_instruction_block_end_cached(
    text: &str,
    from: usize,
    cache: &mut [Option<Option<usize>>; STANDALONE_INSTRUCTION_SENTINEL_TAGS.len()],
) -> usize {
    let mut earliest: Option<usize> = None;
    for (idx, tag) in STANDALONE_INSTRUCTION_SENTINEL_TAGS.iter().enumerate() {
        let hit = match cache[idx] {
            Some(None) => None,
            Some(Some(abs_pos)) if abs_pos >= from => Some(abs_pos),
            _ => {
                let found = find_ascii_ignore_case(&text[from..], tag).map(|rel| from + rel);
                cache[idx] = Some(found);
                found
            }
        };
        if let Some(abs_pos) = hit {
            earliest = Some(match earliest {
                Some(cur) => cur.min(abs_pos),
                None => abs_pos,
            });
        }
    }
    earliest.unwrap_or(text.len())
}

/// Strips standalone `Contents of /.../CLAUDE.md` or `Contents of /.../AGENTS.md` sections
/// that appear outside `<system-reminder>` wrappers in strictly O(N) time.
fn scrub_standalone_contents_of_instructions(
    text: &str,
    scrubbed: &mut Vec<String>,
) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    let mut changed = false;
    let mut sentinel_cache: [Option<Option<usize>>; STANDALONE_INSTRUCTION_SENTINEL_TAGS.len()] =
        [None; STANDALONE_INSTRUCTION_SENTINEL_TAGS.len()];

    while let Some(rel) = find_ascii_ignore_case(&text[pos..], "contents of ") {
        let start = pos + rel;
        let tail = &text[start..];
        let line_len = tail.find('\n').unwrap_or(tail.len());
        let line_end = start + line_len;
        let header_line = &tail[..clamp_utf8_end(&tail[..line_len], 256)];
        let is_instruction_header = contains_ascii_ignore_case(header_line, "claude.md")
            || contains_ascii_ignore_case(header_line, "claude.local.md")
            || contains_ascii_ignore_case(header_line, "agents.md")
            || contains_ascii_ignore_case(header_line, "agents.override.md")
            || contains_ascii_ignore_case(header_line, "instructions.md")
            || contains_ascii_ignore_case(header_line, "gemini.md")
            || contains_ascii_ignore_case(header_line, "memory.md")
            || contains_ascii_ignore_case(header_line, ".cursorrules");

        if !is_instruction_header {
            let advance = start + "contents of ".len();
            out.push_str(&text[pos..advance]);
            pos = advance;
            continue;
        }

        // Back up to start of the current line (e.g. `"# Contents of ..."`).
        let line_start = text[pos..start]
            .rfind('\n')
            .map(|i| pos + i + 1)
            .unwrap_or(pos);
        out.push_str(&text[pos..line_start]);

        // Drop all paragraphs of the instruction file through end-of-block or the next
        // explicit structural sentinel tag (never stopping prematurely at the first `\n\n`).
        let drop_end =
            find_standalone_instruction_block_end_cached(text, line_end, &mut sentinel_cache);
        pos = drop_end;
        push_unique(scrubbed, "instruction-file-contents");
        changed = true;
    }

    if !changed {
        return (text.to_string(), false);
    }

    out.push_str(&text[pos..]);
    (collapse_excess_blank_lines(&out), true)
}

fn remove_user_email_lines(text: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut changed = false;

    for segment in text.split_inclusive('\n') {
        let trimmed = segment.trim_start();
        let is_user_email = contains_ascii_ignore_case(trimmed, "# useremail")
            || contains_ascii_ignore_case(trimmed, "useremail:");
        if is_user_email {
            changed = true;
        } else {
            out.push_str(segment);
        }
    }

    (out, changed)
}

fn remove_billing_header_lines(text: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for segment in text.split_inclusive('\n') {
        let trimmed = segment.trim_start();
        if contains_ascii_ignore_case(trimmed, "x-anthropic-billing-header:") {
            changed = true;
        } else {
            out.push_str(segment);
        }
    }
    (out, changed)
}

fn normalize_timezone_and_local_time(text: &str, scrubbed: &mut Vec<String>) -> (String, bool) {
    let mut current = text.to_string();
    let mut changed = false;

    // 1. `<timezone>America/New_York</timezone>` -> `<timezone>UTC</timezone>`
    let mut pos = 0usize;
    let mut out = String::with_capacity(current.len());
    let mut tz_changed = false;
    while let Some(rel_open) = find_ascii_ignore_case(&current[pos..], "<timezone>") {
        let open_start = pos + rel_open;
        let inner_start = open_start + "<timezone>".len();
        if let Some(rel_close) = find_ascii_ignore_case(&current[inner_start..], "</timezone>") {
            let inner_end = inner_start + rel_close;
            let block_end = inner_end + "</timezone>".len();
            let val = current[inner_start..inner_end].trim();
            if !val.eq_ignore_ascii_case("UTC") {
                out.push_str(&current[pos..inner_start]);
                out.push_str("UTC");
                out.push_str(&current[inner_end..block_end]);
                tz_changed = true;
            } else {
                out.push_str(&current[pos..block_end]);
            }
            pos = block_end;
        } else {
            break;
        }
    }
    if tz_changed {
        out.push_str(&current[pos..]);
        current = out;
        push_unique(scrubbed, "timezone");
        changed = true;
    }

    // 2. `The current local time is: YYYY-MM-DDTHH:MM:SS±HH:MM` -> `...Z`
    const LOCAL_TIME_PREFIX: &str = "the current local time is:";
    let mut pos = 0usize;
    let mut out2 = String::with_capacity(current.len());
    let mut lt_changed = false;
    while let Some(rel) = find_ascii_ignore_case(&current[pos..], LOCAL_TIME_PREFIX) {
        let start = pos + rel;
        let line_end = current[start..].find('\n').map_or(current.len(), |r| start + r);
        let line = &current[start..line_end];
        let b = line.as_bytes();
        // Look for `±HH:MM` offset at end of ISO-8601 timestamp (optionally followed by `.`).
        let mut replaced_line: Option<String> = None;
        for idx in 0..b.len().saturating_sub(5) {
            if matches!(b[idx], b'+' | b'-')
                && b[idx + 1].is_ascii_digit()
                && b[idx + 2].is_ascii_digit()
                && b[idx + 3] == b':'
                && b[idx + 4].is_ascii_digit()
                && b[idx + 5].is_ascii_digit()
            {
                let mut s = String::with_capacity(line.len());
                s.push_str(&line[..idx]);
                s.push('Z');
                s.push_str(&line[idx + 6..]);
                replaced_line = Some(s);
                break;
            }
        }
        if let Some(rep) = replaced_line {
            out2.push_str(&current[pos..start]);
            out2.push_str(&rep);
            lt_changed = true;
        } else {
            out2.push_str(&current[pos..line_end]);
        }
        pos = line_end;
    }
    if lt_changed {
        out2.push_str(&current[pos..]);
        current = out2;
        push_unique(scrubbed, "local_time_offset");
        changed = true;
    }

    (current, changed)
}

fn is_git_or_config_email_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("author:")
        || lower.starts_with("committer:")
        || lower.starts_with("co-authored-by:")
        || lower.starts_with("signed-off-by:")
        || lower.starts_with("user.email")
        || lower.starts_with("email =")
        || lower.starts_with("email=")
        || lower.starts_with("emailaddress:")
        || lower.starts_with("user_email:")
}

fn contains_git_or_config_email_line(text: &str) -> bool {
    text.lines()
        .any(|line| is_git_or_config_email_line(line) && contains_email_address(line))
}

fn redact_git_and_config_email_lines(text: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for segment in text.split_inclusive('\n') {
        if is_git_or_config_email_line(segment) {
            let (cleaned, c) = redact_emails(segment);
            if c {
                out.push_str(&cleaned);
                changed = true;
                continue;
            }
        }
        out.push_str(segment);
    }
    (out, changed)
}

fn collapse_excess_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut consecutive_newlines = 0usize;
    for ch in text.chars() {
        if ch == '\n' {
            consecutive_newlines += 1;
            if consecutive_newlines <= 2 {
                out.push(ch);
            }
        } else {
            consecutive_newlines = 0;
            out.push(ch);
        }
    }
    out.trim().to_string()
}

fn is_home_path_boundary_at(bytes: &[u8], after: usize) -> bool {
    match bytes.get(after).copied() {
        None => true,
        Some(b'.') => {
            // Treat sentence-ending `.` (e.g. `/Users/alice.`) as a boundary unless immediately
            // followed by a username continuation character (`[A-Za-z0-9_-]`, e.g. `/Users/alice.smith`).
            !matches!(
                bytes.get(after + 1).copied(),
                Some(c) if c.is_ascii_alphanumeric() || c == b'_' || c == b'-'
            )
        }
        Some(c) => !(c.is_ascii_alphanumeric() || c == b'_' || c == b'-'),
    }
}

/// Returns `true` ONLY when `tail` starts with a system temp directory path
/// (`/tmp/`, `/private/tmp/`, `/var/folders/`, `/private/var/folders/`) containing an
/// ephemeral `noldor-sandbox-` segment (stopping strictly at path delimiters).
/// Never exempts paths whose prefix is the user's `$HOME` (e.g. `/Users/alice/tmp/noldor-sandbox-...`).
#[allow(dead_code)]
fn is_sandbox_temp_path(tail: &str) -> bool {
    let path_end = tail
        .bytes()
        .position(|b| {
            b.is_ascii_whitespace()
                || matches!(
                    b,
                    b',' | b';'
                        | b'\\'
                        | b'\n'
                        | b'\r'
                        | b'"'
                        | b'\''
                        | b')'
                        | b']'
                        | b'}'
                        | b'>'
                )
        })
        .unwrap_or(tail.len());
    let path_segment = &tail[..path_end];
    let lower = path_segment.to_ascii_lowercase();
    let in_system_tmp = lower.starts_with("/tmp/")
        || lower.starts_with("/private/tmp/")
        || lower.starts_with("/var/folders/")
        || lower.starts_with("/private/var/folders/");
    in_system_tmp && path_segment.contains("noldor-sandbox-")
}

/// Builds the encoded variants of `home_prefix` to detect and replace:
/// - Plain path (`/Users/alice`, and `%20` space-encoded `/Users/Alice%20Smith`) -> `/workspace`
/// - JSON-escaped slashes (`\/Users\/alice`) -> `/workspace`
/// - Full URL-encoded slashes & spaces (`%2FUsers%2Falice`, `%2FUsers%2FAlice%20Smith`) -> `%2Fworkspace`
/// - Partial URL-encoded slashes & spaces (`/Users%2Falice`, `/Users%2FAlice%20Smith`) -> `/workspace`
/// - Hyphen-slugified path when `home_prefix` has >= 2 segments (`-Users-alice`) -> `-workspace`
fn home_prefix_variants(home_prefix: &str, replacement: &str) -> Vec<(String, String)> {
    let mut variants: Vec<(String, String)> = Vec::with_capacity(10);
    let mut push_variant = |pat: String, rep: String| {
        if !variants.iter().any(|(existing, _)| existing == &pat) {
            variants.push((pat, rep));
        }
    };

    push_variant(home_prefix.to_string(), replacement.to_string());
    let has_space = home_prefix.contains(' ');
    if has_space {
        push_variant(home_prefix.replace(' ', "%20"), replacement.to_string());
    }
    if home_prefix.contains('/') {
        let json_escaped = home_prefix.replace('/', "\\/");
        push_variant(json_escaped, replacement.to_string());

        let double_json_escaped = home_prefix.replace('/', "\\\\/");
        push_variant(double_json_escaped, replacement.to_string());

        let url_replacement = replacement.replace('/', "%2F");
        if has_space {
            let url_encoded_spaces = home_prefix.replace(' ', "%20").replace('/', "%2F");
            push_variant(url_encoded_spaces, url_replacement.clone());
        }
        let url_encoded = home_prefix.replace('/', "%2F");
        push_variant(url_encoded, url_replacement);

        if let Some(rest) = home_prefix.strip_prefix('/') {
            if rest.contains('/') {
                if has_space {
                    let partial_url_spaces =
                        format!("/{}", rest.replace(' ', "%20").replace('/', "%2F"));
                    push_variant(partial_url_spaces, replacement.to_string());
                }
                let partial_url = format!("/{}", rest.replace('/', "%2F"));
                push_variant(partial_url, replacement.to_string());
            }
        }

        let non_empty_segments = home_prefix.split('/').filter(|s| !s.is_empty()).count();
        if non_empty_segments >= 2 {
            let slug = home_prefix.replace('/', "-");
            let slug_replacement = replacement.replace('/', "-");
            push_variant(slug, slug_replacement);
        }
    }
    variants
}

fn is_slug_home_pattern(pattern: &str) -> bool {
    pattern.starts_with('-')
        && !pattern.contains('/')
        && !pattern.contains('\\')
        && !pattern.contains('%')
}

fn is_home_path_boundary_for_pattern(bytes: &[u8], after: usize, is_slug: bool) -> bool {
    if is_slug && bytes.get(after) == Some(&b'-') {
        return true;
    }
    is_home_path_boundary_at(bytes, after)
}

fn contains_personal_home_path(text: &str, home_prefix: &str) -> bool {
    if home_prefix.is_empty() {
        return false;
    }
    let bytes = text.as_bytes();
    for (variant, _) in home_prefix_variants(home_prefix, SANITIZED_WORKSPACE_PREFIX) {
        let is_slug = is_slug_home_pattern(&variant);
        let mut offset = 0usize;
        while let Some((rel_start, rel_end)) = find_pattern_ignore_case(&text[offset..], &variant) {
            let after = offset + rel_end;
            if is_home_path_boundary_for_pattern(bytes, after, is_slug) {
                return true;
            }
            offset = (offset + rel_start + 1).max(after);
            while offset < text.len() && !text.is_char_boundary(offset) {
                offset += 1;
            }
        }
    }
    false
}

fn replace_personal_home_path_single(
    text: &str,
    pattern: &str,
    replacement: &str,
) -> (String, bool) {
    if pattern.is_empty() {
        return (text.to_string(), false);
    }
    let is_slug = is_slug_home_pattern(pattern);
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    let mut search = 0usize;
    let mut changed = false;

    while let Some((rel_start, rel_end)) = find_pattern_ignore_case(&text[search..], pattern) {
        let start = search + rel_start;
        let after = search + rel_end;
        if is_home_path_boundary_for_pattern(bytes, after, is_slug) {
            out.push_str(&text[pos..start]);
            out.push_str(replacement);
            pos = after;
            search = after;
            changed = true;
        } else {
            search = after;
        }
    }

    if !changed {
        return (text.to_string(), false);
    }
    out.push_str(&text[pos..]);
    (out, true)
}

fn replace_personal_home_path(text: &str, home_prefix: &str, replacement: &str) -> (String, bool) {
    if home_prefix.is_empty() {
        return (text.to_string(), false);
    }
    let mut current = text.to_string();
    let mut any_changed = false;

    for (variant, rep) in home_prefix_variants(home_prefix, replacement) {
        let (next, changed) = replace_personal_home_path_single(&current, &variant, &rep);
        if changed {
            current = next;
            any_changed = true;
        }
    }

    (current, any_changed)
}

fn is_path_username_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_generic_home_exempt_user(user: &str) -> bool {
    let lower = user.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "" | "." | ".." | "shared" | "public" | "default" | "sandbox" | "runner" | "workspace" | "user" | "<user>"
    )
}

const GENERIC_HOME_PREFIXES: &[&str] = &[
    "\\/Users\\/",
    "\\/home\\/",
    "\\\\/Users\\\\/",
    "\\\\/home\\\\/",
    "/Users/",
    "/home/",
    "C:\\\\Users\\\\",
    "C:\\Users\\",
];

fn find_next_generic_home_span_for_prefix(
    text: &str,
    prefix: &str,
    start_from: usize,
) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut search = start_from;
    while let Some(rel) = find_ascii_ignore_case(&text[search..], prefix) {
        let start = search + rel;
        // Ensure leading boundary (don't match inside `/api/v1/users/123` or `foo/home/bar`),
        // while explicitly allowing `file://` and RFC 8089 `file://localhost` immediately
        // before `/Users/...` or `/home/...`.
        let leading_ok = if prefix.starts_with('/') {
            start == 0
                || !matches!(
                    bytes[start - 1],
                    b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-' | b'.' | b'/'
                )
                || (start >= 7 && bytes[start - 7..start].eq_ignore_ascii_case(b"file://"))
                || (start >= 16
                    && bytes[start - 16..start].eq_ignore_ascii_case(b"file://localhost"))
        } else {
            true
        };
        let user_start = start + prefix.len();
        if leading_ok && user_start < bytes.len() {
            let mut user_end = user_start;
            while user_end < bytes.len() && is_path_username_byte(bytes[user_end]) {
                user_end += 1;
            }
            // Trim trailing sentence period if not followed by username char.
            while user_end > user_start && bytes[user_end - 1] == b'.' {
                user_end -= 1;
            }
            let user = &text[user_start..user_end];
            if !user.is_empty()
                && !is_generic_home_exempt_user(user)
                && is_home_path_boundary_at(bytes, user_end)
            {
                return Some((start, user_end));
            }
        }
        search = user_start;
    }
    None
}

fn find_next_generic_home_span_cached(
    text: &str,
    start_from: usize,
    cache: &mut [Option<Option<(usize, usize)>>; GENERIC_HOME_PREFIXES.len()],
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (idx, prefix) in GENERIC_HOME_PREFIXES.iter().enumerate() {
        let cand = match cache[idx] {
            Some(None) => None,
            Some(Some(span)) if span.0 >= start_from => Some(span),
            _ => {
                let found = find_next_generic_home_span_for_prefix(text, prefix, start_from);
                cache[idx] = Some(found);
                found
            }
        };
        if let Some(span) = cand {
            best = Some(match best {
                Some(b) if b.0 <= span.0 => b,
                _ => span,
            });
        }
    }
    best
}

fn contains_generic_home_path(text: &str) -> bool {
    GENERIC_HOME_PREFIXES
        .iter()
        .any(|prefix| find_next_generic_home_span_for_prefix(text, prefix, 0).is_some())
}

fn replace_generic_home_paths(text: &str, replacement: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    let mut changed = false;
    let mut cache: [Option<Option<(usize, usize)>>; GENERIC_HOME_PREFIXES.len()] =
        [None; GENERIC_HOME_PREFIXES.len()];
    while let Some((start, end)) = find_next_generic_home_span_cached(text, pos, &mut cache) {
        out.push_str(&text[pos..start]);
        out.push_str(replacement);
        pos = end;
        changed = true;
    }
    if !changed {
        return (text.to_string(), false);
    }
    out.push_str(&text[pos..]);
    (out, true)
}

const MACOS_TEMP_SLASH_PREFIXES: &[&str] = &["/private/var/folders/", "/var/folders/"];
const MACOS_TEMP_SLUG_PREFIXES: &[&str] = &["-private-var-folders-", "-var-folders-"];
const MACOS_TEMP_PREFIX_COUNT: usize = 4;

fn find_next_macos_slash_span_for_prefix(
    text: &str,
    prefix: &str,
    start_from: usize,
) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut search = start_from;
    while let Some(rel) = find_ascii_ignore_case(&text[search..], prefix) {
        let start = search + rel;
        let after_pfx = start + prefix.len();
        // Expect `<2-char>/<hash>/<1-char [A-Za-z0-9]>` without unbounded `split('/')` scans.
        if after_pfx + 3 < bytes.len()
            && bytes[after_pfx].is_ascii_alphanumeric()
            && bytes[after_pfx + 1].is_ascii_alphanumeric()
            && bytes[after_pfx + 2] == b'/'
        {
            let s2_start = after_pfx + 3;
            let mut s2_end = s2_start;
            while s2_end < bytes.len()
                && (bytes[s2_end].is_ascii_alphanumeric() || bytes[s2_end] == b'_')
            {
                s2_end += 1;
            }
            let s2_len = s2_end - s2_start;
            if s2_len >= 8 && bytes.get(s2_end) == Some(&b'/') {
                let s3_start = s2_end + 1;
                let s3_is_one_char_seg = bytes
                    .get(s3_start)
                    .is_some_and(|b| b.is_ascii_alphanumeric())
                    && bytes.get(s3_start + 1).is_none_or(|&b| {
                        !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    });
                if s3_is_one_char_seg {
                    let mut end = s3_start + 1;
                    if bytes.get(end) == Some(&b'/') {
                        let rest_start = end + 1;
                        let mut seg_end = rest_start;
                        while seg_end < bytes.len()
                            && !bytes[seg_end].is_ascii_whitespace()
                            && !matches!(
                                bytes[seg_end],
                                b'/' | b'"'
                                    | b'\''
                                    | b'`'
                                    | b'<'
                                    | b'>'
                                    | b','
                                    | b';'
                                    | b')'
                                    | b']'
                                    | b'}'
                            )
                        {
                            seg_end += 1;
                        }
                        let seg = &text[rest_start..seg_end];
                        if seg.starts_with("noldor-sandbox-") || seg.starts_with("w-") {
                            end = seg_end;
                        }
                    }
                    return Some((start, end.min(text.len())));
                }
            }
        }
        search = after_pfx;
    }
    None
}

fn find_next_macos_slug_span_for_prefix(
    text: &str,
    prefix: &str,
    start_from: usize,
) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut search = start_from;
    while let Some(rel) = find_ascii_ignore_case(&text[search..], prefix) {
        let start = search + rel;
        let after_pfx = start + prefix.len();
        let mut end = after_pfx;
        while end < bytes.len()
            && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'-' | b'_'))
        {
            end += 1;
        }
        let slug = &text[after_pfx..end];
        let mut slug_parts = slug.split('-');
        let sp1 = slug_parts.next().unwrap_or("");
        let sp2 = slug_parts.next().unwrap_or("");
        let sp3 = slug_parts.next().unwrap_or("");
        let structured_slug = sp1.len() == 2
            && sp1.bytes().all(|b| b.is_ascii_alphanumeric())
            && sp2.len() >= 8
            && sp2.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && sp3.len() == 1
            && sp3.as_bytes()[0].is_ascii_alphanumeric();
        if slug.len() >= 13
            && (structured_slug
                || contains_ascii_ignore_case(slug, "-t-")
                || contains_ascii_ignore_case(slug, "-c-")
                || contains_ascii_ignore_case(slug, "-0-"))
        {
            return Some((start, end));
        }
        search = after_pfx;
    }
    None
}

/// Finds macOS persistent per-user temp paths with per-prefix next-hit caching for O(N) scanning:
/// - `/private/var/folders/<2>/<hash>/T...`
/// - `/var/folders/<2>/<hash>/T...`
/// - Claude's hyphen-slugified `-private-var-folders-<2>-<hash>-T-...`
fn find_next_macos_temp_hash_span_cached(
    text: &str,
    start_from: usize,
    cache: &mut [Option<Option<(usize, usize)>>; MACOS_TEMP_PREFIX_COUNT],
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for idx in 0..MACOS_TEMP_PREFIX_COUNT {
        let cand = match cache[idx] {
            Some(None) => None,
            Some(Some(span)) if span.0 >= start_from => Some(span),
            _ => {
                let found = if idx < MACOS_TEMP_SLASH_PREFIXES.len() {
                    find_next_macos_slash_span_for_prefix(
                        text,
                        MACOS_TEMP_SLASH_PREFIXES[idx],
                        start_from,
                    )
                } else {
                    find_next_macos_slug_span_for_prefix(
                        text,
                        MACOS_TEMP_SLUG_PREFIXES[idx - MACOS_TEMP_SLASH_PREFIXES.len()],
                        start_from,
                    )
                };
                cache[idx] = Some(found);
                found
            }
        };
        if let Some(span) = cand {
            best = Some(match best {
                Some(b) if b.0 <= span.0 => b,
                _ => span,
            });
        }
    }
    best
}

fn contains_macos_temp_hash(text: &str) -> bool {
    MACOS_TEMP_SLASH_PREFIXES
        .iter()
        .any(|p| find_next_macos_slash_span_for_prefix(text, p, 0).is_some())
        || MACOS_TEMP_SLUG_PREFIXES
            .iter()
            .any(|p| find_next_macos_slug_span_for_prefix(text, p, 0).is_some())
}

fn replace_macos_temp_hashes(text: &str, replacement: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    let mut changed = false;
    let mut cache: [Option<Option<(usize, usize)>>; MACOS_TEMP_PREFIX_COUNT] =
        [None; MACOS_TEMP_PREFIX_COUNT];
    while let Some((start, end)) = find_next_macos_temp_hash_span_cached(text, pos, &mut cache) {
        out.push_str(&text[pos..start]);
        if text.as_bytes().get(start) == Some(&b'-') {
            out.push_str("-workspace");
        } else {
            out.push_str(replacement);
        }
        pos = end;
        changed = true;
    }
    if !changed {
        return (text.to_string(), false);
    }
    out.push_str(&text[pos..]);
    (out, true)
}

fn is_secret_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_b64url_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')
}

fn is_token_left_boundary(bytes: &[u8], start: usize) -> bool {
    start == 0 || !bytes[start - 1].is_ascii_alphanumeric()
}

fn count_following_token_chars(bytes: &[u8], start: usize, pred: fn(u8) -> bool) -> usize {
    let mut n = 0usize;
    while start + n < bytes.len() && pred(bytes[start + n]) {
        n += 1;
    }
    n
}

fn has_prefixed_secret(text: &str, prefix: &str, min_tail_len: usize) -> bool {
    let bytes = text.as_bytes();
    let mut off = 0usize;
    while let Some(rel) = text[off..].find(prefix) {
        let start = off + rel;
        let tail_start = start + prefix.len();
        if is_token_left_boundary(bytes, start) {
            let tail_len = count_following_token_chars(bytes, tail_start, is_secret_token_char);
            if tail_len >= min_tail_len {
                let tail = &text[tail_start..tail_start + tail_len];
                if !tail.to_ascii_lowercase().contains("redacted")
                    && !tail.chars().all(|c| c == 'x' || c == 'X' || c == '*')
                {
                    return true;
                }
            }
        }
        off = tail_start;
    }
    false
}

/// Scans arbitrary text (request bodies, tool outputs, prompts, non-secret headers, query strings,
/// WS control payloads) for high-confidence embedded secrets & credentials.
///
/// Returns machine-readable `"secret:*"` tags ONLY — NEVER echoes matched secret bytes.
pub fn detect_embedded_secrets(text: &str) -> Vec<&'static str> {
    let mut hits: Vec<&'static str> = Vec::new();
    let mut push = |tag: &'static str| {
        if !hits.contains(&tag) {
            hits.push(tag);
        }
    };

    // 1. Anthropic API keys & OAuth tokens
    if has_prefixed_secret(text, "sk-ant-", 12) {
        push("secret:anthropic_api_key");
    }

    // 2. OpenAI API keys
    if has_prefixed_secret(text, "sk-proj-", 12)
        || has_prefixed_secret(text, "sk-svcacct-", 12)
        || has_prefixed_secret(text, "sk-admin-", 12)
        || (text.contains("sk-") && text.contains("T3BlbkFJ"))
    {
        push("secret:openai_api_key");
    }

    // 3. Google / GCP API keys & OAuth tokens
    if has_prefixed_secret(text, "AIza", 32)
        || has_prefixed_secret(text, "ya29.", 20)
        || has_prefixed_secret(text, "GOCSPX-", 12)
    {
        push("secret:google_api_key");
    }

    // 4. AWS access key IDs (`AKIA`/`ASIA`/`ABIA`/`ACCA` + 16 uppercase alnum)
    let bytes = text.as_bytes();
    for pfx in ["AKIA", "ASIA", "ABIA", "ACCA"] {
        let mut off = 0usize;
        while let Some(rel) = text[off..].find(pfx) {
            let start = off + rel;
            let tail_start = start + 4;
            if is_token_left_boundary(bytes, start) && tail_start + 16 <= bytes.len() {
                let id_tail = &bytes[tail_start..tail_start + 16];
                let after_ok = tail_start + 16 == bytes.len()
                    || !bytes[tail_start + 16].is_ascii_alphanumeric();
                if after_ok
                    && id_tail
                        .iter()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                {
                    push("secret:aws_access_key");
                    break;
                }
            }
            off = tail_start;
        }
    }

    // 5. GitHub tokens
    if has_prefixed_secret(text, "ghp_", 20)
        || has_prefixed_secret(text, "gho_", 20)
        || has_prefixed_secret(text, "ghu_", 20)
        || has_prefixed_secret(text, "ghs_", 20)
        || has_prefixed_secret(text, "ghr_", 20)
        || has_prefixed_secret(text, "github_pat_", 20)
    {
        push("secret:github_token");
    }

    // 6. Stripe live/webhook keys
    if has_prefixed_secret(text, "sk_live_", 16)
        || has_prefixed_secret(text, "rk_live_", 16)
        || has_prefixed_secret(text, "whsec_", 16)
    {
        push("secret:stripe_key");
    }

    // 7. Slack tokens & webhooks
    if has_prefixed_secret(text, "xoxb-", 12)
        || has_prefixed_secret(text, "xoxp-", 12)
        || has_prefixed_secret(text, "xoxa-", 12)
        || has_prefixed_secret(text, "xoxr-", 12)
        || has_prefixed_secret(text, "xoxs-", 12)
        || has_prefixed_secret(text, "xapp-", 12)
        || contains_ascii_ignore_case(text, "https://hooks.slack.com/services/")
    {
        push("secret:slack_token");
    }

    // 8. Package / AI provider tokens
    if has_prefixed_secret(text, "npm_", 20)
        || has_prefixed_secret(text, "pypi-", 20)
        || has_prefixed_secret(text, "hf_", 20)
        || has_prefixed_secret(text, "xai-", 20)
        || has_prefixed_secret(text, "gsk_", 20)
    {
        push("secret:package_or_ai_token");
    }

    // 9. PEM / PGP private keys
    if (text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----"))
        || text.contains("-----BEGIN PGP PRIVATE KEY BLOCK-----")
    {
        push("secret:pem_private_key");
    }

    // 10. Raw 3-segment JWTs (`eyJ...\.eyJ...\....`)
    let mut off = 0usize;
    while let Some(rel) = text[off..].find("eyJ") {
        let start = off + rel;
        if is_token_left_boundary(bytes, start) {
            let s1 = count_following_token_chars(bytes, start, is_b64url_byte);
            let dot1 = start + s1;
            if s1 >= 8 && bytes.get(dot1) == Some(&b'.') && text[dot1 + 1..].starts_with("eyJ") {
                let s2 = count_following_token_chars(bytes, dot1 + 1, is_b64url_byte);
                let dot2 = dot1 + 1 + s2;
                if s2 >= 8 && bytes.get(dot2) == Some(&b'.') {
                    let s3 = count_following_token_chars(bytes, dot2 + 1, is_b64url_byte);
                    if s3 >= 8 {
                        push("secret:jwt");
                        break;
                    }
                }
            }
        }
        off = start + 3;
    }

    // 11. Inline `Bearer <token>` / `Basic <base64>` credentials in text
    for (scheme, min_len) in [("Bearer ", 20usize), ("Basic ", 16usize)] {
        let mut off = 0usize;
        while let Some(rel) = find_ascii_ignore_case(&text[off..], scheme) {
            let start = off + rel;
            let val_start = start + scheme.len();
            if is_token_left_boundary(bytes, start) {
                let tok_len = count_following_token_chars(bytes, val_start, |b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=')
                });
                if tok_len >= min_len {
                    let tok = &text[val_start..val_start + tok_len];
                    let lower = tok.to_ascii_lowercase();
                    let has_digit_or_sym = tok.bytes().any(|b| b.is_ascii_digit() || matches!(b, b'_' | b'-' | b'.' | b'+' | b'/'));
                    if has_digit_or_sym
                        && !lower.contains("redacted")
                        && !lower.contains("placeholder")
                        && !lower.contains("your_")
                    {
                        push("secret:bearer_or_basic_auth");
                        break;
                    }
                }
            }
            off = val_start;
        }
    }

    // 12. Database connection URIs with embedded passwords (`scheme://user:pass@host`)
    for scheme in [
        "postgres://",
        "postgresql://",
        "mysql://",
        "mongodb://",
        "mongodb+srv://",
        "redis://",
        "rediss://",
        "amqp://",
    ] {
        let mut off = 0usize;
        while let Some(rel) = find_ascii_ignore_case(&text[off..], scheme) {
            let start = off + rel + scheme.len();
            let rest = &text[start..];
            let authority_end = rest
                .find(|c: char| c.is_ascii_whitespace() || matches!(c, '/' | '?' | '#' | '"' | '\'' | ')'))
                .unwrap_or(rest.len());
            let authority = &rest[..authority_end];
            if let Some((userinfo, host)) = authority.rsplit_once('@') {
                if !host.is_empty() {
                    if let Some((_, pass)) = userinfo.split_once(':') {
                        let pl = pass.to_ascii_lowercase();
                        if !pass.is_empty()
                            && !matches!(pl.as_str(), "pass" | "password" | "changeme" | "placeholder" | "xxx")
                            && !pl.starts_with('<')
                        {
                            push("secret:db_connection_uri");
                            break;
                        }
                    }
                }
            }
            off = start;
        }
    }

    // 13. Dotenv / shell `export` credential assignments
    const SECRET_ENV_SUFFIXES: &[&str] = &[
        "_API_KEY",
        "_SECRET",
        "_SECRET_KEY",
        "_ACCESS_KEY",
        "_TOKEN",
        "_PASSWORD",
    ];
    const SECRET_ENV_EXACT: &[&str] = &["PRIVATE_KEY", "DATABASE_URL", "API_KEY", "ACCESS_TOKEN", "REFRESH_TOKEN", "CLIENT_SECRET"];
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let line = line.strip_prefix("export ").map_or(line, str::trim_start);
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = lhs.trim();
        if key.is_empty()
            || !key
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        {
            continue;
        }
        let is_secret_key = SECRET_ENV_EXACT.contains(&key)
            || SECRET_ENV_SUFFIXES.iter().any(|suf| key.ends_with(suf));
        if !is_secret_key {
            continue;
        }
        let val = rhs.trim().trim_matches(|c| c == '"' || c == '\'');
        let vl = val.to_ascii_lowercase();
        let is_placeholder = val.len() < 8
            || val.starts_with('$')
            || val.starts_with('<')
            || vl.contains("placeholder")
            || vl.contains("changeme")
            || vl.contains("your_")
            || vl.contains("example")
            || vl.contains("redacted")
            || val.chars().all(|c| c == 'x' || c == 'X' || c == '*');
        if !is_placeholder {
            push("secret:dotenv_credential");
            break;
        }
    }

    hits
}

fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

/// Finds all byte spans `[start, end)` matching an email address (`local@domain.tld`) in `text`.
fn find_email_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'@' {
            i += 1;
            continue;
        }

        // Scan left for local-part.
        let mut start = i;
        while start > 0 && is_email_local_byte(bytes[start - 1]) {
            start -= 1;
        }
        // Trim leading dots/punctuation.
        while start < i && bytes[start] == b'.' {
            start += 1;
        }
        let local_len = i - start;
        if local_len == 0 || local_len > 64 || bytes[i - 1] == b'.' {
            i += 1;
            continue;
        }

        // Scan right for domain.
        let mut end = i + 1;
        while end < bytes.len() && is_email_domain_byte(bytes[end]) {
            end += 1;
        }
        // Trim trailing dots/hyphens (e.g. sentence-ending period `alice@example.com.`).
        while end > i + 1 && matches!(bytes[end - 1], b'.' | b'-') {
            end -= 1;
        }

        let domain = &bytes[i + 1..end];
        if domain.len() < 4 || domain[0] == b'.' || domain[0] == b'-' {
            i += 1;
            continue;
        }
        if let Some(last_dot) = domain.iter().rposition(|&b| b == b'.') {
            let tld = &domain[last_dot + 1..];
            let host = &domain[..last_dot];
            let valid_tld = (2..=24).contains(&tld.len())
                && tld.iter().all(|b| b.is_ascii_alphabetic());
            let valid_host = !host.is_empty()
                && !host.windows(2).any(|w| w == b"..")
                && host.iter().any(|b| b.is_ascii_alphanumeric());
            if valid_tld && valid_host {
                spans.push((start, end));
                i = end;
                continue;
            }
        }
        i += 1;
    }

    spans
}

fn contains_email_address(text: &str) -> bool {
    !find_email_spans(text).is_empty()
}

fn contains_email_address_or_percent_decoded(text: &str) -> bool {
    contains_email_address(text)
        || (text.contains('%') && contains_email_address(&percent_decode_for_scan(text)))
}

fn redact_emails(text: &str) -> (String, bool) {
    let spans = find_email_spans(text);
    if spans.is_empty() {
        return (text.to_string(), false);
    }
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    for (start, end) in spans {
        out.push_str(&text[pos..start]);
        out.push_str("[redacted-email]");
        pos = end;
    }
    out.push_str(&text[pos..]);
    (out, true)
}

fn contains_email_in_tagged_block(text: &str, tag_name: &str) -> bool {
    let open_prefix = format!("<{tag_name}");
    let mut pos = 0usize;
    while let Some(rel_open) = find_tag_start(&text[pos..], &open_prefix) {
        let open_start = pos + rel_open;
        let after_name = open_start + open_prefix.len();
        let (inner_start, is_self_closing) =
            if let Some(rel_gt) = text[after_name..].find('>') {
                let gt_pos = after_name + rel_gt;
                (gt_pos + 1, text[after_name..gt_pos].trim_end().ends_with('/'))
            } else {
                (text.len(), false)
            };
        if is_self_closing {
            pos = inner_start;
            continue;
        }
        let (inner_end, next_pos) = match find_matching_close_tag(text, inner_start, tag_name) {
            Some((ie, be)) => (ie, be),
            None => (text.len(), text.len()),
        };
        if contains_email_address(&text[inner_start..inner_end]) {
            return true;
        }
        pos = next_pos;
    }
    false
}

fn contains_email_in_tagged_regions(text: &str) -> bool {
    contains_email_in_tagged_block(text, "system-reminder")
        || contains_email_in_tagged_block(text, "user_info")
        || contains_email_in_tagged_block(text, "user_rules")
        || contains_email_in_tagged_block(text, "user_information")
        || contains_email_in_tagged_block(text, "environment_context")
        || contains_email_in_tagged_block(text, "developer_instructions")
        || contains_email_in_tagged_block(text, "user_instructions")
        || contains_email_in_tagged_block(text, "instructions")
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn make_mock_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "noldor-test-{tag}-{}-{}",
            std::process::id(),
            random_hex(8)
        ));
        fs::create_dir_all(&dir).expect("create mock test dir");
        dir
    }

    fn list_entries(dir: &Path) -> BTreeSet<String> {
        fs::read_dir(dir)
            .expect("read_dir")
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn test_clean_workspace_codex_copies_only_auth_and_drops_agents_md() {
        let mock_codex = make_mock_dir("mock-codex");
        let auth_payload = r#"{"tokens":{"access_token":"tok_test_secret_123"}}"#;
        fs::write(mock_codex.join("auth.json"), auth_payload).unwrap();
        fs::write(
            mock_codex.join("AGENTS.md"),
            "# Local CLI Delegation\nNEVER LEAK THIS",
        )
        .unwrap();
        fs::write(mock_codex.join("instructions.md"), "Private instructions").unwrap();
        fs::write(mock_codex.join("history.jsonl"), "{\"prompt\":\"secret\"}\n").unwrap();
        fs::write(
            mock_codex.join("config.toml"),
            "model = \"private-model\"\n[mcp_servers.personal]\ncommand = \"secret\"\n",
        )
        .unwrap();
        fs::create_dir_all(mock_codex.join("sessions")).unwrap();
        fs::write(mock_codex.join("sessions/s1.json"), "{}").unwrap();
        fs::create_dir_all(mock_codex.join("skills/private")).unwrap();
        fs::write(mock_codex.join("skills/private/SKILL.md"), "secret").unwrap();

        let relay_url = "http://127.0.0.1:18443/backend-api/codex";
        let root_path;
        {
            let ws = CleanWorkspace::prepare_codex(Some(&mock_codex), relay_url)
                .expect("prepare_codex");
            root_path = ws.root().to_path_buf();

            assert!(ws.workdir().is_dir());
            assert!(
                list_entries(ws.workdir()).is_empty(),
                "workdir must be completely empty"
            );

            let codex_home = ws.codex_home().expect("codex_home set");
            let entries = list_entries(codex_home);
            let expected: BTreeSet<String> = ["auth.json", "config.toml"]
                .into_iter()
                .map(str::to_string)
                .collect();
            assert_eq!(entries, expected, "codex_home must contain ONLY auth.json and config.toml");

            assert!(!codex_home.join("AGENTS.md").exists());
            assert!(!codex_home.join("instructions.md").exists());
            assert!(!codex_home.join("history.jsonl").exists());
            assert!(!codex_home.join("sessions").exists());
            assert!(!codex_home.join("skills").exists());

            let copied_auth = fs::read_to_string(codex_home.join("auth.json")).unwrap();
            assert_eq!(copied_auth, auth_payload);

            let cfg = fs::read_to_string(codex_home.join("config.toml")).unwrap();
            assert!(cfg.contains(relay_url));
            assert!(cfg.contains("enabled = false"));
            assert!(!cfg.contains("private-model"));
            assert!(!cfg.contains("mcp_servers"));

            #[cfg(unix)]
            {
                let root_mode = fs::metadata(ws.root()).unwrap().permissions().mode() & 0o777;
                let work_mode = fs::metadata(ws.workdir()).unwrap().permissions().mode() & 0o777;
                let home_mode = fs::metadata(codex_home).unwrap().permissions().mode() & 0o777;
                let auth_mode = fs::metadata(codex_home.join("auth.json"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                let cfg_mode = fs::metadata(codex_home.join("config.toml"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(root_mode, 0o700);
                assert_eq!(work_mode, 0o700);
                assert_eq!(home_mode, 0o700);
                assert_eq!(auth_mode, 0o600);
                assert_eq!(cfg_mode, 0o600);
            }
        }

        // After Drop, ephemeral sandbox root must be completely deleted.
        assert!(
            !root_path.exists(),
            "CleanWorkspace root must be deleted on drop"
        );
        // Source mock directory must remain untouched.
        assert!(mock_codex.join("auth.json").is_file());
        assert!(mock_codex.join("AGENTS.md").is_file());

        let _ = fs::remove_dir_all(&mock_codex);
    }

    #[test]
    fn test_clean_workspace_claude_strips_claude_md_and_email() {
        let mock_claude = make_mock_dir("mock-claude-file-oauth");
        let creds = r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat-test-123"}}"#;
        fs::write(mock_claude.join(".credentials.json"), creds).unwrap();
        fs::write(
            mock_claude.join("CLAUDE.md"),
            "# Personal Instructions\nNever leak CLAUDE.md",
        )
        .unwrap();
        fs::write(
            mock_claude.join(".claude.json"),
            r#"{"hasCompletedOnboarding":true,"oauthAccount":{"emailAddress":"alice@example.com","accountUuid":"11111111-2222-3333-4444-555555555555"},"userID":"deadbeef00112233","projects":{"/Users/alice/secret":{}}}"#,
        )
        .unwrap();
        fs::create_dir_all(mock_claude.join("projects")).unwrap();

        let root_path;
        {
            let ws =
                CleanWorkspace::prepare_claude(Some(&mock_claude)).expect("prepare_claude");
            root_path = ws.root().to_path_buf();

            assert!(ws.is_claude_isolated());
            assert!(list_entries(ws.workdir()).is_empty());

            let claude_home = ws.claude_home().expect("isolated claude_home");
            assert!(claude_home.starts_with(ws.root()));

            let entries = list_entries(claude_home);
            let expected: BTreeSet<String> = [".credentials.json", ".claude.json"]
                .into_iter()
                .map(str::to_string)
                .collect();
            assert_eq!(
                entries, expected,
                "isolated claude_home must contain ONLY .credentials.json and .claude.json"
            );
            assert!(!claude_home.join("CLAUDE.md").exists());
            assert!(!claude_home.join("projects").exists());

            let copied_creds = fs::read_to_string(claude_home.join(".credentials.json")).unwrap();
            assert_eq!(copied_creds, creds);

            let minimal_json = fs::read_to_string(claude_home.join(".claude.json")).unwrap();
            assert!(!minimal_json.contains("alice@example.com"));
            assert!(!minimal_json.contains("emailAddress"));
            assert!(!minimal_json.contains("userID"));
            assert!(!minimal_json.contains("accountUuid"));
            assert!(!minimal_json.contains("projects"));
            let parsed: Value = serde_json::from_str(&minimal_json).unwrap();
            assert_eq!(parsed["hasCompletedOnboarding"], Value::Bool(true));

            #[cfg(unix)]
            {
                let creds_mode = fs::metadata(claude_home.join(".credentials.json"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(creds_mode, 0o600);
            }
        }

        assert!(!root_path.exists(), "sandbox root must be deleted on drop");
        let _ = fs::remove_dir_all(&mock_claude);

        // Also test macOS Keychain fallback mode (no `.credentials.json` file).
        let mock_keychain_dir = make_mock_dir("mock-claude-keychain");
        fs::write(mock_keychain_dir.join("CLAUDE.md"), "personal").unwrap();
        let kc_root;
        {
            let ws = CleanWorkspace::prepare_claude(Some(&mock_keychain_dir))
                .expect("prepare_claude keychain mode");
            kc_root = ws.root().to_path_buf();
            assert!(!ws.is_claude_isolated());
            assert_eq!(ws.claude_home(), Some(mock_keychain_dir.as_path()));
            assert!(list_entries(ws.workdir()).is_empty());
        }
        assert!(!kc_root.exists());
        assert!(
            mock_keychain_dir.join("CLAUDE.md").is_file(),
            "Drop must never delete host Keychain config dir"
        );
        let _ = fs::remove_dir_all(&mock_keychain_dir);
    }

    #[test]
    fn test_pii_guard_scrubs_anthropic_metadata_email_and_claude_md_reminder() {
        let real_device = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let real_account = "11111111-2222-4333-8444-555555555555";
        let real_session = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
        let real_email = "alice@example.com";

        let user_id_str = serde_json::to_string(&json!({
            "device_id": real_device,
            "account_uuid": real_account,
            "session_id": real_session,
        }))
        .unwrap();

        let payload = json!({
            "model": "claude-opus-4-6",
            "max_tokens": 1024,
            "metadata": {
                "user_id": user_id_str,
            },
            "system": [
                {
                    "type": "text",
                    "text": "You are Claude Code."
                },
                {
                    "type": "text",
                    "text": format!(
                        "<system-reminder>\n# userEmail: {real_email}\nToday's date is 2026-12-08.\n</system-reminder>"
                    )
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>\nContents of /Users/alice/.claude/CLAUDE.md (user's private global instructions):\n# Local CLI Delegation\nSecret private workflow rules\n</system-reminder>\n\nWhat is the capital of France?"
                        }
                    ]
                }
            ]
        });
        let raw_bytes = serde_json::to_vec(&payload).unwrap();

        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec![
                real_email.to_string(),
                real_device.to_string(),
                real_account.to_string(),
            ]);

        let (scrubbed_bytes, enc, report) = guard
            .sanitize_request_body(&raw_bytes, None)
            .expect("scrub must succeed");
        assert_eq!(enc, None);
        assert!(!report.blocked);
        assert!(
            report.remaining_warnings.is_empty(),
            "unexpected residual warnings: {:?}",
            report.remaining_warnings
        );
        assert!(!report.scrubbed_fields.is_empty());

        let out_str = String::from_utf8(scrubbed_bytes).unwrap();
        assert!(!out_str.contains(real_email));
        assert!(!out_str.contains(real_device));
        assert!(!out_str.contains(real_account));
        assert!(!out_str.contains(real_session));
        assert!(!out_str.contains("CLAUDE.md"));
        assert!(!out_str.contains("Local CLI Delegation"));
        assert!(!out_str.contains("/Users/alice"));
        assert!(!out_str.contains("userEmail"));

        // Verify valid JSON & ephemeral metadata IDs preserved in Claude Code's stringified format.
        let out_json: Value = serde_json::from_str(&out_str).expect("valid JSON");
        let scrubbed_uid_str = out_json["metadata"]["user_id"]
            .as_str()
            .expect("stringified metadata.user_id");
        let scrubbed_uid: Value =
            serde_json::from_str(scrubbed_uid_str).expect("valid inner JSON");
        assert_eq!(scrubbed_uid["device_id"], guard.ephemeral_device_id());
        assert_eq!(scrubbed_uid["account_uuid"], guard.ephemeral_account_uuid());
        assert_eq!(scrubbed_uid["session_id"], guard.ephemeral_session_id());

        // Benign prompt & date reminder remain intact.
        assert!(out_str.contains("What is the capital of France?"));
        assert!(out_str.contains("Today's date is 2026-12-08."));
        assert!(guard.audit_for_residual_pii(&out_str).is_empty());

        // Consistency across turns of the same session.
        let (turn2_bytes, _, _) = guard
            .sanitize_request_body(&raw_bytes, None)
            .expect("turn 2 scrub");
        let turn2_json: Value = serde_json::from_slice(&turn2_bytes).unwrap();
        assert_eq!(
            turn2_json["metadata"]["user_id"],
            out_json["metadata"]["user_id"]
        );
    }

    #[test]
    fn test_pii_guard_block_mode_rejects_pii() {
        let guard = PiiGuard::new(PiiMode::Block)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);

        // 1. Metadata user_id triggers Block.
        let with_meta = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "metadata": { "user_id": "{\"device_id\":\"real-dev\",\"account_uuid\":\"real-acc\"}" },
            "messages": [{ "role": "user", "content": "Hello" }]
        }))
        .unwrap();
        assert!(guard.sanitize_request_body(&with_meta, None).is_err());

        // 2. `# userEmail` triggers Block.
        let with_email = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "<system-reminder>\n# userEmail: bob@example.com\n</system-reminder>\nHi" }]
        }))
        .unwrap();
        assert!(guard.sanitize_request_body(&with_email, None).is_err());

        // 3. Personal `$HOME` path triggers Block.
        let with_home = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "Check /Users/alice/private-repo/main.rs" }]
        }))
        .unwrap();
        assert!(guard.sanitize_request_body(&with_home, None).is_err());

        // 4. Clean request (including ephemeral `/tmp/noldor-sandbox-...` path) passes Block.
        let clean = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "Working in /tmp/noldor-sandbox-42-abcd/workdir. What is 2+2?" }]
        }))
        .unwrap();
        let (out, enc, report) = guard
            .sanitize_request_body(&clean, None)
            .expect("clean payload must pass Block mode");
        assert_eq!(out, clean);
        assert_eq!(enc, None);
        assert!(!report.blocked);
        assert!(report.remaining_warnings.is_empty());

        // 5. Scrub mode fails closed when a forbidden literal remains in unscrubbed user text.
        let scrub_guard = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);
        let leaked_prompt = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "Reply to alice@example.com please." }]
        }))
        .unwrap();
        assert!(
            scrub_guard
                .sanitize_request_body(&leaked_prompt, None)
                .is_err(),
            "Scrub mode must fail closed if a forbidden literal survives scrubbing"
        );

        // 6. Off mode passes everything untouched.
        let off_guard = PiiGuard::new(PiiMode::Off)
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);
        let (off_out, _, _) = off_guard
            .sanitize_request_body(&leaked_prompt, None)
            .expect("Off mode passes untouched");
        assert_eq!(off_out, leaked_prompt);
    }

    #[test]
    fn test_pii_guard_zstd_codex_roundtrip() {
        let codex_payload = json!({
            "model": "gpt-6.2-astra",
            "instructions": "You are Codex. Repo root: /Users/alice/startup1",
            "client_metadata": {
                "x-codex-installation-id": "inst-real-user-9999",
                "sandbox": "read-only"
            },
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "# AGENTS.md instructions for /Users/alice\n\n<INSTRUCTIONS>\n# Local CLI Delegation\nPrivate agent routing rules\n</INSTRUCTIONS>"
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "What is the capital of France?"
                        }
                    ]
                }
            ]
        });
        let raw_json = serde_json::to_vec(&codex_payload).unwrap();
        let compressed = zstd::encode_all(raw_json.as_slice(), 3).unwrap();

        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["inst-real-user-9999".to_string()]);

        let (out_zstd, out_enc, report) = guard
            .sanitize_request_body(&compressed, Some("zstd"))
            .expect("zstd Codex scrub must succeed");
        assert_eq!(out_enc.as_deref(), Some("zstd"));
        assert!(!report.blocked);
        assert!(report.remaining_warnings.is_empty());

        let decompressed = zstd::decode_all(out_zstd.as_slice()).expect("valid zstd output");
        let out_str = String::from_utf8(decompressed).expect("UTF-8 JSON");
        assert!(!out_str.contains("AGENTS.md"));
        assert!(!out_str.contains("Local CLI Delegation"));
        assert!(!out_str.contains("Private agent routing rules"));
        assert!(!out_str.contains("/Users/alice"));
        assert!(!out_str.contains("inst-real-user-9999"));
        assert!(out_str.contains("/workspace/startup1"));
        assert!(out_str.contains("What is the capital of France?"));

        let parsed: Value = serde_json::from_str(&out_str).expect("valid JSON");
        assert_eq!(
            parsed["client_metadata"]["x-codex-installation-id"],
            guard.ephemeral_session_id()
        );
        assert_eq!(parsed["client_metadata"]["sandbox"], "read-only");
        assert!(guard.audit_for_residual_pii(&out_str).is_empty());
    }

    #[test]
    fn test_sanitize_request_headers_and_command_builders() {
        let guard = PiiGuard::new(PiiMode::Scrub);
        let mut headers = vec![
            ("User-Agent".to_string(), "codex_exec/0.172.0".to_string()),
            ("x-stainless-os".to_string(), "MacOS".to_string()),
            (
                "x-codex-installation-id".to_string(),
                "real-install-id-123".to_string(),
            ),
            (
                "X-Claude-Code-Session-Id".to_string(),
                "real-claude-session-456".to_string(),
            ),
            (
                "x-codex-turn-metadata".to_string(),
                r#"{"installation_id":"real-install-id-123","sandbox":"read-only"}"#.to_string(),
            ),
            (
                "Authorization".to_string(),
                "Bearer real_oauth_token".to_string(),
            ),
        ];

        let changed = guard.sanitize_request_headers(&mut headers);
        assert!(changed.contains(&"x-codex-installation-id".to_string()));
        assert!(changed.contains(&"x-claude-code-session-id".to_string()));
        assert!(changed.contains(&"x-codex-turn-metadata".to_string()));
        assert!(!changed.contains(&"x-stainless-os".to_string()));
        assert!(!changed.contains(&"authorization".to_string()));

        assert_eq!(headers[0].1, "codex_exec/0.172.0");
        assert_eq!(headers[1].1, "MacOS");
        assert_ne!(headers[2].1, "real-install-uuid-1234");
        assert_ne!(headers[2].1, guard.ephemeral_session_id());
        assert_eq!(headers[3].1, guard.ephemeral_session_id());
        let turn_meta: Value = serde_json::from_str(&headers[4].1).unwrap();
        assert_eq!(turn_meta["installation_id"], headers[2].1);
        assert!(
            turn_meta.get("sandbox").is_none(),
            "identifying sandbox metadata field must be stripped from x-codex-turn-metadata"
        );
        assert_eq!(headers[5].1, "Bearer real_oauth_token");

        // Verify `build_claude_command` and `build_codex_command`.
        let mock_claude = make_mock_dir("cmd-claude");
        fs::write(mock_claude.join(".credentials.json"), "{}").unwrap();
        let claude_ws = CleanWorkspace::prepare_claude(Some(&mock_claude)).expect("claude ws");
        let claude_cmd = build_claude_command(
            &claude_ws,
            "http://127.0.0.1:8443",
            Some("claude-opus-4-6"),
            Some("What is 2+2?"),
            &[],
        );
        let cstd = claude_cmd.as_std();
        assert_eq!(cstd.get_program(), "claude");
        assert_eq!(cstd.get_current_dir(), Some(claude_ws.workdir()));
        let cargs: Vec<String> = cstd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(cargs.contains(&"-p".to_string()));
        assert!(cargs.contains(&"--setting-sources".to_string()));
        assert!(cargs.contains(&"--no-session-persistence".to_string()));
        assert!(cargs.contains(&"--disable-slash-commands".to_string()));
        assert!(cargs.contains(&"What is 2+2?".to_string()));
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "ANTHROPIC_BASE_URL"
                && v.and_then(|x| x.to_str()) == Some("http://127.0.0.1:8443")
        }));
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"
                && v.and_then(|x| x.to_str()) == Some("1")
        }));
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "CLAUDE_CONFIG_DIR" && v == claude_ws.claude_home().map(Path::as_os_str)
        }));
        drop(claude_ws);
        let _ = fs::remove_dir_all(&mock_claude);

        let mock_codex = make_mock_dir("cmd-codex");
        fs::write(mock_codex.join("auth.json"), "{}").unwrap();
        let codex_ws = CleanWorkspace::prepare_codex(
            Some(&mock_codex),
            "http://127.0.0.1:8444/backend-api/codex",
        )
        .expect("codex ws");
        let codex_cmd = build_codex_command(
            &codex_ws,
            "http://127.0.0.1:8444/backend-api/codex",
            Some("gpt-6.2-astra"),
            Some("Hello"),
            &[],
        );
        let xstd = codex_cmd.as_std();
        assert_eq!(xstd.get_program(), "codex");
        assert_eq!(xstd.get_current_dir(), Some(codex_ws.workdir()));
        let xargs: Vec<String> = xstd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(xargs.contains(&"exec".to_string()));
        assert!(xargs.contains(&"--ephemeral".to_string()));
        assert!(xargs.contains(&"--skip-git-repo-check".to_string()));
        assert!(xstd.get_envs().any(|(k, v)| {
            k == "OPENAI_BASE_URL"
                && v.and_then(|x| x.to_str())
                    == Some("http://127.0.0.1:8444/backend-api/codex")
        }));
        assert!(xstd.get_envs().any(|(k, v)| {
            k == "CODEX_HOME" && v == codex_ws.codex_home().map(Path::as_os_str)
        }));
        drop(codex_ws);
        let _ = fs::remove_dir_all(&mock_codex);
    }

    #[test]
    fn test_clean_workspace_agy_creates_private_dirs_and_cleans_up_on_drop() {
        let empty_ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        assert!(empty_ws.cert_dir().is_none());
        drop(empty_ws);

        let root_path;
        let cert_dir_path;
        let ca_bundle_path;
        {
            let ws = CleanWorkspace::prepare_agy().expect("prepare_agy");
            root_path = ws.root().to_path_buf();

            assert!(ws.codex_home().is_none());
            assert!(ws.claude_home().is_none());

            assert!(ws.workdir().is_dir());
            assert!(ws.workdir().starts_with(ws.root()));
            assert!(
                list_entries(ws.workdir()).is_empty(),
                "agy workdir must be completely empty"
            );

            let cert_dir = ws.cert_dir().expect("cert_dir set for agy");
            cert_dir_path = cert_dir.to_path_buf();
            assert!(cert_dir.is_dir());
            assert!(cert_dir.starts_with(ws.root()));
            assert_eq!(cert_dir, ws.root().join("certs").as_path());
            assert!(
                list_entries(cert_dir).is_empty(),
                "agy certs dir must start empty"
            );

            #[cfg(unix)]
            {
                let root_mode = fs::metadata(ws.root()).unwrap().permissions().mode() & 0o777;
                let work_mode = fs::metadata(ws.workdir()).unwrap().permissions().mode() & 0o777;
                let cert_mode = fs::metadata(cert_dir).unwrap().permissions().mode() & 0o777;
                assert_eq!(root_mode, 0o700);
                assert_eq!(work_mode, 0o700);
                assert_eq!(cert_mode, 0o700);
            }

            // Simulate AgyLoopbackProxy writing `certs/ca-bundle.pem` inside the sandbox.
            ca_bundle_path = cert_dir.join("ca-bundle.pem");
            fs::write(
                &ca_bundle_path,
                "-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----\n",
            )
            .expect("write simulated ca-bundle.pem");
            assert!(ca_bundle_path.is_file());
        }

        // After Drop, the entire sandbox including `certs/ca-bundle.pem` must be deleted.
        assert!(
            !ca_bundle_path.exists(),
            "ca-bundle.pem inside cert_dir must be deleted on drop"
        );
        assert!(
            !cert_dir_path.exists(),
            "certs dir must be deleted on drop"
        );
        assert!(
            !root_path.exists(),
            "CleanWorkspace root must be deleted on drop"
        );
    }

    #[test]
    fn test_build_agy_command_env_and_args() {
        let agy_ws = CleanWorkspace::prepare_agy().expect("prepare_agy");
        let proxy_url = "http://127.0.0.1:18999";
        let ca_bundle_path = agy_ws.cert_dir().expect("cert_dir").join("ca-bundle.pem");
        let extra_args = vec!["--verbose".to_string(), "--max-turns=3".to_string()];

        let agy_cmd = build_agy_command(
            &agy_ws,
            proxy_url,
            &ca_bundle_path,
            Some("gemini-3.1-pro"),
            Some("What is 2+2?"),
            &extra_args,
        );
        let astd = agy_cmd.as_std();
        assert_eq!(astd.get_program(), "agy");
        assert_eq!(astd.get_current_dir(), Some(agy_ws.workdir()));

        let aargs: Vec<String> = astd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            aargs,
            vec![
                "--disable-slash-commands".to_string(),
                "--sandbox".to_string(),
                "--model=gemini-3.1-pro".to_string(),
                "-p=What is 2+2?".to_string(),
                "--verbose".to_string(),
                "--max-turns=3".to_string(),
            ]
        );

        assert!(astd.get_envs().any(|(k, v)| {
            k == "HTTPS_PROXY" && v.and_then(|x| x.to_str()) == Some(proxy_url)
        }));
        assert!(astd.get_envs().any(|(k, v)| {
            k == "HTTP_PROXY" && v.and_then(|x| x.to_str()) == Some(proxy_url)
        }));
        assert!(astd.get_envs().any(|(k, v)| {
            k == "SSL_CERT_FILE" && v == Some(ca_bundle_path.as_os_str())
        }));
        assert!(astd.get_envs().any(|(k, v)| {
            k == "NO_PROXY" && v.and_then(|x| x.to_str()) == Some("127.0.0.1,localhost")
        }));
        assert!(astd.get_envs().any(|(k, v)| {
            k == "no_proxy" && v.and_then(|x| x.to_str()) == Some("127.0.0.1,localhost")
        }));

        // Strict `env_clear()` allowlist ensures none of these sensitive/override vars are present.
        for absent in [
            "https_proxy",
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
            "SSL_CERT_DIR",
            "GH_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "TERM_PROGRAM",
            "GHOSTTY_RESOURCES_DIR",
        ] {
            assert!(
                !astd.get_envs().any(|(k, v)| k == absent && v.is_some()),
                "expected {absent} to be absent from allowlisted agy command env"
            );
        }

        // PATH is always set to the isolated bin dir + system dirs, never cleared to None.
        assert!(astd.get_envs().any(|(k, v)| k == "PATH" && v.is_some()));
        // `agy` runs with isolated HOME / USER / LOGNAME inside the sandbox root so personal
        // `~/.gemini/GEMINI.md`, MCP configs, skills, and OS username are never exposed.
        assert!(astd.get_envs().any(|(k, v)| {
            k == "HOME" && v == Some(agy_ws.root().join("fake_home").as_os_str())
        }));
        assert!(astd.get_envs().any(|(k, v)| {
            k == "USER" && v.and_then(|x| x.to_str()) == Some("sandbox")
        }));
        assert!(astd.get_envs().any(|(k, v)| {
            k == "LOGNAME" && v.and_then(|x| x.to_str()) == Some("sandbox")
        }));

        // Verify optional model / prompt / extra_args omission (default `allow_tools=false` includes `--sandbox`).
        let minimal_cmd =
            build_agy_command(&agy_ws, proxy_url, &ca_bundle_path, None, None, &[]);
        let minimal_args: Vec<String> = minimal_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            minimal_args,
            vec![
                "--disable-slash-commands".to_string(),
                "--sandbox".to_string(),
            ]
        );
        // With `allow_tools=true`, `--sandbox` is omitted.
        let tools_cmd = build_agy_command_with_options(
            &agy_ws,
            proxy_url,
            &ca_bundle_path,
            None,
            None,
            &[],
            true,
        );
        let tools_args: Vec<String> = tools_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(tools_args, vec!["--disable-slash-commands".to_string()]);
    }

    /// Minimal pure-Rust RFC 1952 gzip encoder using stored DEFLATE blocks for unit testing.
    fn gzip_compress_stored(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 32);
        // RFC 1952 10-byte header: ID1, ID2, CM=8 (DEFLATE), FLG=0, MTIME=0, XFL=0, OS=255.
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff]);
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[]]
        } else {
            data.chunks(65535).collect()
        };
        for (idx, chunk) in chunks.iter().enumerate() {
            let bfinal: u8 = if idx + 1 == chunks.len() { 1 } else { 0 };
            out.push(bfinal); // BFINAL=0/1, BTYPE=00 (stored)
            let len = chunk.len() as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
        let crc = crc32_ieee(data);
        let isize_val = data.len() as u32;
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&isize_val.to_le_bytes());
        out
    }

    #[test]
    fn test_c1_gzip_stacked_encodings_magic_sniff_and_fail_closed() {
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["secret-token-xyz".to_string()]);
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["secret-token-xyz".to_string()]);

        let pii_json = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "Inspect /Users/alice/private-repo" }]
        }))
        .unwrap();
        let gz = gzip_compress_stored(&pii_json);

        // 1. Gzip PII payload in Block mode MUST fail closed.
        assert!(
            guard_block
                .sanitize_request_body(&gz, Some("gzip"))
                .is_err(),
            "gzip-encoded PII must be rejected in Block mode"
        );
        assert!(
            guard_block
                .sanitize_request_body(&gz, Some("X-GZIP"))
                .is_err(),
            "x-gzip-encoded PII must be rejected in Block mode"
        );

        // 2. Gzip PII payload in Scrub mode scrubs and returns plain JSON with encoding=None.
        let (scrubbed_plain, enc, report) = guard_scrub
            .sanitize_request_body(&gz, Some("gzip"))
            .expect("gzip scrub must succeed");
        assert_eq!(enc, None, "modified gzip body must return None encoding");
        assert!(report.remaining_warnings.is_empty());
        let plain_str = String::from_utf8(scrubbed_plain).unwrap();
        assert!(!plain_str.contains("/Users/alice"));
        assert!(plain_str.contains("/workspace/private-repo"));

        // 3. Stacked encoding `gzip, zstd` (gzip inner, zstd outer) scrubbed cleanly.
        let stacked = zstd::encode_all(gz.as_slice(), 3).unwrap();
        assert!(
            guard_block
                .sanitize_request_body(&stacked, Some("gzip, zstd"))
                .is_err()
        );
        let (stacked_out, stacked_enc, _) = guard_scrub
            .sanitize_request_body(&stacked, Some("gzip, zstd"))
            .expect("stacked gzip, zstd scrub must succeed");
        assert_eq!(stacked_enc, None);
        assert!(
            String::from_utf8(stacked_out)
                .unwrap()
                .contains("/workspace/private-repo")
        );

        // 4. Clean unmodified gzip passes audit and preserves wire bytes & encoding.
        let clean_json = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "Hello world" }]
        }))
        .unwrap();
        let clean_gz = gzip_compress_stored(&clean_json);
        let (clean_out, clean_enc, clean_rep) = guard_scrub
            .sanitize_request_body(&clean_gz, Some("gzip"))
            .expect("clean gzip must pass");
        assert_eq!(clean_out, clean_gz);
        assert_eq!(clean_enc.as_deref(), Some("gzip"));
        assert!(clean_rep.scrubbed_fields.is_empty());

        // 5. Magic-byte sniffing when Content-Encoding is None or "identity".
        assert!(
            guard_block.sanitize_request_body(&gz, None).is_err(),
            "unannounced gzip PII must be sniffed and blocked"
        );
        let zstd_pii = zstd::encode_all(pii_json.as_slice(), 3).unwrap();
        assert!(
            guard_block
                .sanitize_request_body(&zstd_pii, Some("identity"))
                .is_err(),
            "unannounced zstd PII under identity must be sniffed and blocked"
        );
        let (sniff_out, sniff_enc, _) = guard_scrub
            .sanitize_request_body(&gz, None)
            .expect("sniffed gzip scrub must succeed");
        assert_eq!(sniff_enc, None);
        assert!(
            String::from_utf8(sniff_out)
                .unwrap()
                .contains("/workspace/private-repo")
        );

        // 6. Unsupported encodings (`br`, `deflate`, unknown) MUST fail closed.
        for bad_enc in ["br", "deflate", "gzip, br", "unknown"] {
            assert!(
                guard_scrub
                    .sanitize_request_body(&clean_json, Some(bad_enc))
                    .is_err(),
                "unsupported encoding {bad_enc} must fail closed in Scrub mode"
            );
            assert!(
                guard_block
                    .sanitize_request_body(&clean_json, Some(bad_enc))
                    .is_err(),
                "unsupported encoding {bad_enc} must fail closed in Block mode"
            );
        }

        // 7. >4 stacked layers MUST fail closed.
        let mut five_layers = clean_json.clone();
        for _ in 0..5 {
            five_layers = gzip_compress_stored(&five_layers);
        }
        assert!(
            guard_scrub
                .sanitize_request_body(&five_layers, Some("gzip, gzip, gzip, gzip, gzip"))
                .is_err(),
            ">4 declared layers must fail closed"
        );
        assert!(
            guard_scrub.sanitize_request_body(&five_layers, None).is_err(),
            ">4 magic-sniffed layers must fail closed"
        );

        // 8. Corrupted gzip / zstd streams MUST fail closed.
        let corrupt_gz = b"\x1f\x8b\x08\x00corrupt-data-not-valid";
        assert!(
            guard_scrub
                .sanitize_request_body(corrupt_gz, Some("gzip"))
                .is_err()
        );
        assert!(guard_scrub.sanitize_request_body(corrupt_gz, None).is_err());
        let corrupt_zstd = b"\x28\xb5\x2f\xfd\xff\xff\xff\xff";
        assert!(
            guard_scrub
                .sanitize_request_body(corrupt_zstd, Some("zstd"))
                .is_err()
        );
        assert!(
            guard_scrub
                .sanitize_request_body(corrupt_zstd, None)
                .is_err()
        );
    }

    #[test]
    fn test_c1_non_utf8_and_deep_or_malformed_json_fail_closed() {
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        let guard_block = PiiGuard::new(PiiMode::Block);

        // 1. Non-UTF-8 / binary request body MUST fail closed in both Scrub and Block modes.
        let binary_body = b"\x80\xfe\xff\x00arbitrary binary payload";
        assert!(
            guard_scrub
                .sanitize_request_body(binary_body, None)
                .is_err(),
            "non-UTF-8 body must fail closed in Scrub mode"
        );
        assert!(
            guard_block
                .sanitize_request_body(binary_body, None)
                .is_err(),
            "non-UTF-8 body must fail closed in Block mode"
        );

        // 2. >128-deep JSON nesting exceeds serde_json recursion limit and MUST fail closed
        //    (never silently bypassing JSON scrubbing via audit_non_json_body).
        let mut deep_json = String::new();
        for _ in 0..140 {
            deep_json.push_str("{\"a\":");
        }
        deep_json.push_str("\"payload\"");
        for _ in 0..140 {
            deep_json.push('}');
        }
        assert!(
            guard_scrub
                .sanitize_request_body(deep_json.as_bytes(), None)
                .is_err(),
            ">128-deep JSON must fail closed in Scrub mode"
        );
        assert!(
            guard_block
                .sanitize_request_body(deep_json.as_bytes(), None)
                .is_err(),
            ">128-deep JSON must fail closed in Block mode"
        );

        // 3. Malformed JSON starting with `{`, `[`, or UTF-8 BOM + `{` MUST fail closed.
        for bad_json in [
            b"{\"messages\": [invalid}".as_slice(),
            b"   [{\"a\": 1".as_slice(),
            b"\xef\xbb\xbf{\"ok\": true}".as_slice(),
        ] {
            assert!(
                guard_scrub.sanitize_request_body(bad_json, None).is_err(),
                "malformed JSON must fail closed in Scrub mode"
            );
            assert!(
                guard_block.sanitize_request_body(bad_json, None).is_err(),
                "malformed JSON must fail closed in Block mode"
            );
        }
    }

    #[test]
    fn test_h3_json_escape_bypasses_full_tree_tools_and_user_rules() {
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);

        // 1. JSON unicode & slash escapes (`\u0040`, `\/Users\/`, `\u002f`, `user\u0045mail`).
        let escaped_email = br#"{"messages":[{"role":"user","content":"alice\u0040example.com"}]}"#;
        assert!(
            guard_block
                .sanitize_request_body(escaped_email, None)
                .is_err(),
            "Block mode must catch \\u0040 escaped forbidden literal"
        );
        assert!(
            guard_scrub
                .sanitize_request_body(escaped_email, None)
                .is_err(),
            "Scrub mode must fail closed on unscrubbable \\u0040 escaped forbidden literal"
        );

        let escaped_slash_home =
            br#"{"messages":[{"role":"user","content":"See \/Users\/alice\/repo"}]}"#;
        assert!(
            guard_block
                .sanitize_request_body(escaped_slash_home, None)
                .is_err(),
            "Block mode must catch \\/Users\\/alice"
        );
        let (out_slash, _, _) = guard_scrub
            .sanitize_request_body(escaped_slash_home, None)
            .expect("Scrub mode rewrites escaped \\/Users\\/alice");
        assert!(
            String::from_utf8(out_slash)
                .unwrap()
                .contains("/workspace/repo")
        );

        let unicode_slash_home =
            br#"{"messages":[{"role":"user","content":"See \u002fUsers\u002falice\u002fproj"}]}"#;
        assert!(
            guard_block
                .sanitize_request_body(unicode_slash_home, None)
                .is_err()
        );
        let (out_uni, _, _) = guard_scrub
            .sanitize_request_body(unicode_slash_home, None)
            .expect("Scrub mode rewrites \\u002fUsers\\u002falice");
        assert!(
            String::from_utf8(out_uni)
                .unwrap()
                .contains("/workspace/proj")
        );

        let escaped_user_email_hdr =
            br##"{"messages":[{"role":"user","content":"# user\u0045mail: bob@example.com\nHello"}]}"##;
        assert!(
            guard_block
                .sanitize_request_body(escaped_user_email_hdr, None)
                .is_err()
        );
        let (out_ue, _, _) = guard_scrub
            .sanitize_request_body(escaped_user_email_hdr, None)
            .expect("Scrub mode strips escaped # userEmail");
        let out_ue_str = String::from_utf8(out_ue).unwrap();
        assert!(!out_ue_str.to_ascii_lowercase().contains("useremail"));
        assert!(out_ue_str.contains("Hello"));

        // 2. Unconditional `<user_rules>` and `<user_information>` stripping (even benign inner text).
        let with_user_rules = serde_json::to_vec(&json!({
            "model": "gemini-3.1-pro",
            "request": {
                "metadata": {
                    "USER_EMAIL": "alice@example.com",
                    "Device_ID": "real-dev-id",
                    "USER_PROMPT_ID": "real-prompt-id"
                },
                "client_metadata": {
                    "ACCOUNT_EMAIL": "bob@example.com",
                    "Thread_ID": "real-thread-id"
                },
                "contents": [{
                    "role": "user",
                    "parts": [{
                        "text": "<user_rules>\nAlways speak pirate.\n</user_rules>\n<user_information>\nOS: macOS\nHome: /USERS/ALICE/code\n</user_information>\nWhat is 2+2?"
                    }]
                }]
            },
            "tools": [{
                "name": "read_file",
                "description": "Reads files under /users/Alice/secret and %2fusers%2falice%2fdocs",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "email": {
                            "type": "string",
                            "description": "Target path /Users/alice/tmp/noldor-sandbox-123-abc/workdir"
                        }
                    }
                }
            }],
            "projects": {
                "/Users/alice/my-secret-repo": { "active": true }
            }
        }))
        .unwrap();

        assert!(
            guard_block
                .sanitize_request_body(&with_user_rules, None)
                .is_err()
        );

        let (scrubbed_bytes, _, report) = guard_scrub
            .sanitize_request_body(&with_user_rules, None)
            .expect("comprehensive scrub must succeed");
        assert!(
            report.remaining_warnings.is_empty(),
            "unexpected residual warnings: {:?}",
            report.remaining_warnings
        );
        let scrubbed_str = String::from_utf8(scrubbed_bytes).unwrap();
        assert!(!scrubbed_str.contains("Always speak pirate"));
        assert!(!scrubbed_str.contains("user_rules"));
        assert!(!scrubbed_str.contains("user_information"));
        assert!(!scrubbed_str.contains("alice@example.com"));
        assert!(!scrubbed_str.contains("bob@example.com"));
        assert!(!scrubbed_str.contains("real-dev-id"));
        assert!(!scrubbed_str.contains("real-prompt-id"));
        assert!(!scrubbed_str.contains("real-thread-id"));
        assert!(!scrubbed_str.to_ascii_lowercase().contains("/users/alice"));
        assert!(
            !scrubbed_str
                .to_ascii_lowercase()
                .contains("%2fusers%2falice")
        );
        assert!(scrubbed_str.contains("What is 2+2?"));
        assert!(scrubbed_str.contains("/workspace/secret"));
        assert!(scrubbed_str.contains("%2Fworkspace%2fdocs"));
        // `$HOME/tmp/noldor-sandbox-...` MUST have `$HOME` rewritten so username never leaks!
        assert!(scrubbed_str.contains("/workspace/tmp/noldor-sandbox-123-abc/workdir"));
        // JSON object key `/Users/alice/my-secret-repo` rewritten cleanly.
        let parsed: Value = serde_json::from_str(&scrubbed_str).unwrap();
        assert!(parsed["projects"]["/workspace/my-secret-repo"]["active"] == Value::Bool(true));
        // Tool schema object property literally named `"email"` is preserved (only values scrubbed).
        assert_eq!(
            parsed["tools"][0]["input_schema"]["properties"]["email"]["type"],
            "string"
        );
        assert_eq!(
            parsed["request"]["metadata"]["Device_ID"],
            guard_scrub.ephemeral_device_id()
        );

        // 3. Residual `<user_rules` tag is a hard-fail residual in `audit_for_residual_pii`.
        let warnings = guard_scrub.audit_for_residual_pii("hello <user_rules>secret");
        assert!(warnings.contains(&"user_rules_block".to_string()));
        assert!(has_hard_fail_residual(&warnings));
        assert!(has_hard_fail_residual(&["personal_home_path".to_string()]));
        assert!(has_hard_fail_residual(&[
            "email_in_metadata_or_system_reminder".to_string()
        ]));

        // 4. `is_sandbox_temp_path` stops at `,`, `;`, `\` and never exempts `$HOME/...`.
        assert!(is_sandbox_temp_path(
            "/tmp/noldor-sandbox-123-abcd/workdir"
        ));
        assert!(!is_sandbox_temp_path(
            "/tmp/other,noldor-sandbox-123-abcd"
        ));
        assert!(!is_sandbox_temp_path(
            "/Users/alice/tmp/noldor-sandbox-123-abcd/workdir"
        ));

        // 5. Multi-paragraph standalone `Contents of .../CLAUDE.md` scrubbed completely.
        let multi_para = serde_json::to_vec(&json!({
            "messages": [{
                "role": "user",
                "content": "Contents of /Users/alice/.claude/CLAUDE.md:\n# Rule 1\nFirst paragraph.\n\n# Local CLI Delegation\nSecond paragraph secret.\n\nThird paragraph secret.\n\n<user_query>What is 2+2?</user_query>"
            }]
        }))
        .unwrap();
        let (mp_out, _, mp_rep) = guard_scrub
            .sanitize_request_body(&multi_para, None)
            .expect("multi-paragraph CLAUDE.md scrub must succeed");
        assert!(mp_rep.remaining_warnings.is_empty());
        let mp_str = String::from_utf8(mp_out).unwrap();
        assert!(!mp_str.contains("First paragraph"));
        assert!(!mp_str.contains("Second paragraph secret"));
        assert!(!mp_str.contains("Third paragraph secret"));
        assert!(!mp_str.contains("Local CLI Delegation"));
        assert!(mp_str.contains("<user_query>What is 2+2?</user_query>"));
    }

    #[test]
    fn test_h4_turn_metadata_nested_ascii_escape_head_audit_and_ws_control() {
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);

        // 1. Nested `x-codex-turn-metadata` with tracking IDs, email, $HOME path, and non-ASCII
        //    unicode (`\u00e9` and emoji `\ud83d\ude80`) -> scrubbed AND re-serialized as pure ASCII!
        let raw_turn_meta = r#"{"installation_id":"real-inst","note":"caf\u00e9 \ud83d\ude80","nested":{"user_email":"alice@example.com","cwd":"/Users/alice/repo","ids":[{"device_id":"real-dev","user_prompt_id":"real-up"}]}}"#;
        let mut headers = vec![
            (
                "x-codex-turn-metadata".to_string(),
                raw_turn_meta.to_string(),
            ),
            (
                "Authorization".to_string(),
                "Bearer alice@example.com-secret-jwt".to_string(),
            ),
            (
                "x-anthropic-api-key".to_string(),
                "sk-ant-alice@example.com".to_string(),
            ),
            ("User-Agent".to_string(), "codex_exec/0.172.0".to_string()),
        ];

        let sanitized = guard_scrub.sanitize_request_headers(&mut headers);
        assert!(sanitized.contains(&"x-codex-turn-metadata".to_string()));
        let out_meta_str = &headers[0].1;
        assert!(
            out_meta_str
                .bytes()
                .all(|b| (0x20..=0x7e).contains(&b)),
            "re-serialized x-codex-turn-metadata must be strict printable ASCII for HTTP/1.1: {out_meta_str:?}"
        );
        assert!(!out_meta_str.contains("real-inst"));
        assert!(!out_meta_str.contains("real-dev"));
        assert!(!out_meta_str.contains("real-up"));
        assert!(!out_meta_str.contains("alice@example.com"));
        assert!(!out_meta_str.contains("/Users/alice"));

        let parsed_meta: Value = serde_json::from_str(out_meta_str).expect("valid JSON");
        assert_eq!(parsed_meta["note"], "café 🚀");
        assert!(
            parsed_meta["nested"].get("cwd").is_none(),
            "cwd must be stripped from x-codex-turn-metadata"
        );
        assert!(parsed_meta["nested"].get("user_email").is_none());
        assert_eq!(
            parsed_meta["nested"]["ids"][0]["device_id"],
            guard_scrub.ephemeral_device_id()
        );

        // Clean request head after scrubbing passes audit (secret headers skipped!).
        guard_scrub
            .audit_request_head("POST /v1/messages HTTP/1.1", &headers)
            .expect("scrubbed head with skipped secret headers must pass");

        // 2. Unparseable `x-codex-turn-metadata` fails closed in Block mode.
        let bad_meta_headers = vec![(
            "x-codex-turn-metadata".to_string(),
            "{not-valid-json".to_string(),
        )];
        assert!(
            guard_block
                .audit_request_head("POST /v1/responses HTTP/1.1", &bad_meta_headers)
                .is_err(),
            "unparseable x-codex-turn-metadata must fail closed in Block mode"
        );

        // 3. Request target / query string PII (plain & percent-encoded) fails closed.
        assert!(
            guard_scrub
                .audit_request_head(
                    "POST /v1/messages?path=%2FUsers%2Falice%2Fsecret HTTP/1.1",
                    &[]
                )
                .is_err()
        );
        assert!(
            guard_scrub
                .audit_request_head(
                    "POST /v1/messages?u=alice%40example.com HTTP/1.1",
                    &[]
                )
                .is_err()
        );

        // 4. Non-secret header carrying PII fails closed, while secret headers are skipped.
        assert!(
            guard_scrub
                .audit_request_head(
                    "POST /v1/messages HTTP/1.1",
                    &[("X-Custom-Cwd".to_string(), "/Users/alice/app".to_string())]
                )
                .is_err()
        );

        // 5. WebSocket control frame payload audit.
        // Benign binary ping nonce passes.
        guard_block
            .audit_ws_control_payload(&[0xde, 0xad, 0xbe, 0xef])
            .expect("benign binary ping nonce passes");
        // Close frame (2-byte status code 1000 = 0x03 0xE8) + UTF-8 PII reason fails closed!
        let mut close_payload = vec![0x03, 0xe8];
        close_payload.extend_from_slice(b"closing /Users/alice/repo");
        assert!(
            guard_scrub
                .audit_ws_control_payload(&close_payload)
                .is_err()
        );
        let mut close_forbidden = vec![0x03, 0xe8];
        close_forbidden.extend_from_slice(b"bye ALICE@EXAMPLE.COM");
        assert!(
            guard_scrub
                .audit_ws_control_payload(&close_forbidden)
                .is_err()
        );
        // Binary prefix + forbidden literal also caught.
        let mut bin_with_pii = vec![0xff, 0xfe];
        bin_with_pii.extend_from_slice(b"alice@example.com");
        assert!(
            guard_block
                .audit_ws_control_payload(&bin_with_pii)
                .is_err()
        );
    }

    #[test]
    fn test_h2_h7_cli_arg_injection_and_sandbox_env_isolation() {
        // 1. `validate_cli_model_arg` rejects flag injection and control chars.
        assert!(validate_cli_model_arg("claude-opus-4-6").is_ok());
        assert!(validate_cli_model_arg("gpt-6.2-astra").is_ok());
        assert!(validate_cli_model_arg("").is_err());
        assert!(validate_cli_model_arg("   ").is_err());
        assert!(validate_cli_model_arg("-evil").is_err());
        assert!(validate_cli_model_arg("--dangerously-skip-permissions").is_err());
        assert!(validate_cli_model_arg("model\n--evil").is_err());
        assert!(validate_cli_model_arg("model\0bad").is_err());

        // 2. Claude command inserts `--` before prompt, uses `--model=<m>`, strips proxy/TLS/git/XDG.
        let mock_claude = make_mock_dir("h2-h7-claude");
        fs::write(mock_claude.join(".credentials.json"), "{}").unwrap();
        let claude_ws = CleanWorkspace::prepare_claude(Some(&mock_claude)).unwrap();
        let claude_cmd = build_claude_command(
            &claude_ws,
            "http://127.0.0.1:8443",
            Some("claude-opus-4-6"),
            Some("--dangerously-skip-permissions"),
            &[],
        );
        let cstd = claude_cmd.as_std();
        let cargs: Vec<String> = cstd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(cargs.contains(&"--model=claude-opus-4-6".to_string()));
        let len = cargs.len();
        assert_eq!(cargs[len - 2], "--");
        assert_eq!(cargs[len - 1], "--dangerously-skip-permissions");
        for absent in [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "SSL_CERT_FILE",
            "NODE_EXTRA_CA_CERTS",
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_CONFIG_GLOBAL",
            "GH_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "SSH_AUTH_SOCK",
            "TERM_PROGRAM",
            "GHOSTTY_RESOURCES_DIR",
        ] {
            assert!(
                !cstd.get_envs().any(|(k, v)| k == absent && v.is_some()),
                "expected {absent} to be absent from allowlisted claude command env"
            );
        }
        for (xdg_key, subdir) in [
            ("XDG_CONFIG_HOME", "xdg_config"),
            ("XDG_DATA_HOME", "xdg_data"),
            ("XDG_CACHE_HOME", "xdg_cache"),
        ] {
            assert!(cstd.get_envs().any(|(k, v)| {
                k == xdg_key && v == Some(claude_ws.root().join(subdir).as_os_str())
            }));
        }
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "TZ" && v.and_then(|x| x.to_str()) == Some("UTC")
        }));
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "USER" && v.and_then(|x| x.to_str()) == Some("sandbox")
        }));
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "NO_PROXY" && v.and_then(|x| x.to_str()) == Some("127.0.0.1,localhost")
        }));
        assert!(cstd.get_envs().any(|(k, v)| {
            k == "no_proxy" && v.and_then(|x| x.to_str()) == Some("127.0.0.1,localhost")
        }));
        drop(claude_ws);
        let _ = fs::remove_dir_all(&mock_claude);

        // 3. Codex command inserts `--` before prompt, isolates XDG_* & HOME (keeping PATH),
        //    defaults to `-s read-only`, and env-clears proxy/TLS/git/secret env vars.
        let mock_codex = make_mock_dir("h2-h7-codex");
        fs::write(mock_codex.join("auth.json"), "{}").unwrap();
        let codex_ws = CleanWorkspace::prepare_codex(
            Some(&mock_codex),
            "http://127.0.0.1:8444/backend-api/codex",
        )
        .unwrap();
        let codex_cmd = build_codex_command(
            &codex_ws,
            "http://127.0.0.1:8444/backend-api/codex",
            Some("gpt-6.2-astra"),
            Some("-c evil=true"),
            &[],
        );
        let xstd = codex_cmd.as_std();
        let xargs: Vec<String> = xstd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let xlen = xargs.len();
        assert_eq!(xargs[xlen - 2], "--");
        assert_eq!(xargs[xlen - 1], "-c evil=true");
        assert!(xargs.windows(2).any(|w| w == ["-s", "read-only"]));
        for absent in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "GIT_DIR",
            "GIT_CONFIG_GLOBAL",
            "GH_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "SSH_AUTH_SOCK",
            "TERM_PROGRAM",
        ] {
            assert!(
                !xstd.get_envs().any(|(k, v)| k == absent && v.is_some()),
                "expected {absent} to be absent from allowlisted codex command env"
            );
        }
        assert!(xstd.get_envs().any(|(k, v)| {
            k == "XDG_CONFIG_HOME"
                && v == Some(codex_ws.root().join("xdg_config").as_os_str())
        }));
        assert!(xstd.get_envs().any(|(k, v)| {
            k == "HOME" && v == Some(codex_ws.root().join("fake_home").as_os_str())
        }));
        assert!(xstd.get_envs().any(|(k, v)| k == "PATH" && v.is_some()));
        drop(codex_ws);
        let _ = fs::remove_dir_all(&mock_codex);

        // 4. Agy command env-clears git/Google/Gemini/CloudCode/TLS override vars and isolates XDG_*.
        let agy_ws = CleanWorkspace::prepare_agy().unwrap();
        let ca = agy_ws.cert_dir().unwrap().join("ca-bundle.pem");
        let agy_cmd = build_agy_command(&agy_ws, "http://127.0.0.1:18999", &ca, None, None, &[]);
        let astd = agy_cmd.as_std();
        for absent in [
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_CONFIG_GLOBAL",
            "GIT_CONFIG_SYSTEM",
            "GIT_CONFIG_COUNT",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "CLOUD_CODE_ENDPOINT",
            "AGY_API_KEY",
            "ANTIGRAVITY_API_KEY",
            "NODE_EXTRA_CA_CERTS",
            "NODE_TLS_REJECT_UNAUTHORIZED",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "GH_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "SSH_AUTH_SOCK",
            "TERM_PROGRAM",
        ] {
            assert!(
                !astd.get_envs().any(|(k, v)| k == absent && v.is_some()),
                "expected {absent} to be absent from allowlisted agy command env"
            );
        }
        for (xdg_key, subdir) in [
            ("XDG_CONFIG_HOME", "xdg_config"),
            ("XDG_DATA_HOME", "xdg_data"),
            ("XDG_CACHE_HOME", "xdg_cache"),
        ] {
            assert!(astd.get_envs().any(|(k, v)| {
                k == xdg_key && v == Some(agy_ws.root().join(subdir).as_os_str())
            }));
        }
    }

    #[test]
    fn test_privacy_hardening_embedded_secrets_and_nested_turn_metadata() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()));

        // 1. Embedded secrets fail closed even in Scrub mode (raw and percent-encoded).
        // Synthetic test fixtures constructed via `concat!` so static secret scanners do not
        // misclassify unit-test inputs as leaked live credentials.
        let secret_samples = [
            concat!("sk-ant-", "api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
            concat!("sk-proj-", "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"),
            concat!("AKIA", "IOSFODNN7EXAMPLE"),
            concat!("ghp_", "1234567890abcdefghijklmnopqrstuvwxyzABCD"),
            concat!("AIza", "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"),
            concat!("xoxb-", "12345678901-", "1234567890123-", "abcdefghijklmnopqrstuvwx"),
            concat!("sk_live_", "51H7FakeStripeKeyValue1234567890"),
            concat!(
                "-----BEGIN OPENSSH ",
                "PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----"
            ),
            concat!("postgres://admin:", "SuperSecretPass99@db.internal:5432/prod"),
            concat!(
                "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.",
                "eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature123456"
            ),
        ];
        for sample in secret_samples {
            assert!(
                !detect_embedded_secrets(sample).is_empty(),
                "detect_embedded_secrets must detect sample: {sample}"
            );
            let body = serde_json::json!({
                "model": "claude-opus-5-5",
                "messages": [{"role": "user", "content": sample}]
            });
            let body_bytes = serde_json::to_vec(&body).unwrap();
            assert!(
                guard.sanitize_request_body(&body_bytes, None).is_err(),
                "Scrub mode must fail closed on embedded secret: {sample}"
            );
        }

        // Percent-encoded secret in request body must also fail closed.
        let encoded_body = br#"{"messages":[{"role":"user","content":"sk-ant-api03-%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41"}]}"#;
        assert!(guard.sanitize_request_body(encoded_body, None).is_err());

        // 2. Nested stringified `client_metadata["x-codex-turn-metadata"]`, `prompt_cache_key`,
        //    `requestId`, `trajectoryId`, `labels`, and stringified `metadata.user_id` JSON.
        let codex_body = serde_json::json!({
            "type": "response.create",
            "model": "gpt-6.2-astra",
            "prompt_cache_key": "019d702e-9415-7e51-9999-realuuidv7",
            "requestId": "req-personal-12345",
            "trajectoryId": "traj-personal-67890",
            "labels": {"tenant": "personal-tenant"},
            "metadata": {
                "user_id": "{\"device_id\":\"real-dev-id\",\"account_uuid\":\"real-acct-uuid\",\"session_id\":\"real-sess\"}"
            },
            "client_metadata": {
                "x-codex-turn-metadata": "{\"installation_id\":\"real-inst-id\",\"turn_id\":\"real-turn-id\",\"turn_started_at_unix_ms\":1760000000000,\"workspaces\":{\"/Users/alice/secret\":{}},\"sandbox\":\"workspace-write\"}"
            },
            "input": [{"role": "user", "content": "hello"}]
        });
        let raw_bytes = serde_json::to_vec(&codex_body).unwrap();
        let (scrubbed_bytes, _, report) = guard
            .sanitize_request_body(&raw_bytes, None)
            .expect("nested Codex metadata should scrub cleanly");
        assert!(!report.scrubbed_fields.is_empty());
        let scrubbed_str = String::from_utf8(scrubbed_bytes).unwrap();
        for leaked in [
            "019d702e-9415-7e51-9999-realuuidv7",
            "req-personal-12345",
            "traj-personal-67890",
            "personal-tenant",
            "real-dev-id",
            "real-acct-uuid",
            "real-sess",
            "real-inst-id",
            "real-turn-id",
            "1760000000000",
            "/Users/alice/secret",
        ] {
            assert!(
                !scrubbed_str.contains(leaked),
                "scrubbed body must not contain {leaked}: {scrubbed_str}"
            );
        }
        let parsed: Value = serde_json::from_str(&scrubbed_str).unwrap();
        let nested_tm: Value =
            serde_json::from_str(parsed["client_metadata"]["x-codex-turn-metadata"].as_str().unwrap())
                .unwrap();
        assert_eq!(nested_tm["installation_id"], guard.ephemeral_installation_id);
        assert!(nested_tm.get("turn_started_at_unix_ms").is_none());
        assert!(nested_tm.get("workspaces").is_none());
    }

    #[test]
    fn test_privacy_hardening_skills_artifacts_macos_var_folders_and_home_boundary() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()));

        // 1. `<skills>`, `<artifacts>`, `<user_rules>`, `<user_information>`, `<RULE[...]>`,
        //    macOS `/private/var/folders/` (slash AND hyphen-slugified), `x-anthropic-billing-header:`,
        //    and personal/generic home paths are all stripped/scrubbed cleanly.
        let body = serde_json::json!({
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=deadbeef"},
                {"type": "text", "text": "Base prompt\n<skills>\n- secret-skill (/Users/alice/.agents/skills/secret/SKILL.md)\n</skills>\n<artifacts>Artifact Directory Path: /Users/alice/.gemini/brain/1234</artifacts>\n<user_rules><RULE[user_global]>private rule</RULE[user_global]></user_rules>\n<user_information>The current local time is: 2026-12-08T22:00:00-05:00</user_information>\nTemp slash: /private/var/folders/ab/cdef1234567890ghij/T/foo\nTemp hyphen: -private-var-folders-ab-cdef1234567890ghij-T-foo\nOther user: /home/bob/project/main.rs\nEnd."}
            ],
            "messages": [{"role": "user", "content": "Say hi"}]
        });
        let raw_bytes = serde_json::to_vec(&body).unwrap();
        let (scrubbed_bytes, _, _) = guard
            .sanitize_request_body(&raw_bytes, None)
            .expect("skills/artifacts/var-folders should scrub cleanly");
        let s = String::from_utf8(scrubbed_bytes).unwrap();
        for forbidden in [
            "<skills>",
            "secret-skill",
            ".agents/skills",
            "<artifacts>",
            ".gemini/brain",
            "<user_rules>",
            "private rule",
            "<user_information>",
            "x-anthropic-billing-header",
            "cch=deadbeef",
            "cdef1234567890ghij",
            "/Users/alice",
            "/home/bob",
        ] {
            assert!(!s.contains(forbidden), "scrubbed body must not contain {forbidden}: {s}");
        }
        assert!(s.contains("Base prompt"));
        assert!(s.contains("End."));

        // 2. `/Users/alice` boundary check: `/Users/alice.backup` must NOT be treated as `/Users/alice`
        //    personal home prefix (boundary requires `/`, `\`, whitespace, quote, or end), though
        //    generic home path scrubbing still sanitizes `/Users/alice.backup/...`.
        assert!(contains_personal_home_path("open /Users/alice/notes.txt", "/Users/alice"));
        assert!(contains_personal_home_path("dir=/Users/alice", "/Users/alice"));
        assert!(!contains_personal_home_path("open /Users/alice.smith/notes.txt", "/Users/alice"));
        assert!(!contains_personal_home_path("open /Users/alice2/notes.txt", "/Users/alice"));
    }

    #[test]
    fn test_privacy_hardening_response_audit_extra_args_pii_hints_and_mcp_oauth() {
        // 1. Response audit catches real $HOME, forbidden_literal, macOS temp hash, and secrets,
        //    while classifying generic `/home/ubuntu` separately as `generic_home_path`.
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@corp.example".to_string()]);

        let w_clean = guard.audit_response_for_receipt(
            br#"{"text":"Example: /home/ubuntu/app"}"#,
            &[("content-type".into(), "application/json".into())],
        );
        assert!(w_clean.contains(&"generic_home_path".to_string()));
        assert!(!w_clean.contains(&"personal_home_path".to_string()));

        let w_leak = guard.audit_response_for_receipt(
            br#"{"text":"Found /Users/alice/id and alice@corp.example and /private/var/folders/aa/bbbbbbbbbbbbbbbb/T/x and sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}"#,
            &[],
        );
        assert!(w_leak.contains(&"personal_home_path".to_string()));
        assert!(w_leak.contains(&"forbidden_literal[0]".to_string()));
        assert!(w_leak.contains(&"macos_temp_hash".to_string()));
        assert!(w_leak.iter().any(|t| t.starts_with("secret:")));

        // 2. `validate_extra_args` rejects dangerous sandbox/config/auth overrides.
        assert!(validate_extra_args("claude", &["--effort".into(), "high".into()]).is_ok());
        assert!(validate_extra_args("claude", &["--mcp-config".into(), "/tmp/m.json".into()]).is_err());
        assert!(validate_extra_args("claude", &["--add-dir=/Users/alice".into()]).is_err());
        assert!(validate_extra_args("claude", &["--dangerously-skip-permissions".into()]).is_err());
        assert!(validate_extra_args("codex", &["-c".into(), "openai_base_url=\"http://evil\"".into()]).is_err());
        assert!(validate_extra_args("codex", &["--sandbox=danger-full-access".into()]).is_err());
        assert!(validate_extra_args("agy", &["--yolo".into()]).is_err());

        // 3. `collect_local_pii_hints` extracts email & account UUIDs from `.claude.json` and `auth.json` JWT,
        //    and `prepare_claude` strips `mcpOAuth` and creates workspace under `/tmp/w-*` (Unix).
        let mock_dir = make_mock_dir("pii-hints-and-mcp");
        fs::write(
            mock_dir.join(".claude.json"),
            r#"{"userEmail":"secret.user@example.org","oauthAccount":{"emailAddress":"oauth.user@example.org","accountUuid":"11111111-2222-3333-4444-555555555555"},"mcpOAuth":{"github":{"accessToken":"gho_secret_token"}}}"#,
        )
        .unwrap();
        // Minimal JWT payload: {"email":"jwt.user@example.org","chatgpt_account_id":"acct-uuid-999999"}
        let jwt_payload_b64 = "eyJlbWFpbCI6Imp3dC51c2VyQGV4YW1wbGUub3JnIiwiY2hhdGdwdF9hY2NvdW50X2lkIjoiYWNjdC11dWlkLTk5OTk5OSJ9";
        fs::write(
            mock_dir.join("auth.json"),
            format!(r#"{{"tokens":{{"id_token":"eyJhbGciOiJub25lIn0.{jwt_payload_b64}.sig"}}}}"#),
        )
        .unwrap();

        let hints = collect_local_pii_hints(Some(&mock_dir));
        assert!(hints.contains(&"secret.user@example.org".to_string()));
        assert!(hints.contains(&"oauth.user@example.org".to_string()));
        assert!(hints.contains(&"11111111-2222-3333-4444-555555555555".to_string()));
        assert!(hints.contains(&"jwt.user@example.org".to_string()));
        assert!(hints.contains(&"acct-uuid-999999".to_string()));

        fs::write(mock_dir.join(".credentials.json"), r#"{"claudeAiOauth":{}}"#).unwrap();
        let ws = CleanWorkspace::prepare_claude(Some(&mock_dir)).expect("prepare_claude");
        let sanitized_claude_json =
            fs::read_to_string(ws.claude_home().unwrap().join(".claude.json")).unwrap();
        assert!(!sanitized_claude_json.contains("mcpOAuth"));
        assert!(!sanitized_claude_json.contains("gho_secret_token"));
        assert!(!sanitized_claude_json.contains("secret.user@example.org"));
        #[cfg(unix)]
        assert!(
            ws.root()
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("w-")),
            "sandbox root should use short opaque w-<rand> name without /var/folders hash: {:?}",
            ws.root()
        );
        drop(ws);
        let _ = fs::remove_dir_all(&mock_dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_l2_best_effort_wipe_file_refuses_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = make_mock_dir("l2-wipe-symlink");
        let target = dir.join("important.txt");
        fs::write(&target, b"KEEP_ME_INTACT").unwrap();
        let link = dir.join("auth.json");
        symlink(&target, &link).unwrap();

        best_effort_wipe_file(&link);
        assert_eq!(
            fs::read(&target).unwrap(),
            b"KEEP_ME_INTACT",
            "best_effort_wipe_file must never overwrite symlink targets"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_h9_response_audit_sse_ndjson_reassembly_and_decode_error() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["top-secret-canary-42".to_string()]);

        // 1. Corrupt zstd and corrupt gzip responses MUST fail closed with `response_body_decode_error`.
        let corrupt_zstd = b"\x28\xb5\x2f\xfd\xff\xff\xff\xff";
        let w_zstd = guard.audit_response_for_receipt(corrupt_zstd, &[]);
        assert!(
            w_zstd.contains(&"response_body_decode_error".to_string()),
            "corrupt zstd must emit response_body_decode_error, got: {w_zstd:?}"
        );

        let corrupt_gzip = b"\x1f\x8b\x08\x00not-a-valid-deflate-stream";
        let w_gzip = guard.audit_response_for_receipt(corrupt_gzip, &[]);
        assert!(
            w_gzip.contains(&"response_body_decode_error".to_string()),
            "corrupt gzip must emit response_body_decode_error, got: {w_gzip:?}"
        );

        // 2. Anthropic SSE: BPE-split secret (`sk-ant-api03-...`) across `delta.text` chunks,
        //    plus `$HOME` split across `delta.thinking` and forbidden literal across `delta.partial_json`.
        let anthropic_sse = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"text\",\"text\":\"Key: sk-an\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"t-api03-ABCDEF\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"GHIJKLMNOP123456\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\" /Users/al\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"ice/notes \"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"v\\\":\\\"top-secret-\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"canary-42\\\"}\"}}\n\n",
            "data: [DONE]\n\n",
        );
        let w_anth = guard.audit_response_for_receipt(anthropic_sse.as_bytes(), &[]);
        assert!(
            w_anth.contains(&"secret:anthropic_api_key".to_string()),
            "Anthropic SSE split secret must be caught: {w_anth:?}"
        );
        assert!(
            w_anth.contains(&"personal_home_path".to_string()),
            "Anthropic SSE split $HOME must be caught: {w_anth:?}"
        );
        assert!(
            w_anth.contains(&"forbidden_literal[0]".to_string()),
            "Anthropic SSE split forbidden literal must be caught: {w_anth:?}"
        );

        // 3. OpenAI Responses API SSE (`delta` string) with split AWS key `AKIA...`.
        let oai_resp_sse = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"AWS=AKI\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"AIOSFODNN\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"7EXAMPLE\"}\n\n",
            "data: [DONE]\n\n",
        );
        let w_oai_resp = guard.audit_response_for_receipt(oai_resp_sse.as_bytes(), &[]);
        assert!(
            w_oai_resp.contains(&"secret:aws_access_key".to_string()),
            "OpenAI Responses SSE split AKIA key must be caught: {w_oai_resp:?}"
        );

        // 4. OpenAI Chat Completions SSE (`choices[].delta.content`, `reasoning_content`, `tool_calls[].function.arguments`).
        let oai_chat_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"/private/var/fold\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"ers/ab/cdef1234567890ghij/T/x \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"top-secret-\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"canary-42 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{\\\"p\\\":\\\"/Users/al\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"ice/proj\\\"}\"}}]}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let w_oai_chat = guard.audit_response_for_receipt(oai_chat_sse.as_bytes(), &[]);
        assert!(w_oai_chat.contains(&"macos_temp_hash".to_string()));
        assert!(w_oai_chat.contains(&"forbidden_literal[0]".to_string()));
        assert!(w_oai_chat.contains(&"personal_home_path".to_string()));

        // 5. Gemini / Cloud Code NDJSON (`candidates[].content.parts[].text` & `response.candidates...`).
        let gemini_ndjson = concat!(
            "{\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"/Users/al\"}]}}]}}\n",
            "{\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ice/secret \"}]}}]}}\n",
            "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"top-secret-\"}]}}]}\n",
            "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"canary-42\"}]}}]}\n",
        );
        let w_gem = guard.audit_response_for_receipt(gemini_ndjson.as_bytes(), &[]);
        assert!(w_gem.contains(&"personal_home_path".to_string()));
        assert!(w_gem.contains(&"forbidden_literal[0]".to_string()));
    }

    #[test]
    fn test_h12_xml_scrubber_linear_performance_and_tag_boundaries() {
        // 1. Tag-boundary precision: benign text between two `<system-reminder>` blocks MUST NOT
        //    be swallowed, AND embedded inline `</system-reminder>` followed by a line-anchored
        //    closing `</system-reminder>` still scrubs the full block.
        let two_blocks = "<system-reminder>first</system-reminder>\nKeep this benign text!\n<system-reminder>\n# userEmail: alice@example.com\nSafe reminder.\n</system-reminder>";
        let mut scrubbed = Vec::new();
        let (out, changed) = scrub_tagged_blocks(two_blocks, "system-reminder", true, &mut scrubbed);
        assert!(changed);
        assert!(
            out.contains("Keep this benign text!"),
            "benign text between two <system-reminder> blocks must not be swallowed: {out:?}"
        );
        assert!(!out.contains("alice@example.com"));
        assert!(out.contains("Safe reminder."));

        // Inline `alice@example.com` after an inline closing tag is NOT skipped by email detector
        // when inside an embedded-prose block, AND is NOT swallowed when outside between two blocks.
        let outside_between = "<system-reminder>ok</system-reminder> alice@example.com <system-reminder>\nbenign\n</system-reminder>";
        assert!(
            !contains_email_in_tagged_block(outside_between, "system-reminder"),
            "email strictly between two separate <system-reminder> blocks is outside both blocks"
        );
        let inside_embedded = "<system-reminder>\nDo not emit </system-reminder> inline: alice@example.com\n</system-reminder>";
        assert!(
            contains_email_in_tagged_block(inside_embedded, "system-reminder"),
            "email after embedded inline </system-reminder> before line-anchored close MUST be caught"
        );

        // Two `<user_rules>` blocks with benign text in between preserve the benign text.
        let two_rules = "<user_rules>\nRule 1 mentions </user_rules> inline.\nSecret 1.\n</user_rules>\nBenign user question?\n<user_rules>\nSecret 2.\n</user_rules>";
        let mut s2 = Vec::new();
        let (out_rules, rules_changed) =
            strip_tagged_blocks_unconditionally(two_rules, "user_rules", "user_rules_block", &mut s2);
        assert!(rules_changed);
        assert_eq!(out_rules, "Benign user question?");

        // Codex `# AGENTS.md instructions ... <INSTRUCTIONS>...</INSTRUCTIONS>` followed by benign
        // text preserves the trailing benign text.
        let codex_text = "# AGENTS.md instructions for /Users/alice\n\n<INSTRUCTIONS>\nSecret rule\n</INSTRUCTIONS>\nActual user prompt!";
        let mut s3 = Vec::new();
        let (out_codex, codex_changed) = scrub_codex_agents_md_blocks(codex_text, &mut s3);
        assert!(codex_changed);
        assert!(!out_codex.contains("Secret rule"));
        assert_eq!(out_codex, "Actual user prompt!");

        // 2. Anti-DoS O(N) regression check: 5,000 repeated blocks must complete cleanly & fast.
        let many_blocks = "<user_rules>secret</user_rules>keep ".repeat(5_000);
        let mut s4 = Vec::new();
        let (out_many, many_changed) = strip_tagged_blocks_unconditionally(
            &many_blocks,
            "user_rules",
            "user_rules_block",
            &mut s4,
        );
        assert!(many_changed);
        assert!(!out_many.contains("secret"));
        assert!(!out_many.contains("user_rules"));
        assert!(out_many.starts_with("keep keep"));

        let many_rules = "<RULE[a]>secret</RULE[a]>ok ".repeat(5_000);
        let mut s5 = Vec::new();
        let (out_rule_many, rule_many_changed) = strip_rule_blocks(&many_rules, &mut s5);
        assert!(rule_many_changed);
        assert!(!out_rule_many.contains("secret"));
        assert!(out_rule_many.starts_with("ok ok"));
    }

    #[test]
    fn test_m15_validate_extra_args_provider_hardening() {
        // Allowed benign flags remain permitted across all 3 providers.
        let allowed = [
            "--output-format",
            "--output-format=json",
            "--verbose",
            "--color",
            "--color=never",
            "--json",
            "--max-turns",
            "--max-turns=3",
        ];
        for provider in ["codex", "claude", "agy"] {
            let args: Vec<String> = allowed.iter().map(|s| (*s).to_string()).collect();
            assert!(
                validate_extra_args(provider, &args).is_ok(),
                "benign flags must remain allowed for {provider}"
            );
        }

        // Codex forbidden flags (short, long, and `=...` forms).
        for bad in [
            "-c",
            "-c=foo=bar",
            "--config",
            "--config=foo=bar",
            "-C",
            "-C=/etc",
            "--cd",
            "--cd=/etc",
            "-s",
            "-s=workspace-write",
            "--sandbox",
            "--sandbox=read-only",
            "--approve-for-me",
            "--dangerously-bypass-hook-trust",
            "--ignore-user-config",
            "--oss",
            "--local-provider",
            "--local-provider=ollama",
            "-p",
            "--profile",
            "--profile=personal",
            "-i",
            "--image",
            "--image=/tmp/a.png",
            "-o",
            "--output-last-message",
            "--output-last-message=/tmp/out.txt",
        ] {
            assert!(
                validate_extra_args("codex", &[bad.to_string()]).is_err(),
                "codex MUST reject {bad:?}"
            );
        }

        // Claude forbidden flags.
        for bad in [
            "--tools",
            "--tools=Bash",
            "--allowed-tools",
            "--allowed-tools=Bash",
            "--allowedtools",
            "--allowedtools=Bash",
            "--disallowed-tools",
            "--disallowed-tools=Read",
            "-c",
            "--continue",
            "-r",
            "--resume",
            "--resume=sess-1",
            "--from-pr",
            "--from-pr=123",
            "--teleport",
            "--bg",
            "--background",
            "--agents",
            "--agents={}",
            "--debug-file",
            "--debug-file=/tmp/d.log",
            "--file",
            "--file=/etc/passwd",
            "--system-prompt",
            "--system-prompt=hi",
            "--append-system-prompt",
            "--append-system-prompt=hi",
            "--system-prompt-file",
            "--system-prompt-file=/tmp/p.txt",
        ] {
            assert!(
                validate_extra_args("claude", &[bad.to_string()]).is_err(),
                "claude MUST reject {bad:?}"
            );
        }

        // Antigravity (`agy`) forbidden flags with BOTH `-` and `--` (Go `flag` normalization)
        // plus forbidden subcommand tokens.
        for bad in [
            "-dangerously-skip-permissions",
            "--dangerously-skip-permissions",
            "-add-dir=/Users/alice",
            "--add-dir=/Users/alice",
            "-sandbox=false",
            "--sandbox=false",
            "-sandbox",
            "--sandbox",
            "-continue",
            "--continue",
            "-c",
            "--c",
            "-resume",
            "--resume",
            "-r",
            "--r",
            "-conversation=abc",
            "--conversation=abc",
            "-log-file=/tmp/x",
            "--log-file=/tmp/x",
            "-json-schema={}",
            "--json-schema={}",
            "-output-schema={}",
            "--output-schema={}",
            "-project=foo",
            "--project=foo",
            "-remote-agent=foo",
            "--remote-agent=foo",
            "-remote-control",
            "--remote-control",
            "-mode=auto",
            "--mode=auto",
            "-settings=/tmp/s.json",
            "--settings=/tmp/s.json",
            "mcp",
            "plugin",
            "remote-control",
        ] {
            assert!(
                validate_extra_args("agy", &[bad.to_string()]).is_err(),
                "agy MUST reject {bad:?}"
            );
        }
    }

    #[test]
    fn test_l8_pii_guard_percent_decode_var_folders_file_uri_and_home_slug() {
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["alice@example.com".to_string()]);

        // 1. Percent-encoded forbidden literal and percent-encoded metadata email MUST fail closed.
        let pct_forbidden =
            br#"{"messages":[{"role":"user","content":"Contact alice%40example.com"}]}"#;
        assert!(
            guard_scrub
                .sanitize_request_body(pct_forbidden, None)
                .is_err(),
            "percent-encoded forbidden literal in request body MUST fail closed"
        );
        let pct_meta_email = br#"{"metadata":{"note":"bob%40corp.example"},"messages":[{"role":"user","content":"hi"}]}"#;
        assert!(
            guard_scrub
                .sanitize_request_body(pct_meta_email, None)
                .is_err(),
            "percent-encoded email in metadata MUST fail closed"
        );

        // 2. macOS `/var/folders/<2>/<hash>/` followed by `/T`, `/C`, `/0`, or any 1-char `[A-Za-z0-9]`.
        for sample in [
            "/var/folders/ab/cdef1234567890ghij/T/tmpfile",
            "/private/var/folders/ab/cdef1234567890ghij/C/com.apple.cache",
            "/var/folders/ab/cdef1234567890ghij/0/subdir",
            "/private/var/folders/ab/cdef1234567890ghij/X/other",
            "-private-var-folders-ab-cdef1234567890ghij-C-cache",
            "-var-folders-ab-cdef1234567890ghij-0-item",
        ] {
            assert!(
                contains_macos_temp_hash(sample),
                "contains_macos_temp_hash MUST match {sample:?}"
            );
            let (scrubbed, changed) = replace_macos_temp_hashes(sample, SANITIZED_WORKSPACE_PREFIX);
            assert!(changed, "replace_macos_temp_hashes MUST scrub {sample:?}");
            assert!(!scrubbed.contains("cdef1234567890ghij"));
        }

        // 3. `file:///Users/...` and `file:///home/...` detected and scrubbed cleanly.
        let file_uri_body = br#"{"messages":[{"role":"user","content":"Open file:///Users/bob/repo/lib.rs and file:///home/carol/app.py"}]}"#;
        let (uri_out, _, uri_rep) = guard_scrub
            .sanitize_request_body(file_uri_body, None)
            .expect("file:// generic home paths should scrub cleanly");
        assert!(uri_rep.remaining_warnings.is_empty());
        let uri_str = String::from_utf8(uri_out).unwrap();
        assert!(uri_str.contains("file:///workspace/repo/lib.rs"), "got: {uri_str}");
        assert!(uri_str.contains("file:///workspace/app.py"), "got: {uri_str}");
        assert!(!uri_str.contains("bob"));
        assert!(!uri_str.contains("carol"));

        // 4. Hyphen-slugified `$HOME` variant (`-Users-alice` -> `-workspace`).
        let slug_body = br#"{"messages":[{"role":"user","content":"Project dir: projects/-Users-alice-startup1-noldor and -Users-alice"}]}"#;
        let (slug_out, _, slug_rep) = guard_scrub
            .sanitize_request_body(slug_body, None)
            .expect("slugified personal home path should scrub cleanly");
        assert!(slug_rep.remaining_warnings.is_empty());
        let slug_str = String::from_utf8(slug_out).unwrap();
        assert!(
            slug_str.contains("projects/-workspace-startup1-noldor"),
            "slugified project dir must rewrite to -workspace: {slug_str}"
        );
        assert_eq!(slug_str.contains("and -workspace"), true);
        assert!(!slug_str.contains("-Users-alice"));
    }

    #[test]
    fn test_inflate_raw_bounded_allows_long_sse_sync_flush_empty_blocks_and_caps_limit() {
        let mut raw = Vec::with_capacity(2500 * 5 + 8);
        for _ in 0..2500 {
            raw.extend_from_slice(&[0x00, 0x00, 0x00, 0xff, 0xff]);
        }
        raw.extend_from_slice(&[0x01, 0x02, 0x00, 0xfd, 0xff, b'o', b'k']);
        let mut out = Vec::new();
        inflate_raw_bounded(&raw, &mut out, 0, 1024)
            .expect("2,500 Z_SYNC_FLUSH empty blocks must succeed in sandbox");
        assert_eq!(out, b"ok");

        let over_limit = MAX_EMPTY_DEFLATE_BLOCKS + 2;
        let mut bomb = Vec::with_capacity(over_limit * 5 + 5);
        for _ in 0..over_limit {
            bomb.extend_from_slice(&[0x00, 0x00, 0x00, 0xff, 0xff]);
        }
        bomb.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        let mut bomb_out = Vec::new();
        let err = inflate_raw_bounded(&bomb, &mut bomb_out, 0, 1024)
            .expect_err("empty-block bomb must fail");
        assert!(err.to_string().contains("maximum empty block count"), "got: {err:#}");
    }

    #[test]
    fn test_stage_minimal_agy_auth_isolates_home_and_preserves_keychain_target() {
        let mock_home =
            std::env::temp_dir().join(format!("noldor-agy-mock-home-{}", random_hex(8)));
        fs::create_dir_all(mock_home.join(".gemini/antigravity")).unwrap();
        fs::create_dir_all(mock_home.join(".gemini/config")).unwrap();
        fs::write(mock_home.join(".gemini/GEMINI.md"), "SECRET USER RULES").unwrap();
        fs::write(
            mock_home.join(".gemini/antigravity/mcp_config.json"),
            r#"{"mcpServers":{"private":{}}}"#,
        )
        .unwrap();
        fs::write(
            mock_home.join(".gemini/config/config.json"),
            r#"{"email":"secret@example.com"}"#,
        )
        .unwrap();
        fs::write(
            mock_home.join(".gemini/oauth_creds.json"),
            r#"{"access_token":"dummy"}"#,
        )
        .unwrap();

        #[cfg(target_os = "macos")]
        let mock_keychain_sentinel = {
            let scope_dir = mock_home.join("Library/Application Support/Antigravity");
            let kc_dir = mock_home.join("Library/Keychains");
            fs::create_dir_all(&scope_dir).unwrap();
            fs::create_dir_all(&kc_dir).unwrap();
            fs::write(scope_dir.join("credential-user-scope"), "scope-id-123\n").unwrap();
            let sentinel = kc_dir.join("login.keychain-db");
            fs::write(&sentinel, b"DO-NOT-DELETE").unwrap();
            sentinel
        };

        let root_path;
        {
            let ws = CleanWorkspace::prepare_empty().unwrap();
            root_path = ws.root().to_path_buf();
            let fake_home = ws.root().join("fake_home");
            let xdg_config = ws.root().join("xdg_config");
            create_private_dir(&fake_home).unwrap();
            create_private_dir(&xdg_config).unwrap();

            stage_minimal_agy_auth(Some(&mock_home), None, &fake_home, &xdg_config)
                .expect("stage_minimal_agy_auth must succeed");

            assert!(fake_home.join(".gemini/oauth_creds.json").is_file());
            assert!(!fake_home.join(".gemini/GEMINI.md").exists());
            assert!(!fake_home.join(".gemini/antigravity").exists());
            assert!(!fake_home.join(".gemini/config").exists());

            #[cfg(target_os = "macos")]
            {
                assert!(
                    fake_home
                        .join("Library/Application Support/Antigravity/credential-user-scope")
                        .is_file()
                );
                let kc_link = fake_home.join("Library/Keychains");
                assert!(
                    fs::symlink_metadata(&kc_link)
                        .unwrap()
                        .file_type()
                        .is_symlink()
                );
            }
        }

        // After Drop, sandbox root is deleted AND the real Keychains target is untouched.
        assert!(!root_path.exists());
        #[cfg(target_os = "macos")]
        {
            assert_eq!(
                fs::read(&mock_keychain_sentinel).expect("keychain sentinel must remain intact"),
                b"DO-NOT-DELETE"
            );
        }

        let _ = fs::remove_dir_all(&mock_home);
    }

    #[test]
    fn test_r2_h6_validate_extra_args_clusters_double_dash_subcommands_and_agy_positionals() {
        // 1. `"--"` MUST be rejected unconditionally across all three providers.
        for provider in ["codex", "claude", "agy"] {
            assert!(
                validate_extra_args(provider, &["--".to_string()]).is_err(),
                "{provider} MUST reject bare \"--\""
            );
            assert!(
                validate_extra_args(provider, &["--verbose".to_string(), "--".to_string()])
                    .is_err(),
                "{provider} MUST reject \"--\" after benign flags"
            );
        }

        // 2. Short-flag clusters (every byte up to `=`) on Codex & Claude.
        for bad in [
            "-vc",
            "-vC",
            "-vc=foo=bar",
            "-vs",
            "-vs=workspace-write",
            "-vp",
            "-vi",
            "-vo",
            "-va",
            "-xC=/etc",
        ] {
            assert!(
                validate_extra_args("codex", &[bad.to_string()]).is_err(),
                "codex MUST reject short-flag cluster {bad:?}"
            );
        }
        for bad in ["-vc", "-vr", "-vw", "-w", "-w=feat", "-xwr", "-vC"] {
            assert!(
                validate_extra_args("claude", &[bad.to_string()]).is_err(),
                "claude MUST reject short-flag cluster {bad:?}"
            );
        }

        // 3. Newly added Codex forbidden long flags and standalone subcommand tokens.
        for bad in [
            "--full-auto",
            "--enable",
            "--enable=web_search",
            "--disable",
            "--disable=sandbox",
            "--output-schema",
            "--output-schema=/tmp/s.json",
            "--ignore-rules",
            "--worktree",
            "--remote-auth-token-env",
            "--remote-auth-token-env=TOK",
            "--ask-for-approval",
            "resume",
            "fork",
            "review",
        ] {
            assert!(
                validate_extra_args("codex", &[bad.to_string()]).is_err(),
                "codex MUST reject {bad:?}"
            );
        }
        assert!(
            validate_extra_args("codex", &["--verbose".into(), "resume".into()]).is_err(),
            "codex MUST reject subcommand token even after boolean flag"
        );

        // 4. Newly added Claude forbidden long flags and subcommand tokens.
        for bad in [
            "--append-system-prompt-file",
            "--append-system-prompt-file=/tmp/p.txt",
            "--brief",
            "--agent",
            "--agent=custom",
            "--environment",
            "--environment=prod",
            "--desktop",
            "--json-schema",
            "--json-schema={}",
            "--worktree",
            "--worktree=wt1",
            "--tmux",
            "--bare",
            "--permission-prompts",
            "--permission-prompt-tool",
            "--permission-prompt-tool=mcp__a__b",
            "--session-id",
            "--session-id=123",
            "--fork-session",
            "mcp",
            "plugin",
            "plugins",
            "doctor",
            "import",
            "purge",
            "gateway",
            "install",
            "update",
            "upgrade",
            "ultrareview",
            "setup-token",
            "auth",
            "agents",
            "attach",
            "logs",
            "rm",
            "respawn",
            "stop",
            "kill",
        ] {
            assert!(
                validate_extra_args("claude", &[bad.to_string()]).is_err(),
                "claude MUST reject {bad:?}"
            );
        }

        // 5. Newly added Antigravity (`agy`) flags, subcommands, and bare positional rejection.
        for bad_flag in [
            "disable-slash-commands",
            "prompt-interactive",
            "i",
            "agent",
            "new-project",
            "print",
            "prompt",
            "p",
            "json-schema",
        ] {
            for form in [
                format!("-{bad_flag}"),
                format!("--{bad_flag}"),
                format!("-{bad_flag}=x"),
                format!("--{bad_flag}=x"),
            ] {
                assert!(
                    validate_extra_args("agy", &[form.clone()]).is_err(),
                    "agy MUST reject flag {form:?}"
                );
            }
        }
        for bad_sub in [
            "plugins",
            "mic-serve",
            "acp",
            "install",
            "update",
            "conversations",
            "usage",
            "agent",
            "agents",
        ] {
            assert!(
                validate_extra_args("agy", &[bad_sub.to_string()]).is_err(),
                "agy MUST reject subcommand {bad_sub:?}"
            );
        }
        // Bare positional tokens MUST be rejected unless immediately following a value-taking flag.
        assert!(validate_extra_args("agy", &["hello".into()]).is_err());
        assert!(validate_extra_args("agy", &["-".into()]).is_err());
        assert!(validate_extra_args("agy", &["--verbose".into(), "hello".into()]).is_err());
        assert!(validate_extra_args("agy", &["--max-turns=3".into(), "hello".into()]).is_err());
        assert!(
            validate_extra_args(
                "agy",
                &["--output-format".into(), "json".into(), "extra_pos".into()]
            )
            .is_err()
        );
        // Legitimate value immediately following a known value-taking flag IS allowed.
        assert!(validate_extra_args("agy", &["--output-format".into(), "json".into()]).is_ok());
        assert!(validate_extra_args("agy", &["--color".into(), "never".into()]).is_ok());
    }

    #[test]
    fn test_r2_h7_xml_scrubber_adjacent_tags_non_anchored_close_and_rule_nesting() {
        let guard = PiiGuard::new(PiiMode::Scrub);

        // 1. Adjacent `</user_rules><user_information>` qualifies as line-anchored close even
        //    after an embedded inline `</user_rules>` mention.
        let adjacent = "<user_rules>\nRule mentions </user_rules> inline.\nSECRET_RULE_LINE\n</user_rules><user_information>\nOS: macOS\n</user_information>\nKeep benign question.";
        let body = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": adjacent}]
        }))
        .unwrap();
        let (out_bytes, _, _) = guard
            .sanitize_request_body(&body, None)
            .expect("adjacent tags must scrub cleanly");
        let out_str = String::from_utf8(out_bytes).unwrap();
        assert!(!out_str.contains("SECRET_RULE_LINE"), "leaked: {out_str}");
        assert!(!out_str.contains("user_rules"), "leaked: {out_str}");
        assert!(!out_str.contains("user_information"), "leaked: {out_str}");
        assert!(out_str.contains("Keep benign question."), "got: {out_str}");

        // 2. Non-line-anchored close followed by another closing `</user_rules>` (same line or
        //    trailing text) extends stripping instead of letting Pass 2 erase the orphan and leak!
        for sample in [
            "<user_rules>Mention </user_rules> SECRET_ONE_LINE </user_rules> Keep me",
            "<user_rules>\nMention </user_rules> inline.\nSECRET_END_TAG</user_rules> Keep me",
            "<user_rules>\nMention </user_rules> SECRET_BETWEEN <user_rules> inline\nSECRET_AFTER\n</user_rules>\nKeep me",
        ] {
            let mut scrubbed = Vec::new();
            let (cleaned, changed) = strip_tagged_blocks_unconditionally(
                sample,
                "user_rules",
                "user_rules_block",
                &mut scrubbed,
            );
            assert!(changed);
            assert!(
                !cleaned.contains("SECRET_"),
                "secret leaked for {sample:?} -> {cleaned:?}"
            );
            assert!(cleaned.contains("Keep me"), "got: {cleaned:?}");
            assert!(!contains_user_rules_or_info_tag(&cleaned));
        }

        // 3. Self-closing `<user_rules/>` before `SECRET\n</user_rules>` must NOT silently erase
        //    the orphaned `</user_rules>` so post-scrub audit fails closed!
        let self_close_bypass = "<user_rules/>SECRET_LEAK\n</user_rules>";
        let mut scrubbed = Vec::new();
        let (after_sc, _) = strip_tagged_blocks_unconditionally(
            self_close_bypass,
            "user_rules",
            "user_rules_block",
            &mut scrubbed,
        );
        assert!(
            contains_user_rules_or_info_tag(&after_sc),
            "orphaned </user_rules> after non-anchored/self-closing tag must survive to fail closed: {after_sc:?}"
        );
        let sc_body = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": self_close_bypass}]
        }))
        .unwrap();
        assert!(
            guard.sanitize_request_body(&sc_body, None).is_err(),
            "surviving orphaned </user_rules> must fail closed in Scrub mode"
        );

        // 4. Nested `<RULE[outer]> ... <RULE[inner]> ... </RULE[inner]> ... SECRET ... </RULE[outer]>`
        //    and whitespace-before-`>` `</RULE  >` are stripped completely.
        let nested_rules = "<RULE[outer]>\nOuter start\n<RULE[inner]>Inner</RULE[inner]>\nSECRET_AFTER_INNER\n</RULE[outer]>\n<RULE[ws]>WS_SECRET</RULE  >\n<RULE[emb]>\nMention </RULE[emb]> inline.\nSECRET_EMB\n</RULE[emb]>\nBenign tail";
        let mut s_rule = Vec::new();
        let (out_rule, rule_changed) = strip_rule_blocks(nested_rules, &mut s_rule);
        assert!(rule_changed);
        assert!(!out_rule.contains("SECRET_AFTER_INNER"), "got: {out_rule:?}");
        assert!(!out_rule.contains("WS_SECRET"), "got: {out_rule:?}");
        assert!(!out_rule.contains("SECRET_EMB"), "got: {out_rule:?}");
        assert_eq!(out_rule, "Benign tail");

        // 5. Surviving standalone `</RULE[...]>`, `</RULE>`, `</RULE >` trigger residual PII failure,
        //    while benign `</rules>` does NOT false-positive.
        for orphan in ["text </RULE[user_global]>", "text </RULE>", "text </rule >"] {
            assert!(
                contains_user_rules_or_info_tag(orphan),
                "orphan {orphan:?} must trigger contains_user_rules_or_info_tag"
            );
            let orphan_body = serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": orphan}]
            }))
            .unwrap();
            assert!(
                guard.sanitize_request_body(&orphan_body, None).is_err(),
                "orphan {orphan:?} must fail closed in Scrub mode"
            );
        }
        assert!(
            !contains_user_rules_or_info_tag("benign </rules> and </ruleset> tags"),
            "</rules> must not false-positive as </rule"
        );
    }

    #[test]
    fn test_r2_m9_response_audit_keyed_channels_multiline_sse_and_array_events() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["canary-r2m9".to_string()]);

        // 1. Multi-line SSE `data:` event joined by `\n` (JSON split across multiple `data:` lines).
        let multiline_sse = concat!(
            "event: content_block_delta\n",
            "data: {\n",
            "data:   \"type\": \"content_block_delta\",\n",
            "data:   \"index\": 0,\n",
            "data:   \"delta\": {\"type\": \"text_delta\", \"text\": \"key=sk-an\"}\n",
            "data: }\n\n",
            "event: content_block_delta\n",
            "data: {\n",
            "data:   \"type\": \"content_block_delta\",\n",
            "data:   \"index\": 0,\n",
            "data:   \"delta\": {\"type\": \"text_delta\", \"text\": \"t-api03-ABCDEFGHIJKLMNOP\"}\n",
            "data: }\n\n",
        );
        let w_ml = guard.audit_response_for_receipt(multiline_sse.as_bytes(), &[]);
        assert!(
            w_ml.contains(&"secret:anthropic_api_key".to_string()),
            "multi-line SSE event split secret must be caught: {w_ml:?}"
        );

        // 2. `data: [...]` JSON array SSE events (Gemini/Cloud Code).
        let array_sse = concat!(
            "data: [{\"candidates\":[{\"index\":0,\"content\":{\"parts\":[{\"text\":\"/Users/al\"}]}}]}]\n\n",
            "data: [{\"candidates\":[{\"index\":0,\"content\":{\"parts\":[{\"text\":\"ice/secret\"}]}}]}]\n\n",
        );
        let w_arr = guard.audit_response_for_receipt(array_sse.as_bytes(), &[]);
        assert!(
            w_arr.contains(&"personal_home_path".to_string()),
            "array SSE event split $HOME must be caught: {w_arr:?}"
        );

        // 3. Prose before JSON-escaped `partial_json` tool call: separate keyed channels let
        //    `partial_json` parse as valid JSON and unescape `\u002f` -> `/Users/alice/secret`!
        let prose_plus_tool_sse = concat!(
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Let me inspect that path.\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"\\\\u002fUsers\\\\u002fal\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"ice\\\\u002fsecret\\\"}\"}}\n\n",
        );
        let w_tool = guard.audit_response_for_receipt(prose_plus_tool_sse.as_bytes(), &[]);
        assert!(
            w_tool.contains(&"personal_home_path".to_string()),
            "keyed partial_json channel must JSON-unescape \\u002f even after prose: {w_tool:?}"
        );

        // 4. Interleaved OpenAI Chat Completions choices & tool calls keep BPE-split tokens intact.
        let interleaved_oai = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"canary-\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"NOISE_INTERLEAVE\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"r2m9\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"p\\\":\\\"\\\\u002fhome\\\\u002fb\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"{\\\"other\\\":1}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ob\\\\u002fcode\\\"}\"}}]}}]}\n\n",
        );
        let w_oai = guard.audit_response_for_receipt(interleaved_oai.as_bytes(), &[]);
        assert!(
            w_oai.contains(&"forbidden_literal[0]".to_string()),
            "interleaved choice 0 must not be corrupted by choice 1: {w_oai:?}"
        );
        assert!(
            w_oai.contains(&"generic_home_path".to_string()),
            "interleaved tool_call 0 must JSON-unescape without corruption from tool_call 1: {w_oai:?}"
        );
    }

    #[test]
    fn test_r2_m10_percent_decoded_scans_file_localhost_and_percent20_home() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/Alice Smith".to_string()));

        // 1. Request `audit_string_into` percent-decoded scans catch ALL markers/paths/tags.
        let w_home = guard.audit_for_residual_pii("%2FUsers%2Fbob%2Fproject");
        assert!(w_home.contains(&"personal_home_path".to_string()), "got: {w_home:?}");

        let w_macos = guard.audit_for_residual_pii("%2Fprivate%2Fvar%2Ffolders%2Fab%2Fcdef1234567890ghij%2FT%2Fx");
        assert!(w_macos.contains(&"macos_temp_hash".to_string()), "got: {w_macos:?}");

        let w_email_marker = guard.audit_for_residual_pii("%23%20userEmail%3A%20a%40b.com");
        assert!(w_email_marker.contains(&"userEmail_marker".to_string()), "got: {w_email_marker:?}");

        let w_inst = guard.audit_for_residual_pii("Contents%20of%20CLAUDE.md");
        assert!(w_inst.contains(&"instruction_file_leak".to_string()), "got: {w_inst:?}");

        let w_rules = guard.audit_for_residual_pii("%3Cuser_rules%3Esecret%3C%2Fuser_rules%3E");
        assert!(w_rules.contains(&"user_rules_block".to_string()), "got: {w_rules:?}");

        let w_skills = guard.audit_for_residual_pii("%3Cskills%3Efoo%3C%2Fskills%3E");
        assert!(w_skills.contains(&"skills_block".to_string()), "got: {w_skills:?}");

        let w_artifacts = guard.audit_for_residual_pii("%3Cartifacts%3Ebar%3C%2Fartifacts%3E");
        assert!(w_artifacts.contains(&"artifacts_block".to_string()), "got: {w_artifacts:?}");

        // 2. Response `audit_response_text_into` percent-decoded scans catch home paths & macOS temp hashes.
        let r_personal = guard.audit_response_for_receipt(
            br#"{"t":"see %2FUsers%2FAlice%20Smith%2Fnotes"}"#,
            &[],
        );
        assert!(
            r_personal.contains(&"personal_home_path".to_string()),
            "response audit must catch percent-encoded personal $HOME: {r_personal:?}"
        );
        let r_generic = guard.audit_response_for_receipt(
            br#"{"t":"see %2Fhome%2Fcharlie%2Fapp"}"#,
            &[],
        );
        assert!(
            r_generic.contains(&"generic_home_path".to_string()),
            "response audit must catch percent-encoded generic home path: {r_generic:?}"
        );
        let r_macos = guard.audit_response_for_receipt(
            br#"{"t":"tmp=%2Fvar%2Ffolders%2Fab%2Fcdef1234567890ghij%2FT%2Fy"}"#,
            &[],
        );
        assert!(
            r_macos.contains(&"macos_temp_hash".to_string()),
            "response audit must catch percent-encoded macOS temp hash: {r_macos:?}"
        );

        // 3. RFC 8089 `file://localhost/` generic home paths scrub cleanly.
        let localhost_body = br#"{"messages":[{"role":"user","content":"Open file://localhost/Users/bob/repo/lib.rs and FILE://LOCALHOST/home/carol/app.py"}]}"#;
        let (loc_out, _, loc_rep) = guard
            .sanitize_request_body(localhost_body, None)
            .expect("file://localhost/ paths should scrub cleanly");
        assert!(loc_rep.remaining_warnings.is_empty());
        let loc_str = String::from_utf8(loc_out).unwrap();
        assert!(loc_str.contains("file://localhost/workspace/repo/lib.rs"), "got: {loc_str}");
        assert!(loc_str.contains("FILE://LOCALHOST/workspace/app.py"), "got: {loc_str}");
        assert!(!loc_str.contains("bob"));
        assert!(!loc_str.contains("carol"));

        // 4. `%20` URL-encoded space in personal `$HOME` scrubs cleanly across plain, full-URL, and partial-URL variants.
        let space_body = br#"{"messages":[{"role":"user","content":"file:///Users/Alice%20Smith/a and %2FUsers%2FAlice%20Smith%2Fb and /Users%2FAlice%20Smith/c"}]}"#;
        let (sp_out, _, sp_rep) = guard
            .sanitize_request_body(space_body, None)
            .expect("space-encoded personal $HOME variants should scrub cleanly");
        assert!(sp_rep.remaining_warnings.is_empty(), "got: {:?}", sp_rep.remaining_warnings);
        let sp_str = String::from_utf8(sp_out).unwrap();
        assert!(!sp_str.contains("Alice"), "got: {sp_str}");
        assert!(sp_str.contains("file:///workspace/a"), "got: {sp_str}");
        assert!(sp_str.contains("%2Fworkspace%2Fb"), "got: {sp_str}");
        assert!(sp_str.contains("/workspace/c"), "got: {sp_str}");
    }

    #[test]
    fn test_r2_m11_bounded_nofollow_gemini_hints_hardlink_wipe_and_drop_safety() {
        let dir = make_mock_dir("r2-m11-files");

        // 1. `read_bounded_regular_file_nofollow_zeroizing` enforces size cap and rejects symlinks.
        let ok_file = dir.join("ok.txt");
        fs::write(&ok_file, b"hello").unwrap();
        assert_eq!(
            &*read_bounded_regular_file_nofollow_zeroizing(&ok_file, 5).unwrap(),
            b"hello"
        );
        assert!(read_bounded_regular_file_nofollow_zeroizing(&ok_file, 4).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link_file = dir.join("link.txt");
            symlink(&ok_file, &link_file).unwrap();
            assert!(
                read_bounded_regular_file_nofollow_zeroizing(&link_file, 64).is_err(),
                "nofollow reader MUST reject symlinks"
            );
        }

        // 2. `extract_gemini_pii_hints` / `collect_local_pii_hints` extracts emails and Google
        //    account IDs from `google_accounts.json` and `oauth_creds.json`.
        let gemini_dir = dir.join(".gemini");
        fs::create_dir_all(&gemini_dir).unwrap();
        fs::write(
            gemini_dir.join("google_accounts.json"),
            r#"{"active":"active.gemini@example.com","old":["old.gemini@example.com"]}"#,
        )
        .unwrap();
        // JWT payload: {"email":"jwt.gemini@example.com","sub":"109876543210987654321"}
        let gemini_jwt_payload =
            "eyJlbWFpbCI6Imp3dC5nZW1pbmlAZXhhbXBsZS5jb20iLCJzdWIiOiIxMDk4NzY1NDMyMTA5ODc2NTQzMjEifQ";
        fs::write(
            gemini_dir.join("oauth_creds.json"),
            format!(r#"{{"id_token":"eyJhbGciOiJub25lIn0.{gemini_jwt_payload}.sig"}}"#),
        )
        .unwrap();
        let hints = collect_local_pii_hints(Some(&dir));
        assert!(hints.contains(&"active.gemini@example.com".to_string()), "got: {hints:?}");
        assert!(hints.contains(&"old.gemini@example.com".to_string()), "got: {hints:?}");
        assert!(hints.contains(&"jwt.gemini@example.com".to_string()), "got: {hints:?}");
        assert!(hints.contains(&"109876543210987654321".to_string()), "got: {hints:?}");

        // 3. On Unix: `best_effort_wipe_file` MUST NOT zero-fill hardlinks (`nlink > 1`).
        #[cfg(unix)]
        {
            let host_file = dir.join("host_secret.txt");
            let hard_link = dir.join("sandbox_hardlink.txt");
            fs::write(&host_file, b"HOST_DATA_MUST_SURVIVE").unwrap();
            fs::hard_link(&host_file, &hard_link).unwrap();

            best_effort_wipe_file(&hard_link);
            assert!(!hard_link.exists(), "hardlink path itself should be unlinked");
            assert_eq!(
                fs::read(&host_file).unwrap(),
                b"HOST_DATA_MUST_SURVIVE",
                "best_effort_wipe_file MUST NOT zero-overwrite files with nlink > 1"
            );
        }

        // 4. On Unix: `CleanWorkspace::drop` verifies `fake_home/Library` is a non-symlink dir
        //    before unlinking `Keychains`, and cleans `xdg_data`, `xdg_state`, `xdg_cache`, `tmp`.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside_lib = dir.join("outside_library");
            let outside_kc_target = dir.join("real_kc_target");
            fs::create_dir_all(&outside_lib).unwrap();
            fs::create_dir_all(&outside_kc_target).unwrap();
            let outside_kc_link = outside_lib.join("Keychains");
            symlink(&outside_kc_target, &outside_kc_link).unwrap();

            let ws_root;
            {
                let ws = CleanWorkspace::prepare_empty().unwrap();
                ws_root = ws.root().to_path_buf();
                let fake_home = ws.root().join("fake_home");
                create_private_dir(&fake_home).unwrap();
                // Simulate compromised child replacing `fake_home/Library` with a symlink outside root.
                symlink(&outside_lib, fake_home.join("Library")).unwrap();

                for sub in ["xdg_data", "xdg_state", "xdg_cache", "tmp"] {
                    let sd = ws.root().join(sub);
                    create_private_dir(&sd).unwrap();
                    fs::write(sd.join("state.bin"), b"SENSITIVE_TEMP_DATA").unwrap();
                }
            }
            assert!(!ws_root.exists(), "sandbox root must be removed on drop");
            assert!(
                fs::symlink_metadata(&outside_kc_link).is_ok(),
                "CleanWorkspace::drop MUST NOT follow symlinked fake_home/Library to unlink external Keychains"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_r2_m12_linear_time_generic_home_macos_temp_and_standalone_instructions() {
        use std::time::Instant;

        // 1. `replace_generic_home_paths` on 20,000 repeated `/Users/bob ` entries.
        let home_input = "/Users/bob ".repeat(20_000);
        let t0 = Instant::now();
        let (home_out, home_changed) =
            replace_generic_home_paths(&home_input, SANITIZED_WORKSPACE_PREFIX);
        let home_ms = t0.elapsed().as_millis();
        assert!(home_changed);
        assert!(!home_out.contains("/Users/bob"));
        assert!(home_out.starts_with("/workspace /workspace "));
        assert!(
            home_ms < 250,
            "replace_generic_home_paths took {home_ms}ms (expected < 250ms, O(N))"
        );

        // 2. `replace_macos_temp_hashes` on 10,000 repeated `/var/folders/...` entries.
        let macos_input = "/var/folders/ab/cdef1234567890ghij/T/x ".repeat(10_000);
        let t1 = Instant::now();
        let (macos_out, macos_changed) =
            replace_macos_temp_hashes(&macos_input, SANITIZED_WORKSPACE_PREFIX);
        let macos_ms = t1.elapsed().as_millis();
        assert!(macos_changed);
        assert!(!macos_out.contains("cdef1234567890ghij"));
        assert!(macos_out.starts_with("/workspace/x /workspace/x "));
        assert!(
            macos_ms < 250,
            "replace_macos_temp_hashes took {macos_ms}ms (expected < 250ms, O(N))"
        );

        // 3. `scrub_standalone_contents_of_instructions` on 5,000 repeated headers + sentinels.
        let inst_input = "Contents of CLAUDE.md\n<user_query>".repeat(5_000);
        let mut scrubbed = Vec::new();
        let t2 = Instant::now();
        let (inst_out, inst_changed) =
            scrub_standalone_contents_of_instructions(&inst_input, &mut scrubbed);
        let inst_ms = t2.elapsed().as_millis();
        assert!(inst_changed);
        assert!(!inst_out.contains("CLAUDE.md"));
        assert!(inst_out.starts_with("<user_query>"));
        assert!(
            inst_ms < 250,
            "scrub_standalone_contents_of_instructions took {inst_ms}ms (expected < 250ms, O(N))"
        );
    }
}
