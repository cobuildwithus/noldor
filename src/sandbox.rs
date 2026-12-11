//! Ephemeral clean workspace isolation and fail-closed pre-transmission PII guard
//! for `noldor` (`noldor run` launcher + `noldor relay` sanitizer).
//!
//! Ensures personal files (`CLAUDE.md`, `AGENTS.md`, `instructions.md`, `history.jsonl`,
//! `.claude.json` profile metadata, local `/Users/<user>` paths, git history) and
//! persistent account/device tracking identifiers (`userEmail`, `device_id`, `account_uuid`,
//! `x-codex-installation-id`) never leak into attested transcripts or reach the Verifier.

use std::{
    collections::{BTreeMap, HashSet},
    fmt, fs,
    io::Read as _,
    path::{Path, PathBuf},
    str::FromStr,
    sync::OnceLock,
};

#[cfg(any(unix, test))]
use std::io::Write as _;

#[cfg(unix)]
use std::collections::VecDeque;
#[cfg(unix)]
use std::ffi::{CStr, CString, OsString};
#[cfg(unix)]
use std::os::unix::{
    ffi::{OsStrExt as _, OsStringExt as _},
    fs::{MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _},
    io::{AsRawFd as _, FromRawFd as _, IntoRawFd as _, OwnedFd, RawFd},
};

use anyhow::{Context, Result, bail};
use ring::rand::{SecureRandom as _, SystemRandom};
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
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

/// Maximum number of concatenated zstd frames (standard + skippable) inspected in one stream.
const MAX_ZSTD_FRAMES: usize = 1024;

/// Maximum total byte size of extracted compressed wrapper metadata (gzip `FEXTRA`/`FNAME`/
/// `FCOMMENT` or zstd RFC 8878 skippable frames); streams exceeding this cap fail closed.
const MAX_COMPRESSED_WRAPPER_METADATA_BYTES: usize = 256 * 1024;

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

/// A sensitive credential literal extracted directly from the exact bytes staged into a
/// [`CleanWorkspace`] (`codex_home/auth.json`, `claude_home/.credentials.json`,
/// `fake_home/.gemini/oauth_creds.json`, `fake_home/.gemini/google_accounts.json`) so callers
/// (e.g. `noldor run`) can seed credential leak tracking BEFORE launching the child process
/// (`[R15-SC-H3]`).
///
/// Implements redacted [`fmt::Debug`] (never prints `bytes`) and stores `bytes` in
/// [`Zeroizing<Vec<u8>>`] so staged secret values are wiped from memory on [`Drop`].
pub struct StagedCredentialSecret {
    pub kind: &'static str,
    pub bytes: Zeroizing<Vec<u8>>,
}

impl fmt::Debug for StagedCredentialSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedCredentialSecret")
            .field("kind", &self.kind)
            .field(
                "bytes",
                &format_args!("<redacted {} bytes>", self.bytes.len()),
            )
            .finish()
    }
}

/// Ephemeral isolated workspace for launching `claude`, `codex`, or `agy` under `noldor run`.
///
/// Creates a private `0o700` temporary root directory containing an empty `0o700` `workdir/`
/// (zero personal files, zero `CLAUDE.md`, zero `AGENTS.md`, zero `.git`).
///
/// On [`Drop`], any copied credential files strictly inside `root` are best-effort wiped
/// with zeros before unlinking, and `root` is recursively removed unless `keep_on_drop` is set.
pub struct CleanWorkspace {
    root: PathBuf,
    workdir: PathBuf,
    #[cfg(unix)]
    root_dir_file: Option<fs::File>,
    #[cfg(unix)]
    root_dev_ino: Option<(u64, u64)>,
    #[cfg(target_os = "linux")]
    root_mnt_id: Option<u64>,
    #[cfg(target_os = "linux")]
    linux_open_strategy: LinuxOpenStrategy,
    codex_home: Option<PathBuf>,
    staged_codex_auth_json: Option<Zeroizing<Vec<u8>>>,
    staged_agy_auth_hints: Option<Vec<String>>,
    staged_credential_secrets: Vec<StagedCredentialSecret>,
    prepared_for_claude_profile: bool,
    claude_home: Option<PathBuf>,
    cert_dir: Option<PathBuf>,
    keep_on_drop: bool,
}

impl fmt::Debug for CleanWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("CleanWorkspace");
        s.field("root", &self.root).field("workdir", &self.workdir);
        #[cfg(unix)]
        {
            s.field("root_dir_file", &self.root_dir_file.is_some())
                .field("root_dev_ino", &self.root_dev_ino);
        }
        #[cfg(target_os = "linux")]
        {
            s.field("root_mnt_id", &self.root_mnt_id)
                .field("linux_open_strategy", &self.linux_open_strategy);
        }
        let redacted_auth = self
            .staged_codex_auth_json
            .as_ref()
            .map(|b| format!("<redacted {} bytes>", b.len()));
        let redacted_agy_hints = self
            .staged_agy_auth_hints
            .as_ref()
            .map(|h| format!("<redacted {} hint(s)>", h.len()));
        let redacted_secrets = format!(
            "<redacted {} secret(s)>",
            self.staged_credential_secrets.len()
        );
        s.field("codex_home", &self.codex_home)
            .field("staged_codex_auth_json", &redacted_auth)
            .field("staged_agy_auth_hints", &redacted_agy_hints)
            .field("staged_credential_secrets", &redacted_secrets)
            .field(
                "prepared_for_claude_profile",
                &self.prepared_for_claude_profile,
            )
            .field("claude_home", &self.claude_home)
            .field("cert_dir", &self.cert_dir)
            .field("keep_on_drop", &self.keep_on_drop)
            .finish()
    }
}

impl CleanWorkspace {
    /// Creates an empty isolated workspace without preparing Codex, Claude, or Antigravity
    /// subdirectories.
    pub fn prepare_empty() -> Result<Self> {
        let isolated = create_isolated_root()?;
        Ok(Self {
            root: isolated.root,
            workdir: isolated.workdir,
            #[cfg(unix)]
            root_dir_file: isolated.root_dir_file,
            #[cfg(unix)]
            root_dev_ino: isolated.root_dev_ino,
            #[cfg(target_os = "linux")]
            root_mnt_id: isolated.root_mnt_id,
            #[cfg(target_os = "linux")]
            linux_open_strategy: isolated.linux_open_strategy,
            codex_home: None,
            staged_codex_auth_json: None,
            staged_agy_auth_hints: None,
            staged_credential_secrets: Vec::new(),
            prepared_for_claude_profile: false,
            claude_home: None,
            cert_dir: None,
            keep_on_drop: false,
        })
    }

    #[cfg(unix)]
    fn root_fd(&self) -> Result<RawFd> {
        self.root_dir_file
            .as_ref()
            .map(|f| f.as_raw_fd())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "CleanWorkspace at {} is missing retained root directory descriptor",
                    self.root.display()
                )
            })
    }

    #[cfg(unix)]
    fn create_root_subdir_fd(&self, name: &CStr, display_path: &Path) -> Result<fs::File> {
        let root_fd = self.root_fd()?;
        create_private_dir_at_fd(root_fd, name, display_path)
            .with_context(|| format!("create private directory {}", display_path.display()))
    }

    #[cfg(unix)]
    fn open_or_create_root_subdir_fd(&self, name: &CStr, display_path: &Path) -> Result<fs::File> {
        let root_fd = self.root_fd()?;
        open_or_create_private_dir_at_fd(root_fd, name, display_path)
            .with_context(|| format!("open or create private directory {}", display_path.display()))
    }

    #[cfg(unix)]
    fn remove_root_subdir_if_empty(&self, name: &CStr) {
        if let Some(ref root_file) = self.root_dir_file {
            // SAFETY: `root_file` is an open directory fd and `name` is NUL-terminated.
            let _ = unsafe {
                libc::unlinkat(root_file.as_raw_fd(), name.as_ptr(), libc::AT_REMOVEDIR)
            };
        }
    }

    #[cfg(unix)]
    fn has_root_rel_regular_file(&self, rel_components: &[&str]) -> bool {
        let Some((leaf, parents)) = rel_components.split_last() else {
            return false;
        };
        let Some(ref root_file) = self.root_dir_file else {
            return false;
        };
        let Some((expected_dev, _)) = self.root_dev_ino else {
            return false;
        };
        let mut current: Option<fs::File> = None;
        for comp in parents {
            let Ok(c_comp) = CString::new(comp.as_bytes()) else {
                return false;
            };
            let base_fd = current
                .as_ref()
                .map_or_else(|| root_file.as_raw_fd(), |f| f.as_raw_fd());
            // SAFETY: `base_fd` is an open directory fd and `c_comp` is NUL-terminated.
            let fd = unsafe {
                libc::openat(
                    base_fd,
                    c_comp.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                return false;
            }
            // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
            let dir_file = unsafe { fs::File::from_raw_fd(fd) };
            let Ok(meta) = dir_file.metadata() else {
                return false;
            };
            if !meta.file_type().is_dir() || meta.dev() != expected_dev {
                return false;
            }
            current = Some(dir_file);
        }
        let Ok(c_leaf) = CString::new(leaf.as_bytes()) else {
            return false;
        };
        let dir_fd = current
            .as_ref()
            .map_or_else(|| root_file.as_raw_fd(), |f| f.as_raw_fd());
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `dir_fd` is an open directory fd and `c_leaf` is NUL-terminated.
        let rc = unsafe {
            libc::fstatat(dir_fd, c_leaf.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW)
        };
        rc == 0 && (st.st_mode & libc::S_IFMT) == libc::S_IFREG && (st.st_dev as u64) == expected_dev
    }

    /// Re-verifies before child launch that `self.root` STILL resolves through trusted,
    /// non-replaceable ancestors to the exact retained `root_dir_file` `(dev, ino)` with
    /// owner-only `0o700` permissions, `nlink >= 1`, trusted local POSIX mount, and no unsafe
    /// extended/POSIX/NFSv4 ACLs (`[R14-SC-H3]`).
    pub fn verify_root_integrity(&self) -> Result<()> {
        #[cfg(unix)]
        {
            let root_file = self.root_dir_file.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "CleanWorkspace at {} is missing retained root directory descriptor",
                    self.root.display()
                )
            })?;
            let (expected_dev, expected_ino) = self.root_dev_ino.ok_or_else(|| {
                anyhow::anyhow!(
                    "CleanWorkspace at {} is missing expected root (dev, ino)",
                    self.root.display()
                )
            })?;
            // SAFETY: `geteuid()` has no preconditions and always succeeds.
            let euid = unsafe { libc::geteuid() };
            let fd_meta = root_file.metadata().with_context(|| {
                format!(
                    "fstat retained isolated sandbox root at {}",
                    self.root.display()
                )
            })?;
            if !fd_meta.file_type().is_dir()
                || fd_meta.dev() != expected_dev
                || fd_meta.ino() != expected_ino
                || fd_meta.uid() != euid
                || (fd_meta.mode() & 0o7777) != 0o700
                || fd_meta.nlink() < 1
            {
                bail!(
                    "retained isolated sandbox root {} failed integrity verification (uid={}, euid={euid}, mode={:04o}, nlink={})",
                    self.root.display(),
                    fd_meta.uid(),
                    fd_meta.mode() & 0o7777,
                    fd_meta.nlink()
                );
            }
            verify_no_unsafe_acl_on_fd(
                root_file.as_raw_fd(),
                &self.root,
                "isolated sandbox root",
                true,
            )
            .with_context(|| {
                format!(
                    "verify isolated sandbox root ACL/mount at {}",
                    self.root.display()
                )
            })?;

            let (parent, root_c) =
                split_parent_and_child_cstr(&self.root, "isolated sandbox root")
                    .with_context(|| format!("resolve isolated sandbox root {}", self.root.display()))?;
            let parent_dir = open_verified_parent_dir_no_acl(&parent, "isolated sandbox root")
                .with_context(|| {
                    format!(
                        "re-verify isolated sandbox root ancestors for {}",
                        self.root.display()
                    )
                })?;
            // SAFETY: `parent_dir` is a verified open directory fd and `root_c` is NUL-terminated.
            let reopened_fd = unsafe {
                libc::openat(
                    parent_dir.as_raw_fd(),
                    root_c.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if reopened_fd < 0 {
                return Err(std::io::Error::last_os_error()).with_context(|| {
                    format!(
                        "re-open isolated sandbox root {} before child launch",
                        self.root.display()
                    )
                });
            }
            // SAFETY: `reopened_fd` was just returned by `openat` and is exclusively owned here.
            let reopened_file = unsafe { fs::File::from_raw_fd(reopened_fd) };
            let reopened_meta = reopened_file.metadata().with_context(|| {
                format!(
                    "fstat re-opened isolated sandbox root {}",
                    self.root.display()
                )
            })?;
            if !reopened_meta.file_type().is_dir()
                || reopened_meta.dev() != expected_dev
                || reopened_meta.ino() != expected_ino
            {
                bail!(
                    "isolated sandbox root {} was substituted before child launch (expected dev/ino ({expected_dev}, {expected_ino}), got ({}, {}))",
                    self.root.display(),
                    reopened_meta.dev(),
                    reopened_meta.ino()
                );
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            Err(anyhow::Error::new(
                unsupported_non_unix_private_staging_error(),
            ))
        }
    }

    /// Prepares an isolated workspace for Codex CLI (`codex exec`).
    ///
    /// - Creates `codex_home/` (`0o700`) inside the ephemeral sandbox root.
    /// - Copies **only** `auth.json` (`0o600`) from `source_codex_home` (defaulting to
    ///   `$CODEX_HOME` or `$HOME/.codex`) — **never** copies `AGENTS.md`, `instructions.md`,
    ///   `history.jsonl`, `sessions/`, `skills/`, or user `config.toml` — and retains the exact
    ///   staged bytes in a zeroizing buffer exposed via [`Self::staged_codex_auth_json`].
    /// - Writes a clean minimal `config.toml` (`0o600`) pointing Codex to `relay_base_url`
    ///   with analytics, history persistence, feedback, and update checks disabled.
    pub fn prepare_codex(
        source_codex_home: Option<&Path>,
        relay_base_url: &str,
    ) -> Result<Self> {
        Self::prepare_codex_inner(
            source_codex_home,
            relay_base_url,
            env_var_non_empty("OPENAI_API_KEY"),
        )
    }

    fn prepare_codex_inner(
        source_codex_home: Option<&Path>,
        relay_base_url: &str,
        has_openai_api_key: bool,
    ) -> Result<Self> {
        validate_relay_base_url(relay_base_url)?;

        let src_dir = resolve_codex_source_dir(source_codex_home)?;
        let mut ws = Self::prepare_empty()?;

        let codex_home = ws.root.join("codex_home");
        #[cfg(unix)]
        let codex_home_dir = ws
            .create_root_subdir_fd(c"codex_home", &codex_home)
            .with_context(|| format!("create isolated codex_home at {}", codex_home.display()))?;
        #[cfg(not(unix))]
        create_private_dir(&codex_home)
            .with_context(|| format!("create isolated codex_home at {}", codex_home.display()))?;
        ws.codex_home = Some(codex_home.clone());

        let src_auth = src_dir.join("auth.json");
        if src_auth.is_file() {
            #[cfg(unix)]
            let staged_auth = copy_private_file_at_fd(
                &src_auth,
                codex_home_dir.as_raw_fd(),
                c"auth.json",
                &codex_home.join("auth.json"),
            )
            .with_context(|| {
                format!(
                    "copy Codex auth.json from {} into isolated sandbox",
                    src_auth.display()
                )
            })?;
            #[cfg(not(unix))]
            let staged_auth =
                copy_private_file(&src_auth, &codex_home.join("auth.json")).with_context(|| {
                    format!(
                        "copy Codex auth.json from {} into isolated sandbox",
                        src_auth.display()
                    )
                })?;
            extract_staged_credential_secrets_from_json_bytes(
                staged_auth.as_slice(),
                &mut ws.staged_credential_secrets,
            );
            ws.staged_codex_auth_json = Some(staged_auth);
        } else if !has_openai_api_key {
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
        #[cfg(unix)]
        write_private_file_at_fd(
            codex_home_dir.as_raw_fd(),
            c"config.toml",
            &codex_home.join("config.toml"),
            config_toml.as_bytes(),
        )
        .context("write minimal Codex config.toml")?;
        #[cfg(not(unix))]
        write_private_file(&codex_home.join("config.toml"), config_toml.as_bytes())
            .context("write minimal Codex config.toml")?;

        Ok(ws)
    }

    /// Prepares an isolated workspace for Claude Code (`claude`).
    ///
    /// - Always creates a clean empty `workdir/` (`0o700`).
    /// - **File-based OAuth mode** (any `source_claude_config_dir` containing `.credentials.json`):
    ///   creates an isolated `claude_home/` (`0o700`) inside the ephemeral sandbox containing
    ///   **only** `.credentials.json` (`0o600`) and a minimal `.claude.json`
    ///   (`{"hasCompletedOnboarding":true}`, `0o600`) — zero `emailAddress`, zero `userID`,
    ///   zero `accountUuid`, zero `projects`, zero `CLAUDE.md`.
    /// - **API-key or non-macOS mode** (no `.credentials.json`, and either `ANTHROPIC_API_KEY` is
    ///   set or running on non-macOS): always creates an isolated `claude_home/` (`0o700`) with a
    ///   minimal `.claude.json` so real `HOME` and host `~/.claude` are NEVER exposed.
    /// - **macOS Keychain fallback mode** (`#[cfg(target_os = "macos")]` only, when neither
    ///   `.credentials.json` nor `ANTHROPIC_API_KEY` is present): records `source_claude_config_dir`
    ///   (or `CLAUDE_CONFIG_DIR`) so Claude Code resolves its macOS Keychain entry while still
    ///   running in the empty `workdir/` with `--setting-sources ""`, `--disable-slash-commands`,
    ///   `--no-session-persistence`, and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`.
    pub fn prepare_claude(source_claude_config_dir: Option<&Path>) -> Result<Self> {
        Self::prepare_claude_inner(source_claude_config_dir, env_var_non_empty("ANTHROPIC_API_KEY"))
    }

    fn prepare_claude_inner(
        source_claude_config_dir: Option<&Path>,
        has_anthropic_api_key: bool,
    ) -> Result<Self> {
        let mut ws = Self::prepare_empty()?;

        // [R11-SC-L11] Resolve relative profile paths against the caller's cwd before storing
        // them in `ws.claude_home` so macOS Keychain fallback passes an absolute `CLAUDE_CONFIG_DIR`
        // even though the child `claude` process runs inside `ws.workdir()`.
        let explicit_dir = match source_claude_config_dir {
            Some(dir) => Some(resolve_claude_profile_path(dir)?),
            None => None,
        };
        let env_dir = if explicit_dir.is_none() {
            match std::env::var_os("CLAUDE_CONFIG_DIR").filter(|v| !v.is_empty()) {
                Some(v) => Some(resolve_claude_profile_path(&PathBuf::from(v))?),
                None => None,
            }
        } else {
            None
        };
        let default_dir = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|h| PathBuf::from(h).join(".claude"));

        let candidate_dir = explicit_dir
            .clone()
            .or_else(|| env_dir.clone())
            .or(default_dir);

        let mut staged_oauth = false;
        let mut created_claude_home = false;
        #[cfg(unix)]
        let mut claude_home_dir: Option<fs::File> = None;
        if let Some(src_creds) = candidate_dir
            .as_ref()
            .map(|d| d.join(".credentials.json"))
            .filter(|p| p.is_file())
        {
            let claude_home = ws.root.join("claude_home");
            #[cfg(unix)]
            {
                let dir_file = ws
                    .create_root_subdir_fd(c"claude_home", &claude_home)
                    .with_context(|| {
                        format!("create isolated claude_home at {}", claude_home.display())
                    })?;
                created_claude_home = true;
                if let Some(staged_claude_creds) = copy_minimized_claude_credentials_at_fd(
                    &src_creds,
                    dir_file.as_raw_fd(),
                    c".credentials.json",
                    &claude_home.join(".credentials.json"),
                )
                .with_context(|| {
                    format!(
                        "copy minimized Claude .credentials.json from {} into isolated sandbox",
                        src_creds.display()
                    )
                })? {
                    extract_staged_credential_secrets_from_json_bytes(
                        staged_claude_creds.as_slice(),
                        &mut ws.staged_credential_secrets,
                    );
                    staged_oauth = true;
                }
                if staged_oauth {
                    write_private_file_at_fd(
                        dir_file.as_raw_fd(),
                        c".claude.json",
                        &claude_home.join(".claude.json"),
                        MINIMAL_CLAUDE_JSON.as_bytes(),
                    )
                    .context("write minimal isolated .claude.json")?;
                    ws.claude_home = Some(claude_home);
                }
                claude_home_dir = Some(dir_file);
            }
            #[cfg(not(unix))]
            {
                create_private_dir(&claude_home).with_context(|| {
                    format!("create isolated claude_home at {}", claude_home.display())
                })?;
                created_claude_home = true;
                if let Some(staged_claude_creds) = copy_minimized_claude_credentials(
                    &src_creds,
                    &claude_home.join(".credentials.json"),
                )
                .with_context(|| {
                    format!(
                        "copy minimized Claude .credentials.json from {} into isolated sandbox",
                        src_creds.display()
                    )
                })? {
                    extract_staged_credential_secrets_from_json_bytes(
                        staged_claude_creds.as_slice(),
                        &mut ws.staged_credential_secrets,
                    );
                    staged_oauth = true;
                }
                if staged_oauth {
                    write_private_file(
                        &claude_home.join(".claude.json"),
                        MINIMAL_CLAUDE_JSON.as_bytes(),
                    )
                    .context("write minimal isolated .claude.json")?;
                    ws.claude_home = Some(claude_home);
                }
            }
        }

        if !staged_oauth {
            if cfg!(target_os = "macos") && !has_anthropic_api_key {
                // macOS Keychain fallback mode (strictly macOS when ANTHROPIC_API_KEY is unset
                // and no usable `.credentials.json` OAuth token was staged): clean up any empty
                // isolated `claude_home` and preserve explicit `source_claude_config_dir` (or
                // active `CLAUDE_CONFIG_DIR`) so Claude Code resolves the matching Keychain
                // service entry (`[R10-SC-M5]`).
                if created_claude_home {
                    #[cfg(unix)]
                    {
                        drop(claude_home_dir);
                        ws.remove_root_subdir_if_empty(c"claude_home");
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = fs::remove_dir(ws.root.join("claude_home"));
                    }
                }
                ws.claude_home = explicit_dir.or(env_dir);
                ws.prepared_for_claude_profile = true;
            } else {
                // Non-macOS (no Keychain fallback) OR explicit `ANTHROPIC_API_KEY` mode:
                // isolate `claude_home` inside `ws.root` so real `HOME` / host `~/.claude` are never exposed.
                let claude_home = ws.root.join("claude_home");
                #[cfg(unix)]
                {
                    let dir_file = match claude_home_dir {
                        Some(f) => f,
                        None => ws
                            .create_root_subdir_fd(c"claude_home", &claude_home)
                            .with_context(|| {
                                format!("create isolated claude_home at {}", claude_home.display())
                            })?,
                    };
                    write_private_file_at_fd(
                        dir_file.as_raw_fd(),
                        c".claude.json",
                        &claude_home.join(".claude.json"),
                        MINIMAL_CLAUDE_JSON.as_bytes(),
                    )
                    .context("write minimal isolated .claude.json")?;
                }
                #[cfg(not(unix))]
                {
                    if !created_claude_home {
                        create_private_dir(&claude_home).with_context(|| {
                            format!("create isolated claude_home at {}", claude_home.display())
                        })?;
                    }
                    write_private_file(
                        &claude_home.join(".claude.json"),
                        MINIMAL_CLAUDE_JSON.as_bytes(),
                    )
                    .context("write minimal isolated .claude.json")?;
                }
                ws.claude_home = Some(claude_home);
            }
        } else {
            ws.prepared_for_claude_profile = true;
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
        let real_home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let real_xdg_config = std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::prepare_agy_from_home(real_home.as_deref(), real_xdg_config.as_deref())
    }

    fn prepare_agy_from_home(
        real_home: Option<&Path>,
        real_xdg_config: Option<&Path>,
    ) -> Result<Self> {
        let mut ws = Self::prepare_empty()?;

        let certs_dir = ws.root.join("certs");
        let fake_home = ws.root.join("fake_home");
        let xdg_config = ws.root.join("xdg_config");

        #[cfg(unix)]
        let (fake_home_dir, xdg_config_dir) = {
            let _certs_dir = ws
                .create_root_subdir_fd(c"certs", &certs_dir)
                .with_context(|| format!("create isolated certs dir at {}", certs_dir.display()))?;
            let fake_home_dir = ws
                .create_root_subdir_fd(c"fake_home", &fake_home)
                .with_context(|| {
                    format!("create isolated agy fake_home at {}", fake_home.display())
                })?;
            let xdg_config_dir = ws
                .create_root_subdir_fd(c"xdg_config", &xdg_config)
                .with_context(|| {
                    format!("create isolated agy xdg_config at {}", xdg_config.display())
                })?;
            (fake_home_dir, xdg_config_dir)
        };
        #[cfg(not(unix))]
        {
            create_private_dir(&certs_dir)
                .with_context(|| format!("create isolated certs dir at {}", certs_dir.display()))?;
            create_private_dir(&fake_home).with_context(|| {
                format!("create isolated agy fake_home at {}", fake_home.display())
            })?;
            create_private_dir(&xdg_config).with_context(|| {
                format!("create isolated agy xdg_config at {}", xdg_config.display())
            })?;
        }
        ws.cert_dir = Some(certs_dir);

        #[cfg(unix)]
        let staged = stage_minimal_agy_auth_at_fds(
            real_home,
            real_xdg_config,
            fake_home_dir.as_raw_fd(),
            &fake_home,
            xdg_config_dir.as_raw_fd(),
            &xdg_config,
        )?;
        #[cfg(not(unix))]
        let staged = stage_minimal_agy_auth(real_home, real_xdg_config, &fake_home, &xdg_config)?;
        ws.staged_agy_auth_hints = Some(staged.pii_hints);
        ws.staged_credential_secrets = staged.secrets;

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

    /// Exact bytes read from the source Codex `auth.json` and staged into the isolated
    /// `codex_home/auth.json` (`None` when running in pure `OPENAI_API_KEY` mode without an
    /// `auth.json` file). Stored in a `Zeroizing<Vec<u8>>` so `cmd_run` can inspect the exact
    /// staged bytes for endpoint routing without a second filesystem read (`[R13-SC-M6]`).
    pub fn staged_codex_auth_json(&self) -> Option<&[u8]> {
        self.staged_codex_auth_json.as_deref().map(Vec::as_slice)
    }

    /// PII hints (emails, Google/opaque account IDs, JWT `sub` claims) extracted directly from
    /// the exact Gemini credential bytes (`oauth_creds.json` / `google_accounts.json`) staged
    /// into this AGY workspace (`Some(&[])` if prepared for AGY with no file-based Gemini
    /// credentials present, `None` for non-AGY workspaces) so `noldor run` never reopens host
    /// Gemini files after staging (`[R15-SC-M3]`).
    pub fn staged_agy_auth_hints(&self) -> Option<&[String]> {
        self.staged_agy_auth_hints.as_deref()
    }

    /// All sensitive credential literals (`refresh_token`, `access_token`, `id_token`, API keys,
    /// client secrets, etc.) extracted directly from the exact credential bytes staged into this
    /// workspace (`codex_home/auth.json`, `claude_home/.credentials.json`,
    /// `fake_home/.gemini/{oauth_creds,google_accounts}.json`), retained in [`Zeroizing<Vec<u8>>`]
    /// so `noldor run` can seed `RunCredentialTracker` BEFORE launching the child process
    /// (`[R15-SC-H3]`).
    pub fn staged_credential_secrets(&self) -> &[StagedCredentialSecret] {
        &self.staged_credential_secrets
    }

    /// Returns the typed [`StagedAuthProfile`] describing the exact credentials/hints staged into
    /// this workspace so [`collect_local_pii_hints_for_staged_profile`] never rediscovers
    /// unrelated host auth profiles on API-key-only Codex or AGY runs (`[R15-SC-M3 / R15-SC-L1]`).
    pub fn staged_auth_profile(&self) -> StagedAuthProfile<'_> {
        StagedAuthProfile::Staged {
            codex_auth_json: self.staged_codex_auth_json(),
            agy_hints: self.staged_agy_auth_hints(),
            include_claude_profile: self.prepared_for_claude_profile,
        }
    }

    /// Atomically writes `config.toml` (`0o600`) inside the isolated `codex_home/` strictly via
    /// the retained workspace root directory descriptor (`root_dir_file` -> `openat("codex_home",
    /// O_DIRECTORY | O_NOFOLLOW)` -> temp file `openat(O_CREAT | O_EXCL | O_NOFOLLOW)` + `0o600` +
    /// ACL clear/verify -> `renameat`), after re-verifying [`Self::verify_root_integrity`] so a
    /// substituted workspace pathname can never redirect the config rewrite (`[R15-SC-L2]`).
    pub fn write_codex_config_toml(&self, contents: &str) -> Result<()> {
        let codex_home = self.codex_home.as_deref().ok_or_else(|| {
            anyhow::anyhow!("CleanWorkspace was not prepared for Codex (codex_home is unset)")
        })?;
        self.verify_root_integrity()?;
        #[cfg(unix)]
        {
            let root_fd = self.root_fd()?;
            let (expected_dev, _) = self.root_dev_ino.ok_or_else(|| {
                anyhow::anyhow!(
                    "CleanWorkspace at {} is missing expected root (dev, ino)",
                    self.root.display()
                )
            })?;
            // SAFETY: `root_fd` is a verified open directory fd and `c"codex_home"` is NUL-terminated.
            let dir_fd = unsafe {
                libc::openat(
                    root_fd,
                    c"codex_home".as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if dir_fd < 0 {
                return Err(std::io::Error::last_os_error()).with_context(|| {
                    format!(
                        "open isolated codex_home via retained root fd at {}",
                        codex_home.display()
                    )
                });
            }
            // SAFETY: `dir_fd` was just returned by `openat` and is exclusively owned here.
            let dir_file = unsafe { fs::File::from_raw_fd(dir_fd) };
            // SAFETY: `geteuid()` has no preconditions and always succeeds.
            let euid = unsafe { libc::geteuid() };
            let meta = dir_file.metadata().with_context(|| {
                format!("fstat isolated codex_home at {}", codex_home.display())
            })?;
            if !meta.file_type().is_dir()
                || meta.dev() != expected_dev
                || meta.uid() != euid
                || (meta.mode() & 0o7777) != 0o700
                || meta.nlink() < 1
            {
                bail!(
                    "isolated codex_home at {} failed integrity verification (uid={}, euid={euid}, mode={:04o}, nlink={})",
                    codex_home.display(),
                    meta.uid(),
                    meta.mode() & 0o7777,
                    meta.nlink()
                );
            }
            #[cfg(target_os = "linux")]
            if let Some(expected_mnt_id) = self.root_mnt_id {
                let actual_mnt_id = linux_fd_mnt_id(dir_file.as_raw_fd()).with_context(|| {
                    format!(
                        "inspect Linux mount ID for isolated codex_home at {}",
                        codex_home.display()
                    )
                })?;
                if actual_mnt_id != Some(expected_mnt_id) {
                    bail!(
                        "isolated codex_home at {} crossed mount boundary (expected mnt_id={expected_mnt_id}, got {actual_mnt_id:?})",
                        codex_home.display()
                    );
                }
            }
            verify_no_unsafe_acl_on_fd(
                dir_file.as_raw_fd(),
                codex_home,
                "isolated codex_home",
                true,
            )
            .with_context(|| {
                format!(
                    "verify isolated codex_home ACL/mount at {}",
                    codex_home.display()
                )
            })?;
            write_private_file_atomic_at_fd(
                dir_file.as_raw_fd(),
                c"config.toml",
                &codex_home.join("config.toml"),
                contents.as_bytes(),
            )
            .context("atomically update minimal Codex config.toml via retained workspace fd")
        }
        #[cfg(not(unix))]
        {
            let _ = (codex_home, contents);
            Err(anyhow::Error::new(
                unsupported_non_unix_private_staging_error(),
            ))
        }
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
        #[cfg(unix)]
        if let Some(ref root_file) = self.root_dir_file {
            let _ = open_or_create_private_dir_at_fd(root_file.as_raw_fd(), c"tmp", &dir);
            return dir;
        }
        #[cfg(not(unix))]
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

impl Drop for CleanWorkspace {
    fn drop(&mut self) {
        if let Some(ref mut hints) = self.staged_agy_auth_hints {
            for hint in hints.iter_mut() {
                hint.zeroize();
            }
            hints.clear();
        }
        if self.keep_on_drop {
            return;
        }
        #[cfg(unix)]
        {
            if let Some(root_file) = self.root_dir_file.as_ref() {
                let root_fd = root_file.as_raw_fd();
                let expected_root_dev = self.root_dev_ino.map(|(dev, _)| dev).or_else(|| {
                    let mut st: libc::stat = unsafe { std::mem::zeroed() };
                    let rc = unsafe { libc::fstat(root_fd, &mut st) };
                    (rc == 0).then_some(st.st_dev as u64)
                });
                if let Some(root_dev) = expected_root_dev {
                    let anchor = UnixMountAnchor {
                        root_dev,
                        #[cfg(target_os = "linux")]
                        root_mnt_id: self
                            .root_mnt_id
                            .or_else(|| linux_fd_mnt_id(root_fd).ok().flatten()),
                        #[cfg(target_os = "linux")]
                        open_strategy: self.linux_open_strategy,
                    };
                    // Descriptor-relative cleanup anchored at the original `root_dir_file` with strict
                    // mount-boundary enforcement:
                    // 1. Unlink `fake_home/Library/Keychains` symlink first strictly via `openat`/`unlinkat`.
                    unlink_keychains_symlink_at(root_fd, anchor);
                    // 2. Iteratively wipe bounded non-sparse staged credential files and unlink ALL
                    //    entries strictly under `root_dir_file` on the same mount at arbitrary depth.
                    if let Err(err) = best_effort_wipe_and_unlink_tree_at(root_fd, anchor) {
                        tracing::warn!(
                            root = %self.root.display(),
                            error = %err,
                            "CleanWorkspace cleanup encountered incomplete entries"
                        );
                    }
                } else {
                    tracing::warn!(
                        root = %self.root.display(),
                        "CleanWorkspace cleanup skipped: failed to determine root_dir_file st_dev"
                    );
                }
                // 3. Remove `self.root` ONLY IF `lstat(&self.root)` STILL matches the original
                //    `(root_dev, root_ino)` while `root_dir_file` remains open (preventing inode reuse).
                if let Some((expected_dev, expected_ino)) = self.root_dev_ino
                    && let Ok(lmeta) = fs::symlink_metadata(&self.root)
                    && !lmeta.file_type().is_symlink()
                    && lmeta.file_type().is_dir()
                    && lmeta.dev() == expected_dev
                    && lmeta.ino() == expected_ino
                {
                    if let Err(err) = fs::remove_dir(&self.root) {
                        tracing::warn!(
                            root = %self.root.display(),
                            error = %err,
                            "CleanWorkspace failed to remove empty workspace root directory"
                        );
                    }
                }
                return;
            }
        }
        #[cfg(not(unix))]
        {
            cleanup_workspace_root_non_unix(&self.root);
        }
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

fn select_isolated_temp_bases_from(candidates: &[PathBuf], home: Option<&Path>) -> Vec<PathBuf> {
    let mut bases = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if !cand.is_dir() {
            continue;
        }
        let inside_home = home.is_some_and(|home_dir| is_path_inside_home(cand, home_dir));
        if inside_home {
            continue;
        }
        if !bases.iter().any(|b| b == cand) {
            bases.push(cand.clone());
        }
    }
    bases
}

fn select_isolated_temp_bases() -> Vec<PathBuf> {
    let default_tmp = std::env::temp_dir();
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let mut candidates = Vec::with_capacity(2);
    // On Unix, prefer neutral `/tmp` first (eliminating macOS `/private/var/folders/<user-hash>/T/`
    // per-user temp hashes), then check `std::env::temp_dir()` — enforcing the canonical `$HOME`
    // containment check on EVERY candidate.
    #[cfg(unix)]
    {
        candidates.push(PathBuf::from("/tmp"));
    }
    candidates.push(default_tmp);
    select_isolated_temp_bases_from(&candidates, home.as_deref())
}

/// [R14-SC-M5] Fails closed with [`std::io::ErrorKind::Unsupported`] on non-Unix platforms
/// where owner-only POSIX permissions and descriptor ACL verification cannot be established
/// without inheriting default OS security descriptors.
#[cfg(any(not(unix), test))]
fn unsupported_non_unix_private_staging_error() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "private sandbox directory and credential staging require Unix owner-only permissions and ACL verification",
    )
}

struct IsolatedRoot {
    root: PathBuf,
    workdir: PathBuf,
    #[cfg(unix)]
    root_dir_file: Option<fs::File>,
    #[cfg(unix)]
    root_dev_ino: Option<(u64, u64)>,
    #[cfg(target_os = "linux")]
    root_mnt_id: Option<u64>,
    #[cfg(target_os = "linux")]
    linux_open_strategy: LinuxOpenStrategy,
}

fn create_isolated_root() -> Result<IsolatedRoot> {
    let bases = select_isolated_temp_bases();
    create_isolated_root_from_bases(&bases)
}

fn create_isolated_root_from_bases(bases: &[PathBuf]) -> Result<IsolatedRoot> {
    #[cfg(not(unix))]
    {
        let _ = bases;
        Err(anyhow::Error::new(
            unsupported_non_unix_private_staging_error(),
        ))
    }
    #[cfg(unix)]
    {
        if bases.is_empty() {
            bail!(
                "no isolated temporary base directory outside $HOME is available for CleanWorkspace (refusing to create sandbox inside personal home directory)"
            );
        }
        let mut last_err: Option<anyhow::Error> = None;

        for base_tmp in bases {
            let parent_dir = match open_verified_parent_dir_no_acl(base_tmp, "isolated sandbox root")
            {
                Ok(dir) => dir,
                Err(err) => {
                    last_err = Some(anyhow::Error::new(err).context(format!(
                        "verify isolated sandbox temp base at {}",
                        base_tmp.display()
                    )));
                    continue;
                }
            };
            for _ in 0..16 {
                let suffix = random_hex(8);
                let root_name = format!("w-{suffix}");
                let root_c = CString::new(root_name.as_bytes()).expect("hex suffix has no NUL");
                let root = base_tmp.join(&root_name);
                match create_private_dir_at_fd(parent_dir.as_raw_fd(), &root_c, &root) {
                    Ok(root_dir_file) => {
                        let meta = match root_dir_file.metadata() {
                            Ok(m) if m.file_type().is_dir() => m,
                            Ok(_) => {
                                drop(root_dir_file);
                                unsafe {
                                    libc::unlinkat(
                                        parent_dir.as_raw_fd(),
                                        root_c.as_ptr(),
                                        libc::AT_REMOVEDIR,
                                    );
                                }
                                bail!(
                                    "isolated sandbox root {} is not a directory",
                                    root.display()
                                );
                            }
                            Err(err) => {
                                drop(root_dir_file);
                                unsafe {
                                    libc::unlinkat(
                                        parent_dir.as_raw_fd(),
                                        root_c.as_ptr(),
                                        libc::AT_REMOVEDIR,
                                    );
                                }
                                return Err(err).with_context(|| {
                                    format!("fstat isolated sandbox root at {}", root.display())
                                });
                            }
                        };
                        let dev_ino = (meta.dev(), meta.ino());
                        #[cfg(target_os = "linux")]
                        let root_mnt_id = linux_fd_mnt_id(root_dir_file.as_raw_fd()).ok().flatten();

                        // Create `workdir` directly relative to the retained `root_dir_file` fd
                        // (zero pathname reopens between root creation and staging, `[R14-SC-H3]`).
                        let workdir = root.join("workdir");
                        if let Err(err) = create_private_dir_at_fd(
                            root_dir_file.as_raw_fd(),
                            c"workdir",
                            &workdir,
                        ) {
                            let (expected_dev, expected_ino) = dev_ino;
                            let anchor = UnixMountAnchor {
                                root_dev: expected_dev,
                                #[cfg(target_os = "linux")]
                                root_mnt_id,
                                #[cfg(target_os = "linux")]
                                open_strategy: LinuxOpenStrategy::Openat2,
                            };
                            let _ = best_effort_wipe_and_unlink_tree_at(
                                root_dir_file.as_raw_fd(),
                                anchor,
                            );
                            let mut st: libc::stat = unsafe { std::mem::zeroed() };
                            if unsafe {
                                libc::fstatat(
                                    parent_dir.as_raw_fd(),
                                    root_c.as_ptr(),
                                    &mut st,
                                    libc::AT_SYMLINK_NOFOLLOW,
                                )
                            } == 0
                                && (st.st_mode & libc::S_IFMT) == libc::S_IFDIR
                                && st.st_dev as u64 == expected_dev
                                && st.st_ino as u64 == expected_ino
                            {
                                unsafe {
                                    libc::unlinkat(
                                        parent_dir.as_raw_fd(),
                                        root_c.as_ptr(),
                                        libc::AT_REMOVEDIR,
                                    );
                                }
                            }
                            return Err(err).with_context(|| {
                                format!("create clean workdir at {}", workdir.display())
                            });
                        }

                        // [R8-SC-M8 / R9-SC-L1] On Linux, probe the mount-safe cleanup mechanism
                        // (`openat2`, or mount-ID-verified `openat`/`statx(STATX_MNT_ID)` when a
                        // kernel/seccomp filter returns `ENOSYS` or `EPERM` for `openat2`) on the
                        // empty workspace BEFORE returning so callers (`prepare_codex`,
                        // `prepare_claude`, `prepare_agy`) NEVER stage credentials into a directory
                        // that `Drop` would refuse to descend into and remove.
                        #[cfg(target_os = "linux")]
                        let linux_open_strategy = match probe_linux_cleanup_viability(
                            root_dir_file.as_raw_fd(),
                            dev_ino.0,
                            root_mnt_id,
                        ) {
                            Ok(strategy) => strategy,
                            Err(err) => {
                                let (expected_dev, expected_ino) = dev_ino;
                                let _ = unsafe {
                                    libc::unlinkat(
                                        root_dir_file.as_raw_fd(),
                                        c"workdir".as_ptr(),
                                        libc::AT_REMOVEDIR,
                                    )
                                };
                                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                                if unsafe {
                                    libc::fstatat(
                                        parent_dir.as_raw_fd(),
                                        root_c.as_ptr(),
                                        &mut st,
                                        libc::AT_SYMLINK_NOFOLLOW,
                                    )
                                } == 0
                                    && (st.st_mode & libc::S_IFMT) == libc::S_IFDIR
                                    && st.st_dev as u64 == expected_dev
                                    && st.st_ino as u64 == expected_ino
                                {
                                    unsafe {
                                        libc::unlinkat(
                                            parent_dir.as_raw_fd(),
                                            root_c.as_ptr(),
                                            libc::AT_REMOVEDIR,
                                        );
                                    }
                                }
                                last_err = Some(anyhow::Error::new(err).context(format!(
                                    "Linux mount-safe workspace cleanup probe failed on {} (refusing to stage credentials without working openat2 or statx STATX_MNT_ID)",
                                    root.display()
                                )));
                                break;
                            }
                        };

                        return Ok(IsolatedRoot {
                            root,
                            workdir,
                            root_dir_file: Some(root_dir_file),
                            root_dev_ino: Some(dev_ino),
                            #[cfg(target_os = "linux")]
                            root_mnt_id,
                            #[cfg(target_os = "linux")]
                            linux_open_strategy,
                        });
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
}

/// Normalizes 32-bit sign-extended Linux `statfs::f_type` values to an unsigned 64-bit magic
/// constant (`[R14-SC-M4]`).
#[cfg(any(target_os = "linux", test))]
fn normalize_linux_statfs_magic(f_type: i64) -> u64 {
    let raw = f_type as u64;
    if (raw >> 32) == 0xFFFF_FFFF {
        raw & 0xFFFF_FFFF
    } else {
        raw
    }
}

/// [R14-SC-M4] Strict positive allowlist of local POSIX-enforcing Linux filesystems safe for
/// isolated workspace and credential staging. Rejects network, FUSE, and non-POSIX filesystems
/// (CIFS/SMB/SMB2, NFS, FUSE/SSHFS, VFAT/MSDOS, NTFS, EXFAT, 9P, etc.) fail-closed.
#[cfg(any(target_os = "linux", test))]
fn is_linux_trusted_local_posix_fs(f_type: i64) -> bool {
    const EXT2_3_4_SUPER_MAGIC: u64 = 0x0000_EF53;
    const TMPFS_MAGIC: u64 = 0x0102_1994;
    const XFS_SUPER_MAGIC: u64 = 0x5846_5342;
    const BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
    const OVERLAYFS_SUPER_MAGIC: u64 = 0x794C_7630;
    const ZFS_SUPER_MAGIC: u64 = 0x2FC1_2FC1;
    const F2FS_SUPER_MAGIC: u64 = 0xF2F5_2010;
    const RAMFS_MAGIC: u64 = 0x8584_58F6;
    const BCACHEFS_SUPER_MAGIC: u64 = 0xCA45_1A4E;
    const ECRYPTFS_SUPER_MAGIC: u64 = 0x0000_F15F;
    const JFS_SUPER_MAGIC: u64 = 0x3153_464A;
    const REISERFS_SUPER_MAGIC: u64 = 0x5265_4973;

    matches!(
        normalize_linux_statfs_magic(f_type),
        EXT2_3_4_SUPER_MAGIC
            | TMPFS_MAGIC
            | XFS_SUPER_MAGIC
            | BTRFS_SUPER_MAGIC
            | OVERLAYFS_SUPER_MAGIC
            | ZFS_SUPER_MAGIC
            | F2FS_SUPER_MAGIC
            | RAMFS_MAGIC
            | BCACHEFS_SUPER_MAGIC
            | ECRYPTFS_SUPER_MAGIC
            | JFS_SUPER_MAGIC
            | REISERFS_SUPER_MAGIC
    )
}

/// macOS `<sys/mount.h>` `MNT_LOCAL` (`0x0000_1000`).
#[cfg(any(target_os = "macos", test))]
const MACOS_MNT_LOCAL: u32 = 0x0000_1000;
/// macOS `<sys/mount.h>` `MNT_IGNORE_OWNERSHIP` / `MNT_UNKNOWNPERMISSIONS` (`0x0020_0000`).
#[cfg(any(target_os = "macos", test))]
const MACOS_MNT_IGNORE_OWNERSHIP: u32 = 0x0020_0000;

/// [R14-SC-M4] Verifies a macOS mount enforces local POSIX ownership and permissions:
/// `MNT_LOCAL` must be set, `MNT_IGNORE_OWNERSHIP` must be clear, and non-POSIX / network /
/// FUSE filesystem types (`msdos`, `exfat`, `ntfs`, `smbfs`, `nfs`, `afpfs`, `macfuse`,
/// `osxfuse`, `fusefs`, etc.) are rejected fail-closed.
#[cfg(any(target_os = "macos", test))]
fn is_macos_trusted_local_posix_mount(f_flags: u32, fstypename: &str) -> bool {
    if (f_flags & MACOS_MNT_LOCAL) == 0 || (f_flags & MACOS_MNT_IGNORE_OWNERSHIP) != 0 {
        return false;
    }
    let lower = fstypename.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    !matches!(
        lower.as_str(),
        "msdos"
            | "exfat"
            | "ntfs"
            | "smbfs"
            | "nfs"
            | "afpfs"
            | "macfuse"
            | "osxfuse"
            | "fusefs"
            | "webdav"
            | "ftp"
            | "cifs"
            | "udf"
            | "cd9660"
    )
}

/// [R14-SC-H3] Ownership and write-protection policy for traversed strict ancestor directories:
/// must be owned by `euid` or `root` AND either non-group/world-writable (`mode & 0o022 == 0`)
/// or sticky (`mode & 0o1000 != 0`).
#[cfg(any(unix, test))]
fn is_trusted_ancestor_dir_owner_and_mode(uid: u32, euid: u32, mode: u32) -> bool {
    let perms = mode & 0o7777;
    let trusted_owner = uid == euid || uid == 0;
    let protected_write = (perms & 0o022 == 0) || (perms & 0o1000 != 0);
    trusted_owner && protected_write
}

/// [R14-SC-H3] Ownership and write-protection policy for the final parent directory hosting a
/// private workspace root or private file/subdir: must be EITHER owner-only writable
/// (`uid == euid && mode & 0o022 == 0`) OR sticky and owned by `euid` or `root`
/// (`mode & 0o1000 != 0 && (uid == euid || uid == 0)`).
#[cfg(any(unix, test))]
fn is_trusted_parent_dir_owner_and_mode(uid: u32, euid: u32, mode: u32) -> bool {
    let perms = mode & 0o7777;
    let owner_only_writable = uid == euid && (perms & 0o022 == 0);
    let sticky_trusted_owner = (perms & 0o1000 != 0) && (uid == euid || uid == 0);
    owner_only_writable || sticky_trusted_owner
}

/// [R14-SC-H3] Parses a raw Linux `system.posix_acl_access` extended attribute and returns `true`
/// if any non-owner entry (`ACL_USER`, `ACL_GROUP_OBJ`, `ACL_GROUP`, `ACL_OTHER`) has effective
/// write permission (`ACL_WRITE = 0x02`), or if the xattr payload is malformed/unrecognized.
#[cfg(any(target_os = "linux", test))]
fn linux_posix_acl_grants_non_owner_write(raw: &[u8]) -> bool {
    const POSIX_ACL_XATTR_VERSION: u32 = 0x0002;
    const ACL_USER_OBJ: u16 = 0x01;
    const ACL_USER: u16 = 0x02;
    const ACL_GROUP_OBJ: u16 = 0x04;
    const ACL_GROUP: u16 = 0x08;
    const ACL_MASK: u16 = 0x10;
    const ACL_OTHER: u16 = 0x20;
    const ACL_WRITE: u16 = 0x02;

    if raw.len() < 4 || !(raw.len() - 4).is_multiple_of(8) {
        return true;
    }
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if version != POSIX_ACL_XATTR_VERSION {
        return true;
    }
    let mut mask: Option<u16> = None;
    let mut entries = Vec::new();
    for chunk in raw[4..].chunks_exact(8) {
        let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
        let perm = u16::from_le_bytes([chunk[2], chunk[3]]);
        if tag == ACL_MASK {
            mask = Some(perm);
        }
        entries.push((tag, perm));
    }
    for (tag, perm) in entries {
        match tag {
            ACL_USER_OBJ | ACL_MASK => {}
            ACL_OTHER => {
                if (perm & ACL_WRITE) != 0 {
                    return true;
                }
            }
            ACL_USER | ACL_GROUP_OBJ | ACL_GROUP => {
                let effective = match mask {
                    Some(m) => perm & m,
                    None => perm,
                };
                if (effective & ACL_WRITE) != 0 {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

/// [R14-SC-M4] Verifies that `fd` resides on a trusted local POSIX-enforcing macOS mount
/// (`MNT_LOCAL` set, `MNT_IGNORE_OWNERSHIP` clear, non-POSIX/network/FUSE fstypes rejected).
#[cfg(target_os = "macos")]
fn verify_trusted_local_posix_fs_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<()> {
    let mut stfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open descriptor and `stfs` points to valid writable storage.
    if unsafe { libc::fstatfs(fd, &mut stfs) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect macOS mount flags/type for {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    // SAFETY: `stfs.f_fstypename` is a fixed-size initialized C char array.
    let raw_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            stfs.f_fstypename.as_ptr().cast::<u8>(),
            stfs.f_fstypename.len(),
        )
    };
    let nul_pos = raw_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(raw_bytes.len());
    let fstype = std::str::from_utf8(&raw_bytes[..nul_pos]).unwrap_or("");
    if !is_macos_trusted_local_posix_mount(stfs.f_flags, fstype) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing {label} on untrusted or non-POSIX macOS mount (fstype={fstype:?}, f_flags=0x{:x}) at {}",
                stfs.f_flags,
                display_path.display()
            ),
        ));
    }
    Ok(())
}

/// [R14-SC-M4] Verifies that `fd` resides on a strictly allowlisted local POSIX-enforcing Linux
/// filesystem (`EXT2/3/4`, `TMPFS`, `XFS`, `BTRFS`, `OVERLAYFS`, `ZFS`, `F2FS`, `RAMFS`,
/// `BCACHEFS`, `ECRYPTFS`, `JFS`, `REISERFS`).
#[cfg(target_os = "linux")]
fn verify_trusted_local_posix_fs_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<()> {
    let mut stfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is a valid open descriptor and `stfs` points to valid writable storage.
    if unsafe { libc::fstatfs(fd, &mut stfs) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect filesystem type for {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    if !is_linux_trusted_local_posix_fs(stfs.f_type as i64) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing {label} on untrusted or non-local POSIX filesystem (f_type=0x{:x}) at {}",
                normalize_linux_statfs_magic(stfs.f_type as i64),
                display_path.display()
            ),
        ));
    }
    Ok(())
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn verify_trusted_local_posix_fs_on_fd(
    _fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "local POSIX mount trust verification is unsupported on this Unix target for {label} at {}",
            display_path.display()
        ),
    ))
}

#[cfg(target_os = "macos")]
struct MacosAclGuard(*mut libc::c_void);

#[cfg(target_os = "macos")]
impl Drop for MacosAclGuard {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn acl_free(obj_p: *mut libc::c_void) -> libc::c_int;
        }
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned non-null by `acl_get_fd_np` or `acl_init`.
            unsafe {
                let _ = acl_free(self.0);
            }
        }
    }
}

/// [R13-SC-M1] On macOS, inspects `ACL_TYPE_EXTENDED` (`0x100`) on an open file/directory
/// descriptor via `acl_get_fd_np`.
#[cfg(target_os = "macos")]
fn fd_has_extended_acl_macos(
    fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<bool> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    const ACL_FIRST_ENTRY: libc::c_int = 0;

    type AclT = *mut libc::c_void;
    type AclEntryT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_get_fd_np(fd: libc::c_int, acl_type: libc::c_int) -> AclT;
        fn acl_get_entry(
            acl: AclT,
            entry_id: libc::c_int,
            entry_p: *mut AclEntryT,
        ) -> libc::c_int;
    }

    // SAFETY: `fd` is a valid open file descriptor.
    let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
    if acl.is_null() {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENOENT | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(false);
        }
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect extended ACL on {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    let _guard = MacosAclGuard(acl);
    let mut entry: AclEntryT = std::ptr::null_mut();
    // SAFETY: `acl` is a non-null `acl_t` returned by `acl_get_fd_np`; freed by `_guard`.
    let rc = unsafe { acl_get_entry(acl, ACL_FIRST_ENTRY, &mut entry) };
    if rc == 0 {
        Ok(true)
    } else if rc == -1 {
        Ok(false)
    } else {
        Err(std::io::Error::other(format!(
            "unexpected macOS acl_get_entry return value {rc} on {label} at {}",
            display_path.display()
        )))
    }
}

/// [R14-SC-H3] Inspects an ancestor directory's extended macOS ACL: tolerates pure DENY ACEs
/// (such as macOS `/Users/<user>`'s standard `group:everyone deny delete`) and read-only ALLOW
/// ACEs, while failing closed on ANY ALLOW ACE granting write/mutation/admin rights or any
/// unrecognized ACE tag.
#[cfg(target_os = "macos")]
fn verify_no_unsafe_ancestor_acl_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<()> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    const ACL_FIRST_ENTRY: libc::c_int = 0;
    const ACL_NEXT_ENTRY: libc::c_int = -1;
    const ACL_EXTENDED_ALLOW: libc::c_uint = 1;
    const ACL_EXTENDED_DENY: libc::c_uint = 2;
    // macOS `<sys/acl.h>`: `ACL_READ_DATA`, `ACL_EXECUTE`, `ACL_READ_ATTRIBUTES`,
    // `ACL_READ_EXTATTRIBUTES`, `ACL_READ_SECURITY`, `ACL_SYNCHRONIZE`.
    const ACL_READ_ONLY_PERMS_MASK: u64 =
        (1 << 1) | (1 << 3) | (1 << 7) | (1 << 9) | (1 << 11) | (1 << 20);

    type AclT = *mut libc::c_void;
    type AclEntryT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_get_fd_np(fd: libc::c_int, acl_type: libc::c_int) -> AclT;
        fn acl_get_entry(
            acl: AclT,
            entry_id: libc::c_int,
            entry_p: *mut AclEntryT,
        ) -> libc::c_int;
        fn acl_get_tag_type(entry_d: AclEntryT, tag_type_p: *mut libc::c_uint) -> libc::c_int;
        fn acl_get_permset_mask_np(entry_d: AclEntryT, mask_p: *mut u64) -> libc::c_int;
    }

    verify_trusted_local_posix_fs_on_fd(fd, display_path, label)?;

    // SAFETY: `fd` is a valid open file descriptor.
    let acl = unsafe { acl_get_fd_np(fd, ACL_TYPE_EXTENDED) };
    if acl.is_null() {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENOENT | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(());
        }
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect extended ACL on {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    let _guard = MacosAclGuard(acl);
    let mut entry: AclEntryT = std::ptr::null_mut();
    let mut entry_id = ACL_FIRST_ENTRY;
    loop {
        // SAFETY: `acl` is a valid non-null `acl_t` and `entry` is a valid out-pointer.
        let rc = unsafe { acl_get_entry(acl, entry_id, &mut entry) };
        if rc == -1 {
            return Ok(());
        }
        if rc != 0 {
            return Err(std::io::Error::other(format!(
                "unexpected macOS acl_get_entry return value {rc} on {label} at {}",
                display_path.display()
            )));
        }
        let mut tag: libc::c_uint = 0;
        // SAFETY: `entry` was returned by `acl_get_entry` and `tag` is valid writable memory.
        if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 {
            let err = std::io::Error::last_os_error();
            return Err(std::io::Error::new(
                err.kind(),
                format!(
                    "failed to inspect macOS ACL entry tag on {label} at {}: {err}",
                    display_path.display()
                ),
            ));
        }
        if tag == ACL_EXTENDED_DENY {
            entry_id = ACL_NEXT_ENTRY;
            continue;
        }
        if tag == ACL_EXTENDED_ALLOW {
            let mut perm_mask: u64 = 0;
            // SAFETY: `entry` was returned by `acl_get_entry` and `perm_mask` is writable.
            if unsafe { acl_get_permset_mask_np(entry, &mut perm_mask) } != 0 {
                let err = std::io::Error::last_os_error();
                return Err(std::io::Error::new(
                    err.kind(),
                    format!(
                        "failed to inspect macOS ACL permission mask on {label} at {}: {err}",
                        display_path.display()
                    ),
                ));
            }
            if (perm_mask & !ACL_READ_ONLY_PERMS_MASK) != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!(
                        "refusing unsafe write-granting extended ACL on {label} at {}",
                        display_path.display()
                    ),
                ));
            }
            entry_id = ACL_NEXT_ENTRY;
            continue;
        }
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing unrecognized extended ACL tag ({tag}) on {label} at {}",
                display_path.display()
            ),
        ));
    }
}

/// [R13-SC-M1 / R14-SC-M4] Rejects untrusted mounts and any unsafe extended ACL on an open macOS
/// descriptor.
#[cfg(target_os = "macos")]
fn verify_no_unsafe_acl_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> std::io::Result<()> {
    verify_trusted_local_posix_fs_on_fd(fd, display_path, label)?;
    if fd_has_extended_acl_macos(fd, display_path, label)? {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing unsafe extended ACL on {label} at {}",
                display_path.display()
            ),
        ));
    }
    Ok(())
}

/// [R13-SC-M1 / R14-SC-M4] On macOS, verifies mount trust, strips any inherited extended ACL
/// (`ACL_TYPE_EXTENDED`) from a newly created private directory/file descriptor BEFORE secret
/// material is written, and re-verifies no extended ACL entries remain.
#[cfg(target_os = "macos")]
fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> std::io::Result<()> {
    const ACL_TYPE_EXTENDED: libc::c_int = 0x0000_0100;
    type AclT = *mut libc::c_void;

    unsafe extern "C" {
        fn acl_set_fd_np(fd: libc::c_int, acl: AclT, acl_type: libc::c_int) -> libc::c_int;
        fn acl_init(count: libc::c_int) -> AclT;
    }

    verify_trusted_local_posix_fs_on_fd(fd, display_path, label)?;

    if !fd_has_extended_acl_macos(fd, display_path, label)? {
        return Ok(());
    }

    // SAFETY: `acl_init(0)` allocates an empty ACL object freed unconditionally by `_guard`.
    let empty_acl = unsafe { acl_init(0) };
    if empty_acl.is_null() {
        let err = std::io::Error::last_os_error();
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to allocate empty extended ACL for {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    let _guard = MacosAclGuard(empty_acl);
    // SAFETY: `fd` is a valid open file descriptor and `empty_acl` is a valid `acl_t`.
    if unsafe { acl_set_fd_np(fd, empty_acl, ACL_TYPE_EXTENDED) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to clear inherited extended ACL on {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }

    verify_no_unsafe_acl_on_fd(fd, display_path, label, is_dir)
}

/// [R14-SC-H3 / R14-SC-M4] On Linux, verifies the traversed strict ancestor resides on an
/// allowlisted local POSIX filesystem and carries no NFSv4 ACL or write-granting POSIX access ACL.
#[cfg(target_os = "linux")]
fn verify_no_unsafe_ancestor_acl_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<()> {
    verify_trusted_local_posix_fs_on_fd(fd, display_path, label)?;

    // Reject any NFSv4 ACL xattr unconditionally.
    // SAFETY: `fd` is a valid open fd, xattr name is NUL-terminated, NULL/0 queries size.
    let nfs4_rc =
        unsafe { libc::fgetxattr(fd, c"system.nfs4_acl".as_ptr(), std::ptr::null_mut(), 0) };
    if nfs4_rc >= 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing unsafe NFSv4 ACL on {label} at {}",
                display_path.display()
            ),
        ));
    }
    let nfs4_err = std::io::Error::last_os_error();
    if !matches!(
        nfs4_err.raw_os_error(),
        Some(libc::ENODATA | libc::ENOTSUP | libc::EOPNOTSUPP)
    ) {
        return Err(std::io::Error::new(
            nfs4_err.kind(),
            format!(
                "failed to inspect NFSv4 ACL on {label} at {}: {nfs4_err}",
                display_path.display()
            ),
        ));
    }

    // Inspect `system.posix_acl_access` and fail closed if any non-owner write bit is granted
    // or if the xattr cannot be read/parsed.
    let size = unsafe {
        libc::fgetxattr(
            fd,
            c"system.posix_acl_access".as_ptr(),
            std::ptr::null_mut(),
            0,
        )
    };
    if size < 0 {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENODATA | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(());
        }
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect POSIX access ACL on {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    let size = size as usize;
    if size == 0 {
        return Ok(());
    }
    if size > 65_536 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing oversized POSIX access ACL ({size} bytes) on {label} at {}",
                display_path.display()
            ),
        ));
    }
    let mut buf = vec![0u8; size];
    let n = unsafe {
        libc::fgetxattr(
            fd,
            c"system.posix_acl_access".as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            buf.len(),
        )
    };
    if n < 0 {
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENODATA | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(());
        }
        return Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to read POSIX access ACL on {label} at {}: {err}",
                display_path.display()
            ),
        ));
    }
    buf.truncate(n as usize);
    if linux_posix_acl_grants_non_owner_write(&buf) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing write-granting POSIX access ACL on {label} at {}",
                display_path.display()
            ),
        ));
    }
    Ok(())
}

/// [R13-SC-M1 / R14-SC-M4] On Linux, enforces the strict local POSIX filesystem allowlist
/// (rejecting CIFS/SMB/SMB2, NFS, FUSE, VFAT, NTFS, 9P, etc.) and rejects NFSv4 ACL xattrs
/// (`system.nfs4_acl`) and POSIX ACL xattrs (`system.posix_acl_access` and, on directories,
/// `system.posix_acl_default`) on an open descriptor.
#[cfg(target_os = "linux")]
fn verify_no_unsafe_acl_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> std::io::Result<()> {
    verify_trusted_local_posix_fs_on_fd(fd, display_path, label)?;

    let check_xattr = |xattr: &CStr, kind: &str| -> std::io::Result<()> {
        // SAFETY: `fd` is a valid open fd, `xattr` is NUL-terminated, NULL/0 queries size.
        let rc = unsafe { libc::fgetxattr(fd, xattr.as_ptr(), std::ptr::null_mut(), 0) };
        if rc >= 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "refusing unsafe {kind} ACL on {label} at {}",
                    display_path.display()
                ),
            ));
        }
        let err = std::io::Error::last_os_error();
        if matches!(
            err.raw_os_error(),
            Some(libc::ENODATA | libc::ENOTSUP | libc::EOPNOTSUPP)
        ) {
            return Ok(());
        }
        Err(std::io::Error::new(
            err.kind(),
            format!(
                "failed to inspect {kind} ACL on {label} at {}: {err}",
                display_path.display()
            ),
        ))
    };
    check_xattr(c"system.posix_acl_access", "POSIX access")?;
    if is_dir {
        check_xattr(c"system.posix_acl_default", "POSIX default")?;
    }
    check_xattr(c"system.nfs4_acl", "NFSv4")?;
    Ok(())
}

/// [R13-SC-M1 / R14-SC-M4] On Linux, verifies local POSIX filesystem trust, removes any inherited
/// POSIX ACL xattrs on a newly created descriptor, and re-verifies no POSIX/NFSv4 ACLs remain.
#[cfg(target_os = "linux")]
fn clear_and_verify_no_unsafe_acl_on_fd(
    fd: RawFd,
    display_path: &Path,
    label: &str,
    is_dir: bool,
) -> std::io::Result<()> {
    verify_trusted_local_posix_fs_on_fd(fd, display_path, label)?;

    let remove_xattr = |xattr: &CStr, kind: &str| -> std::io::Result<()> {
        // SAFETY: `fd` is a valid open fd and `xattr` is NUL-terminated.
        let rc = unsafe { libc::fremovexattr(fd, xattr.as_ptr()) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if !matches!(
                err.raw_os_error(),
                Some(libc::ENODATA | libc::ENOTSUP | libc::EOPNOTSUPP)
            ) {
                return Err(std::io::Error::new(
                    err.kind(),
                    format!(
                        "failed to clear {kind} ACL on {label} at {}: {err}",
                        display_path.display()
                    ),
                ));
            }
        }
        Ok(())
    };
    remove_xattr(c"system.posix_acl_access", "POSIX access")?;
    if is_dir {
        remove_xattr(c"system.posix_acl_default", "POSIX default")?;
    }
    verify_no_unsafe_acl_on_fd(fd, display_path, label, is_dir)
}

/// [R13-SC-M1] Fail closed with `ErrorKind::Unsupported` on Unix targets without explicit ACL
/// inspection/clearing support.
#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn verify_no_unsafe_ancestor_acl_on_fd(
    _fd: RawFd,
    display_path: &Path,
    label: &str,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "ancestor extended ACL inspection is unsupported on this Unix target for {label} at {}",
            display_path.display()
        ),
    ))
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn verify_no_unsafe_acl_on_fd(
    _fd: RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "extended ACL inspection is unsupported on this Unix target for {label} at {}",
            display_path.display()
        ),
    ))
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
fn clear_and_verify_no_unsafe_acl_on_fd(
    _fd: RawFd,
    display_path: &Path,
    label: &str,
    _is_dir: bool,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "extended ACL clearing/verification is unsupported on this Unix target for {label} at {}",
            display_path.display()
        ),
    ))
}

#[cfg(unix)]
fn split_parent_and_child_cstr(
    path: &Path,
    label: &str,
) -> std::io::Result<(PathBuf, CString)> {
    let file_name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{label} path {} has no final component", path.display()),
        )
    })?;
    let child_c = CString::new(file_name.as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{label} filename contains NUL byte: {}", path.display()),
        )
    })?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    Ok((parent, child_c))
}

#[cfg(unix)]
const MAX_SANDBOX_ANCESTOR_SYMLINKS: usize = 16;

#[cfg(unix)]
enum SandboxPathWalkComp {
    Parent,
    Normal(OsString),
}

#[cfg(unix)]
fn push_sandbox_walk_comps_back(path: &Path, queue: &mut VecDeque<SandboxPathWalkComp>) {
    use std::path::Component;
    for comp in path.components() {
        match comp {
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            Component::ParentDir => queue.push_back(SandboxPathWalkComp::Parent),
            Component::Normal(seg) => queue.push_back(SandboxPathWalkComp::Normal(seg.to_os_string())),
        }
    }
}

#[cfg(unix)]
fn push_sandbox_walk_comps_front(path: &Path, queue: &mut VecDeque<SandboxPathWalkComp>) {
    use std::path::Component;
    let mut comps = Vec::new();
    for comp in path.components() {
        match comp {
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
            Component::ParentDir => comps.push(SandboxPathWalkComp::Parent),
            Component::Normal(seg) => comps.push(SandboxPathWalkComp::Normal(seg.to_os_string())),
        }
    }
    for comp in comps.into_iter().rev() {
        queue.push_front(comp);
    }
}

#[cfg(unix)]
fn readlinkat_os_string_sandbox(
    dirfd: RawFd,
    name: &CStr,
    display_path: &Path,
) -> std::io::Result<OsString> {
    let mut cap = 256usize;
    loop {
        let mut buf = vec![0u8; cap];
        // SAFETY: `dirfd` is open, `name` is NUL-terminated, and `buf` has `cap` writable bytes.
        let n = unsafe {
            libc::readlinkat(
                dirfd,
                name.as_ptr(),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if n < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return Ok(OsString::from_vec(buf));
        }
        if cap >= 65_536 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "ancestor symlink target at {} exceeds 64 KiB",
                    display_path.display()
                ),
            ));
        }
        cap *= 2;
    }
}

#[cfg(unix)]
fn verify_ancestor_dir_safe(
    dir_file: &fs::File,
    ancestor: &Path,
    euid: libc::uid_t,
    label: &str,
) -> std::io::Result<()> {
    let meta = dir_file.metadata()?;
    if !meta.file_type().is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "ancestor path {} for {label} is not a directory",
                ancestor.display()
            ),
        ));
    }
    let uid = meta.uid();
    let mode = meta.mode() & 0o7777;
    if !is_trusted_ancestor_dir_owner_and_mode(uid, euid, mode) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing {label} under replaceable or untrusted ancestor directory {} (uid={uid}, euid={euid}, mode={mode:04o}; requires owned by current user or root and non-group/world-writable or sticky)",
                ancestor.display()
            ),
        ));
    }
    verify_no_unsafe_ancestor_acl_on_fd(
        dir_file.as_raw_fd(),
        ancestor,
        &format!("ancestor directory of {label}"),
    )
}

#[cfg(unix)]
fn verify_final_parent_dir_safe(
    dir_file: &fs::File,
    parent: &Path,
    euid: libc::uid_t,
    label: &str,
) -> std::io::Result<()> {
    let meta = dir_file.metadata()?;
    if !meta.file_type().is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "parent path {} for {label} is not a directory",
                parent.display()
            ),
        ));
    }
    let uid = meta.uid();
    let mode = meta.mode() & 0o7777;
    if !is_trusted_parent_dir_owner_and_mode(uid, euid, mode) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing {label} in replaceable or untrusted parent directory {} (uid={uid}, euid={euid}, mode={mode:04o}; requires owner-only writable or sticky directory owned by current user or root)",
                parent.display()
            ),
        ));
    }
    verify_no_unsafe_acl_on_fd(
        dir_file.as_raw_fd(),
        parent,
        &format!("parent directory of {label}"),
        true,
    )
}

#[cfg(unix)]
fn open_root_verified_dir_fd_sandbox(
    euid: libc::uid_t,
    is_final: bool,
    label: &str,
) -> std::io::Result<fs::File> {
    // SAFETY: static NUL-terminated path `"/"`.
    let fd = unsafe {
        libc::open(
            c"/".as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` was just returned by `libc::open` and is exclusively owned here.
    let root_file = unsafe { fs::File::from_raw_fd(fd) };
    if is_final {
        verify_final_parent_dir_safe(&root_file, Path::new("/"), euid, label)?;
    } else {
        verify_ancestor_dir_safe(&root_file, Path::new("/"), euid, label)?;
    }
    Ok(root_file)
}

/// [R13-SC-M1 / R14-SC-H3 / R14-SC-M4] Walks `parent` component-by-component from `/` using
/// `openat(cur_fd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` and verifies EVERY
/// traversed ancestor and the final parent directory for:
/// - trusted ownership (`uid == euid || uid == 0`),
/// - non-replaceable write protection (strict ancestors: `mode & 0o022 == 0 || sticky`; final
///   parent: owner-only writable or sticky owned by `euid`/`root`),
/// - trusted local POSIX mount (`MNT_LOCAL && !MNT_IGNORE_OWNERSHIP` + non-POSIX fstype rejection
///   on macOS; strict local POSIX filesystem allowlist on Linux), and
/// - absence of write-granting ancestor ACLs and ANY extended/POSIX/NFSv4 ACL on the final parent.
///
/// Follows trusted intermediate symlinks (owned by `root` or `euid` inside a protected directory)
/// and root-owned OS final symlinks inside root-owned non-group/world-writable directories (such
/// as macOS `/tmp -> private/tmp` and `/var -> private/var`), walking every symlink target
/// component through the exact same checks.
#[cfg(unix)]
fn open_verified_parent_dir_no_acl(parent: &Path, label: &str) -> std::io::Result<fs::File> {
    // SAFETY: `geteuid()` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };

    let effective = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let abs_parent = if effective.is_absolute() {
        effective.to_path_buf()
    } else {
        std::env::current_dir()?.join(effective)
    };

    let mut queue = VecDeque::new();
    push_sandbox_walk_comps_back(&abs_parent, &mut queue);

    let mut cur_file = open_root_verified_dir_fd_sandbox(euid, queue.is_empty(), label)?;
    let mut cur_path = PathBuf::from("/");
    let mut symlinks_followed = 0usize;

    while let Some(comp) = queue.pop_front() {
        let is_final = queue.is_empty();
        match comp {
            SandboxPathWalkComp::Parent => {
                let next_path = cur_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("/"));
                // SAFETY: `cur_file` is an open directory fd and `".."` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c"..".as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                let next_file = unsafe { fs::File::from_raw_fd(fd) };
                if is_final {
                    verify_final_parent_dir_safe(&next_file, &next_path, euid, label)?;
                } else {
                    verify_ancestor_dir_safe(&next_file, &next_path, euid, label)?;
                }
                cur_file = next_file;
                cur_path = next_path;
            }
            SandboxPathWalkComp::Normal(seg) => {
                let c_name = CString::new(seg.as_bytes()).map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "parent directory path for {label} contains NUL byte: {}",
                            effective.display()
                        ),
                    )
                })?;
                let next_path = cur_path.join(&seg);
                // SAFETY: `cur_file` is a verified open directory fd and `c_name` is NUL-terminated.
                let fd = unsafe {
                    libc::openat(
                        cur_file.as_raw_fd(),
                        c_name.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if fd >= 0 {
                    // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
                    let next_file = unsafe { fs::File::from_raw_fd(fd) };
                    if is_final {
                        verify_final_parent_dir_safe(&next_file, &next_path, euid, label)?;
                    } else {
                        verify_ancestor_dir_safe(&next_file, &next_path, euid, label)?;
                    }
                    cur_file = next_file;
                    cur_path = next_path;
                    continue;
                }

                let open_err = std::io::Error::last_os_error();
                if matches!(open_err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
                    let mut st: libc::stat = unsafe { std::mem::zeroed() };
                    let st_rc = unsafe {
                        libc::fstatat(
                            cur_file.as_raw_fd(),
                            c_name.as_ptr(),
                            &mut st,
                            libc::AT_SYMLINK_NOFOLLOW,
                        )
                    };
                    if st_rc == 0 && (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
                        let cur_meta = cur_file.metadata()?;
                        let cur_uid = cur_meta.uid();
                        let cur_mode = cur_meta.mode() & 0o7777;
                        if is_final {
                            // Allow ONLY root-owned OS symlinks inside a root-owned non-writable
                            // directory (e.g. macOS `/tmp -> private/tmp`), rejecting user-level
                            // symlinked parent directories.
                            let root_os_symlink =
                                cur_uid == 0 && (cur_mode & 0o022) == 0 && st.st_uid == 0;
                            if !root_os_symlink {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    format!(
                                        "refusing symlinked parent directory {} for {label}",
                                        next_path.display()
                                    ),
                                ));
                            }
                        } else {
                            if !is_trusted_ancestor_dir_owner_and_mode(cur_uid, euid, cur_mode) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    format!(
                                        "refusing ancestor symlink {} inside unprotected directory {} (uid={cur_uid}, euid={euid}, mode={cur_mode:04o}) for {label}",
                                        next_path.display(),
                                        cur_path.display()
                                    ),
                                ));
                            }
                            if st.st_uid != 0 && st.st_uid != euid {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    format!(
                                        "refusing untrusted ancestor symlink {} owned by uid {} (expected euid {euid} or root) for {label}",
                                        next_path.display(),
                                        st.st_uid
                                    ),
                                ));
                            }
                        }
                        symlinks_followed += 1;
                        if symlinks_followed > MAX_SANDBOX_ANCESTOR_SYMLINKS {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::PermissionDenied,
                                format!(
                                    "too many ancestor symlinks (> {MAX_SANDBOX_ANCESTOR_SYMLINKS}) while resolving parent directory {} for {label}",
                                    effective.display()
                                ),
                            ));
                        }
                        let link_target = readlinkat_os_string_sandbox(
                            cur_file.as_raw_fd(),
                            &c_name,
                            &next_path,
                        )?;
                        let target_bytes = link_target.as_bytes();
                        if target_bytes.is_empty() {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                format!(
                                    "ancestor symlink {} has empty target for {label}",
                                    next_path.display()
                                ),
                            ));
                        }
                        push_sandbox_walk_comps_front(Path::new(&link_target), &mut queue);
                        if target_bytes[0] == b'/' {
                            cur_file =
                                open_root_verified_dir_fd_sandbox(euid, queue.is_empty(), label)?;
                            cur_path = PathBuf::from("/");
                        } else if queue.is_empty() {
                            verify_final_parent_dir_safe(&cur_file, &cur_path, euid, label)?;
                        }
                        continue;
                    }
                }
                return Err(open_err);
            }
        }
    }

    Ok(cur_file)
}

/// [R13-SC-M1 / R14-SC-H3] Creates a `0o700` child directory relative to an already-verified open
/// parent directory descriptor (`mkdirat` + `openat(O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` +
/// `fchmod(0o700)` + `clear_and_verify_no_unsafe_acl_on_fd`) and RETURNS the retained directory
/// `File` descriptor so callers never need to reopen by pathname.
#[cfg(unix)]
fn create_private_dir_at_fd(
    parent_fd: RawFd,
    child_c: &CStr,
    display_path: &Path,
) -> std::io::Result<fs::File> {
    // SAFETY: `parent_fd` is a valid open directory fd and `child_c` is NUL-terminated.
    if unsafe { libc::mkdirat(parent_fd, child_c.as_ptr(), 0o700) } != 0 {
        return Err(std::io::Error::last_os_error());
    }

    // SAFETY: `parent_fd` is a valid open directory fd and `child_c` is NUL-terminated.
    let child_fd = unsafe {
        libc::openat(
            parent_fd,
            child_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if child_fd < 0 {
        let err = std::io::Error::last_os_error();
        // SAFETY: Best-effort removal of the empty directory we just created.
        unsafe {
            libc::unlinkat(parent_fd, child_c.as_ptr(), libc::AT_REMOVEDIR);
        }
        return Err(err);
    }
    // SAFETY: `child_fd` was just returned by `libc::openat` and is exclusively owned here.
    let dir_file = unsafe { fs::File::from_raw_fd(child_fd) };
    let euid = unsafe { libc::geteuid() };
    let harden_res: std::io::Result<()> = (|| {
        let meta = dir_file.metadata()?;
        if !meta.file_type().is_dir() {
            return Err(std::io::Error::other(format!(
                "created path {} is not a directory",
                display_path.display()
            )));
        }
        if meta.uid() != euid {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "created private directory {} has unexpected owner uid {} (expected {euid})",
                    display_path.display(),
                    meta.uid()
                ),
            ));
        }
        dir_file.set_permissions(fs::Permissions::from_mode(0o700))?;
        let post_meta = dir_file.metadata()?;
        if (post_meta.mode() & 0o7777) != 0o700 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "failed to enforce 0700 mode on private directory {} (got {:04o})",
                    display_path.display(),
                    post_meta.mode() & 0o7777
                ),
            ));
        }
        clear_and_verify_no_unsafe_acl_on_fd(
            dir_file.as_raw_fd(),
            display_path,
            "private directory",
            true,
        )?;
        Ok(())
    })();
    if let Err(err) = harden_res {
        drop(dir_file);
        // SAFETY: Best-effort removal of the newly created directory on hardening failure.
        unsafe {
            libc::unlinkat(parent_fd, child_c.as_ptr(), libc::AT_REMOVEDIR);
        }
        return Err(err);
    }
    Ok(dir_file)
}

/// Opens an existing `0o700` owner-only ACL-free same-device directory relative to `parent_fd`
/// via `openat(O_NOFOLLOW)`, or creates it via [`create_private_dir_at_fd`] if absent.
#[cfg(unix)]
fn open_or_create_private_dir_at_fd(
    parent_fd: RawFd,
    child_c: &CStr,
    display_path: &Path,
) -> std::io::Result<fs::File> {
    match create_private_dir_at_fd(parent_fd, child_c, display_path) {
        Ok(dir_file) => Ok(dir_file),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            // SAFETY: `parent_fd` is a valid open directory fd and `child_c` is NUL-terminated.
            let fd = unsafe {
                libc::openat(
                    parent_fd,
                    child_c.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: `fd` was just returned by `openat` and is exclusively owned here.
            let dir_file = unsafe { fs::File::from_raw_fd(fd) };
            let mut parent_st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(parent_fd, &mut parent_st) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let meta = dir_file.metadata()?;
            let euid = unsafe { libc::geteuid() };
            if !meta.file_type().is_dir()
                || meta.dev() != parent_st.st_dev as u64
                || meta.uid() != euid
                || (meta.mode() & 0o7777) != 0o700
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!(
                        "existing private directory {} failed ownership/mode/mount check (uid={}, euid={euid}, mode={:04o})",
                        display_path.display(),
                        meta.uid(),
                        meta.mode() & 0o7777
                    ),
                ));
            }
            verify_no_unsafe_acl_on_fd(
                dir_file.as_raw_fd(),
                display_path,
                "private directory",
                true,
            )?;
            Ok(dir_file)
        }
        Err(err) => Err(err),
    }
}

/// [R13-SC-M1 / R14-SC-H3] Atomically creates a `0o600` private regular file relative to an
/// already-verified open directory descriptor (`openat(O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC)`),
/// enforces `fchmod(0o600)` and `clear_and_verify_no_unsafe_acl_on_fd` BEFORE writing `bytes`,
/// and unlinks on any failure.
#[cfg(unix)]
fn write_private_file_at_fd(
    parent_fd: RawFd,
    child_c: &CStr,
    display_path: &Path,
    bytes: &[u8],
) -> Result<()> {
    // SAFETY: `parent_fd` is a verified ACL-free open directory fd, `child_c` is
    // NUL-terminated, and variadic `mode` is promoted to `libc::c_uint`.
    let fd = unsafe {
        libc::openat(
            parent_fd,
            child_c.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600 as libc::c_uint,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(err)
            .with_context(|| format!("create private file {}", display_path.display()));
    }
    // SAFETY: `fd` was just returned by `libc::openat` and is exclusively owned here.
    let mut file = unsafe { fs::File::from_raw_fd(fd) };
    let write_res: Result<()> = (|| {
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| format!("fchmod 0600 {}", display_path.display()))?;
        clear_and_verify_no_unsafe_acl_on_fd(
            file.as_raw_fd(),
            display_path,
            "private file",
            false,
        )
        .with_context(|| format!("verify/clear ACL on private file {}", display_path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("write private file {}", display_path.display()))?;
        file.flush()
            .with_context(|| format!("flush private file {}", display_path.display()))?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        // SAFETY: Best-effort cleanup of newly created private file on hardening/write error.
        unsafe {
            libc::unlinkat(parent_fd, child_c.as_ptr(), 0);
        }
        return Err(err);
    }
    Ok(())
}

/// [R15-SC-L2] Atomically replaces `child_c` inside an already-verified open directory descriptor
/// `parent_fd` by writing a unique `0o600` ACL-free temporary file via [`write_private_file_at_fd`]
/// (`openat(O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC)`) and renaming it into place with
/// `renameat(2)`, unlinking the temp file on any error.
#[cfg(unix)]
fn write_private_file_atomic_at_fd(
    parent_fd: RawFd,
    child_c: &CStr,
    display_path: &Path,
    bytes: &[u8],
) -> Result<()> {
    let parent_display = display_path.parent().unwrap_or_else(|| Path::new("."));
    let leaf_name = child_c.to_string_lossy();
    let mut last_exists_err: Option<anyhow::Error> = None;
    for _ in 0..8 {
        let tmp_name = format!(".{leaf_name}.tmp.{}", random_hex(12));
        let tmp_c = CString::new(tmp_name.as_bytes())
            .map_err(|_| anyhow::anyhow!("atomic temp filename contains NUL byte"))?;
        let tmp_display = parent_display.join(&tmp_name);
        match write_private_file_at_fd(parent_fd, &tmp_c, &tmp_display, bytes) {
            Ok(()) => {
                // SAFETY: `parent_fd` is an open verified directory fd and `tmp_c`/`child_c` are
                // NUL-terminated single-component filenames.
                let rc = unsafe {
                    libc::renameat(parent_fd, tmp_c.as_ptr(), parent_fd, child_c.as_ptr())
                };
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    // SAFETY: Best-effort cleanup of temp file after failed `renameat`.
                    unsafe {
                        libc::unlinkat(parent_fd, tmp_c.as_ptr(), 0);
                    }
                    return Err(err).with_context(|| {
                        format!(
                            "atomically rename temp private file into {}",
                            display_path.display()
                        )
                    });
                }
                return Ok(());
            }
            Err(err)
                if err
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists) =>
            {
                last_exists_err = Some(err);
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_exists_err.unwrap_or_else(|| {
        anyhow::anyhow!(
            "failed to allocate unique temp filename for {}",
            display_path.display()
        )
    }))
}

#[cfg(unix)]
fn symlink_at_dir_fd_if_missing(
    dir_fd: RawFd,
    link_name: &CStr,
    target: &Path,
) -> std::io::Result<()> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is a valid open directory fd and `link_name` is NUL-terminated.
    let rc = unsafe {
        libc::fstatat(
            dir_fd,
            link_name.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc == 0 {
        return Ok(());
    }
    let stat_err = std::io::Error::last_os_error();
    if stat_err.raw_os_error() != Some(libc::ENOENT) {
        return Err(stat_err);
    }
    let target_c = CString::new(target.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("symlink target contains NUL byte: {}", target.display()),
        )
    })?;
    // SAFETY: `target_c` and `link_name` are NUL-terminated and `dir_fd` is a valid directory fd.
    if unsafe { libc::symlinkat(target_c.as_ptr(), dir_fd, link_name.as_ptr()) } != 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(any(not(unix), test))]
fn create_private_dir(path: &Path) -> Result<()> {
    create_private_dir_raw(path)
        .with_context(|| format!("create private directory {}", path.display()))
}

#[cfg(any(not(unix), test))]
fn create_private_dir_raw(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        // [R13-SC-M1 / R14-SC-H3] Verify parent directory and ancestors are non-replaceable,
        // on a trusted local POSIX mount, and ACL-free BEFORE creating the child directory via
        // `mkdirat`, then enforce `fchmod(0o700)` and strip/re-verify ACLs on the child fd.
        let (parent, child_c) = split_parent_and_child_cstr(path, "private directory")?;
        let parent_dir = open_verified_parent_dir_no_acl(&parent, "private directory")?;
        let _dir_file = create_private_dir_at_fd(parent_dir.as_raw_fd(), &child_c, path)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Err(unsupported_non_unix_private_staging_error())
    }
}

#[cfg(not(unix))]
fn ensure_private_dir_if_missing(path: &Path) {
    if !path.exists() {
        let _ = create_private_dir_raw(path);
    }
}

#[cfg(any(not(unix), test))]
fn write_private_file(path: &Path, bytes: &[u8]) -> Result<()> {
    #[cfg(unix)]
    {
        // [R13-SC-M1 / R14-SC-H3] Verify parent directory and ancestors are non-replaceable,
        // on a trusted local POSIX mount, and ACL-free BEFORE creating the file via `openat`,
        // then apply `fchmod(0o600)` + `clear_and_verify_no_unsafe_acl_on_fd` BEFORE writing bytes.
        let (parent, child_c) = split_parent_and_child_cstr(path, "private file")
            .with_context(|| format!("resolve private file path {}", path.display()))?;
        let parent_dir = open_verified_parent_dir_no_acl(&parent, "private file")
            .with_context(|| format!("verify parent directory ACL for {}", path.display()))?;
        write_private_file_at_fd(parent_dir.as_raw_fd(), &child_c, path, bytes)
    }
    #[cfg(not(unix))]
    {
        let _ = (path, bytes);
        Err(anyhow::Error::new(
            unsupported_non_unix_private_staging_error(),
        ))
    }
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

#[cfg(unix)]
fn copy_private_file_at_fd(
    src: &Path,
    dst_parent_fd: RawFd,
    dst_name: &CStr,
    dst_display: &Path,
) -> Result<Zeroizing<Vec<u8>>> {
    let data = read_bounded_regular_file_nofollow_zeroizing(src, MAX_CREDENTIAL_FILE_BYTES)
        .with_context(|| format!("read credential file {}", src.display()))?;
    write_private_file_at_fd(dst_parent_fd, dst_name, dst_display, &data)?;
    Ok(data)
}

#[cfg(not(unix))]
fn copy_private_file(src: &Path, dst: &Path) -> Result<Zeroizing<Vec<u8>>> {
    let data = read_bounded_regular_file_nofollow_zeroizing(src, MAX_CREDENTIAL_FILE_BYTES)
        .with_context(|| format!("read credential file {}", src.display()))?;
    write_private_file(dst, &data)?;
    Ok(data)
}

#[cfg(unix)]
fn ensure_private_dir_chain_at_fd(
    base_fd: RawFd,
    base_display: &Path,
    rel_components: &[&str],
) -> Result<(fs::File, PathBuf)> {
    let mut cur_file: Option<fs::File> = None;
    let mut cur_path = base_display.to_path_buf();
    for comp in rel_components {
        if comp.is_empty() || comp.contains('/') || *comp == "." || *comp == ".." {
            bail!("invalid relative private directory component {comp:?}");
        }
        let c_comp = CString::new(comp.as_bytes())
            .map_err(|_| anyhow::anyhow!("private directory component contains NUL byte"))?;
        cur_path.push(comp);
        let parent_fd = cur_file.as_ref().map_or(base_fd, |f| f.as_raw_fd());
        let next = open_or_create_private_dir_at_fd(parent_fd, &c_comp, &cur_path)
            .with_context(|| format!("create private directory {}", cur_path.display()))?;
        cur_file = Some(next);
    }
    let dir_file = match cur_file {
        Some(f) => f,
        None => fs::File::from(dup_fd_cloexec(base_fd)?),
    };
    Ok((dir_file, cur_path))
}

#[cfg(not(unix))]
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

#[derive(Default)]
struct StagedAgyAuthArtifacts {
    pii_hints: Vec<String>,
    secrets: Vec<StagedCredentialSecret>,
}

fn classify_staged_credential_secret_key(key: &str) -> Option<&'static str> {
    let mut norm = String::with_capacity(key.len());
    for c in key.chars() {
        if c != '_' && c != '-' {
            for lc in c.to_lowercase() {
                norm.push(lc);
            }
        }
    }
    match norm.as_str() {
        "accesstoken" => Some("oauth-access-token"),
        "idtoken" => Some("oauth-id-token"),
        "refreshtoken" => Some("oauth-refresh-token"),
        "apikey" | "openaiapikey" | "anthropicapikey" | "geminiapikey" | "googleapikey" => {
            Some("oauth-api-key")
        }
        "clientsecret" => Some("oauth-client-secret"),
        "token" | "oauthtoken" | "sessiontoken" | "bearertoken" => Some("oauth-generic-token"),
        _ => None,
    }
}

fn push_unique_staged_secret(
    out: &mut Vec<StagedCredentialSecret>,
    kind: &'static str,
    raw: &str,
) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let bytes = trimmed.as_bytes();
    if out
        .iter()
        .any(|existing| existing.kind == kind && existing.bytes.as_slice() == bytes)
    {
        return;
    }
    out.push(StagedCredentialSecret {
        kind,
        bytes: Zeroizing::new(bytes.to_vec()),
    });
}

fn extract_staged_credential_secrets_from_value(
    val: &Value,
    depth: usize,
    out: &mut Vec<StagedCredentialSecret>,
) {
    if depth > 6 {
        return;
    }
    match val {
        Value::Array(items) => {
            for item in items {
                extract_staged_credential_secrets_from_value(item, depth + 1, out);
            }
        }
        Value::Object(map) => {
            for (key, value) in map {
                if let Some(kind) = classify_staged_credential_secret_key(key) {
                    if let Some(s) = value.as_str() {
                        push_unique_staged_secret(out, kind, s);
                    } else {
                        extract_staged_credential_secrets_from_value(value, depth + 1, out);
                    }
                } else {
                    extract_staged_credential_secrets_from_value(value, depth + 1, out);
                }
            }
        }
        _ => {}
    }
}

/// Extracts sensitive credential literals (`refresh_token`, `access_token`, `id_token`, API keys,
/// client secrets, OAuth/session tokens) strictly from an already-loaded JSON credential byte
/// slice staged into [`CleanWorkspace`], recursively zeroizing the parsed JSON AST on drop
/// (`[R15-SC-H3]`).
fn extract_staged_credential_secrets_from_json_bytes(
    bytes: &[u8],
    out: &mut Vec<StagedCredentialSecret>,
) {
    if bytes.len() > MAX_CREDENTIAL_FILE_BYTES {
        return;
    }
    let Ok(val) = serde_json::from_slice::<Value>(bytes).map(ZeroizingJsonValue) else {
        return;
    };
    extract_staged_credential_secrets_from_value(&val.0, 0, out);
}

#[cfg(unix)]
fn copy_optional_private_regular_file_bounded_at_fd(
    src: &Path,
    dst_parent_fd: RawFd,
    dst_name: &CStr,
    dst_display: &Path,
    max_bytes: usize,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let meta = match fs::symlink_metadata(src) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("stat auth file {}", src.display()));
        }
    };
    if !meta.file_type().is_file() {
        return Ok(None);
    }
    let buf = read_bounded_regular_file_nofollow_zeroizing(src, max_bytes)
        .with_context(|| format!("read auth file {}", src.display()))?;
    write_private_file_at_fd(dst_parent_fd, dst_name, dst_display, &buf)?;
    Ok(Some(buf))
}

#[cfg(not(unix))]
fn copy_optional_private_regular_file_bounded(
    src: &Path,
    dst: &Path,
    max_bytes: usize,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let meta = match fs::symlink_metadata(src) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("stat auth file {}", src.display()));
        }
    };
    if !meta.file_type().is_file() {
        return Ok(None);
    }
    let buf = read_bounded_regular_file_nofollow_zeroizing(src, max_bytes)
        .with_context(|| format!("read auth file {}", src.display()))?;
    write_private_file(dst, &buf)?;
    Ok(Some(buf))
}

/// Stages ONLY the minimal credential bootstrap artifacts required for `agy` to authenticate
/// inside an isolated `fake_home` / `xdg_config` sandbox strictly via retained directory file
/// descriptors (`mkdirat`/`openat`/`symlinkat`) — never copying `GEMINI.md`, `mcp_config.json`,
/// `settings.json`, skills, hooks, or conversation history (`[R14-SC-H3]`).
///
/// Extracts and returns Gemini PII hints (`[R15-SC-M3]`) and staged credential secrets
/// (`[R15-SC-H3]`) directly from the exact bytes read and written into the sandbox.
#[cfg(unix)]
fn stage_minimal_agy_auth_at_fds(
    real_home: Option<&Path>,
    real_xdg_config: Option<&Path>,
    fake_home_fd: RawFd,
    fake_home_display: &Path,
    xdg_config_fd: RawFd,
    xdg_config_display: &Path,
) -> Result<StagedAgyAuthArtifacts> {
    let mut artifacts = StagedAgyAuthArtifacts::default();
    let Some(home) = real_home else {
        return Ok(artifacts);
    };

    #[cfg(target_os = "macos")]
    {
        let _ = (real_xdg_config, xdg_config_fd, xdg_config_display);
        let src_scope = home
            .join("Library")
            .join("Application Support")
            .join("Antigravity")
            .join("credential-user-scope");
        if fs::symlink_metadata(&src_scope).is_ok_and(|m| m.file_type().is_file()) {
            let (dst_dir_file, dst_dir_path) = ensure_private_dir_chain_at_fd(
                fake_home_fd,
                fake_home_display,
                &["Library", "Application Support", "Antigravity"],
            )?;
            let _ = copy_optional_private_regular_file_bounded_at_fd(
                &src_scope,
                dst_dir_file.as_raw_fd(),
                c"credential-user-scope",
                &dst_dir_path.join("credential-user-scope"),
                64 * 1024,
            )?;
        }

        let src_keychains = home.join("Library").join("Keychains");
        if fs::metadata(&src_keychains).is_ok_and(|m| m.is_dir()) {
            let (lib_dir_file, lib_dir_path) =
                ensure_private_dir_chain_at_fd(fake_home_fd, fake_home_display, &["Library"])?;
            let link_path = lib_dir_path.join("Keychains");
            symlink_at_dir_fd_if_missing(lib_dir_file.as_raw_fd(), c"Keychains", &src_keychains)
                .with_context(|| {
                    format!(
                        "symlink macOS Keychains dir into isolated agy fake_home at {}",
                        link_path.display()
                    )
                })?;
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
                let (dst_xdg_file, dst_xdg_path) = ensure_private_dir_chain_at_fd(
                    xdg_config_fd,
                    xdg_config_display,
                    &["Antigravity"],
                )?;
                let _ = copy_optional_private_regular_file_bounded_at_fd(
                    &src_scope,
                    dst_xdg_file.as_raw_fd(),
                    c"credential-user-scope",
                    &dst_xdg_path.join("credential-user-scope"),
                    64 * 1024,
                )?;
                let (dst_cfg_file, dst_cfg_path) = ensure_private_dir_chain_at_fd(
                    fake_home_fd,
                    fake_home_display,
                    &[".config", "Antigravity"],
                )?;
                let _ = copy_optional_private_regular_file_bounded_at_fd(
                    &src_scope,
                    dst_cfg_file.as_raw_fd(),
                    c"credential-user-scope",
                    &dst_cfg_path.join("credential-user-scope"),
                    64 * 1024,
                )?;
                break;
            }
        }
    }

    // Also support file-based Gemini OAuth credentials when present, copying strictly the
    // credential files and never `GEMINI.md`, `config/`, `antigravity/`, or `antigravity-cli/`.
    // Extract PII hints (`[R15-SC-M3]`) and staged credential secrets (`[R15-SC-H3]`) strictly
    // from the exact bytes staged into the workspace.
    for (name, c_name, limit) in [
        ("oauth_creds.json", c"oauth_creds.json", 1024 * 1024usize),
        (
            "google_accounts.json",
            c"google_accounts.json",
            256 * 1024usize,
        ),
    ] {
        let src = home.join(".gemini").join(name);
        if fs::symlink_metadata(&src).is_ok_and(|m| m.file_type().is_file()) {
            let (dst_dir_file, dst_dir_path) =
                ensure_private_dir_chain_at_fd(fake_home_fd, fake_home_display, &[".gemini"])?;
            if let Some(staged_bytes) = copy_optional_private_regular_file_bounded_at_fd(
                &src,
                dst_dir_file.as_raw_fd(),
                c_name,
                &dst_dir_path.join(name),
                limit,
            )? {
                extract_gemini_pii_hints_from_bytes(
                    staged_bytes.as_slice(),
                    &mut artifacts.pii_hints,
                );
                extract_staged_credential_secrets_from_json_bytes(
                    staged_bytes.as_slice(),
                    &mut artifacts.secrets,
                );
            }
        }
    }

    Ok(artifacts)
}

/// Stages ONLY the minimal credential bootstrap artifacts required for `agy` to authenticate
/// inside an isolated `fake_home` / `xdg_config` sandbox — never copying `GEMINI.md`,
/// `mcp_config.json`, `settings.json`, skills, hooks, or conversation history.
#[cfg(any(not(unix), test))]
fn stage_minimal_agy_auth(
    real_home: Option<&Path>,
    real_xdg_config: Option<&Path>,
    fake_home: &Path,
    xdg_config: &Path,
) -> Result<StagedAgyAuthArtifacts> {
    #[cfg(unix)]
    {
        let fake_home_file = open_verified_parent_dir_no_acl(fake_home, "isolated agy fake_home")
            .with_context(|| format!("verify isolated agy fake_home at {}", fake_home.display()))?;
        let xdg_config_file =
            open_verified_parent_dir_no_acl(xdg_config, "isolated agy xdg_config").with_context(
                || format!("verify isolated agy xdg_config at {}", xdg_config.display()),
            )?;
        stage_minimal_agy_auth_at_fds(
            real_home,
            real_xdg_config,
            fake_home_file.as_raw_fd(),
            fake_home,
            xdg_config_file.as_raw_fd(),
            xdg_config,
        )
    }
    #[cfg(not(unix))]
    {
        let mut artifacts = StagedAgyAuthArtifacts::default();
        let Some(home) = real_home else {
            return Ok(artifacts);
        };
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
        for (name, limit) in [
            ("oauth_creds.json", 1024 * 1024usize),
            ("google_accounts.json", 256 * 1024usize),
        ] {
            let src = home.join(".gemini").join(name);
            if fs::symlink_metadata(&src).is_ok_and(|m| m.file_type().is_file()) {
                let dst_dir = ensure_private_dir_chain(fake_home, &[".gemini"])?;
                if let Some(staged_bytes) =
                    copy_optional_private_regular_file_bounded(&src, &dst_dir.join(name), limit)?
                {
                    extract_gemini_pii_hints_from_bytes(
                        staged_bytes.as_slice(),
                        &mut artifacts.pii_hints,
                    );
                    extract_staged_credential_secrets_from_json_bytes(
                        staged_bytes.as_slice(),
                        &mut artifacts.secrets,
                    );
                }
            }
        }
        Ok(artifacts)
    }
}

/// Strips redundant `.` (`Component::CurDir`) components without lexically collapsing `..`
/// (`Component::ParentDir`), preserving filesystem traversal semantics (`[R12-SC-M5]`).
fn strip_cur_dir_components(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

fn path_has_parent_dir(path: &Path) -> bool {
    path.components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
}

/// Canonicalizes `path` ONLY after verifying the OS kernel resolves `path` via `fs::metadata`
/// (`stat(2)`), preventing Darwin `realpath(3)` from collapsing `<non-dir>/..` in userspace
/// when kernel traversal returns `ENOTDIR` (`[R12-SC-M5]`).
fn canonicalize_kernel_verified(path: &Path, require_dir: bool) -> Option<PathBuf> {
    let meta = fs::metadata(path).ok()?;
    if require_dir && !meta.is_dir() {
        return None;
    }
    fs::canonicalize(path).ok()
}

fn resolve_claude_profile_path_from(path: &Path, base_cwd: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        if !path_has_parent_dir(path) {
            return Ok(path.to_path_buf());
        }
        if let Some(canon) = canonicalize_kernel_verified(path, false) {
            return Ok(canon);
        }
        if let (Some(parent), Some(std::path::Component::Normal(leaf))) =
            (path.parent(), path.components().next_back())
            && let Some(canon_parent) = canonicalize_kernel_verified(parent, true)
        {
            let candidate = canon_parent.join(leaf);
            if fs::symlink_metadata(&candidate).is_err() {
                return Ok(candidate);
            }
        }
        bail!(
            "cannot resolve Claude profile path containing '..' across non-existent or non-directory component: {}",
            path.display()
        );
    }

    let joined = base_cwd.join(path);
    if let Some(canon) = canonicalize_kernel_verified(&joined, false) {
        return Ok(canon);
    }
    // If only the final normal component does not exist yet (e.g. `./profiles/existing/../fresh`),
    // resolve its parent via the real filesystem so symlinks and missing/non-dir components obey
    // OS semantics instead of unsafe lexical `..` collapse (`[R12-SC-M5]`).
    if let (Some(parent), Some(std::path::Component::Normal(leaf))) =
        (joined.parent(), joined.components().next_back())
        && let Some(canon_parent) = canonicalize_kernel_verified(parent, true)
    {
        let candidate = canon_parent.join(leaf);
        if fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    if path_has_parent_dir(&joined) {
        bail!(
            "cannot resolve relative Claude profile path containing '..' across non-existent or non-directory component: {}",
            path.display()
        );
    }
    Ok(strip_cur_dir_components(&joined))
}

fn resolve_claude_profile_path(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() && !path_has_parent_dir(path) {
        return Ok(path.to_path_buf());
    }
    let cwd = std::env::current_dir().with_context(|| {
        format!(
            "resolve current working directory for Claude profile path {}",
            path.display()
        )
    })?;
    resolve_claude_profile_path_from(path, &cwd)
}

/// Supported OAuth credential token field names inside Claude Code's `claudeAiOauth` object
/// (`[R10-SC-M5]`).
const CLAUDE_OAUTH_TOKEN_FIELDS: &[&str] = &[
    "accessToken",
    "access_token",
    "refreshToken",
    "refresh_token",
    "oauthToken",
    "oauth_token",
    "token",
];

/// Returns `true` ONLY when a `claudeAiOauth` JSON object contains at least one non-blank
/// supported OAuth token string field (`accessToken`, `access_token`, `refreshToken`,
/// `refresh_token`, `oauthToken`, `oauth_token`, or `token`), distinguishing real OAuth
/// credentials from scopes-only/metadata-only objects, empty objects (`{}`), `null`, or blank
/// placeholders (`[R9-SC-M8 / R10-SC-M5]`).
fn claude_oauth_value_has_usable_auth(val: &Value) -> bool {
    let Some(map) = val.as_object() else {
        return false;
    };
    CLAUDE_OAUTH_TOKEN_FIELDS.iter().any(|field| {
        map.get(*field)
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
    })
}

/// Copies Claude Code `.credentials.json` while retaining ONLY a usable `claudeAiOauth` entry
/// (stripping `mcpOAuth` third-party MCP server tokens and any extraneous keys).
///
/// Returns `Ok(true)` if usable `claudeAiOauth` credentials were staged to `dst`, or `Ok(false)`
/// WITHOUT creating an empty `.credentials.json` when the source file carries no usable
/// `claudeAiOauth` authentication (so `ANTHROPIC_API_KEY` remains usable, `[R9-SC-M8]`).
/// Fails closed if the source file is not a bounded regular JSON object; recursively zeroizes
/// all parsed/minimized JSON strings and keys on drop.
fn encode_minimized_claude_credentials(src: &Path) -> Result<Option<Zeroizing<Vec<u8>>>> {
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
    let Some(oauth) = obj.remove("claudeAiOauth") else {
        return Ok(None);
    };
    if !claude_oauth_value_has_usable_auth(&oauth) {
        let _zeroize_on_drop = ZeroizingJsonValue(oauth);
        return Ok(None);
    }
    let mut minimized_map = serde_json::Map::new();
    minimized_map.insert("claudeAiOauth".to_string(), oauth);
    let minimized = ZeroizingJsonValue(Value::Object(minimized_map));
    let encoded = Zeroizing::new(
        serde_json::to_vec(&minimized.0)
            .context("serialize minimized Claude credentials JSON")?,
    );
    Ok(Some(encoded))
}

#[cfg(unix)]
fn copy_minimized_claude_credentials_at_fd(
    src: &Path,
    dst_parent_fd: RawFd,
    dst_name: &CStr,
    dst_display: &Path,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let Some(encoded) = encode_minimized_claude_credentials(src)? else {
        return Ok(None);
    };
    write_private_file_at_fd(dst_parent_fd, dst_name, dst_display, &encoded)?;
    Ok(Some(encoded))
}

#[cfg(not(unix))]
fn copy_minimized_claude_credentials(
    src: &Path,
    dst: &Path,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let Some(encoded) = encode_minimized_claude_credentials(src)? else {
        return Ok(None);
    };
    write_private_file(dst, &encoded)?;
    Ok(Some(encoded))
}

#[cfg(unix)]
const MAX_CACHED_CLEANUP_DIR_FDS: usize = 64;

/// Maximum directory entries read per `readdir` batch during workspace teardown so wide
/// directories (e.g. 1M entries) are cleaned in strictly bounded `O(1)` memory per level.
#[cfg(unix)]
const CLEANUP_DIR_BATCH_SIZE: usize = 256;

/// Maximum unremovable entry names retained per directory frame to prevent infinite re-scans
/// without allowing adversarial unremovable directories to grow memory unboundedly.
#[cfg(unix)]
const MAX_TRACKED_UNREMOVABLE_PER_DIR: usize = 1024;

#[cfg(unix)]
fn dup_fd_cloexec(fd: RawFd) -> std::io::Result<OwnedFd> {
    let dup_fd = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if dup_fd < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(unsafe { OwnedFd::from_raw_fd(dup_fd) })
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinuxOpenStrategy {
    Openat2,
    OpenatWithStatxFallback,
}

#[cfg(unix)]
#[derive(Debug, Clone, Copy)]
struct UnixMountAnchor {
    root_dev: u64,
    #[cfg(target_os = "linux")]
    root_mnt_id: Option<u64>,
    #[cfg(target_os = "linux")]
    open_strategy: LinuxOpenStrategy,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct LinuxOpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

#[cfg(target_os = "linux")]
const LINUX_RESOLVE_NO_XDEV: u64 = 0x01;
#[cfg(target_os = "linux")]
const LINUX_RESOLVE_NO_SYMLINKS: u64 = 0x04;
#[cfg(target_os = "linux")]
const LINUX_RESOLVE_BENEATH: u64 = 0x08;

/// Returns `true` when `openat2` failed with an errno indicating the kernel or container seccomp
/// filter blocks the `openat2` syscall itself (`ENOSYS` or `EPERM`, `[R9-SC-L1]`), eligible for
/// probing the mount-ID-checked `openat(O_NOFOLLOW)` + `statx(STATX_MNT_ID)` fallback.
#[cfg(any(target_os = "linux", all(unix, test)))]
fn is_linux_openat2_probe_fallback_errno(raw_os_error: Option<i32>) -> bool {
    matches!(raw_os_error, Some(libc::ENOSYS) | Some(libc::EPERM))
}

/// Fail-closed mount-boundary predicate for Linux `statx` fallback paths (when `openat2` is
/// unavailable): treats a descriptor as crossing a mount boundary if `STATX_ATTR_MOUNT_ROOT`
/// is set, if either mount ID is unavailable, or if `entry_mnt_id != root_mnt_id`.
#[cfg(any(target_os = "linux", test))]
fn linux_statx_indicates_mount_boundary(
    root_mnt_id: Option<u64>,
    entry_mnt_id: Option<u64>,
    is_mount_root_attr: bool,
) -> bool {
    if is_mount_root_attr {
        return true;
    }
    match (root_mnt_id, entry_mnt_id) {
        (Some(expected), Some(actual)) => actual != expected,
        _ => true,
    }
}

/// Pure probe selection logic (`[R8-SC-M8 / R9-SC-L1]`): selects `Openat2` when `openat2`
/// succeeds, or probes the `openat` + `statx(STATX_MNT_ID)` fallback ONLY when `openat2` returns
/// `ENOSYS` or `EPERM` (e.g. container seccomp filter) AND `statx` confirms the known empty
/// `workdir` shares `root_mnt_id` and is not a mount root.
#[cfg(all(unix, test))]
fn select_linux_cleanup_strategy(
    openat2_errno: Option<i32>,
    root_mnt_id: Option<u64>,
    child_mnt_id: Option<u64>,
    child_is_mount_root: bool,
) -> std::result::Result<LinuxOpenStrategy, i32> {
    match openat2_errno {
        None => Ok(LinuxOpenStrategy::Openat2),
        Some(errno) if is_linux_openat2_probe_fallback_errno(Some(errno)) => {
            if !linux_statx_indicates_mount_boundary(root_mnt_id, child_mnt_id, child_is_mount_root)
            {
                Ok(LinuxOpenStrategy::OpenatWithStatxFallback)
            } else {
                Err(libc::EXDEV)
            }
        }
        Some(errno) => Err(errno),
    }
}

/// Pure viability predicate for the Linux mount-safe cleanup probe (`[R8-SC-M8]`):
/// cleanup can safely descend and wipe staged credentials iff EITHER `openat2(RESOLVE_NO_XDEV)`
/// is supported OR `statx(STATX_MNT_ID)` confirms the child shares `root_mnt_id` and is not a
/// mount root.
#[cfg(test)]
fn linux_cleanup_probe_viable(
    openat2_available: bool,
    root_mnt_id: Option<u64>,
    child_mnt_id: Option<u64>,
    child_is_mount_root: bool,
) -> bool {
    openat2_available
        || !linux_statx_indicates_mount_boundary(root_mnt_id, child_mnt_id, child_is_mount_root)
}

/// Probes mount-safe directory opening against the freshly created empty `workdir/` child on
/// Linux BEFORE any credential files are staged (`[R8-SC-M8 / R9-SC-L1]`):
/// - Prefers `openat2(RESOLVE_NO_XDEV | RESOLVE_NO_SYMLINKS | RESOLVE_BENEATH)`.
/// - When `openat2` returns `ENOSYS` or `EPERM` (e.g. seccomp container filter), probes the
///   mount-ID-checked `openat(O_NOFOLLOW)` + `statx(STATX_MNT_ID)` path on `workdir/` and
///   selects `OpenatWithStatxFallback` ONLY after mount verification succeeds!
/// - Fails closed if neither mechanism can verify the mount boundary.
#[cfg(target_os = "linux")]
fn probe_linux_cleanup_viability(
    root_fd: RawFd,
    root_dev: u64,
    root_mnt_id: Option<u64>,
) -> std::io::Result<LinuxOpenStrategy> {
    let flags =
        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let (owned, strategy) = match linux_openat2_no_xdev(root_fd, c"workdir", flags) {
        Ok(Some(fd)) => (fd, LinuxOpenStrategy::Openat2),
        Ok(None) => {
            let fd = linux_openat_with_statx_mount_check(root_fd, c"workdir", flags, root_mnt_id)?;
            (fd, LinuxOpenStrategy::OpenatWithStatxFallback)
        }
        Err(err) if is_linux_openat2_probe_fallback_errno(err.raw_os_error()) => {
            let fd = linux_openat_with_statx_mount_check(root_fd, c"workdir", flags, root_mnt_id)?;
            (fd, LinuxOpenStrategy::OpenatWithStatxFallback)
        }
        Err(err) => return Err(err),
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(owned.as_raw_fd(), &mut st) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return Err(std::io::Error::from_raw_os_error(libc::ENOTDIR));
    }
    if (st.st_dev as u64) != root_dev {
        return Err(std::io::Error::from_raw_os_error(libc::EXDEV));
    }
    drop(owned);
    Ok(strategy)
}

#[cfg(target_os = "linux")]
fn linux_fd_mnt_id(fd: RawFd) -> std::io::Result<Option<u64>> {
    let mut stx: libc::statx = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::statx(
            fd,
            c"".as_ptr(),
            libc::AT_EMPTY_PATH | libc::AT_SYMLINK_NOFOLLOW,
            libc::STATX_MNT_ID,
            &mut stx,
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if matches!(err.raw_os_error(), Some(libc::ENOSYS) | Some(libc::EPERM)) {
            return Ok(None);
        }
        return Err(err);
    }
    if (stx.stx_mask & libc::STATX_MNT_ID) != 0 {
        Ok(Some(stx.stx_mnt_id))
    } else {
        Ok(None)
    }
}

#[cfg(target_os = "linux")]
fn linux_is_mount_root_fd(fd: RawFd, root_mnt_id: Option<u64>) -> std::io::Result<bool> {
    let mut stx: libc::statx = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::statx(
            fd,
            c"".as_ptr(),
            libc::AT_EMPTY_PATH | libc::AT_SYMLINK_NOFOLLOW,
            libc::STATX_MNT_ID,
            &mut stx,
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if matches!(err.raw_os_error(), Some(libc::ENOSYS) | Some(libc::EPERM)) {
            // Fail closed: without `openat2` or `statx` mount-ID verification, treat the
            // entry as a mount boundary rather than descending into or zeroing a bind mount.
            return Ok(true);
        }
        return Err(err);
    }
    let attr_mask = libc::STATX_ATTR_MOUNT_ROOT as u64;
    let is_mount_root =
        (stx.stx_attributes_mask & attr_mask) != 0 && (stx.stx_attributes & attr_mask) != 0;
    let entry_mnt_id = ((stx.stx_mask & libc::STATX_MNT_ID) != 0).then_some(stx.stx_mnt_id);
    Ok(linux_statx_indicates_mount_boundary(
        root_mnt_id,
        entry_mnt_id,
        is_mount_root,
    ))
}

#[cfg(target_os = "linux")]
fn linux_openat_with_statx_mount_check(
    parent_fd: RawFd,
    name: &CStr,
    flags: libc::c_int,
    root_mnt_id: Option<u64>,
) -> std::io::Result<OwnedFd> {
    let fd = unsafe { libc::openat(parent_fd, name.as_ptr(), flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    if linux_is_mount_root_fd(owned.as_raw_fd(), root_mnt_id)? {
        return Err(std::io::Error::from_raw_os_error(libc::EXDEV));
    }
    Ok(owned)
}

#[cfg(target_os = "linux")]
fn linux_openat2_no_xdev(
    parent_fd: RawFd,
    name: &CStr,
    flags: libc::c_int,
) -> std::io::Result<Option<OwnedFd>> {
    let how = LinuxOpenHow {
        flags: flags as u32 as u64,
        mode: 0,
        resolve: LINUX_RESOLVE_NO_XDEV | LINUX_RESOLVE_NO_SYMLINKS | LINUX_RESOLVE_BENEATH,
    };
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            parent_fd,
            name.as_ptr(),
            &how as *const LinuxOpenHow,
            std::mem::size_of::<LinuxOpenHow>(),
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOSYS) {
            return Ok(None);
        }
        return Err(err);
    }
    Ok(Some(unsafe { OwnedFd::from_raw_fd(fd as RawFd) }))
}

#[cfg(target_os = "linux")]
fn linux_open_mount_safe_at(
    parent_fd: RawFd,
    name: &CStr,
    flags: libc::c_int,
    anchor: UnixMountAnchor,
) -> std::io::Result<OwnedFd> {
    match anchor.open_strategy {
        LinuxOpenStrategy::Openat2 => match linux_openat2_no_xdev(parent_fd, name, flags)? {
            Some(fd) => Ok(fd),
            None => linux_openat_with_statx_mount_check(parent_fd, name, flags, anchor.root_mnt_id),
        },
        LinuxOpenStrategy::OpenatWithStatxFallback => {
            linux_openat_with_statx_mount_check(parent_fd, name, flags, anchor.root_mnt_id)
        }
    }
}

#[cfg(unix)]
fn open_dir_at_nofollow(
    parent_fd: RawFd,
    name: &CStr,
    anchor: UnixMountAnchor,
) -> std::io::Result<OwnedFd> {
    let flags =
        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    #[cfg(target_os = "linux")]
    let owned = linux_open_mount_safe_at(parent_fd, name, flags, anchor)?;
    #[cfg(not(target_os = "linux"))]
    let owned = {
        let fd = unsafe { libc::openat(parent_fd, name.as_ptr(), flags) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        unsafe { OwnedFd::from_raw_fd(fd) }
    };

    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(owned.as_raw_fd(), &mut st) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return Err(std::io::Error::from_raw_os_error(libc::ENOTDIR));
    }
    if (st.st_dev as u64) != anchor.root_dev {
        return Err(std::io::Error::from_raw_os_error(libc::EXDEV));
    }
    Ok(owned)
}

#[cfg(unix)]
fn repair_unreadable_owned_dir_at(
    parent_fd: RawFd,
    name: &CStr,
    anchor: UnixMountAnchor,
) -> std::io::Result<bool> {
    let euid = unsafe { libc::geteuid() };
    #[cfg(target_os = "linux")]
    {
        let flags = libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let path_fd = linux_open_mount_safe_at(parent_fd, name, flags, anchor)?;
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(path_fd.as_raw_fd(), &mut st) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
            return Err(std::io::Error::from_raw_os_error(libc::ENOTDIR));
        }
        if (st.st_dev as u64) != anchor.root_dev {
            return Err(std::io::Error::from_raw_os_error(libc::EXDEV));
        }
        if st.st_uid != euid {
            return Ok(false);
        }
        let proc_fd = CString::new(format!("/proc/self/fd/{}", path_fd.as_raw_fd()))
            .map_err(|_| std::io::Error::from_raw_os_error(libc::EINVAL))?;
        let rc = unsafe { libc::chmod(proc_fd.as_ptr(), 0o700) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(true)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe {
            libc::fstatat(
                parent_fd,
                name.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
            return Err(std::io::Error::from_raw_os_error(libc::ENOTDIR));
        }
        if (st.st_dev as u64) != anchor.root_dev {
            return Err(std::io::Error::from_raw_os_error(libc::EXDEV));
        }
        if st.st_uid != euid {
            return Ok(false);
        }
        let rc = unsafe {
            libc::fchmodat(
                parent_fd,
                name.as_ptr(),
                0o700,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(true)
    }
}

#[cfg(unix)]
fn reopen_rel_dir_from_root(
    root_fd: RawFd,
    rel_path: &[CString],
    anchor: UnixMountAnchor,
) -> std::io::Result<OwnedFd> {
    let mut current: Option<OwnedFd> = None;
    for comp in rel_path {
        let base_fd = current.as_ref().map_or(root_fd, |f| f.as_raw_fd());
        let next = match open_dir_at_nofollow(base_fd, comp, anchor) {
            Ok(fd) => fd,
            Err(err) if err.raw_os_error() == Some(libc::EACCES) => {
                if repair_unreadable_owned_dir_at(base_fd, comp, anchor)? {
                    open_dir_at_nofollow(base_fd, comp, anchor)?
                } else {
                    return Err(err);
                }
            }
            Err(err) => return Err(err),
        };
        current = Some(next);
    }
    if let Some(fd) = current {
        Ok(fd)
    } else {
        dup_fd_cloexec(root_fd)
    }
}

#[cfg(unix)]
fn unlink_keychains_symlink_at(root_fd: RawFd, anchor: UnixMountAnchor) {
    let Ok(fake_home_c) = CString::new("fake_home") else {
        return;
    };
    let Ok(library_c) = CString::new("Library") else {
        return;
    };
    let Ok(keychains_c) = CString::new("Keychains") else {
        return;
    };
    let Ok(fake_home_fd) = open_dir_at_nofollow(root_fd, &fake_home_c, anchor) else {
        return;
    };
    let Ok(lib_fd) = open_dir_at_nofollow(fake_home_fd.as_raw_fd(), &library_c, anchor) else {
        return;
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::fstatat(
            lib_fd.as_raw_fd(),
            keychains_c.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc == 0 && (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
        let _ = unsafe { libc::unlinkat(lib_fd.as_raw_fd(), keychains_c.as_ptr(), 0) };
    }
}

/// Sets the thread-local C `errno` on Unix targets so POSIX `readdir(3)` EOF vs error can be
/// distinguished reliably (`[R14-SC-L1 / R15-SC-L3]`).
#[cfg(unix)]
fn set_unix_errno(val: libc::c_int) {
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    // SAFETY: `__error()` returns valid thread-local writable storage for `errno`.
    unsafe {
        *libc::__error() = val;
    }
    #[cfg(any(target_os = "linux", target_os = "dragonfly"))]
    // SAFETY: `__errno_location()` returns valid thread-local writable storage for `errno`.
    unsafe {
        *libc::__errno_location() = val;
    }
    #[cfg(any(target_os = "android", target_os = "netbsd", target_os = "openbsd"))]
    // SAFETY: `__errno()` returns valid thread-local writable storage for `errno`.
    unsafe {
        *libc::__errno() = val;
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "linux",
        target_os = "android",
        target_os = "netbsd",
        target_os = "openbsd"
    )))]
    {
        let _ = val;
    }
}

/// Core batch directory reader using an injectable `next_entry` / `close_stream` pair so unit
/// tests can verify `errno = 0` clearing before every `readdir` call and nonzero `errno`
/// capture BEFORE `closedir` (`[R14-SC-L1]`).
#[cfg(unix)]
fn read_dir_entries_batch_with<FNext, FClose>(
    skip_names: &HashSet<CString>,
    max_entries: usize,
    mut next_entry: FNext,
    close_stream: FClose,
) -> std::io::Result<(Vec<CString>, bool)>
where
    FNext: FnMut() -> Option<CString>,
    FClose: FnOnce(),
{
    let cap = max_entries.max(1);
    let mut names = Vec::with_capacity(cap.min(CLEANUP_DIR_BATCH_SIZE));
    let mut has_more = false;
    let mut readdir_err: Option<std::io::Error> = None;
    loop {
        set_unix_errno(0);
        let Some(c_name) = next_entry() else {
            let err_no = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err_no != 0 {
                readdir_err = Some(std::io::Error::from_raw_os_error(err_no));
            }
            break;
        };
        let bytes = c_name.as_bytes();
        if bytes == b"." || bytes == b".." || skip_names.contains(&c_name) {
            continue;
        }
        if names.len() >= cap {
            has_more = true;
            break;
        }
        names.push(c_name);
    }
    close_stream();
    if let Some(err) = readdir_err {
        return Err(err);
    }
    Ok((names, has_more))
}

#[cfg(unix)]
fn list_dir_entries_batch_at(
    dir_fd: RawFd,
    skip_names: &HashSet<CString>,
    max_entries: usize,
) -> std::io::Result<(Vec<CString>, bool)> {
    let dup_fd = dup_fd_cloexec(dir_fd)?;
    let raw_dup = dup_fd.into_raw_fd();
    let dirp = unsafe { libc::fdopendir(raw_dup) };
    if dirp.is_null() {
        let err = std::io::Error::last_os_error();
        unsafe {
            libc::close(raw_dup);
        }
        return Err(err);
    }
    unsafe {
        libc::rewinddir(dirp);
    }
    read_dir_entries_batch_with(
        skip_names,
        max_entries,
        || {
            // SAFETY: `dirp` is a valid open `DIR*` stream; `errno` was cleared immediately
            // before invoking this closure.
            let entry = unsafe { libc::readdir(dirp) };
            if entry.is_null() {
                None
            } else {
                // SAFETY: `entry` is non-null and `d_name` is NUL-terminated.
                let c_name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) };
                Some(c_name.to_owned())
            }
        },
        || {
            // SAFETY: `dirp` is closed exactly once after any nonzero `readdir` `errno` has
            // already been captured.
            unsafe {
                libc::closedir(dirp);
            }
        },
    )
}

#[cfg(unix)]
fn is_staged_credential_subtree(rel_path: &[CString]) -> bool {
    let Some(first) = rel_path.first() else {
        return false;
    };
    matches!(
        first.as_bytes(),
        b"codex_home" | b"claude_home" | b"fake_home" | b"xdg_config" | b"certs"
    )
}

#[cfg(unix)]
fn is_sparse_regular_file_stat(size: u64, blocks_512: u64) -> bool {
    // Files `<= 4096` bytes may be stored inline in the inode with `st_blocks == 0` on some
    // filesystems; zeroing them allocates at most one 4 KiB block. For larger files, skip
    // zero-fill whenever allocated 512-byte sectors are fewer than logical size so sparse holes
    // can never be materialized during teardown.
    size > 4096 && blocks_512.saturating_mul(512) < size
}

#[cfg(unix)]
fn best_effort_wipe_regular_file_at(
    dir_fd: RawFd,
    name: &CStr,
    expected: &libc::stat,
    anchor: UnixMountAnchor,
) {
    // Never zero-fill hardlinks (`nlink > 1`), oversized files (`> MAX_CREDENTIAL_FILE_BYTES`),
    // sparse files, or cross-mount / Linux same-device bind-mounted files so an isolated sandbox
    // can never overwrite host files or exhaust host disk.
    if (expected.st_mode & libc::S_IFMT) != libc::S_IFREG
        || (expected.st_nlink as u64) != 1
        || expected.st_size <= 0
        || (expected.st_dev as u64) != anchor.root_dev
    {
        return;
    }
    let expected_len = expected.st_size as u64;
    if expected_len > MAX_CREDENTIAL_FILE_BYTES as u64
        || is_sparse_regular_file_stat(expected_len, expected.st_blocks.max(0) as u64)
    {
        return;
    }
    let flags = libc::O_WRONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    #[cfg(target_os = "linux")]
    let owned = match linux_open_mount_safe_at(dir_fd, name, flags, anchor) {
        Ok(fd) => fd,
        Err(_) => return,
    };
    #[cfg(not(target_os = "linux"))]
    let owned = {
        let raw_fd = unsafe { libc::openat(dir_fd, name.as_ptr(), flags) };
        if raw_fd < 0 {
            return;
        }
        unsafe { OwnedFd::from_raw_fd(raw_fd) }
    };
    let mut file = fs::File::from(owned);
    let verified_len = match file.metadata() {
        Ok(fmeta) => {
            let flen = fmeta.len();
            if fmeta.file_type().is_file()
                && fmeta.dev() == expected.st_dev as u64
                && fmeta.dev() == anchor.root_dev
                && fmeta.ino() == expected.st_ino as u64
                && fmeta.nlink() == 1
                && flen > 0
                && flen <= MAX_CREDENTIAL_FILE_BYTES as u64
                && !is_sparse_regular_file_stat(flen, fmeta.blocks())
            {
                Some(flen)
            } else {
                None
            }
        }
        Err(_) => None,
    };
    let Some(len) = verified_len else {
        return;
    };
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

/// Iteratively wipes bounded non-sparse staged credential files (`nlink == 1`) and unlinks all
/// files, symlinks, special nodes, and subdirectories strictly rooted at `root_dir_fd` on
/// `anchor.root_dev` via descriptor-relative `*at` syscalls (`openat2`/`openat`, `fstatat`, `unlinkat`).
///
/// Enforces mount boundaries on every descent/reopen AND regular-file wipe (never descending into
/// or zeroing a different `st_dev` or Linux bind mount), safely repairs unreadable owned `000`
/// directories before enumeration, uses `O_CLOEXEC` / `F_DUPFD_CLOEXEC` everywhere, maintains
/// strict `O(depth)` path memory via one shared component stack, and returns an error if any
/// entries could not be cleaned up.
#[cfg(unix)]
fn best_effort_wipe_and_unlink_tree_at(root_fd: RawFd, anchor: UnixMountAnchor) -> Result<()> {
    // Verify `root_fd` itself matches `anchor.root_dev` before touching anything.
    {
        let mut root_st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(root_fd, &mut root_st) };
        if rc != 0 {
            bail!(
                "fstat workspace root_fd failed: {}",
                std::io::Error::last_os_error()
            );
        }
        if (root_st.st_mode & libc::S_IFMT) != libc::S_IFDIR
            || (root_st.st_dev as u64) != anchor.root_dev
        {
            bail!("workspace root_fd failed directory/mount-device verification");
        }
    }

    struct Frame {
        fd: Option<OwnedFd>,
        pending_subdirs: Vec<CString>,
        unremovable: HashSet<CString>,
        chmod_done: bool,
        dir_exhausted: bool,
    }

    impl Frame {
        fn record_unremovable(&mut self, name: CString) {
            if self.unremovable.len() < MAX_TRACKED_UNREMOVABLE_PER_DIR {
                self.unremovable.insert(name);
            } else {
                // Bound memory even in adversarial directories with huge numbers of unremovable entries.
                self.dir_exhausted = true;
            }
        }
    }

    let euid = unsafe { libc::geteuid() };
    let mut cleanup_failures = 0usize;
    // One shared relative-component stack (`stack.len() == rel_components.len() + 1` at loop head)
    // combined with bounded-batch `readdir` passes (`<= CLEANUP_DIR_BATCH_SIZE` entries per pass)
    // so directory traversal memory is strictly O(depth) independent of directory width.
    let mut rel_components: Vec<CString> = Vec::new();
    let mut stack: Vec<Frame> = vec![Frame {
        fd: None,
        pending_subdirs: Vec::new(),
        unremovable: HashSet::new(),
        chmod_done: false,
        dir_exhausted: false,
    }];

    while !stack.is_empty() {
        let stack_len = stack.len();
        let frame = stack.last_mut().expect("non-empty cleanup stack");
        let is_root = rel_components.is_empty();
        if frame.pending_subdirs.is_empty() && !frame.dir_exhausted {
            let reopened: Option<OwnedFd>;
            let cur_fd = if is_root {
                root_fd
            } else if let Some(ref f) = frame.fd {
                f.as_raw_fd()
            } else {
                match reopen_rel_dir_from_root(root_fd, &rel_components, anchor) {
                    Ok(f) => {
                        reopened = Some(f);
                        reopened.as_ref().expect("reopened fd").as_raw_fd()
                    }
                    Err(err) => {
                        if err.raw_os_error() != Some(libc::ENOENT) {
                            cleanup_failures += 1;
                        }
                        frame.dir_exhausted = true;
                        continue;
                    }
                }
            };
            // Ensure owned same-mount directory is readable/writable by owner so child unlinks
            // succeed even if a child process chmod'd a subdirectory read-only inside the sandbox.
            if !frame.chmod_done {
                frame.chmod_done = true;
                let mut cur_st: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe { libc::fstat(cur_fd, &mut cur_st) } == 0
                    && (cur_st.st_mode & libc::S_IFMT) == libc::S_IFDIR
                    && (cur_st.st_dev as u64) == anchor.root_dev
                    && cur_st.st_uid == euid
                {
                    let _ = unsafe { libc::fchmod(cur_fd, 0o700) };
                }
            }

            let wipe_here = is_staged_credential_subtree(&rel_components);
            let (entries, has_more) =
                match list_dir_entries_batch_at(cur_fd, &frame.unremovable, CLEANUP_DIR_BATCH_SIZE)
                {
                    Ok(batch) => batch,
                    Err(_) => {
                        cleanup_failures += 1;
                        frame.dir_exhausted = true;
                        continue;
                    }
                };
            if entries.is_empty() {
                frame.dir_exhausted = true;
            } else {
                for name in entries {
                    let mut st: libc::stat = unsafe { std::mem::zeroed() };
                    let rc = unsafe {
                        libc::fstatat(cur_fd, name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW)
                    };
                    if rc != 0 {
                        if std::io::Error::last_os_error().raw_os_error() != Some(libc::ENOENT) {
                            cleanup_failures += 1;
                            frame.record_unremovable(name);
                        }
                        continue;
                    }
                    match st.st_mode & libc::S_IFMT {
                        libc::S_IFDIR => {
                            if (st.st_dev as u64) != anchor.root_dev {
                                // Never descend into or mutate a mounted filesystem!
                                cleanup_failures += 1;
                                frame.record_unremovable(name);
                                continue;
                            }
                            frame.pending_subdirs.push(name);
                        }
                        libc::S_IFREG => {
                            if wipe_here && (st.st_dev as u64) == anchor.root_dev {
                                best_effort_wipe_regular_file_at(cur_fd, &name, &st, anchor);
                            }
                            if unsafe { libc::unlinkat(cur_fd, name.as_ptr(), 0) } != 0
                                && std::io::Error::last_os_error().raw_os_error()
                                    != Some(libc::ENOENT)
                            {
                                cleanup_failures += 1;
                                frame.record_unremovable(name);
                            }
                        }
                        _ => {
                            // Symlink, FIFO, socket, or device: never open/follow; unlink directly.
                            if unsafe { libc::unlinkat(cur_fd, name.as_ptr(), 0) } != 0
                                && std::io::Error::last_os_error().raw_os_error()
                                    != Some(libc::ENOENT)
                            {
                                cleanup_failures += 1;
                                frame.record_unremovable(name);
                            }
                        }
                    }
                }
                if !has_more {
                    frame.dir_exhausted = true;
                }
            }
        }

        if let Some(next_subdir) = frame.pending_subdirs.pop() {
            let reopened: Option<OwnedFd>;
            let cur_fd = if is_root {
                root_fd
            } else if let Some(ref f) = frame.fd {
                f.as_raw_fd()
            } else {
                match reopen_rel_dir_from_root(root_fd, &rel_components, anchor) {
                    Ok(f) => {
                        reopened = Some(f);
                        reopened.as_ref().expect("reopened fd").as_raw_fd()
                    }
                    Err(err) => {
                        if err.raw_os_error() != Some(libc::ENOENT) {
                            cleanup_failures += 1;
                        }
                        frame.pending_subdirs.clear();
                        frame.dir_exhausted = true;
                        continue;
                    }
                }
            };
            let open_res = match open_dir_at_nofollow(cur_fd, &next_subdir, anchor) {
                Ok(fd) => Ok(fd),
                Err(err) if err.raw_os_error() == Some(libc::EACCES) => {
                    match repair_unreadable_owned_dir_at(cur_fd, &next_subdir, anchor) {
                        Ok(true) => open_dir_at_nofollow(cur_fd, &next_subdir, anchor),
                        Ok(false) => Err(err),
                        Err(repair_err) => Err(repair_err),
                    }
                }
                Err(err) => Err(err),
            };
            let child_fd = match open_res {
                Ok(fd) => fd,
                Err(err) => {
                    match err.raw_os_error() {
                        Some(libc::ENOENT) => {}
                        Some(libc::EXDEV) => {
                            // Mount boundary (including Linux same-device bind mount): never touch.
                            cleanup_failures += 1;
                            frame.record_unremovable(next_subdir);
                        }
                        _ => {
                            if unsafe {
                                libc::unlinkat(cur_fd, next_subdir.as_ptr(), libc::AT_REMOVEDIR)
                            } != 0
                                && std::io::Error::last_os_error().raw_os_error()
                                    != Some(libc::ENOENT)
                            {
                                cleanup_failures += 1;
                                frame.record_unremovable(next_subdir);
                            }
                        }
                    }
                    continue;
                }
            };
            // Cap simultaneously open cached directory FDs so arbitrarily deep trees never hit EMFILE.
            if stack_len >= MAX_CACHED_CLEANUP_DIR_FDS {
                frame.fd = None;
            }
            rel_components.push(next_subdir);
            stack.push(Frame {
                fd: Some(child_fd),
                pending_subdirs: Vec::new(),
                unremovable: HashSet::new(),
                chmod_done: false,
                dir_exhausted: false,
            });
        } else if !frame.dir_exhausted {
            // More directory entries remain in the current directory; loop to fetch the next batch.
            continue;
        } else {
            let finished = stack.pop().expect("non-empty cleanup stack");
            // Drop the child directory FD before unlinking the directory from its parent.
            drop(finished.fd);
            if let Some(child_name) = rel_components.pop() {
                if let Some(parent) = stack.last_mut() {
                    let reopened: Option<OwnedFd>;
                    let parent_fd = if rel_components.is_empty() {
                        root_fd
                    } else if let Some(ref f) = parent.fd {
                        f.as_raw_fd()
                    } else {
                        match reopen_rel_dir_from_root(root_fd, &rel_components, anchor) {
                            Ok(f) => {
                                reopened = Some(f);
                                reopened.as_ref().expect("reopened fd").as_raw_fd()
                            }
                            Err(err) => {
                                if err.raw_os_error() != Some(libc::ENOENT) {
                                    cleanup_failures += 1;
                                }
                                parent.record_unremovable(child_name);
                                continue;
                            }
                        }
                    };
                    if unsafe {
                        libc::unlinkat(parent_fd, child_name.as_ptr(), libc::AT_REMOVEDIR)
                    } != 0
                        && std::io::Error::last_os_error().raw_os_error() != Some(libc::ENOENT)
                    {
                        cleanup_failures += 1;
                        parent.record_unremovable(child_name);
                    }
                }
            }
        }
    }

    if cleanup_failures > 0 {
        bail!("incomplete sandbox cleanup ({cleanup_failures} failure(s))");
    }
    Ok(())
}

/// [R13-SC-H4] Non-Unix/Windows cleanup delegates directly to Rust's race-protected
/// `std::fs::remove_dir_all` (which traverses via directory handles and refuses to follow NTFS
/// junctions/symlinks or overwrite externally hard-linked files), avoiding any pathname pre-walk.
#[cfg(any(test, not(unix)))]
fn cleanup_workspace_root_non_unix(root: &Path) {
    if let Err(err) = fs::remove_dir_all(root)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            root = %root.display(),
            error = %err,
            "CleanWorkspace failed to remove workspace root directory"
        );
    }
}

#[cfg(all(test, unix))]
fn best_effort_wipe_file(path: &Path) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if !meta.file_type().is_file() {
        return;
    }
    // Never zero-fill hardlinks (`nlink > 1`) so an isolated sandbox can never overwrite host files.
    let safe_to_overwrite = meta.nlink() == 1
        && meta.len() <= MAX_CREDENTIAL_FILE_BYTES as u64
        && !is_sparse_regular_file_stat(meta.len(), meta.blocks());

    let len = meta.len();
    if safe_to_overwrite && len > 0 {
        let mut opts = fs::OpenOptions::new();
        opts.write(true);
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
        if let Ok(mut file) = opts.open(path) {
            let verified = match file.metadata() {
                Ok(fmeta) => {
                    fmeta.file_type().is_file()
                        && fmeta.dev() == meta.dev()
                        && fmeta.ino() == meta.ino()
                        && fmeta.nlink() == 1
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

/// Maximum JSON container nesting depth permitted during PII/secret auditing before failing
/// closed with [`StrictJsonParseError::LimitExceeded`].
const MAX_AUDIT_JSON_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrictJsonLimitKind {
    DuplicateKey,
    LimitExceeded,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StrictJsonParseError {
    DuplicateKey(String),
    LimitExceeded(String),
    Syntax(String),
}

impl fmt::Display for StrictJsonParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateKey(msg) | Self::LimitExceeded(msg) | Self::Syntax(msg) => {
                f.write_str(msg)
            }
        }
    }
}

struct StrictAuditJsonSeed<'a> {
    nodes: &'a mut usize,
    depth: usize,
    kind: &'a mut Option<StrictJsonLimitKind>,
}

struct StrictAuditJsonVisitor<'a> {
    nodes: &'a mut usize,
    depth: usize,
    kind: &'a mut Option<StrictJsonLimitKind>,
}

impl<'de> DeserializeSeed<'de> for StrictAuditJsonSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        *self.nodes = self.nodes.saturating_add(1);
        if *self.nodes > crate::policy::MAX_JSON_NODES {
            *self.kind = Some(StrictJsonLimitKind::LimitExceeded);
            return Err(serde::de::Error::custom(format!(
                "JSON document exceeds maximum node limit ({})",
                crate::policy::MAX_JSON_NODES
            )));
        }
        if self.depth > MAX_AUDIT_JSON_DEPTH {
            *self.kind = Some(StrictJsonLimitKind::LimitExceeded);
            return Err(serde::de::Error::custom(format!(
                "JSON document exceeds maximum nesting depth ({MAX_AUDIT_JSON_DEPTH})"
            )));
        }
        deserializer.deserialize_any(StrictAuditJsonVisitor {
            nodes: self.nodes,
            depth: self.depth,
            kind: self.kind,
        })
    }
}

impl<'de> Visitor<'de> for StrictAuditJsonVisitor<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON floating-point value"))
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out = Vec::new();
        while let Some(elem) = seq.next_element_seed(StrictAuditJsonSeed {
            nodes: self.nodes,
            depth: self.depth.saturating_add(1),
            kind: self.kind,
        })? {
            out.push(elem);
        }
        Ok(Value::Array(out))
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut out = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if out.contains_key(&key) {
                *self.kind = Some(StrictJsonLimitKind::DuplicateKey);
                return Err(serde::de::Error::custom("duplicate JSON key"));
            }
            let val = map.next_value_seed(StrictAuditJsonSeed {
                nodes: self.nodes,
                depth: self.depth.saturating_add(1),
                kind: self.kind,
            })?;
            out.insert(key, val);
        }
        Ok(Value::Object(out))
    }
}

/// Strictly parses a JSON byte slice while distinguishing duplicate keys (`DuplicateKey`),
/// parser node/depth resource-limit exhaustion (`LimitExceeded`), and ordinary syntax errors
/// (`Syntax`) so every JSON audit path fails closed on `LimitExceeded` (`[R8-SC-M3]`).
fn parse_strict_json_value(bytes: &[u8]) -> std::result::Result<Value, StrictJsonParseError> {
    let mut nodes = 0usize;
    let mut kind: Option<StrictJsonLimitKind> = None;
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let seed = StrictAuditJsonSeed {
        nodes: &mut nodes,
        depth: 0,
        kind: &mut kind,
    };
    match seed.deserialize(&mut de) {
        Ok(val) => match de.end() {
            Ok(()) => Ok(val),
            Err(err) => Err(StrictJsonParseError::Syntax(format!(
                "trailing tokens after JSON value: {err}"
            ))),
        },
        Err(err) => {
            let msg = err.to_string();
            match kind {
                Some(StrictJsonLimitKind::DuplicateKey) => {
                    Err(StrictJsonParseError::DuplicateKey(msg))
                }
                Some(StrictJsonLimitKind::LimitExceeded) => {
                    Err(StrictJsonParseError::LimitExceeded(msg))
                }
                None if msg.contains("recursion limit exceeded") => {
                    Err(StrictJsonParseError::LimitExceeded(msg))
                }
                None => Err(StrictJsonParseError::Syntax(msg)),
            }
        }
    }
}

fn parse_strict_json_str(s: &str) -> std::result::Result<Value, StrictJsonParseError> {
    parse_strict_json_value(s.as_bytes())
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum AuditScope {
    Root,
    Request,
    Metadata,
    TurnMetadata,
    Payload,
}

impl AuditScope {
    fn nested(self) -> Self {
        match self {
            Self::Metadata | Self::TurnMetadata => Self::Metadata,
            _ => Self::Payload,
        }
    }

    fn field(self, key: &str, value: &Value) -> Self {
        if self != Self::Payload && key.eq_ignore_ascii_case("x-codex-turn-metadata") {
            return Self::TurnMetadata;
        }
        if self == Self::Root && key == "request" && value.is_object() {
            return Self::Request;
        }
        if matches!(self, Self::Root | Self::Request) {
            let lower = key.to_ascii_lowercase();
            if matches!(lower.as_str(), "metadata" | "client_metadata") || is_email_key(&lower) {
                return Self::Metadata;
            }
        }
        self.nested()
    }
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
    forbidden_literals_folded: Vec<String>,
    literal_sources: Vec<&'static str>,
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
            forbidden_literals_folded: Vec::new(),
            literal_sources: Vec::new(),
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
            self.add_literal(lit, "user");
        }
        self
    }

    fn add_literal(&mut self, lit: String, source: &'static str) {
        if lit.trim().is_empty() {
            return;
        }
        if let Some(i) = self.forbidden_literals.iter().position(|v| v == &lit) {
            if source == "user" || self.literal_sources[i] == "hostname" {
                self.literal_sources[i] = source;
            }
            return;
        }
        self.forbidden_literals_folded.push(unicode_case_fold(&lit));
        self.forbidden_literals.push(lit);
        self.literal_sources.push(source);
    }

    pub fn with_local_hints(self, profile: Option<&Path>) -> Self {
        self.with_local_hints_for_staged_profile(profile, StagedAuthProfile::DiscoverHost)
    }

    pub fn with_local_hints_for_staged_profile(
        mut self,
        source_profile: Option<&Path>,
        profile: StagedAuthProfile<'_>,
    ) -> Self {
        if self.mode != PiiMode::Off {
            for host in local_host_hints() {
                self.add_literal(host, "hostname");
            }
            for lit in profile_hints_for_staged_profile(source_profile, profile) {
                let source = if lit.contains('@') {
                    "email"
                } else {
                    "profile"
                };
                self.add_literal(lit, source);
            }
        }
        self
    }

    fn literal_tag(&self, idx: usize) -> String {
        format!("forbidden_literal[{}:{idx}]", self.literal_sources[idx])
    }

    fn short_host(&self, idx: usize) -> bool {
        self.literal_sources[idx] == "hostname"
            && self.forbidden_literals[idx].len() < 8
            && !self.forbidden_literals[idx].contains('.')
    }

    fn folded_literal_matches(&self, idx: usize, text: &str, literal: &str) -> bool {
        if !self.short_host(idx) {
            return text.contains(literal);
        }
        text.char_indices().any(|(start, _)| {
            text[start..].strip_prefix(literal).is_some_and(|tail| {
                !text[..start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric)
                    && !tail.chars().next().is_some_and(char::is_alphanumeric)
            })
        })
    }

    fn byte_literal_matches(&self, idx: usize, bytes: &[u8], literal: &[u8]) -> bool {
        if self.short_host(idx) {
            self.folded_literal_matches(
                idx,
                &unicode_case_fold(&String::from_utf8_lossy(bytes)),
                &self.forbidden_literals_folded[idx],
            )
        } else {
            bytes_contain_ignore_ascii_case(bytes, literal)
        }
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

        let (decoded, is_single_zstd, wrapper_metadata) =
            decode_request_body(body, content_encoding)?;
        let has_wrapper_metadata = !wrapper_metadata.is_empty();
        let mut wrapper_warnings = Vec::new();
        if has_wrapper_metadata {
            for chunk in &wrapper_metadata {
                for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                    if !lit.is_empty() && self.byte_literal_matches(idx, chunk, lit.as_bytes()) {
                        push_unique(&mut wrapper_warnings, self.literal_tag(idx));
                    }
                }
                let lossy = String::from_utf8_lossy(chunk);
                self.audit_string_into(&lossy, &mut wrapper_warnings);
                if contains_email_address_or_percent_decoded(&lossy) {
                    push_unique(
                        &mut wrapper_warnings,
                        "email_in_metadata_or_system_reminder",
                    );
                }
            }
            if wrapper_metadata.len() > 1 {
                let joined = wrapper_metadata.concat();
                for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                    if !lit.is_empty() && self.byte_literal_matches(idx, &joined, lit.as_bytes()) {
                        push_unique(&mut wrapper_warnings, self.literal_tag(idx));
                    }
                }
                let joined_lossy = String::from_utf8_lossy(&joined);
                self.audit_string_into(&joined_lossy, &mut wrapper_warnings);
                if contains_email_address_or_percent_decoded(&joined_lossy) {
                    push_unique(
                        &mut wrapper_warnings,
                        "email_in_metadata_or_system_reminder",
                    );
                }
            }
        }

        let mut json_val = match parse_strict_json_value(&decoded) {
            Ok(v) => v,
            Err(StrictJsonParseError::DuplicateKey(_)) => {
                bail!(
                    "PII guard ({} mode, fail-closed) refused JSON request body containing duplicate object keys",
                    self.mode
                );
            }
            Err(StrictJsonParseError::LimitExceeded(err)) => {
                bail!(
                    "PII guard ({} mode, fail-closed) refused JSON request body exceeding parser resource limits: {err}",
                    self.mode
                );
            }
            Err(StrictJsonParseError::Syntax(err)) => {
                if looks_like_json(&decoded) {
                    bail!(
                        "PII guard ({} mode, fail-closed) refused malformed or excessively nested JSON request body: {err}",
                        self.mode
                    );
                }
                return self.audit_non_json_body(
                    body,
                    &decoded,
                    orig_encoding,
                    is_single_zstd,
                    has_wrapper_metadata,
                    wrapper_warnings,
                );
            }
        };

        let original_text = std::str::from_utf8(&decoded)
            .context("valid JSON request body must be UTF-8")?;
        let mut pre_warnings = wrapper_warnings;
        self.audit_string_into(original_text, &mut pre_warnings);
        self.audit_json_value_for_residual_pii(&json_val, AuditScope::Root, 0, &mut pre_warnings);

        let mut scrubbed_fields = Vec::new();
        if has_wrapper_metadata {
            push_unique(&mut scrubbed_fields, "compressed_wrapper_metadata");
        }
        let json_modified = self.scrub_json_root(&mut json_val, &mut scrubbed_fields)?;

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
        self.audit_json_value_for_residual_pii(&json_val, AuditScope::Root, 0, &mut remaining_warnings);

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
        is_single_zstd: bool,
        has_wrapper_metadata: bool,
        wrapper_warnings: Vec<String>,
    ) -> Result<(Vec<u8>, Option<String>, PiiAuditReport)> {
        let Ok(text) = std::str::from_utf8(decoded) else {
            bail!(
                "PII guard ({} mode, fail-closed) refused non-UTF-8 / binary request body ({} bytes)",
                self.mode,
                decoded.len()
            );
        };

        let warnings = self.audit_for_residual_pii(text);
        if self.mode == PiiMode::Block
            && (has_wrapper_metadata || !wrapper_warnings.is_empty() || !warnings.is_empty())
        {
            let mut all_warnings = wrapper_warnings;
            for w in warnings {
                push_unique(&mut all_warnings, w);
            }
            bail!(
                "PII guard (Block mode) refused non-JSON request: wrapper_metadata={has_wrapper_metadata}, warnings={:?}",
                all_warnings
            );
        }
        if self.mode == PiiMode::Scrub && has_hard_fail_residual(&warnings) {
            bail!(
                "PII guard (Scrub mode, fail-closed) refused non-JSON request: residual PII={:?}",
                warnings
            );
        }

        if has_wrapper_metadata {
            let report = PiiAuditReport {
                scrubbed_fields: vec!["compressed_wrapper_metadata".to_string()],
                remaining_warnings: warnings,
                blocked: false,
            };
            if is_single_zstd {
                let recompressed = zstd::encode_all(decoded, 3)
                    .context("re-compress scrubbed non-JSON request body with zstd")?;
                return Ok((recompressed, Some("zstd".to_string()), report));
            }
            return Ok((decoded.to_vec(), None, report));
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
    /// - `"forbidden_literal[<source>:<i>]"` for a match against a configured literal
    /// - `"userEmail_marker"` for `# userEmail` or `userEmail:`
    /// - `"instruction_file_leak"` for `CLAUDE.md` / `AGENTS.md` instruction injection markers
    /// - `"user_rules_block"` for residual `<user_rules>` / `<user_information>` tags
    /// - `"personal_home_path"` for personal `$HOME` paths
    /// - `"email_in_metadata_or_system_reminder"` for email patterns inside metadata or
    ///   `<system-reminder>` / `<user_info>` / `<user_rules>` / `<user_information>` blocks
    pub fn audit_for_residual_pii(&self, text: &str) -> Vec<String> {
        let mut warnings = self.audit_plain_text_for_residual_pii(text);
        match parse_strict_json_str(text) {
            Ok(val) => {
                self.audit_json_value_for_residual_pii(&val, AuditScope::Root, 0, &mut warnings);
            }
            Err(StrictJsonParseError::DuplicateKey(_)) => {
                push_unique(&mut warnings, "duplicate_json_key");
            }
            Err(StrictJsonParseError::LimitExceeded(_)) => {
                push_unique(&mut warnings, "json_limit_exceeded");
            }
            Err(StrictJsonParseError::Syntax(_)) => {}
        }
        warnings
    }

    fn audit_plain_text_for_residual_pii(&self, text: &str) -> Vec<String> {
        let mut warnings = Vec::new();
        self.audit_string_into(text, &mut warnings);
        warnings
    }

    fn audit_forbidden_literals_into(&self, text: &str, warnings: &mut Vec<String>) {
        if self.forbidden_literals_folded.is_empty() {
            return;
        }
        let folded = unicode_case_fold(text);
        for (idx, folded_lit) in self.forbidden_literals_folded.iter().enumerate() {
            if !folded_lit.is_empty() && self.folded_literal_matches(idx, &folded, folded_lit) {
                push_unique(warnings, self.literal_tag(idx));
            }
        }
    }

    fn audit_string_into(&self, text: &str, warnings: &mut Vec<String>) {
        // 1. Forbidden literals (full Unicode case-folded substring check, `[R11-SC-M9]`).
        self.audit_forbidden_literals_into(text, warnings);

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
            self.audit_forbidden_literals_into(&decoded, warnings);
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
        scope: AuditScope,
        string_json_depth: usize,
        warnings: &mut Vec<String>,
    ) {
        let in_metadata = scope.nested() == AuditScope::Metadata;
        match val {
            Value::String(s) => {
                self.audit_string_into(s, warnings);
                if in_metadata && contains_email_address_or_percent_decoded(s) {
                    push_unique(warnings, "email_in_metadata_or_system_reminder");
                }
                let trimmed = s.trim_start();
                if scope == AuditScope::TurnMetadata
                    || trimmed.starts_with('{')
                    || trimmed.starts_with('[')
                {
                    match parse_strict_json_str(s) {
                        Ok(inner) => {
                            if string_json_depth < MAX_STRINGIFIED_JSON_DEPTH {
                                self.audit_json_value_for_residual_pii(
                                    &inner,
                                    scope.nested(),
                                    string_json_depth + 1,
                                    warnings,
                                );
                            } else {
                                // [R9-SC-M1] Fail closed when another stringified JSON container
                                // remains at the recursion depth cap instead of scanning only as
                                // escaped text.
                                push_unique(warnings, "json_limit_exceeded");
                            }
                        }
                        Err(StrictJsonParseError::DuplicateKey(_)) => {
                            // Ambiguous JSON cannot establish that every decoded value is safe.
                            push_unique(warnings, "duplicate_json_key");
                        }
                        Err(StrictJsonParseError::LimitExceeded(_)) => {
                            push_unique(warnings, "json_limit_exceeded");
                        }
                        Err(_) if scope == AuditScope::TurnMetadata => {
                            push_unique(warnings, "unparseable_turn_metadata");
                        }
                        Err(_) => {}
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.audit_json_value_for_residual_pii(
                        item,
                        scope.nested(),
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
                    let child_scope = scope.field(k, v);
                    self.audit_json_value_for_residual_pii(
                        v,
                        child_scope,
                        string_json_depth,
                        warnings,
                    );
                }
            }
            _ => {}
        }
    }

    /// Audits an HTTP request line (target + query string) and all non-exempt HTTP request
    /// headers for PII / forbidden literals / embedded secrets / residual leaks.
    ///
    /// - Exempts ONLY strict outbound auth credential headers (`is_skipped_secret_header_for_pii_audit`).
    /// - Checks request line, target, query string, and all non-exempt headers (raw, percent-decoded,
    ///   and recursively parsed JSON values/keys) for emails, `$HOME`, macOS temp hashes, forbidden
    ///   literals, and embedded secrets.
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
        //    structured JSON metadata headers (`x-codex-turn-metadata`, etc.) strictly without
        //    duplicate keys even though `x-codex-turn-metadata` is also ZK-masked on the wire.
        for (name, value) in headers {
            let lower = name.to_ascii_lowercase();
            if is_structured_metadata_header(&lower) {
                match parse_strict_json_str(value) {
                    Ok(meta_val) => {
                        self.audit_json_value_for_residual_pii(&meta_val, AuditScope::Metadata, 0, &mut warnings);
                    }
                    Err(StrictJsonParseError::DuplicateKey(_)) => {
                        if self.mode == PiiMode::Block {
                            bail!(
                                "PII guard (Block mode) refused duplicate JSON key in {lower} header"
                            );
                        }
                        push_unique(&mut warnings, "duplicate_json_key");
                    }
                    Err(StrictJsonParseError::LimitExceeded(err)) => {
                        if self.mode == PiiMode::Block {
                            bail!(
                                "PII guard (Block mode) refused {lower} header exceeding JSON resource limits: {err}"
                            );
                        }
                        push_unique(&mut warnings, "json_limit_exceeded");
                    }
                    Err(StrictJsonParseError::Syntax(err)) => {
                        if self.mode == PiiMode::Block {
                            bail!(
                                "PII guard (Block mode) refused unparseable {lower} header: {err}"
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
            if value == METADATA_HEADER_SCRUB_ERROR_SENTINEL {
                push_unique(&mut warnings, "duplicate_json_key");
                continue;
            }
            let trimmed_val = value.trim();
            if (trimmed_val.starts_with('{') && trimmed_val.ends_with('}'))
                || (trimmed_val.starts_with('[') && trimmed_val.ends_with(']'))
            {
                match parse_strict_json_str(trimmed_val) {
                    Ok(parsed_val) => {
                        self.audit_json_value_for_residual_pii(&parsed_val, AuditScope::Metadata, 0, &mut warnings);
                    }
                    Err(StrictJsonParseError::DuplicateKey(_)) => {
                        push_unique(&mut warnings, "duplicate_json_key");
                    }
                    Err(StrictJsonParseError::LimitExceeded(_)) => {
                        push_unique(&mut warnings, "json_limit_exceeded");
                    }
                    Err(StrictJsonParseError::Syntax(_)) => {}
                }
            } else if trimmed_val.starts_with('"')
                && trimmed_val.ends_with('"')
                && trimmed_val.contains('\\')
                && let Ok(decoded_json_str) = serde_json::from_str::<String>(trimmed_val)
            {
                self.audit_string_into(&decoded_json_str, &mut warnings);
                if contains_email_address_or_percent_decoded(&decoded_json_str) {
                    push_unique(&mut warnings, "email_in_metadata_or_system_reminder");
                }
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
            if !lit.is_empty() && self.byte_literal_matches(idx, payload, lit.as_bytes()) {
                push_unique(&mut warnings, self.literal_tag(idx));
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
        self.audit_response_for_receipt_with_secrets(response_body, response_headers_redacted, &[])
    }

    /// Audits an HTTP/WS response body and redacted response headers before writing receipts,
    /// ALSO scanning every keyed-channel reassembled stream text, parsed JSON tool-argument
    /// string, raw response text, and compressed wrapper metadata against `extra_secret_values`
    /// (untyped turn request & upstream response credentials) even when `PiiMode::Off`.
    pub fn audit_response_for_receipt_with_secrets(
        &self,
        response_body: &[u8],
        response_headers_redacted: &[(String, String)],
        extra_secret_values: &[&str],
    ) -> Vec<String> {
        let typed_secrets: Vec<crate::http::TypedSecretSlice<'_>> = extra_secret_values
            .iter()
            .map(|s| crate::http::TypedSecretSlice {
                header_name: "",
                value: s.as_bytes(),
            })
            .collect();
        self.audit_response_for_receipt_with_typed_secrets(
            response_body,
            response_headers_redacted,
            &typed_secrets,
        )
    }

    /// Audits an HTTP/WS response body and redacted response headers before writing receipts,
    /// ALSO scanning every keyed-channel reassembled stream text (with separate SSE vs NDJSON
    /// reconstruction buffers, `[R9-SC-H2]`), parsed JSON tool-argument string, raw response text,
    /// and compressed wrapper metadata against typed `extra_secrets` (preserving request `Cookie`
    /// vs response `Set-Cookie` vs `Authorization` header context, `[R9-SC-H3]`) even when
    /// `PiiMode::Off`.
    pub fn audit_response_for_receipt_with_typed_secrets(
        &self,
        response_body: &[u8],
        response_headers_redacted: &[(String, String)],
        extra_secrets: &[crate::http::TypedSecretSlice<'_>],
    ) -> Vec<String> {
        let run_pii = self.mode != PiiMode::Off;
        let secret_slices: Vec<crate::http::TypedSecretSlice<'_>> = extra_secrets
            .iter()
            .copied()
            .filter(|s| s.value.len() >= 6)
            .collect();
        if !run_pii && secret_slices.is_empty() {
            return Vec::new();
        }

        let mut warnings = Vec::new();

        for (name, value) in response_headers_redacted {
            if run_pii {
                self.audit_response_text_into(name, &mut warnings);
                self.audit_response_text_into(value, &mut warnings);
                if value.contains('%') {
                    let decoded = percent_decode_lossy(value);
                    self.audit_response_text_into(&decoded, &mut warnings);
                }
            }
            if !secret_slices.is_empty() {
                scan_haystacks_for_extra_secrets(
                    &[
                        ("response_header_name", name.as_bytes()),
                        ("response_header_value", value.as_bytes()),
                    ],
                    &secret_slices,
                    &mut warnings,
                );
            }
        }

        if !response_body.is_empty() {
            let mut wrapper_meta: Vec<Vec<u8>> = Vec::new();
            let mut meta_bytes = 0usize;
            let mut decoded_cow: Option<std::borrow::Cow<'_, [u8]>> =
                Some(std::borrow::Cow::Borrowed(response_body));
            let mut layers = 0usize;

            while let Some(current_cow) = decoded_cow.as_ref() {
                let current = current_cow.as_ref();
                if is_zstd_frame_magic(current) {
                    if layers >= MAX_CONTENT_ENCODING_LAYERS {
                        push_unique(&mut warnings, "response_body_decode_error");
                        decoded_cow = None;
                        break;
                    }
                    layers += 1;
                    if extract_zstd_skippable_metadata(current, &mut wrapper_meta, &mut meta_bytes)
                        .is_err()
                    {
                        push_unique(&mut warnings, "response_body_decode_error");
                    }
                    match crate::http::zstd_decode_bounded(current, MAX_DECOMPRESSED_BODY_BYTES) {
                        Ok(decoded) => {
                            decoded_cow = Some(std::borrow::Cow::Owned(decoded));
                        }
                        Err(_) => {
                            push_unique(&mut warnings, "response_body_decode_error");
                            decoded_cow = None;
                            break;
                        }
                    }
                } else if current.starts_with(&GZIP_MAGIC) {
                    if layers >= MAX_CONTENT_ENCODING_LAYERS {
                        push_unique(&mut warnings, "response_body_decode_error");
                        decoded_cow = None;
                        break;
                    }
                    layers += 1;
                    match gunzip_bounded_with_metadata(
                        current,
                        MAX_DECOMPRESSED_BODY_BYTES,
                        Some((&mut wrapper_meta, &mut meta_bytes)),
                    ) {
                        Ok(decoded) => {
                            decoded_cow = Some(std::borrow::Cow::Owned(decoded));
                        }
                        Err(_) => {
                            push_unique(&mut warnings, "response_body_decode_error");
                            decoded_cow = None;
                            break;
                        }
                    }
                } else {
                    break;
                }
            }

            for chunk in &wrapper_meta {
                if run_pii {
                    for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                        if !lit.is_empty() && self.byte_literal_matches(idx, chunk, lit.as_bytes())
                        {
                            push_unique(&mut warnings, self.literal_tag(idx));
                        }
                    }
                    let meta_text = String::from_utf8_lossy(chunk);
                    self.audit_response_text_into(&meta_text, &mut warnings);
                }
                if !secret_slices.is_empty() {
                    scan_haystacks_for_extra_secrets(
                        &[("response_wrapper_meta", chunk.as_slice())],
                        &secret_slices,
                        &mut warnings,
                    );
                }
            }
            if wrapper_meta.len() > 1 {
                let joined = wrapper_meta.concat();
                if run_pii {
                    for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                        if !lit.is_empty()
                            && self.byte_literal_matches(idx, &joined, lit.as_bytes())
                        {
                            push_unique(&mut warnings, self.literal_tag(idx));
                        }
                    }
                    let joined_text = String::from_utf8_lossy(&joined);
                    self.audit_response_text_into(&joined_text, &mut warnings);
                }
                if !secret_slices.is_empty() {
                    scan_haystacks_for_extra_secrets(
                        &[("response_wrapper_meta_joined", joined.as_slice())],
                        &secret_slices,
                        &mut warnings,
                    );
                }
            }

            if let Some(decoded_cow) = decoded_cow {
                let bytes = decoded_cow.as_ref();

                if run_pii {
                    for (idx, lit) in self.forbidden_literals.iter().enumerate() {
                        if !lit.is_empty() && self.byte_literal_matches(idx, bytes, lit.as_bytes())
                        {
                            push_unique(&mut warnings, self.literal_tag(idx));
                        }
                    }
                }
                if !secret_slices.is_empty() {
                    scan_haystacks_for_extra_secrets(
                        &[("response_body", bytes)],
                        &secret_slices,
                        &mut warnings,
                    );
                }

                let text_lossy = String::from_utf8_lossy(bytes);
                // Strip one optional leading UTF-8 BOM (`\u{FEFF}`) per WHATWG SSE / JSON parsers.
                let text = text_lossy.strip_prefix('\u{FEFF}').unwrap_or(&text_lossy);
                if run_pii {
                    self.audit_response_text_into(text, &mut warnings);
                }
                let mut sse_channels: BTreeMap<StreamDeltaChannel, String> = BTreeMap::new();
                let mut ndjson_channels: BTreeMap<StreamDeltaChannel, String> = BTreeMap::new();
                match parse_strict_json_str(text) {
                    Ok(val) => {
                        if run_pii {
                            self.audit_response_json_value(&val, 0, &mut warnings);
                        }
                        scan_json_value_for_extra_secrets(
                            &val,
                            "response_json_string",
                            &secret_slices,
                            &mut warnings,
                        );
                        if matches!(&val, Value::Array(_) | Value::Object(_)) {
                            append_streamed_response_deltas(&val, &mut sse_channels);
                        }
                    }
                    Err(StrictJsonParseError::DuplicateKey(_)) => {
                        push_unique(&mut warnings, "response_duplicate_json_key");
                    }
                    Err(StrictJsonParseError::LimitExceeded(_)) => {
                        push_unique(&mut warnings, "response_json_limit_exceeded");
                    }
                    Err(StrictJsonParseError::Syntax(_)) => {
                        // Multi-chunk SSE (`data: {...}`, including multi-line `data:` events and
                        // `data: [...]` arrays) or NDJSON (`{...}` / `[...]`) streaming response:
                        // audit every JSON event individually (for BOTH PII and decoded-value
                        // credentials!) AND reassemble streamed deltas per keyed channel into
                        // SEPARATE SSE vs NDJSON maps (`[R9-SC-H2]`) so neither stream format can
                        // break up or conceal a forbidden literal spanning two genuine deltas of
                        // the other format.
                        const MAX_SSE_EVENT_DATA_LINES: usize = 4096;
                        const MAX_SSE_EVENT_BUFFER_BYTES: usize = 8 * 1024 * 1024;
                        let mut sse_data_lines: Vec<&str> = Vec::new();
                        let mut sse_data_bytes: usize = 0;
                        let mut sse_event_over_budget = false;
                        let flush_sse_event = |data_lines: &mut Vec<&str>,
                                               data_bytes: &mut usize,
                                               channels: &mut BTreeMap<StreamDeltaChannel, String>,
                                               warnings: &mut Vec<String>| {
                            if data_lines.is_empty() {
                                return;
                            }
                            let joined_cow: std::borrow::Cow<'_, str> = if data_lines.len() == 1 {
                                std::borrow::Cow::Borrowed(data_lines[0])
                            } else {
                                std::borrow::Cow::Owned(data_lines.join("\n"))
                            };
                            let trimmed = joined_cow.trim();
                            if !trimmed.is_empty() && trimmed != "[DONE]" {
                                match parse_strict_json_str(trimmed) {
                                    Ok(event_val) => {
                                        if run_pii {
                                            self.audit_response_json_value(&event_val, 0, warnings);
                                        }
                                        scan_json_value_for_extra_secrets(
                                            &event_val,
                                            "response_sse_json_string",
                                            &secret_slices,
                                            warnings,
                                        );
                                        append_streamed_response_deltas(&event_val, channels);
                                    }
                                    Err(StrictJsonParseError::DuplicateKey(_)) => {
                                        push_unique(warnings, "response_duplicate_json_key");
                                    }
                                    Err(StrictJsonParseError::LimitExceeded(_)) => {
                                        push_unique(warnings, "response_json_limit_exceeded");
                                    }
                                    Err(StrictJsonParseError::Syntax(_)) if data_lines.len() > 1 => {
                                        // Fallback for compact blank-line-free SSE streams where each
                                        // `data:` line holds its own standalone JSON event.
                                        for single in data_lines.iter() {
                                            let s = single.trim();
                                            if s.is_empty() || s == "[DONE]" {
                                                continue;
                                            }
                                            match parse_strict_json_str(s) {
                                                Ok(event_val) => {
                                                    if run_pii {
                                                        self.audit_response_json_value(
                                                            &event_val, 0, warnings,
                                                        );
                                                    }
                                                    scan_json_value_for_extra_secrets(
                                                        &event_val,
                                                        "response_sse_json_string",
                                                        &secret_slices,
                                                        warnings,
                                                    );
                                                    append_streamed_response_deltas(
                                                        &event_val, channels,
                                                    );
                                                }
                                                Err(StrictJsonParseError::DuplicateKey(_)) => {
                                                    push_unique(
                                                        warnings,
                                                        "response_duplicate_json_key",
                                                    );
                                                }
                                                Err(StrictJsonParseError::LimitExceeded(_)) => {
                                                    push_unique(
                                                        warnings,
                                                        "response_json_limit_exceeded",
                                                    );
                                                }
                                                Err(StrictJsonParseError::Syntax(_)) => {}
                                            }
                                        }
                                    }
                                    Err(StrictJsonParseError::Syntax(_)) => {}
                                }
                            }
                            data_lines.clear();
                            *data_bytes = 0;
                        };

                        // Stream SSE lines lazily on CRLF (`\r\n`), LF (`\n`), AND lone CR (`\r`)
                        // per WHATWG SSE with zero upfront line-table allocation (`[R8-SC-M4]`:
                        // dispatch ONLY on strictly empty lines `line.is_empty()` and compare
                        // SSE field names literally without trimming leading whitespace).
                        for line in SseLines::new(text) {
                            if line.is_empty() {
                                if sse_event_over_budget {
                                    sse_event_over_budget = false;
                                    sse_data_lines.clear();
                                    sse_data_bytes = 0;
                                } else {
                                    flush_sse_event(
                                        &mut sse_data_lines,
                                        &mut sse_data_bytes,
                                        &mut sse_channels,
                                        &mut warnings,
                                    );
                                }
                                continue;
                            }
                            // WHATWG SSE comment line (leading `:`): ignore without ending event.
                            if line.starts_with(':') {
                                continue;
                            }
                            let (field, payload) = match line.split_once(':') {
                                Some((f, rest)) => (f, rest.strip_prefix(' ').unwrap_or(rest)),
                                None => (line, ""),
                            };
                            if field == "data" {
                                if sse_event_over_budget {
                                    continue;
                                }
                                let added_bytes = payload
                                    .len()
                                    .saturating_add(usize::from(!sse_data_lines.is_empty()));
                                if sse_data_lines.len() >= MAX_SSE_EVENT_DATA_LINES
                                    || sse_data_bytes.saturating_add(added_bytes)
                                        > MAX_SSE_EVENT_BUFFER_BYTES
                                {
                                    // Fail closed on over-budget SSE events rather than splitting
                                    // half-fragments and silently dropping unparseable JSON.
                                    push_unique(&mut warnings, "response_sse_event_over_budget");
                                    sse_data_lines.clear();
                                    sse_data_bytes = 0;
                                    sse_event_over_budget = true;
                                    continue;
                                }
                                sse_data_bytes = sse_data_bytes.saturating_add(added_bytes);
                                sse_data_lines.push(payload);
                            } else {
                                // [R9-SC-H2] Parse standalone `{...}` / `[...]` NDJSON lines into
                                // their own separate `ndjson_channels` map WITHOUT mutating
                                // `sse_data_lines` or `sse_channels`, so an injected standalone
                                // JSON line can never split or conceal an SSE delta sequence (nor
                                // can an unclosed `data:` line hide NDJSON lines).
                                let candidate = line.trim();
                                if candidate.starts_with('{') || candidate.starts_with('[') {
                                    match parse_strict_json_str(candidate) {
                                        Ok(event_val) => {
                                            if run_pii {
                                                self.audit_response_json_value(
                                                    &event_val,
                                                    0,
                                                    &mut warnings,
                                                );
                                            }
                                            scan_json_value_for_extra_secrets(
                                                &event_val,
                                                "response_ndjson_string",
                                                &secret_slices,
                                                &mut warnings,
                                            );
                                            append_streamed_response_deltas(
                                                &event_val,
                                                &mut ndjson_channels,
                                            );
                                        }
                                        Err(StrictJsonParseError::DuplicateKey(_)) => {
                                            push_unique(
                                                &mut warnings,
                                                "response_duplicate_json_key",
                                            );
                                        }
                                        Err(StrictJsonParseError::LimitExceeded(_)) => {
                                            push_unique(
                                                &mut warnings,
                                                "response_json_limit_exceeded",
                                            );
                                        }
                                        Err(StrictJsonParseError::Syntax(_)) => {}
                                    }
                                }
                            }
                        }
                        if !sse_event_over_budget {
                            flush_sse_event(
                                &mut sse_data_lines,
                                &mut sse_data_bytes,
                                &mut sse_channels,
                                &mut warnings,
                            );
                        }
                    }
                }

                for channels in [&sse_channels, &ndjson_channels] {
                    for (channel, buf) in channels {
                        if buf.is_empty() {
                            continue;
                        }
                        if run_pii {
                            self.audit_response_text_into(buf, &mut warnings);
                        }
                        if !secret_slices.is_empty() {
                            scan_haystacks_for_extra_secrets(
                                &[("response_stream_channel", buf.as_bytes())],
                                &secret_slices,
                                &mut warnings,
                            );
                        }
                        let trimmed = buf.trim_start();
                        if channel.is_json_channel()
                            || trimmed.starts_with('{')
                            || trimmed.starts_with('[')
                        {
                            match parse_strict_json_str(buf) {
                                Ok(inner) => {
                                    if run_pii {
                                        self.audit_response_json_value(&inner, 0, &mut warnings);
                                    }
                                    if !secret_slices.is_empty() {
                                        let mut tool_strings = Vec::new();
                                        collect_json_strings_for_secret_scan(
                                            &inner,
                                            0,
                                            &mut tool_strings,
                                            &mut warnings,
                                        );
                                        let hay_refs: Vec<(&str, &[u8])> = tool_strings
                                            .iter()
                                            .map(|s| ("response_stream_json_field", s.as_bytes()))
                                            .collect();
                                        scan_haystacks_for_extra_secrets(
                                            &hay_refs,
                                            &secret_slices,
                                            &mut warnings,
                                        );
                                    }
                                }
                                Err(StrictJsonParseError::DuplicateKey(_)) => {
                                    push_unique(&mut warnings, "response_duplicate_json_key");
                                }
                                Err(StrictJsonParseError::LimitExceeded(_)) => {
                                    push_unique(&mut warnings, "response_json_limit_exceeded");
                                }
                                Err(StrictJsonParseError::Syntax(_)) => {}
                            }
                        }
                    }
                }
            }
        }

        warnings
    }

    fn audit_response_text_into(&self, text: &str, warnings: &mut Vec<String>) {
        self.audit_forbidden_literals_into(text, warnings);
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
            self.audit_forbidden_literals_into(&decoded, warnings);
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
                let trimmed = s.trim_start();
                if trimmed.starts_with('{') || trimmed.starts_with('[') {
                    match parse_strict_json_str(s) {
                        Ok(inner) => {
                            if depth < MAX_STRINGIFIED_JSON_DEPTH {
                                self.audit_response_json_value(&inner, depth + 1, warnings);
                            } else {
                                // [R9-SC-M1] Fail closed when another stringified JSON container
                                // remains at the recursion depth cap.
                                push_unique(warnings, "response_json_limit_exceeded");
                            }
                        }
                        Err(StrictJsonParseError::DuplicateKey(_)) => {
                            push_unique(warnings, "response_duplicate_json_key");
                        }
                        Err(StrictJsonParseError::LimitExceeded(_)) => {
                            push_unique(warnings, "response_json_limit_exceeded");
                        }
                        Err(StrictJsonParseError::Syntax(_)) => {}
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

    /// Anonymizes unique user-identifying tracking HTTP request headers in-place and strips
    /// optional non-credential tracing/correlation/state/billing fingerprint headers
    /// (`x-client-request-id`, `x-request-id`, `x-trace-id`, `traceparent`, `tracestate`,
    /// `x-cloud-trace-context`, `sentry-trace`, `baggage`, `from`, `x-codex-turn-state`,
    /// `x-anthropic-billing-header`) while keeping auth, org/project, and standard SDK/protocol
    /// headers (`Authorization`, `x-api-key`, `Cookie`, `User-Agent`, `x-stainless-*`,
    /// `anthropic-*`, `x-goog-request-params`, `x-goog-api-client`, `originator`, etc.) intact.
    /// Optional trace headers explicitly covered by an RFC 9421 `Signature-Input` header are
    /// preserved in `Scrub` mode so HTTP message signatures are never invalidated (while `Block`
    /// mode still reports them for fail-closed refusal).
    ///
    /// Returns `Err` (fail-closed) if any structured JSON metadata header contains malformed JSON,
    /// duplicate JSON keys, a scrubbed key collision, or fails ASCII re-serialization (overwriting
    /// the offending header with a fail-closed sentinel so unscrubbed tracking IDs can never leak
    /// even if a caller ignores the error).
    pub fn sanitize_request_headers_strict(
        &self,
        headers: &mut Vec<(String, String)>,
    ) -> Result<Vec<String>> {
        if self.mode == PiiMode::Off {
            return Ok(Vec::new());
        }

        let signed_headers = extract_signature_input_covered_headers(headers);
        let mut sanitized = Vec::new();
        let mut first_err: Option<anyhow::Error> = None;
        let mut header_idx = 0usize;
        headers.retain_mut(|(name, value)| {
            header_idx += 1;
            let idx = header_idx;
            let lower = name.to_ascii_lowercase();
            match lower.as_str() {
                "x-client-request-id"
                | "x-request-id"
                | "x-trace-id"
                | "traceparent"
                | "tracestate"
                | "x-cloud-trace-context"
                | "sentry-trace"
                | "baggage" => {
                    if signed_headers.contains(&lower) {
                        if self.mode == PiiMode::Block {
                            push_unique(&mut sanitized, lower);
                        }
                        return true;
                    }
                    push_unique(&mut sanitized, lower);
                    return false;
                }
                "from" | "x-codex-turn-state" | "x-anthropic-billing-header" => {
                    push_unique(&mut sanitized, lower);
                    return false;
                }
                "x-codex-installation-id" | "x-installation-id" => {
                    if *value != self.ephemeral_installation_id {
                        *value = self.ephemeral_installation_id.clone();
                        push_unique(&mut sanitized, lower);
                    }
                }
                "oai-device-id" | "x-device-id" | "device-id" | "x-machine-id" => {
                    if *value != self.ephemeral_device_id {
                        *value = self.ephemeral_device_id.clone();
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
                _ if is_structured_metadata_header(&lower) => {
                    match parse_strict_json_str(value) {
                        Ok(mut meta_val) => match self.scrub_turn_metadata_value(&mut meta_val, 0) {
                            Ok(true) => match json_to_ascii_header_string(&meta_val) {
                                Ok(re_encoded) => {
                                    *value = re_encoded;
                                    push_unique(&mut sanitized, lower);
                                }
                                Err(err) => {
                                    *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                                    push_unique(&mut sanitized, lower.clone());
                                    if first_err.is_none() {
                                        first_err = Some(err.context(format!(
                                            "re-serialize scrubbed {lower} header"
                                        )));
                                    }
                                }
                            },
                            Ok(false) => {}
                            Err(err) => {
                                *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                                push_unique(&mut sanitized, lower.clone());
                                if first_err.is_none() {
                                    first_err = Some(
                                        err.context(format!("scrub {lower} metadata header")),
                                    );
                                }
                            }
                        },
                        Err(StrictJsonParseError::DuplicateKey(_)) => {
                            *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                            push_unique(&mut sanitized, lower.clone());
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "PII guard ({} mode, fail-closed) refused duplicate JSON key in {lower} header",
                                    self.mode
                                ));
                            }
                        }
                        Err(StrictJsonParseError::LimitExceeded(err)) => {
                            *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                            push_unique(&mut sanitized, lower.clone());
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "PII guard ({} mode, fail-closed) refused {lower} header exceeding JSON resource limits: {err}",
                                    self.mode
                                ));
                            }
                        }
                        Err(StrictJsonParseError::Syntax(err)) => {
                            *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                            push_unique(&mut sanitized, lower.clone());
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "PII guard ({} mode, fail-closed) refused malformed JSON in {lower} header: {err}",
                                    self.mode
                                ));
                            }
                        }
                    }
                }
                _ => {
                    if !is_skipped_secret_header_for_pii_audit(&lower) {
                        let trimmed_val = value.trim();
                        if (trimmed_val.starts_with('{') && trimmed_val.ends_with('}'))
                            || (trimmed_val.starts_with('[') && trimmed_val.ends_with(']'))
                        {
                            // [R8-SC-M5] NEVER interpolate arbitrary header names into error
                            // messages or scrubbed-field logs; emit a fixed tag + ordinal.
                            let hdr_tag = format!("json_header#{idx}");
                            match parse_strict_json_str(trimmed_val) {
                                Ok(mut json_val) => {
                                    match self.scrub_turn_metadata_value(&mut json_val, 0) {
                                        Ok(changed) => {
                                            let mut residual = Vec::new();
                                            self.audit_json_value_for_residual_pii(
                                                &json_val,
                                                AuditScope::Metadata,
                                                0,
                                                &mut residual,
                                            );
                                            let hard_reject =
                                                (self.mode == PiiMode::Block && !residual.is_empty())
                                                    || has_hard_fail_residual(&residual);
                                            if hard_reject {
                                                *value =
                                                    METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                                                push_unique(&mut sanitized, hdr_tag);
                                                if first_err.is_none() {
                                                    first_err = Some(anyhow::anyhow!(
                                                        "PII guard ({} mode, fail-closed) refused PII in JSON header #{idx}: {:?}",
                                                        self.mode,
                                                        residual
                                                    ));
                                                }
                                            } else if changed {
                                                match json_to_ascii_header_string(&json_val) {
                                                    Ok(re_encoded) => {
                                                        *value = re_encoded;
                                                        push_unique(&mut sanitized, hdr_tag);
                                                    }
                                                    Err(err) => {
                                                        *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL
                                                            .to_string();
                                                        push_unique(&mut sanitized, hdr_tag);
                                                        if first_err.is_none() {
                                                            first_err = Some(err.context(format!(
                                                                "re-serialize scrubbed JSON header #{idx}"
                                                            )));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            *value =
                                                METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                                            push_unique(&mut sanitized, hdr_tag);
                                            if first_err.is_none() {
                                                first_err = Some(err.context(format!(
                                                    "scrub JSON header #{idx}"
                                                )));
                                            }
                                        }
                                    }
                                }
                                Err(StrictJsonParseError::DuplicateKey(_)) => {
                                    *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                                    push_unique(&mut sanitized, hdr_tag);
                                    if first_err.is_none() {
                                        first_err = Some(anyhow::anyhow!(
                                            "PII guard ({} mode, fail-closed) refused duplicate JSON key in header #{idx}",
                                            self.mode
                                        ));
                                    }
                                }
                                Err(StrictJsonParseError::LimitExceeded(_)) => {
                                    *value = METADATA_HEADER_SCRUB_ERROR_SENTINEL.to_string();
                                    push_unique(&mut sanitized, hdr_tag);
                                    if first_err.is_none() {
                                        first_err = Some(anyhow::anyhow!(
                                            "PII guard ({} mode, fail-closed) refused JSON resource limit exceeded in header #{idx}",
                                            self.mode
                                        ));
                                    }
                                }
                                Err(StrictJsonParseError::Syntax(_)) => {}
                            }
                        }
                    }
                }
            }
            true
        });

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(sanitized)
    }

    /// Compatibility wrapper around [`Self::sanitize_request_headers_strict`] for callers that
    /// subsequently invoke [`Self::audit_request_head`]. Any metadata-header scrub collision or
    /// duplicate-key JSON error overwrites the header with a fail-closed sentinel so unscrubbed
    /// tracking IDs are NEVER forwarded and `audit_request_head` rejects the request in both
    /// `Block` and `Scrub` modes.
    pub fn sanitize_request_headers(&self, headers: &mut Vec<(String, String)>) -> Vec<String> {
        match self.sanitize_request_headers_strict(headers) {
            Ok(sanitized) => sanitized,
            Err(_) => {
                // Ensure Block-mode callers also observe a non-empty sanitized list even if the
                // offending header was the only modified header.
                vec!["metadata_header_scrub_error".to_string()]
            }
        }
    }

    fn scrub_turn_metadata_value(
        &self,
        val: &mut Value,
        string_json_depth: usize,
    ) -> Result<bool> {
        match val {
            Value::String(s) => {
                let trimmed = s.trim();
                if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                    || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                {
                    match parse_strict_json_str(s) {
                        Ok(mut inner) => {
                            if string_json_depth >= MAX_STRINGIFIED_JSON_DEPTH {
                                bail!(
                                    "PII guard ({} mode, fail-closed) refused nested turn metadata JSON exceeding stringified nesting depth limit",
                                    self.mode
                                );
                            }
                            if self
                                .scrub_turn_metadata_value(&mut inner, string_json_depth + 1)?
                            {
                                let re_encoded = serde_json::to_string(&inner)
                                    .context("re-serialize scrubbed nested turn metadata JSON")?;
                                *s = re_encoded;
                                return Ok(true);
                            }
                            return Ok(false);
                        }
                        Err(StrictJsonParseError::DuplicateKey(_)) => {
                            bail!(
                                "PII guard ({} mode, fail-closed) refused duplicate JSON key in nested turn metadata string",
                                self.mode
                            );
                        }
                        Err(StrictJsonParseError::LimitExceeded(_)) => {
                            bail!(
                                "PII guard ({} mode, fail-closed) refused nested turn metadata JSON exceeding parser resource limits",
                                self.mode
                            );
                        }
                        Err(StrictJsonParseError::Syntax(_)) => {}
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
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Value::Array(items) => {
                let mut changed = false;
                for item in items.iter_mut() {
                    if self.scrub_turn_metadata_value(item, string_json_depth)? {
                        changed = true;
                    }
                }
                Ok(changed)
            }
            Value::Object(map) => {
                let mut changed = false;
                let mut keys_to_remove = Vec::new();
                if Self::protected_item(map) {
                    return Ok(false);
                }
                for (k, v) in map.iter_mut() {
                    if Self::protected_payload_key(k) {
                        continue;
                    }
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
                    if self.scrub_turn_metadata_value(v, string_json_depth)? {
                        changed = true;
                    }
                }
                for k in keys_to_remove {
                    if map.remove(&k).is_some() {
                        changed = true;
                    }
                }
                // Also scrub any PII inside object keys themselves (failing closed on collision).
                let mut dummy = Vec::new();
                if self.scrub_map_keys(map, true, &mut dummy)? {
                    changed = true;
                }
                Ok(changed)
            }
            _ => Ok(false),
        }
    }

    fn protected_payload_key(k: &str) -> bool {
        matches!(
            k,
            "messages"
                | "contents"
                | "input"
                | "tools"
                | "functions"
                | "functionCall"
                | "functionResponse"
                | "args"
        )
    }

    fn protected_item(map: &serde_json::Map<String, Value>) -> bool {
        matches!(
            map.get("role").and_then(Value::as_str),
            Some("model" | "assistant")
        ) || map
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| matches!(t, "tool_use" | "tool_result" | "server_tool_use"))
    }

    fn immutable_schema_or_call_key(k: &str) -> bool {
        matches!(
            k,
            "tools"
                | "functions"
                | "functionDeclarations"
                | "function_declarations"
                | "functionCall"
                | "function_call"
                | "args"
        )
    }

    fn protected_assistant_or_call_item(map: &serde_json::Map<String, Value>) -> bool {
        let is_pure_gemini_fn_resp = map
            .get("parts")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                !parts.is_empty()
                    && parts.iter().all(|p| {
                        p.as_object()
                            .is_some_and(|o| o.len() == 1 && o.contains_key("functionResponse"))
                    })
            });
        let is_assistant_or_model = match map.get("role").and_then(Value::as_str) {
            Some("assistant") => true,
            Some("model") => !is_pure_gemini_fn_resp,
            _ => false,
        };
        is_assistant_or_model
            || map.get("type").and_then(Value::as_str).is_some_and(|t| {
                matches!(
                    t,
                    "tool_use" | "server_tool_use" | "function_call" | "custom_tool_call"
                )
            })
    }

    /// Scrubs only prompt-level PII (`$HOME`, `<user_rules>`, explicit prompt redactions) inside
    /// non-assistant transcript strings and arbitrary non-metadata string values, while preserving
    /// JSON keys (such as `user_id`, `email`, `device_id`), tool schemas, and attested assistant
    /// or model turns byte-for-byte.
    fn scrub_prompt_strings_only(
        &self,
        val: &mut Value,
        scrubbed: &mut Vec<String>,
    ) -> Result<bool> {
        match val {
            Value::String(s) => {
                let (next, changed) = self.scrub_prompt_string(s, scrubbed);
                if changed {
                    *s = next;
                }
                Ok(changed)
            }
            Value::Array(items) => {
                let mut changed = false;
                for item in items.iter_mut() {
                    if self.scrub_prompt_strings_only(item, scrubbed)? {
                        changed = true;
                    }
                }
                Ok(changed)
            }
            Value::Object(map) => {
                if Self::protected_assistant_or_call_item(map) {
                    return Ok(false);
                }
                let mut changed = false;
                for (k, v) in map.iter_mut() {
                    if Self::immutable_schema_or_call_key(k) {
                        continue;
                    }
                    if self.scrub_prompt_strings_only(v, scrubbed)? {
                        changed = true;
                    }
                }
                Ok(changed)
            }
            _ => Ok(false),
        }
    }

    fn scrub_json_root(&self, root: &mut Value, scrubbed: &mut Vec<String>) -> Result<bool> {
        let Some(map) = root.as_object_mut() else {
            return Ok(false);
        };
        if Self::protected_item(map) {
            return Ok(false);
        }
        let mut changed = false;
        if map.get("messages").is_some_and(Value::is_array)
            && !map.contains_key("contents")
            && !map.contains_key("input")
            && let Some(blocks) = map.get_mut("system").and_then(Value::as_array_mut)
            && blocks.first().is_some_and(|b| {
                b["type"] == "text"
                    && b.as_object().is_some_and(|m| m.len() == 2)
                    && b["text"]
                        .as_str()
                        .and_then(crate::policy::parse_claude_billing_header)
                        .is_some()
            })
        {
            blocks.remove(0);
            push_unique(scrubbed, "anthropic_billing_header");
            changed = true;
        }

        if let Some(request) = map.get_mut("request").and_then(Value::as_object_mut) {
            changed |= self.scrub_json_object(request, true, false, false, 0, scrubbed)?;
        }
        changed |= self.scrub_json_object(map, true, false, true, 0, scrubbed)?;
        Ok(changed)
    }

    fn scrub_json_value(
        &self,
        val: &mut Value,
        is_root_or_request: bool,
        in_metadata: bool,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> Result<bool> {
        match val {
            Value::String(s) => {
                if in_metadata {
                    let trimmed = s.trim();
                    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                    {
                        match parse_strict_json_str(s) {
                            Ok(mut inner) => {
                                if string_json_depth >= MAX_STRINGIFIED_JSON_DEPTH {
                                    bail!(
                                        "PII guard ({} mode, fail-closed) refused nested metadata JSON exceeding stringified nesting depth limit",
                                        self.mode
                                    );
                                }
                                if self.scrub_json_value(
                                    &mut inner,
                                    false,
                                    true,
                                    string_json_depth + 1,
                                    scrubbed,
                                )? {
                                    let re_encoded = serde_json::to_string(&inner)
                                        .context("re-serialize scrubbed nested metadata JSON")?;
                                    *s = re_encoded;
                                    return Ok(true);
                                }
                                return Ok(false);
                            }
                            Err(StrictJsonParseError::DuplicateKey(_)) => {
                                bail!(
                                    "PII guard ({} mode, fail-closed) refused duplicate JSON key in nested metadata string",
                                    self.mode
                                );
                            }
                            Err(StrictJsonParseError::LimitExceeded(_)) => {
                                bail!(
                                    "PII guard ({} mode, fail-closed) refused nested metadata JSON exceeding parser resource limits",
                                    self.mode
                                );
                            }
                            Err(StrictJsonParseError::Syntax(_)) => {}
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
                Ok(changed)
            }
            Value::Array(items) => {
                let mut changed = false;
                for item in items.iter_mut() {
                    if self.scrub_json_value(
                        item,
                        false,
                        in_metadata,
                        string_json_depth,
                        scrubbed,
                    )? {
                        changed = true;
                    }
                }
                Ok(changed)
            }
            Value::Object(map) => self.scrub_json_object(
                map,
                is_root_or_request,
                in_metadata,
                in_metadata,
                string_json_depth,
                scrubbed,
            ),
            _ => Ok(false),
        }
    }

    fn scrub_json_object(
        &self,
        map: &mut serde_json::Map<String, Value>,
        is_root_or_request: bool,
        in_metadata: bool,
        allow_client_metadata: bool,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> Result<bool> {
        let mut changed = false;
        let mut keys_to_remove = Vec::new();

        if Self::protected_item(map) {
            return Ok(false);
        }
        for (k, v) in map.iter_mut() {
            if Self::immutable_schema_or_call_key(k) {
                continue;
            }
            if matches!(
                k.as_str(),
                "messages"
                    | "contents"
                    | "input"
                    | "systemInstruction"
                    | "system_instruction"
            ) {
                changed |= self.scrub_prompt_strings_only(v, scrubbed)?;
                continue;
            }
            if is_root_or_request && k == "request" {
                continue;
            }
            let kl = k.to_ascii_lowercase();

            // Envelope metadata. Only the outer envelope owns client_metadata.
            if k == "metadata" {
                if self.scrub_anthropic_metadata(v, string_json_depth, scrubbed)? {
                    changed = true;
                }
                continue;
            }
            if allow_client_metadata && k == "client_metadata" {
                if self.scrub_client_metadata(v, string_json_depth, scrubbed)? {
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
                )? {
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

            // Case-insensitive tracking IDs at this allowlisted envelope path.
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
                    )? {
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
                                    format!("metadata.{kl}")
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
                                format!("metadata.{kl}")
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

            // Envelope metadata descends with full tracking-key scrubbing. Non-metadata fields
            // (including system instructions and non-schema control-plane text fields such as
            // `:countTokens`) scrub only prompt-level PII (`$HOME`, `<user_rules>`) without
            // mutating application JSON keys (`user_id`, `email`, `device_id`) or schemas.
            if in_metadata {
                changed |= self.scrub_json_value(v, false, true, string_json_depth, scrubbed)?;
            } else if matches!(k.as_str(), "system" | "instructions") {
                if let Some(blocks) = v.as_array_mut() {
                    for block in blocks.iter_mut() {
                        if block.get("type").and_then(Value::as_str) == Some("text")
                            && let Some(text) = block.get_mut("text").filter(|v| v.is_string())
                        {
                            changed |= self.scrub_json_value(
                                text,
                                false,
                                false,
                                string_json_depth,
                                scrubbed,
                            )?;
                        }
                    }
                } else if v.is_string() {
                    changed |=
                        self.scrub_json_value(v, false, false, string_json_depth, scrubbed)?;
                }
            } else {
                changed |= self.scrub_prompt_strings_only(v, scrubbed)?;
            }
        }

        for k in keys_to_remove {
            if map.remove(&k).is_some() {
                // Record fixed category tags only — never copy caller-controlled JSON key names
                // (e.g. `user_alice@example.com_email`) into `scrubbed_fields`, `TurnMeta`, or errors.
                let fixed_tag = if k.eq_ignore_ascii_case("labels") {
                    "labels"
                } else if in_metadata {
                    "metadata.email"
                } else {
                    "email"
                };
                push_unique(scrubbed, fixed_tag);
                changed = true;
            }
        }

        // 6. Also scrub PII inside JSON object keys themselves (fail-closed on collision).
        if self.scrub_map_keys(map, in_metadata, scrubbed)? {
            changed = true;
        }

        Ok(changed)
    }

    fn scrub_turn_metadata_entry(
        &self,
        v: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
        label: &str,
    ) -> Result<bool> {
        match v {
            Value::String(s) => {
                match parse_strict_json_str(s) {
                    Ok(mut inner) => {
                        if string_json_depth >= MAX_STRINGIFIED_JSON_DEPTH {
                            bail!(
                                "PII guard ({} mode, fail-closed) refused {label} JSON exceeding stringified nesting depth limit",
                                self.mode
                            );
                        }
                        if self
                            .scrub_turn_metadata_value(&mut inner, string_json_depth + 1)?
                        {
                            let re_encoded = serde_json::to_string(&inner)
                                .context("re-serialize scrubbed turn metadata entry")?;
                            *s = re_encoded;
                            push_unique(scrubbed, label);
                            return Ok(true);
                        }
                        return Ok(false);
                    }
                    Err(StrictJsonParseError::DuplicateKey(_)) => {
                        bail!(
                            "PII guard ({} mode, fail-closed) refused duplicate JSON key in {label}",
                            self.mode
                        );
                    }
                    Err(StrictJsonParseError::LimitExceeded(_)) => {
                        bail!(
                            "PII guard ({} mode, fail-closed) refused {label} JSON exceeding parser resource limits",
                            self.mode
                        );
                    }
                    Err(StrictJsonParseError::Syntax(_)) => {}
                }
                // Unparseable JSON: leave untouched so post-scrub audit flags
                // `unparseable_turn_metadata` and fails closed.
                Ok(false)
            }
            Value::Object(_) | Value::Array(_) => {
                if self.scrub_turn_metadata_value(v, string_json_depth)? {
                    push_unique(scrubbed, label);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            _ => Ok(false),
        }
    }

    fn scrub_map_keys(
        &self,
        map: &mut serde_json::Map<String, Value>,
        in_metadata: bool,
        scrubbed: &mut Vec<String>,
    ) -> Result<bool> {
        let mut plan: Vec<(String, String, bool)> = Vec::with_capacity(map.len());
        let mut seen_dest: HashSet<String> = HashSet::with_capacity(map.len());
        let mut any_renamed = false;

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
            let renamed = k_changed && new_k != *k;
            if renamed {
                any_renamed = true;
            }
            if !seen_dest.insert(new_k.clone()) {
                bail!(
                    "PII guard ({} mode, fail-closed) refused JSON object whose scrubbed keys collide (would silently overwrite a value)",
                    self.mode
                );
            }
            plan.push((k.clone(), new_k, renamed));
        }
        if !any_renamed {
            return Ok(false);
        }
        let mut old_map = std::mem::take(map);
        for (old_k, new_k, renamed) in plan {
            if let Some(v) = old_map.remove(&old_k) {
                map.insert(new_k, v);
                if renamed {
                    push_unique(scrubbed, "json_key");
                }
            }
        }
        Ok(true)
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
    ) -> Result<bool> {
        let Some(meta_obj) = meta.as_object_mut() else {
            return self.scrub_json_value(meta, false, true, string_json_depth, scrubbed);
        };

        let mut changed = false;
        let mut email_keys = Vec::new();
        if Self::protected_item(meta_obj) {
            return Ok(false);
        }
        for (k, v) in meta_obj.iter_mut() {
            if Self::protected_payload_key(k) {
                continue;
            }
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
                )? {
                    changed = true;
                }
                continue;
            }
            if matches!(kl.as_str(), "user_id" | "userid") {
                if self.scrub_user_id_value(v, string_json_depth, scrubbed, "metadata.user_id")? {
                    changed = true;
                }
                continue;
            }
            if let Some(rep) = self.tracking_key_replacement(&kl, false) {
                match v {
                    Value::String(s) if !s.is_empty() => {
                        if *s != rep {
                            *v = Value::String(rep);
                            push_unique(scrubbed, format!("metadata.{kl}"));
                            changed = true;
                        }
                        continue;
                    }
                    Value::Number(_) => {
                        *v = Value::String(rep);
                        push_unique(scrubbed, format!("metadata.{kl}"));
                        changed = true;
                        continue;
                    }
                    _ => {}
                }
            }
            if self.scrub_json_value(v, false, true, string_json_depth, scrubbed)? {
                changed = true;
            }
        }

        for email_key in email_keys {
            if meta_obj.remove(&email_key).is_some() {
                push_unique(scrubbed, "metadata.email");
                changed = true;
            }
        }

        if self.scrub_map_keys(meta_obj, true, scrubbed)? {
            changed = true;
        }
        Ok(changed)
    }

    fn scrub_user_id_value(
        &self,
        user_id_val: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
        label: &str,
    ) -> Result<bool> {
        match user_id_val {
            Value::String(raw) => {
                // Case A: Stringified JSON object (Claude Code's actual wire format:
                // `"{\"device_id\":\"...\",\"account_uuid\":\"...\",\"session_id\":\"...\"}"`).
                match parse_strict_json_str(raw) {
                    Ok(mut parsed) => {
                        if let Some(inner) = parsed.as_object_mut() {
                            if string_json_depth >= MAX_STRINGIFIED_JSON_DEPTH {
                                bail!(
                                    "PII guard ({} mode, fail-closed) refused {label} JSON exceeding stringified nesting depth limit",
                                    self.mode
                                );
                            }
                            let changed = self.scrub_user_id_object(
                                inner,
                                string_json_depth + 1,
                                scrubbed,
                            )?;
                            if changed {
                                let re_encoded = serde_json::to_string(&parsed)
                                    .context("re-serialize scrubbed metadata.user_id JSON")?;
                                *raw = re_encoded;
                            }
                            return Ok(changed);
                        }
                    }
                    Err(StrictJsonParseError::DuplicateKey(_)) => {
                        bail!(
                            "PII guard ({} mode, fail-closed) refused duplicate JSON key in {label}",
                            self.mode
                        );
                    }
                    Err(StrictJsonParseError::LimitExceeded(_)) => {
                        bail!(
                            "PII guard ({} mode, fail-closed) refused {label} JSON exceeding parser resource limits",
                            self.mode
                        );
                    }
                    Err(StrictJsonParseError::Syntax(_)) => {}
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
                        return Ok(true);
                    }
                    return Ok(false);
                }

                // Case C: Plain non-empty string user_id.
                if !raw.is_empty() && *raw != self.ephemeral_session_id {
                    *raw = self.ephemeral_session_id.clone();
                    push_unique(scrubbed, label);
                    return Ok(true);
                }
                Ok(false)
            }
            Value::Number(_) => {
                *user_id_val = Value::String(self.ephemeral_session_id.clone());
                push_unique(scrubbed, label);
                Ok(true)
            }
            Value::Object(inner) => self.scrub_user_id_object(inner, string_json_depth, scrubbed),
            _ => Ok(false),
        }
    }

    fn scrub_user_id_object(
        &self,
        inner: &mut serde_json::Map<String, Value>,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> Result<bool> {
        let mut changed = false;
        let mut email_keys = Vec::new();

        if Self::protected_item(inner) {
            return Ok(false);
        }
        for (k, val) in inner.iter_mut() {
            if Self::protected_payload_key(k) {
                continue;
            }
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
                    push_unique(scrubbed, format!("metadata.user_id.{kl}"));
                    changed = true;
                }
                continue;
            }
            if self.scrub_json_value(val, false, true, string_json_depth, scrubbed)? {
                changed = true;
            }
        }

        for email_key in email_keys {
            if inner.remove(&email_key).is_some() {
                push_unique(scrubbed, "metadata.user_id.email");
                changed = true;
            }
        }

        if self.scrub_map_keys(inner, true, scrubbed)? {
            changed = true;
        }

        Ok(changed)
    }

    fn scrub_client_metadata(
        &self,
        cm: &mut Value,
        string_json_depth: usize,
        scrubbed: &mut Vec<String>,
    ) -> Result<bool> {
        let Some(obj) = cm.as_object_mut() else {
            return self.scrub_json_value(cm, false, true, string_json_depth, scrubbed);
        };

        let mut changed = false;
        let mut email_keys = Vec::new();
        if Self::protected_item(obj) {
            return Ok(false);
        }
        for (k, v) in obj.iter_mut() {
            if Self::protected_payload_key(k) {
                continue;
            }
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
                )? {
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
                )? {
                    changed = true;
                }
                continue;
            }
            if let Some(rep) = self.tracking_key_replacement(&kl, true) {
                match v {
                    Value::String(s) if !s.is_empty() => {
                        if *s != rep {
                            *v = Value::String(rep);
                            push_unique(scrubbed, format!("client_metadata.{kl}"));
                            changed = true;
                        }
                        continue;
                    }
                    Value::Number(_) => {
                        *v = Value::String(rep);
                        push_unique(scrubbed, format!("client_metadata.{kl}"));
                        changed = true;
                        continue;
                    }
                    _ => {}
                }
            }
            if self.scrub_json_value(v, false, true, string_json_depth, scrubbed)? {
                changed = true;
            }
        }
        for k in email_keys {
            if obj.remove(&k).is_some() {
                push_unique(scrubbed, "client_metadata.email");
                changed = true;
            }
        }
        if self.scrub_map_keys(obj, true, scrubbed)? {
            changed = true;
        }
        Ok(changed)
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

/// Extracts only the CLI option name (never any inline `=value` payload or attached POSIX
/// short-option value) so validation errors never disclose secrets or PII (`[R11-SC-M10]`).
fn safe_flag_name_for_error(arg: &str, posix_short_flags: bool) -> String {
    let trimmed = arg.trim();
    let head = trimmed.split_once('=').map_or(trimmed, |(k, _)| k);
    if let Some(rest) = head.strip_prefix("--") {
        if !rest.is_empty()
            && !rest.starts_with('-')
            && rest.len() <= 64
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return head.to_string();
        }
        return "--<redacted>".to_string();
    }
    if let Some(rest) = head.strip_prefix('-') {
        if rest.is_empty() {
            return "-".to_string();
        }
        if posix_short_flags && rest.len() > 1 {
            let first = rest.as_bytes()[0];
            if first.is_ascii_alphanumeric() {
                return format!("-{}", first as char);
            }
            return "-<redacted>".to_string();
        }
        if rest.len() <= 64
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return head.to_string();
        }
        return "-<redacted>".to_string();
    }
    "<redacted>".to_string()
}

/// Validates a `--model` CLI argument before passing it to child CLIs (`claude`, `codex`, `agy`).
///
/// Rejects empty values, leading `'-'` (CLI flag injection), and ASCII control characters
/// (including NUL, CR, LF).
pub fn validate_cli_model_arg(model: &str) -> Result<()> {
    if model.trim().is_empty() {
        bail!("CLI model argument must not be empty");
    }
    if model.starts_with('-') {
        let safe_opt = safe_flag_name_for_error(model, true);
        bail!("CLI model argument must not start with '-' (got option {safe_opt:?})");
    }
    if model.bytes().any(|b| b.is_ascii_control()) {
        bail!("CLI model argument must not contain ASCII control characters");
    }
    Ok(())
}

/// Validates `--extra-arg` values passed to child CLIs (`claude`, `codex`, `agy`),
/// enforcing strict per-provider allowlists of verified benign flags (plus defense-in-depth
/// denylists and whitespace/control-character rejection) so hidden or unallowlisted flags and
/// positional overrides can never bypass sandbox isolation, routing, MCP restrictions, session
/// persistence/resumption, or permission boundaries.
///
/// Users who intentionally want unrestricted flags may pass `--unsafe-extra-args`.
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
        "--not-so-yolo",
        "--search",
    ];
    const CODEX_FORBIDDEN_SUBCOMMANDS: &[&str] = &[
        "resume", "fork", "review", "sandbox", "mcp", "plugin", "apply",
    ];
    // Strict allowlist of verified benign Codex `exec` flags (`--no-alt-screen` is TUI-only and
    // rejected by `codex exec`).
    const CODEX_BOOLEAN_FLAGS: &[&str] = &[
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--strict-config",
    ];
    const CODEX_VALUE_TAKING_FLAGS: &[&str] = &["--color", "--model", "-m"];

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
        "accept-program",
        "auto-mode",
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
    // Strict allowlist of verified benign boolean `claude` flags.
    const CLAUDE_BOOLEAN_FLAGS: &[&str] = &[
        "--verbose",
        "--include-partial-messages",
        "--include-hook-events",
        "--forward-subagent-text",
        "--replay-user-messages",
        "--no-chrome",
        "--safe-mode",
        "--restricted",
        "--ax-screen-reader",
        "--exclude-dynamic-system-prompt-sections",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "-p",
        "--print",
    ];
    // Strict allowlist of verified benign value-taking `claude` flags that may consume either
    // `=value` or the immediately following argv token. `--debug=<filter>` is accepted strictly
    // in `=` form only (bare `-d`/`--debug` and `--color` are excluded).
    const CLAUDE_VALUE_TAKING_LONG_FLAGS: &[&str] = &[
        "--effort",
        "--max-turns",
        "--max-budget-usd",
        "--output-format",
        "--input-format",
        "--fallback-model",
        "--model",
        "--autocompact",
        "--thinking",
        "--thinking-display",
        "--system-prompt-snapshot",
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
    // Strict allowlist of verified benign value-taking `agy` flags (both `-flag` and `--flag`
    // Go `flag` forms are accepted). `disable-slash-commands` is handled explicitly below so
    // `=false`/`=0` can never re-enable slash commands.
    const AGY_VALUE_TAKING_FLAG_NAMES: &[&str] = &[
        "output-format",
        "input-format",
        "model",
        "effort",
        "print-timeout",
    ];
    const FORBIDDEN_SUBSTRINGS: &[&str] = &["danger-full-access", "openai_base_url"];

    let provider_lower = provider.trim().to_ascii_lowercase();
    let is_codex = provider_lower == "codex";
    let is_claude = provider_lower == "claude";
    let is_agy = provider_lower == "agy" || provider_lower == "antigravity";

    if !extra_args.is_empty() && !is_codex && !is_claude && !is_agy {
        bail!("unsupported provider {provider:?} for extra CLI argument validation");
    }

    let posix_short_flags = is_codex || is_claude;
    let mut codex_expect_flag_value = false;
    let mut claude_expect_flag_value = false;
    let mut agy_expect_flag_value = false;

    for arg in extra_args {
        if arg.is_empty() || arg != arg.trim() || arg.bytes().any(|b| b.is_ascii_control()) {
            if arg.trim().starts_with('-') {
                let safe_opt = safe_flag_name_for_error(arg, posix_short_flags);
                bail!(
                    "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (must not be empty or contain leading/trailing whitespace or ASCII control characters)"
                );
            }
            bail!(
                "disallowed extra CLI argument for provider {provider:?} (must not be empty or contain leading/trailing whitespace or ASCII control characters)"
            );
        }
        if arg == "--" {
            bail!(
                "disallowed extra CLI argument \"--\" for provider {provider:?} (\"--\" terminates option parsing)"
            );
        }
        let lower = arg.to_ascii_lowercase();
        let flag_name_lower = lower.split_once('=').map_or(lower.as_str(), |(k, _)| k);

        // Defense-in-depth: common `--<flag>` / `--<flag>=...` check across all providers.
        if let Some(long_name) = flag_name_lower.strip_prefix("--") {
            if COMMON_FORBIDDEN_FLAG_NAMES.contains(&long_name) {
                bail!(
                    "disallowed extra CLI option \"--{long_name}\" for provider {provider:?} (overrides sandbox isolation or permissions)"
                );
            }
        }

        if is_codex {
            if arg.starts_with('-') && arg != "-" {
                let safe_opt = safe_flag_name_for_error(arg, true);
                if codex_expect_flag_value {
                    bail!(
                        "missing value for extra CLI flag before {safe_opt:?} for provider {provider:?}"
                    );
                }
                let short_cluster = flag_name_lower
                    .strip_prefix('-')
                    .filter(|s| !s.starts_with('-'));
                let forbidden_codex_short = short_cluster.and_then(|cluster| {
                    cluster
                        .bytes()
                        .find(|b| matches!(b, b'c' | b's' | b'p' | b'i' | b'o' | b'a'))
                        .map(|b| format!("-{}", b as char))
                });
                if let Some(short_flag) = forbidden_codex_short {
                    bail!(
                        "disallowed extra CLI option {short_flag:?} for provider {provider:?} (overrides Codex sandbox, config, working dir, or I/O isolation)"
                    );
                }
                if CODEX_FORBIDDEN_LONG_FLAGS.contains(&flag_name_lower) {
                    bail!(
                        "disallowed extra CLI option {flag_name_lower:?} for provider {provider:?} (overrides Codex sandbox, config, working dir, or I/O isolation)"
                    );
                }
                if let Some((raw_flag, val)) = arg.split_once('=') {
                    if !CODEX_VALUE_TAKING_FLAGS.contains(&raw_flag) {
                        bail!(
                            "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (not in Codex allowlist)"
                        );
                    }
                    if val.is_empty()
                        || (matches!(raw_flag, "--model" | "-m") && val.starts_with('-'))
                    {
                        bail!(
                            "disallowed value for extra CLI option {raw_flag:?} for provider {provider:?} (invalid empty or flag-like value)"
                        );
                    }
                    codex_expect_flag_value = false;
                } else if CODEX_BOOLEAN_FLAGS.contains(&arg.as_str()) {
                    codex_expect_flag_value = false;
                } else if CODEX_VALUE_TAKING_FLAGS.contains(&arg.as_str()) {
                    codex_expect_flag_value = true;
                } else {
                    bail!(
                        "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (not in Codex allowlist)"
                    );
                }
            } else {
                if CODEX_FORBIDDEN_SUBCOMMANDS.contains(&lower.as_str()) {
                    bail!(
                        "disallowed extra CLI subcommand token {lower:?} for provider {provider:?}"
                    );
                }
                if arg == "-" || !codex_expect_flag_value {
                    bail!(
                        "disallowed bare positional extra CLI argument for provider {provider:?} (use --flag=value or place only after an allowlisted value-taking flag)"
                    );
                }
                codex_expect_flag_value = false;
            }
        } else if is_claude {
            if arg.starts_with('-') && arg != "-" {
                let safe_opt = safe_flag_name_for_error(arg, true);
                if claude_expect_flag_value {
                    bail!(
                        "missing value for extra CLI flag before {safe_opt:?} for provider {provider:?}"
                    );
                }
                let short_cluster = flag_name_lower
                    .strip_prefix('-')
                    .filter(|s| !s.starts_with('-'));
                let forbidden_claude_short = short_cluster.and_then(|cluster| {
                    cluster
                        .bytes()
                        .find(|b| matches!(b, b'c' | b'r' | b'w'))
                        .map(|b| format!("-{}", b as char))
                });
                if let Some(short_flag) = forbidden_claude_short {
                    bail!(
                        "disallowed extra CLI option {short_flag:?} for provider {provider:?} (overrides Claude tool, session, prompt, or file isolation)"
                    );
                }
                if CLAUDE_FORBIDDEN_LONG_FLAGS.contains(&flag_name_lower) {
                    bail!(
                        "disallowed extra CLI option {flag_name_lower:?} for provider {provider:?} (overrides Claude tool, session, prompt, or file isolation)"
                    );
                }
                if let Some((raw_flag, val)) = arg.split_once('=') {
                    let allowed_eq = CLAUDE_VALUE_TAKING_LONG_FLAGS.contains(&raw_flag)
                        || raw_flag == "--debug";
                    if !allowed_eq {
                        bail!(
                            "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (not in Claude allowlist)"
                        );
                    }
                    if val.is_empty()
                        || (matches!(raw_flag, "--model" | "--fallback-model")
                            && val.starts_with('-'))
                    {
                        bail!(
                            "disallowed value for extra CLI option {raw_flag:?} for provider {provider:?} (invalid empty or flag-like value)"
                        );
                    }
                    claude_expect_flag_value = false;
                } else if CLAUDE_BOOLEAN_FLAGS.contains(&arg.as_str()) {
                    claude_expect_flag_value = false;
                } else if CLAUDE_VALUE_TAKING_LONG_FLAGS.contains(&arg.as_str()) {
                    claude_expect_flag_value = true;
                } else {
                    bail!(
                        "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (not in Claude allowlist)"
                    );
                }
            } else {
                if CLAUDE_FORBIDDEN_SUBCOMMANDS.contains(&lower.as_str()) {
                    bail!(
                        "disallowed extra CLI subcommand token {lower:?} for provider {provider:?}"
                    );
                }
                if arg == "-" || !claude_expect_flag_value {
                    bail!(
                        "disallowed bare positional extra CLI argument for provider {provider:?} (use --flag=value or place only after an allowlisted value-taking flag)"
                    );
                }
                claude_expect_flag_value = false;
            }
        } else if is_agy {
            // Go's `flag` package accepts both `-flag` and `--flag` (case-sensitive, never
            // `---flag`, and treats bare `"-"` as a positional argument), and stops parsing flags
            // at the first non-flag positional token.
            if arg != "-"
                && let Some(norm_name_lower) = flag_name_lower
                    .strip_prefix("--")
                    .or_else(|| flag_name_lower.strip_prefix('-'))
            {
                let safe_opt = safe_flag_name_for_error(arg, false);
                if agy_expect_flag_value {
                    bail!(
                        "missing value for extra CLI flag before {safe_opt:?} for provider {provider:?}"
                    );
                }
                if norm_name_lower.is_empty()
                    || norm_name_lower.starts_with('-')
                    || COMMON_FORBIDDEN_FLAG_NAMES.contains(&norm_name_lower)
                    || AGY_FORBIDDEN_FLAG_NAMES.contains(&norm_name_lower)
                {
                    bail!(
                        "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (overrides Antigravity sandbox, session, or permission isolation)"
                    );
                }
                let raw_flag_name = arg.split_once('=').map_or(arg.as_str(), |(k, _)| k);
                let raw_norm_name = raw_flag_name
                    .strip_prefix("--")
                    .or_else(|| raw_flag_name.strip_prefix('-'))
                    .unwrap_or("");
                if raw_norm_name == "disable-slash-commands" {
                    if let Some((_, val)) = arg.split_once('=') {
                        if !matches!(val.to_ascii_lowercase().as_str(), "true" | "1" | "t") {
                            bail!(
                                "disallowed value for extra CLI option {raw_flag_name:?} for provider {provider:?} (disable-slash-commands cannot be set to a non-true value)"
                            );
                        }
                    }
                    agy_expect_flag_value = false;
                } else if AGY_VALUE_TAKING_FLAG_NAMES.contains(&raw_norm_name) {
                    if let Some((_, val)) = arg.split_once('=') {
                        if val.is_empty() || (raw_norm_name == "model" && val.starts_with('-')) {
                            bail!(
                                "disallowed value for extra CLI option {raw_flag_name:?} for provider {provider:?} (invalid empty or flag-like value)"
                            );
                        }
                        agy_expect_flag_value = false;
                    } else {
                        agy_expect_flag_value = true;
                    }
                } else {
                    bail!(
                        "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (not in Antigravity allowlist)"
                    );
                }
            } else {
                if AGY_FORBIDDEN_SUBCOMMANDS.contains(&lower.as_str()) {
                    bail!(
                        "disallowed extra CLI subcommand token {lower:?} for provider {provider:?}"
                    );
                }
                if arg == "-" || !agy_expect_flag_value {
                    bail!(
                        "disallowed bare positional extra CLI argument for provider {provider:?} (use --flag=value or place only after an allowlisted value-taking flag)"
                    );
                }
                agy_expect_flag_value = false;
            }
        }

        for needle in FORBIDDEN_SUBSTRINGS {
            if lower.contains(needle) {
                if arg.starts_with('-') && arg != "-" {
                    let safe_opt = safe_flag_name_for_error(arg, posix_short_flags);
                    bail!(
                        "disallowed extra CLI option {safe_opt:?} for provider {provider:?} (contains forbidden override {needle:?})"
                    );
                }
                bail!(
                    "disallowed extra CLI argument value for provider {provider:?} (contains forbidden override {needle:?})"
                );
            }
        }
    }

    if codex_expect_flag_value || claude_expect_flag_value || agy_expect_flag_value {
        bail!(
            "disallowed extra CLI arguments for provider {provider:?} (trailing value-taking flag is missing its value)"
        );
    }

    Ok(())
}

/// Controls whether [`collect_local_pii_hints_for_staged_profile`] discovers host credential
/// profiles on disk or restricts Codex/AGY/Claude PII hint collection strictly to the staged
/// workspace snapshot (`[R15-SC-M3 / R15-SC-L1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedAuthProfile<'a> {
    /// Explicitly discover profile/host auth files (`.claude.json`, `auth.json`,
    /// `~/.gemini/{google_accounts,oauth_creds}.json`) from `source_profile` or default host
    /// directories (e.g., `noldor relay`).
    DiscoverHost,
    /// Derive PII hints strictly from the credentials/hints staged into a [`CleanWorkspace`]:
    /// - When `codex_auth_json` is `Some(bytes)`, Codex hints come exclusively from `bytes`;
    ///   when `None` (e.g. API-key-only Codex run), host `auth.json` is NEVER reopened.
    /// - When `agy_hints` is `Some(hints)`, AGY/Gemini hints come exclusively from `hints`
    ///   extracted from the exact staged bytes; host `~/.gemini/*` is NEVER reopened.
    /// - Claude `.claude.json` metadata is inspected ONLY when `include_claude_profile` is `true`.
    Staged {
        codex_auth_json: Option<&'a [u8]>,
        agy_hints: Option<&'a [String]>,
        include_claude_profile: bool,
    },
}

/// Collects local machine and profile PII hints (non-generic hostname, plus any email /
/// `accountUuid` / `chatgpt_account_id` / `userID` / Google account ID found in
/// `source_profile/.claude.json`, `source_profile/auth.json`, or `~/.gemini/google_accounts.json`
/// and `~/.gemini/oauth_creds.json`) so callers can auto-seed [`PiiGuard::with_forbidden_literals`].
///
/// Best-effort and never fails if files or fields are absent.
pub fn collect_local_pii_hints(source_profile: Option<&Path>) -> Vec<String> {
    collect_local_pii_hints_for_staged_profile(source_profile, StagedAuthProfile::DiscoverHost)
}

/// Extracts Codex PII hints (emails, `account_id`/`accountUuid`, and JWT profile/account claims)
/// strictly from an already-loaded `auth.json` byte slice (such as
/// [`CleanWorkspace::staged_codex_auth_json`]) without reopening the host filesystem (`[R14-SC-M2]`).
pub fn collect_codex_pii_hints_from_auth_bytes(bytes: &[u8]) -> Vec<String> {
    let mut hints = Vec::new();
    extract_codex_auth_pii_hints_from_bytes(bytes, &mut hints);
    hints
}

/// Collects local machine and profile PII hints according to a typed [`StagedAuthProfile`],
/// cleanly distinguishing an empty staged profile (e.g. API-key-only Codex run where no host auth
/// file was staged) from an explicit request for host discovery (`[R15-SC-M3 / R15-SC-L1]`).
pub fn collect_local_pii_hints_for_staged_profile(
    source_profile: Option<&Path>,
    profile: StagedAuthProfile<'_>,
) -> Vec<String> {
    let mut hints = local_host_hints();
    collect_profile_pii_hints_into(source_profile, profile, &mut hints);
    hints
}

/// Collects local machine and profile PII hints just like [`collect_local_pii_hints`], except
/// when `staged_codex_auth_json` is `Some(bytes)`, Codex account/email/JWT hints are derived
/// EXCLUSIVELY from those exact staged bytes instead of reopening host `auth.json` (`[R14-SC-M2]`).
///
/// Retained for backwards compatibility; callers with a prepared [`CleanWorkspace`] should prefer
/// [`collect_local_pii_hints_for_staged_profile`] with [`CleanWorkspace::staged_auth_profile`].
pub fn collect_local_pii_hints_with_staged_auth(
    source_profile: Option<&Path>,
    staged_codex_auth_json: Option<&[u8]>,
) -> Vec<String> {
    let mut hints = local_host_hints();
    collect_claude_profile_pii_hints(source_profile, &mut hints);
    if let Some(staged_bytes) = staged_codex_auth_json {
        extract_codex_auth_pii_hints_from_bytes(staged_bytes, &mut hints);
    } else {
        collect_host_codex_pii_hints(source_profile, &mut hints);
    }
    collect_host_gemini_pii_hints(source_profile, &mut hints);
    hints
}

fn local_host_hints() -> Vec<String> {
    let mut hints = Vec::new();
    collect_machine_hostname_pii_hints(&mut hints);
    hints
}

fn profile_hints_for_staged_profile(
    source_profile: Option<&Path>,
    profile: StagedAuthProfile<'_>,
) -> Vec<String> {
    let mut hints = Vec::new();
    collect_profile_pii_hints_into(source_profile, profile, &mut hints);
    hints
}

fn collect_profile_pii_hints_into(
    source_profile: Option<&Path>,
    profile: StagedAuthProfile<'_>,
    hints: &mut Vec<String>,
) {
    match profile {
        StagedAuthProfile::DiscoverHost => {
            collect_claude_profile_pii_hints(source_profile, hints);
            collect_host_codex_pii_hints(source_profile, hints);
            collect_host_gemini_pii_hints(source_profile, hints);
        }
        StagedAuthProfile::Staged {
            codex_auth_json,
            agy_hints,
            include_claude_profile,
        } => {
            if include_claude_profile {
                collect_claude_profile_pii_hints(source_profile, hints);
            }
            if let Some(staged_bytes) = codex_auth_json {
                extract_codex_auth_pii_hints_from_bytes(staged_bytes, hints);
            }
            if let Some(staged_agy) = agy_hints {
                for hint in staged_agy {
                    push_unique(hints, hint);
                }
            }
        }
    }
}

fn collect_machine_hostname_pii_hints(hints: &mut Vec<String>) {
    // 1. Non-generic machine hostname (plus short host without `.local`/`.lan`/`.home`).
    if let Some(hostname) = get_machine_hostname() {
        push_pii_hint_if_non_generic_host(hints, &hostname);
        if let Some((short, suffix)) = hostname.split_once('.') {
            if matches!(
                suffix.to_ascii_lowercase().as_str(),
                "local" | "lan" | "home" | "localdomain"
            ) {
                push_pii_hint_if_non_generic_host(hints, short);
            }
        }
    }
}

fn collect_claude_profile_pii_hints(source_profile: Option<&Path>, hints: &mut Vec<String>) {
    let mut claude_json_paths = Vec::new();
    if let Some(dir) = source_profile {
        // [R12-SC-M5] Resolve Claude profile path identically to `prepare_claude_inner` so
        // PII hints always inspect the exact same profile directory as credential staging/fallback.
        if let Ok(resolved_claude_dir) = resolve_claude_profile_path(dir) {
            claude_json_paths.push(resolved_claude_dir.join(".claude.json"));
        }
    } else {
        if let Some(dir) = std::env::var_os("CLAUDE_CONFIG_DIR").filter(|v| !v.is_empty()) {
            if let Ok(resolved_claude_dir) = resolve_claude_profile_path(&PathBuf::from(dir)) {
                claude_json_paths.push(resolved_claude_dir.join(".claude.json"));
            }
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            let h = PathBuf::from(home);
            claude_json_paths.push(h.join(".claude.json"));
            claude_json_paths.push(h.join(".claude").join(".claude.json"));
        }
    }
    for path in claude_json_paths {
        extract_claude_json_pii_hints(&path, hints);
    }
}

fn collect_host_codex_pii_hints(source_profile: Option<&Path>, hints: &mut Vec<String>) {
    let mut codex_auth_paths = Vec::new();
    if let Some(dir) = source_profile {
        codex_auth_paths.push(dir.join("auth.json"));
    } else {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            codex_auth_paths.push(PathBuf::from(home).join(".codex").join("auth.json"));
        }
        if let Some(dir) = std::env::var_os("CODEX_HOME").filter(|v| !v.is_empty()) {
            codex_auth_paths.push(PathBuf::from(dir).join("auth.json"));
        }
    }
    for path in codex_auth_paths {
        extract_codex_auth_pii_hints(&path, hints);
    }
}

fn collect_host_gemini_pii_hints(source_profile: Option<&Path>, hints: &mut Vec<String>) {
    let mut gemini_paths = Vec::new();
    if let Some(dir) = source_profile {
        gemini_paths.push(dir.join("google_accounts.json"));
        gemini_paths.push(dir.join("oauth_creds.json"));
        gemini_paths.push(dir.join(".gemini").join("google_accounts.json"));
        gemini_paths.push(dir.join(".gemini").join("oauth_creds.json"));
    } else if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let h = PathBuf::from(home);
        gemini_paths.push(h.join(".gemini").join("google_accounts.json"));
        gemini_paths.push(h.join(".gemini").join("oauth_creds.json"));
    }
    for path in gemini_paths {
        extract_gemini_pii_hints(&path, hints);
    }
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
            | "studio"
            | "mini"
            | "imac"
            | "mac-mini"
            | "mac-studio"
            | "macbook-pro"
            | "macbook-air"
            | "server"
            | "dev"
            | "work"
            | "alpha"
            | "beta"
            | "nova"
            | "atlas"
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
    extract_codex_auth_pii_hints_from_bytes(&bytes, hints);
}

fn extract_codex_auth_pii_hints_from_bytes(bytes: &[u8], hints: &mut Vec<String>) {
    if bytes.len() > MAX_CREDENTIAL_FILE_BYTES {
        return;
    }
    let Ok(val) = serde_json::from_slice::<Value>(bytes).map(ZeroizingJsonValue) else {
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
    extract_gemini_pii_hints_from_bytes(&bytes, hints);
}

fn extract_gemini_pii_hints_from_bytes(bytes: &[u8], hints: &mut Vec<String>) {
    if bytes.len() > MAX_CREDENTIAL_FILE_BYTES {
        return;
    }
    let Ok(val) = serde_json::from_slice::<Value>(bytes).map(ZeroizingJsonValue) else {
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

/// Internal runner options for constructing isolated provider CLI commands while keeping
/// runner-generated flags (`reasoning_effort`) cleanly separated from caller-supplied `extra_args`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandRunOptions {
    pub allow_tools: bool,
    pub reasoning_effort: Option<crate::policy::ReasoningEffort>,
    pub allow_unsafe_extra_args: bool,
}

/// Prompts above this UTF-8 byte length are streamed to Claude and Codex.
pub const PROMPT_STDIN_THRESHOLD: usize = 32 * 1024;

pub const MAX_AGY_PROMPT_ARG_BYTES: usize = 64 * 1024;

#[derive(Debug)]
pub struct AgyPromptTooLong;

impl AgyPromptTooLong {
    pub const REASON: &str = "AGY passes the prompt in a single -p= argument limited to 64 KiB";
    pub const REMEDIATION: &str =
        "Shorten the prompt or use --provider claude or --provider codex to stream it over stdin.";

    pub fn check(bytes: usize) -> Result<()> {
        if bytes > MAX_AGY_PROMPT_ARG_BYTES {
            return Err(Self.into());
        }
        Ok(())
    }
}

impl std::fmt::Display for AgyPromptTooLong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}. {}", Self::REASON, Self::REMEDIATION)
    }
}

impl std::error::Error for AgyPromptTooLong {}


/// Builds a `tokio::process::Command` to launch Claude Code (`claude`) inside
/// `workspace.workdir()`, routed through `relay_base_url` with strict `env_clear()`
/// allowlisting, setting/history/telemetry isolation, validated `model`/`extra_args`, and
/// built-in tools disabled by default.
pub fn build_claude_command(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
) -> Result<tokio::process::Command> {
    build_claude_command_with_options(workspace, relay_base_url, model, prompt, extra_args, false)
}

/// Builds a `tokio::process::Command` to launch Claude Code (`claude`) inside
/// `workspace.workdir()` with explicit `allow_tools` control (`false` passes `--tools ""`
/// to disable all built-in tools) and strict `validate_extra_args("claude", extra_args)` checking.
pub fn build_claude_command_with_options(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    allow_tools: bool,
) -> Result<tokio::process::Command> {
    build_claude_command_with_run_options(
        workspace,
        relay_base_url,
        model,
        prompt,
        extra_args,
        CommandRunOptions {
            allow_tools,
            reasoning_effort: None,
            allow_unsafe_extra_args: false,
        },
    )
}

/// Builds a `tokio::process::Command` to launch Claude Code (`claude`) with explicit runner options,
/// keeping internally generated `--effort` arguments separate from validated user `extra_args`.

pub fn build_claude_command_with_run_options(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    options: CommandRunOptions,
) -> Result<tokio::process::Command> {
    build_claude_command_with_options_inner(
        workspace,
        relay_base_url,
        model,
        prompt,
        extra_args,
        options,
        env_var_non_empty("ANTHROPIC_API_KEY"),
    )
}

fn build_claude_command_with_options_inner(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    options: CommandRunOptions,
    has_anthropic_api_key: bool,
) -> Result<tokio::process::Command> {
    if !options.allow_unsafe_extra_args {
        validate_extra_args("claude", extra_args)?;
    }
    if let Some(m) = model {
        validate_cli_model_arg(m)
            .context("invalid CLI model argument passed to build_claude_command")?;
    }
    workspace.verify_root_integrity()?;

    let mut cmd = tokio::process::Command::new("claude");
    cmd.current_dir(workspace.workdir());

    #[cfg(unix)]
    let has_isolated_creds = workspace.is_claude_isolated()
        && workspace.has_root_rel_regular_file(&["claude_home", ".credentials.json"]);
    #[cfg(not(unix))]
    let has_isolated_creds = workspace
        .claude_home()
        .is_some_and(|dir| workspace.is_claude_isolated() && dir.join(".credentials.json").is_file());
    // Restrict macOS Keychain fallback (preserving real HOME) strictly to macOS when neither
    // isolated `.credentials.json` nor `ANTHROPIC_API_KEY` is used. On non-macOS, ALWAYS use
    // isolated `fake_home` and forward `ANTHROPIC_API_KEY` when set.
    #[cfg(target_os = "macos")]
    let preserve_real_home = !workspace.is_claude_isolated() && !has_anthropic_api_key;
    #[cfg(not(target_os = "macos"))]
    let preserve_real_home = false;

    let extra_env_keys: &[&str] = if has_isolated_creds {
        &[]
    } else {
        &["ANTHROPIC_API_KEY"]
    };
    configure_allowlisted_sandbox_env(
        &mut cmd,
        workspace,
        "claude",
        preserve_real_home,
        extra_env_keys,
    )?;

    cmd.env("ANTHROPIC_BASE_URL", relay_base_url);
    cmd.env("NO_PROXY", "127.0.0.1,localhost");
    cmd.env("no_proxy", "127.0.0.1,localhost");
    cmd.env("ENABLE_TOOL_SEARCH", "false");
    cmd.env("CLAUDE_CODE_DISABLE_FAST_MODE", "1");
    cmd.env("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "1");
    cmd.env("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1");
    cmd.env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
    cmd.env("DISABLE_TELEMETRY", "1");
    cmd.env("DISABLE_AUTOUPDATER", "1");
    cmd.env("DISABLE_ERROR_REPORTING", "1");
    cmd.env("API_TIMEOUT_MS", "600000");

    if workspace.is_claude_isolated() || preserve_real_home {
        if let Some(claude_home) = workspace.claude_home() {
            cmd.env("CLAUDE_CONFIG_DIR", claude_home);
        }
    }

    if prompt.is_some() {
        cmd.arg("-p");
    }
    cmd.args(["--setting-sources", ""]);
    if !options.allow_tools {
        // Place variadic `--tools <tools...>` BEFORE fixed boolean flags so Commander.js
        // unconditionally terminates `--tools` option parsing before `extra_args`.
        cmd.args(["--tools", ""]);
    }
    cmd.arg("--no-session-persistence");
    cmd.arg("--disable-slash-commands");
    cmd.arg("--strict-mcp-config");

    if let Some(m) = model {
        cmd.arg(format!("--model={m}"));
    }

    if let Some(effort) = options.reasoning_effort {
        cmd.args(["--effort", effort.as_str()]);
    }

    cmd.args(extra_args);

    if let Some(p) = prompt.filter(|p| p.len() <= PROMPT_STDIN_THRESHOLD) {
        cmd.arg("--");
        cmd.arg(p);
    }

    Ok(cmd)
}

/// Codex `-c` config override passed unconditionally by [`build_codex_command_with_run_options`]
/// so Codex CLI v0.175.0+ (which enabled `features.reasoning_effort_override` by default) keeps
/// top-level `"reasoning": {"effort": ...}` intact instead of appending `configuration_update`
/// input items that `policy.rs` (`R5-H4`) unconditionally rejects.
pub const CODEX_DISABLE_REASONING_EFFORT_OVERRIDE_CONFIG: &str =
    "features.reasoning_effort_override=false";

/// Builds a `tokio::process::Command` to launch Codex CLI (`codex`) inside
/// `workspace.workdir()`, routed through `relay_base_url` with strict `env_clear()`
/// allowlisting, `CODEX_HOME`, XDG, `HOME` isolation, validated `model`/`extra_args`, and
/// read-only sandbox by default.
pub fn build_codex_command(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
) -> Result<tokio::process::Command> {
    build_codex_command_with_options(workspace, relay_base_url, model, prompt, extra_args, false)
}

/// Builds a `tokio::process::Command` to launch Codex CLI (`codex`) inside
/// `workspace.workdir()` with explicit `allow_tools` control (`false` passes `-s read-only`)
/// and strict `validate_extra_args("codex", extra_args)` checking.
pub fn build_codex_command_with_options(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    allow_tools: bool,
) -> Result<tokio::process::Command> {
    build_codex_command_with_run_options(
        workspace,
        relay_base_url,
        model,
        prompt,
        extra_args,
        CommandRunOptions {
            allow_tools,
            reasoning_effort: None,
            allow_unsafe_extra_args: false,
        },
    )
}

/// Builds a `tokio::process::Command` to launch Codex CLI (`codex`) with explicit runner options,
/// emitting internal `-c openai_base_url=...`, `-c features.reasoning_effort_override=false`, and
/// `-c model_reasoning_effort=...` separately from validated user `extra_args`.
pub fn build_codex_command_with_run_options(
    workspace: &CleanWorkspace,
    relay_base_url: &str,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    options: CommandRunOptions,
) -> Result<tokio::process::Command> {
    if !options.allow_unsafe_extra_args {
        validate_extra_args("codex", extra_args)?;
    }
    if let Some(m) = model {
        validate_cli_model_arg(m)
            .context("invalid CLI model argument passed to build_codex_command")?;
    }
    workspace.verify_root_integrity()?;

    let mut cmd = tokio::process::Command::new("codex");
    cmd.current_dir(workspace.workdir());

    #[cfg(unix)]
    let has_isolated_auth = workspace.codex_home().is_some()
        && (workspace.staged_codex_auth_json().is_some()
            || workspace.has_root_rel_regular_file(&["codex_home", "auth.json"]));
    #[cfg(not(unix))]
    let has_isolated_auth = workspace
        .codex_home()
        .is_some_and(|dir| dir.join("auth.json").is_file());
    let extra_env_keys: &[&str] = if has_isolated_auth {
        &[]
    } else {
        &["OPENAI_API_KEY"]
    };
    configure_allowlisted_sandbox_env(&mut cmd, workspace, "codex", false, extra_env_keys)?;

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
    }

    if !options.allow_tools {
        cmd.args(["-s", "read-only"]);
    }

    let quoted_url = serde_json::to_string(relay_base_url)
        .unwrap_or_else(|_| format!("\"{relay_base_url}\""));
    cmd.args(["-c", &format!("openai_base_url={quoted_url}")]);
    cmd.args(["-c", CODEX_DISABLE_REASONING_EFFORT_OVERRIDE_CONFIG]);

    if let Some(effort) = options.reasoning_effort {
        cmd.args([
            "-c",
            &format!("model_reasoning_effort=\"{}\"", effort.as_str()),
        ]);
    }

    if let Some(m) = model {
        cmd.args(["-m", m]);
    }

    cmd.args(extra_args);

    if let Some(p) = prompt {
        cmd.arg("--");
        cmd.arg(if p.len() > PROMPT_STDIN_THRESHOLD {
            "-"
        } else {
            p
        });
    }

    Ok(cmd)
}

/// Default AGY settings JSON passed when `allow_tools` is false so headless `agy` does not run
/// in `"auto"` mode (which spawns non-frontier classifier/search model calls and crashes headless
/// sessions when a tool requires interactive `"command"` approval).
pub const AGY_NO_TOOLS_SETTINGS: &str = r#"{"agentMode":"","toolPermission":"strict","permissions":{"deny":["command(*)","write_file(*)","read_file(*)","read_url(*)","execute_url(*)","download_url(*)","mcp(*)"]}}"#;

/// Default AGY settings JSON passed when `allow_tools` is true (unless the caller supplies an
/// explicit `--settings` override via `extra_args`) so headless `agy` keeps tools enabled while
/// disabling `"auto"` mode's non-frontier classifier/search routing calls.
pub const AGY_ALLOW_TOOLS_SETTINGS: &str = r#"{"agentMode":""}"#;

/// Builds a `tokio::process::Command` to launch Antigravity CLI (`agy`) inside
/// `workspace.workdir()`, routed through the ephemeral local loopback HTTPS proxy
/// (`proxy_url`), trusting the combined CA bundle at `ca_bundle_path`, with strict
/// `env_clear()` allowlisting, validated `model`/`extra_args`, and `--sandbox` enabled by default.
pub fn build_agy_command(
    workspace: &CleanWorkspace,
    proxy_url: &str,
    ca_bundle_path: &Path,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
) -> Result<tokio::process::Command> {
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
/// `workspace.workdir()` with explicit `allow_tools` control (`false` passes `--sandbox` and
/// `AGY_NO_TOOLS_SETTINGS`; `true` passes `AGY_ALLOW_TOOLS_SETTINGS` unless `extra_args` supplies
/// `--settings`) and strict `validate_extra_args("agy", extra_args)` checking.
pub fn build_agy_command_with_options(
    workspace: &CleanWorkspace,
    proxy_url: &str,
    ca_bundle_path: &Path,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    allow_tools: bool,
) -> Result<tokio::process::Command> {
    build_agy_command_with_run_options(
        workspace,
        proxy_url,
        ca_bundle_path,
        model,
        prompt,
        extra_args,
        CommandRunOptions {
            allow_tools,
            reasoning_effort: None,
            allow_unsafe_extra_args: false,
        },
    )
}

/// Builds a `tokio::process::Command` to launch Antigravity CLI (`agy`) with explicit runner
/// options. Claude and the default model take an explicit effort flag. Other models
/// retain AGY's model-suffix convention.
pub fn build_agy_command_with_run_options(
    workspace: &CleanWorkspace,
    proxy_url: &str,
    ca_bundle_path: &Path,
    model: Option<&str>,
    prompt: Option<&str>,
    extra_args: &[String],
    options: CommandRunOptions,
) -> Result<tokio::process::Command> {
    if let Some(prompt) = prompt {
        AgyPromptTooLong::check(prompt.len())?;
    }
    if !options.allow_unsafe_extra_args {
        validate_extra_args("agy", extra_args)?;
    }
    if let Some(m) = model {
        validate_cli_model_arg(m)
            .context("invalid CLI model argument passed to build_agy_command")?;
    }

    // [R13-SC-L1] Normalize and inspect ALL `--model` / `-model` and `--effort` / `-effort`
    // flags inside `extra_args` together with structured `model` and `options.reasoning_effort`
    // BEFORE launching the child so extra arguments can never smuggle conflicting models or
    // reasoning efforts (or silently override structured effort settings via Go's last-flag-wins).
    // Also track explicit caller `--settings` / `-settings` overrides (permitted under
    // `allow_unsafe_extra_args`) so `allow_tools` does not emit a duplicate `--settings` flag.
    let mut extra_models: Vec<&str> = Vec::new();
    let mut extra_efforts: Vec<crate::policy::ReasoningEffort> = Vec::new();
    let mut extra_has_settings = false;
    {
        let mut idx = 0usize;
        while idx < extra_args.len() {
            let arg = extra_args[idx].as_str();
            if arg == "--" {
                break;
            }
            if arg != "-"
                && let Some(raw_rest) = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-'))
                && !raw_rest.is_empty()
                && !raw_rest.starts_with('-')
            {
                let (raw_flag_name, inline_val) = match arg.split_once('=') {
                    Some((k, v)) => (k, Some(v)),
                    None => (arg, None),
                };
                let norm_name = raw_flag_name
                    .strip_prefix("--")
                    .or_else(|| raw_flag_name.strip_prefix('-'))
                    .unwrap_or("");
                match norm_name {
                    "model" => {
                        let val = match inline_val {
                            Some(v) => v,
                            None => {
                                idx += 1;
                                extra_args.get(idx).map(String::as_str).ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "missing value for AGY extra CLI option {raw_flag_name:?}"
                                    )
                                })?
                            }
                        };
                        validate_cli_model_arg(val).context(
                            "invalid CLI model argument in extra_args passed to build_agy_command",
                        )?;
                        extra_models.push(val);
                    }
                    "effort" => {
                        let val = match inline_val {
                            Some(v) => v,
                            None => {
                                idx += 1;
                                extra_args.get(idx).map(String::as_str).ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "missing value for AGY extra CLI option {raw_flag_name:?}"
                                    )
                                })?
                            }
                        };
                        let eff = crate::policy::ReasoningEffort::from_str(val).map_err(|_| {
                            anyhow::anyhow!(
                                "invalid AGY reasoning effort for extra CLI option {raw_flag_name:?}; expected one of: none, minimal, low, medium, high, xhigh, max, ultra"
                            )
                        })?;
                        extra_efforts.push(eff);
                    }
                    "settings" => {
                        extra_has_settings = true;
                        if inline_val.is_none() {
                            idx += 1;
                        }
                    }
                    "output-format" | "input-format" | "print-timeout" if inline_val.is_none() => {
                        idx += 1;
                    }
                    _ => {}
                }
            }
            idx += 1;
        }
    }

    if !options.allow_tools && extra_has_settings {
        bail!(
            "conflicting AGY settings: --settings/-settings in extra_args cannot override no-tools mode (pass --allow-tools to customize AGY settings)"
        );
    }

    let mut reconciled_effort: Option<(crate::policy::ReasoningEffort, String)> = None;
    let mut check_effort =
        |effort: crate::policy::ReasoningEffort, source: String| -> Result<()> {
            if let Some((prev_effort, ref prev_source)) = reconciled_effort {
                if prev_effort != effort {
                    bail!(
                        "conflicting AGY reasoning effort: {prev_source} specifies {:?} while {source} requests {:?}",
                        prev_effort.as_str(),
                        effort.as_str()
                    );
                }
            } else {
                reconciled_effort = Some((effort, source));
            }
            Ok(())
        };

    if let Some(m) = model
        && let Some(model_effort) = crate::policy::canonicalize_model_id(m).1
    {
        check_effort(model_effort, format!("model {m:?}"))?;
    }
    if let Some(req_effort) = options.reasoning_effort {
        check_effort(req_effort, "reasoning_effort".to_string())?;
    }
    for &extra_m in &extra_models {
        if let Some(extra_model_effort) = crate::policy::canonicalize_model_id(extra_m).1 {
            check_effort(extra_model_effort, format!("extra_args model {extra_m:?}"))?;
        }
    }
    for &extra_eff in &extra_efforts {
        check_effort(extra_eff, "extra_args --effort".to_string())?;
    }

    // [R11-SC-L13 / R12-SC-L4 / R13-SC-L1] Pass AGY's independent `--effort=<level>` flag whenever
    // `reasoning_effort` is requested for Claude models or when `model` is left at default. For
    // other models, suffix the model if it has no effort tier; if it already carries an effort
    // tier suffix, any conflict across structured options and `extra_args` was already rejected
    // above, and duplicate `--effort` is omitted when both agree.
    let (effective_model, effort_flag): (Option<String>, Option<crate::policy::ReasoningEffort>) =
        match (model, options.reasoning_effort) {
            (Some(m), Some(req_effort)) if m.starts_with("claude-") => {
                (Some(m.to_owned()), Some(req_effort))
            }
            (Some(m), Some(req_effort)) => match crate::policy::canonicalize_model_id(m).1 {
                None => (Some(format!("{m}-{}", req_effort.as_str())), None),
                Some(_) => (Some(m.to_string()), None),
            },
            (Some(m), None) => (Some(m.to_string()), None),
            (None, Some(effort)) => (None, Some(effort)),
            (None, None) => (None, None),
        };
    if let Some(ref m) = effective_model {
        validate_cli_model_arg(m)
            .context("invalid CLI model argument passed to build_agy_command")?;
    }

    // Reject any conflicting effective model across structured options and `extra_args` (including
    // duplicate conflicting `--model` flags inside `extra_args` or an unsuffixed `--model` in
    // `extra_args` that would override a suffixed structured `effective_model`).
    let mut reconciled_model: Option<(&str, &str)> = effective_model
        .as_deref()
        .map(|m| (m, "effective model"));
    for &extra_m in &extra_models {
        if let Some((prev_m, prev_src)) = reconciled_model {
            if !prev_m.trim().eq_ignore_ascii_case(extra_m.trim()) {
                bail!(
                    "conflicting AGY model: {prev_src} specifies {prev_m:?} while extra_args specifies {extra_m:?}"
                );
            }
        } else {
            reconciled_model = Some((extra_m, "extra_args --model"));
        }
    }

    workspace.verify_root_integrity()?;

    let mut cmd = tokio::process::Command::new("agy");
    cmd.current_dir(workspace.workdir());

    configure_allowlisted_sandbox_env(&mut cmd, workspace, "agy", false, &[])?;

    cmd.env("HTTPS_PROXY", proxy_url);
    cmd.env("HTTP_PROXY", proxy_url);
    cmd.env("SSL_CERT_FILE", ca_bundle_path);
    cmd.env("NO_PROXY", "127.0.0.1,localhost");
    cmd.env("no_proxy", "127.0.0.1,localhost");

    cmd.arg("--disable-slash-commands");
    if !options.allow_tools {
        cmd.arg("--sandbox");
        cmd.arg(format!("--settings={AGY_NO_TOOLS_SETTINGS}"));
    } else if !extra_has_settings {
        cmd.arg(format!("--settings={AGY_ALLOW_TOOLS_SETTINGS}"));
    }

    if let Some(ref m) = effective_model {
        cmd.arg(format!("--model={m}"));
    }

    if let Some(effort) = effort_flag {
        cmd.arg(format!("--effort={}", effort.as_str()));
    }

    if let Some(p) = prompt {
        cmd.arg(format!("-p={p}"));
    }

    cmd.args(extra_args);

    Ok(cmd)
}

/// Locates executable `name` across `path_os`, resolving any relative `PATH` directory entries
/// (including `.`, `./bin`, `../bin`, or POSIX empty `""`) against `base_cwd` (or
/// `std::env::current_dir()`) so the returned path is always absolute and safe to install as a
/// symlink target inside `<sandbox>/bin` (`[R12-SC-L2]`).
#[cfg(any(unix, test))]
fn find_executable_in_path_from(
    name: &str,
    path_os: &std::ffi::OsStr,
    base_cwd: Option<&Path>,
) -> Option<PathBuf> {
    let mut cached_cwd: Option<PathBuf> = base_cwd.map(Path::to_path_buf);
    for dir in std::env::split_paths(path_os) {
        let effective_dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir.as_path()
        };
        let abs_dir = if effective_dir.is_absolute() {
            effective_dir.to_path_buf()
        } else {
            let cwd = match cached_cwd.as_ref() {
                Some(cwd) => cwd,
                None => {
                    let cur = std::env::current_dir().ok()?;
                    cached_cwd.insert(cur)
                }
            };
            let joined = cwd.join(effective_dir);
            if !fs::metadata(&joined).is_ok_and(|m| m.is_dir()) {
                continue;
            }
            // Canonicalize the verified directory (not the executable symlink itself) so relative
            // segments resolve against caller cwd while preserving shim/multi-call basenames.
            fs::canonicalize(&joined).unwrap_or(joined)
        };
        if !abs_dir.is_absolute() {
            continue;
        }
        let candidate = abs_dir.join(name);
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

#[cfg(any(unix, test))]
fn find_executable_in_path(name: &str) -> Option<PathBuf> {
    let path_os = std::env::var_os("PATH")?;
    find_executable_in_path_from(name, &path_os, None)
}

#[cfg(unix)]
fn install_sandbox_bin_symlinks_at_fd(
    bin_dir_fd: RawFd,
    tool_binary: &str,
    path_os: Option<&std::ffi::OsStr>,
    base_cwd: Option<&Path>,
) {
    for helper in [tool_binary, "node", "env", "security", "sh"] {
        let Ok(helper_c) = CString::new(helper.as_bytes()) else {
            continue;
        };
        let found = match path_os {
            Some(p) => find_executable_in_path_from(helper, p, base_cwd),
            None => find_executable_in_path(helper),
        };
        if let Some(target) = found.filter(|p| p.is_absolute()) {
            let _ = symlink_at_dir_fd_if_missing(bin_dir_fd, &helper_c, &target);
        }
    }
}

#[cfg(all(unix, test))]
fn install_sandbox_bin_symlinks_from(
    bin_dir: &Path,
    tool_binary: &str,
    path_os: Option<&std::ffi::OsStr>,
    base_cwd: Option<&Path>,
) {
    if let Ok(bin_dir_file) = open_verified_parent_dir_no_acl(bin_dir, "sandbox bin dir") {
        install_sandbox_bin_symlinks_at_fd(bin_dir_file.as_raw_fd(), tool_binary, path_os, base_cwd);
    }
}

fn configure_allowlisted_sandbox_env(
    cmd: &mut tokio::process::Command,
    workspace: &CleanWorkspace,
    tool_binary: &str,
    preserve_real_home: bool,
    extra_env_keys: &[&str],
) -> Result<()> {
    let bin_dir = workspace.root().join("bin");
    let tmp_dir = workspace.root().join("tmp");
    let xdg_config = workspace.root().join("xdg_config");
    let xdg_data = workspace.root().join("xdg_data");
    let xdg_cache = workspace.root().join("xdg_cache");
    let xdg_state = workspace.root().join("xdg_state");
    let fake_home = workspace.root().join("fake_home");

    #[cfg(unix)]
    {
        let bin_dir_file = workspace.open_or_create_root_subdir_fd(c"bin", &bin_dir)?;
        let _ = workspace.open_or_create_root_subdir_fd(c"tmp", &tmp_dir)?;
        let _ = workspace.open_or_create_root_subdir_fd(c"xdg_config", &xdg_config)?;
        let _ = workspace.open_or_create_root_subdir_fd(c"xdg_data", &xdg_data)?;
        let _ = workspace.open_or_create_root_subdir_fd(c"xdg_cache", &xdg_cache)?;
        let _ = workspace.open_or_create_root_subdir_fd(c"xdg_state", &xdg_state)?;
        let _ = workspace.open_or_create_root_subdir_fd(c"fake_home", &fake_home)?;

        // Resolve `tool_binary` and essential helpers from parent PATH BEFORE clearing env,
        // symlinking them strictly via `symlinkat` on the retained `<root>/bin` descriptor so
        // child `PATH` never contains `/Users/<username>` and relative `PATH` entries never
        // produce dangling links (`[R12-SC-L2 / R14-SC-H3]`).
        install_sandbox_bin_symlinks_at_fd(bin_dir_file.as_raw_fd(), tool_binary, None, None);
    }
    #[cfg(not(unix))]
    {
        let _ = tool_binary;
        let _ = workspace.workspace_temp_dir();
        ensure_private_dir_if_missing(&bin_dir);
        ensure_private_dir_if_missing(&xdg_config);
        ensure_private_dir_if_missing(&xdg_data);
        ensure_private_dir_if_missing(&xdg_cache);
        ensure_private_dir_if_missing(&xdg_state);
        ensure_private_dir_if_missing(&fake_home);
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

    Ok(())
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

/// Returns `true` if `raw` begins with an RFC 8878 §3.1.2 Zstd skippable frame magic number
/// (`0x184D2A50..=0x184D2A5F` little-endian).
fn is_zstd_skippable_magic(raw: &[u8]) -> bool {
    if raw.len() < 4 {
        return false;
    }
    let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    (magic & 0xffff_fff0) == 0x184d_2a50
}

/// Returns `true` if `raw` begins with either a standard Zstd frame magic (`ZSTD_MAGIC`) or an
/// RFC 8878 §3.1.2 Zstd skippable frame magic.
pub fn is_zstd_frame_magic(raw: &[u8]) -> bool {
    raw.starts_with(&ZSTD_MAGIC) || is_zstd_skippable_magic(raw)
}

fn push_wrapper_metadata_chunk(
    out: &mut Vec<Vec<u8>>,
    total_bytes: &mut usize,
    chunk: &[u8],
) -> Result<()> {
    *total_bytes = total_bytes
        .checked_add(chunk.len())
        .ok_or_else(|| anyhow::anyhow!("compressed wrapper metadata size overflow"))?;
    if *total_bytes > MAX_COMPRESSED_WRAPPER_METADATA_BYTES {
        bail!(
            "compressed wrapper metadata exceeds maximum size ({MAX_COMPRESSED_WRAPPER_METADATA_BYTES} bytes)"
        );
    }
    out.push(chunk.to_vec());
    Ok(())
}

/// Walks all concatenated RFC 8878 frames (standard + skippable) in `raw` and extracts every
/// skippable frame payload (`0x184D2A50..=0x184D2A5F`) into `out`, failing closed on truncated,
/// malformed, or oversized wrapper metadata.
fn extract_zstd_skippable_metadata(
    raw: &[u8],
    out: &mut Vec<Vec<u8>>,
    total_bytes: &mut usize,
) -> Result<()> {
    let mut pos = 0usize;
    let mut frame_count = 0usize;
    while pos < raw.len() {
        frame_count += 1;
        if frame_count > MAX_ZSTD_FRAMES {
            bail!("zstd stream exceeds maximum frame count ({MAX_ZSTD_FRAMES})");
        }
        if pos.checked_add(4).is_none_or(|end| end > raw.len()) {
            bail!("truncated zstd frame magic");
        }
        let magic = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
        pos += 4;

        if (magic & 0xffff_fff0) == 0x184d_2a50 {
            if pos.checked_add(4).is_none_or(|end| end > raw.len()) {
                bail!("truncated zstd skippable frame size");
            }
            let frame_size =
                u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
            pos += 4;
            let payload_end = pos
                .checked_add(frame_size)
                .filter(|&end| end <= raw.len())
                .ok_or_else(|| anyhow::anyhow!("truncated zstd skippable frame payload"))?;
            push_wrapper_metadata_chunk(out, total_bytes, &raw[pos..payload_end])?;
            pos = payload_end;
            continue;
        }

        if magic != 0xfd2f_b528 {
            bail!("invalid zstd frame magic: {magic:#010x}");
        }

        // RFC 8878 §3.1.1: Standard Zstandard Frame header + data blocks + optional checksum.
        if pos >= raw.len() {
            bail!("truncated zstd frame header descriptor");
        }
        let fhd = raw[pos];
        pos += 1;

        let fcs_flag = (fhd >> 6) & 0x03;
        let single_segment = (fhd & 0x20) != 0;
        let reserved_bit = (fhd & 0x08) != 0;
        if reserved_bit {
            bail!("invalid zstd frame header reserved bit set");
        }
        let content_checksum = (fhd & 0x04) != 0;
        let did_flag = fhd & 0x03;

        let window_desc_len: usize = usize::from(!single_segment);
        let did_len: usize = match did_flag {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        let fcs_len: usize = match fcs_flag {
            0 => usize::from(single_segment),
            1 => 2,
            2 => 4,
            _ => 8,
        };
        let header_extra = window_desc_len + did_len + fcs_len;
        pos = pos
            .checked_add(header_extra)
            .filter(|&end| end <= raw.len())
            .ok_or_else(|| anyhow::anyhow!("truncated zstd frame header fields"))?;

        loop {
            if pos.checked_add(3).is_none_or(|end| end > raw.len()) {
                bail!("truncated zstd block header");
            }
            let bh = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], 0]);
            pos += 3;

            let last_block = (bh & 0x01) != 0;
            let block_type = (bh >> 1) & 0x03;
            let block_size = (bh >> 3) as usize;

            if block_size > 128 * 1024 {
                bail!("zstd block size exceeds 128 KiB RFC 8878 limit ({block_size})");
            }

            let compressed_body_len = match block_type {
                0 | 2 => block_size,
                1 => 1,
                _ => bail!("invalid zstd reserved block type 3"),
            };

            pos = pos
                .checked_add(compressed_body_len)
                .filter(|&end| end <= raw.len())
                .ok_or_else(|| anyhow::anyhow!("truncated zstd block payload"))?;

            if last_block {
                break;
            }
        }

        if content_checksum {
            pos = pos
                .checked_add(4)
                .filter(|&end| end <= raw.len())
                .ok_or_else(|| anyhow::anyhow!("truncated zstd content checksum"))?;
        }
    }
    Ok(())
}

/// Inspects a compressed gzip or zstd stream (walking up to `MAX_CONTENT_ENCODING_LAYERS`
/// stacked layers) and extracts any out-of-band wrapper metadata (gzip RFC 1952
/// `FEXTRA`/`FNAME`/`FCOMMENT` payloads across all concatenated members, or zstd RFC 8878
/// §3.1.2 skippable frame payloads across all concatenated frames).
///
/// Fails closed on truncated, malformed, >4 stacked layers, or oversized (>256 KiB) metadata.
#[cfg(test)]
fn extract_compressed_wrapper_metadata(raw: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut metadata = Vec::new();
    let mut total_bytes = 0usize;
    let mut current = std::borrow::Cow::Borrowed(raw);
    let mut layers = 0usize;

    loop {
        if current.starts_with(&GZIP_MAGIC) {
            if layers >= MAX_CONTENT_ENCODING_LAYERS {
                bail!(
                    "compressed stream exceeds maximum stacked layers ({MAX_CONTENT_ENCODING_LAYERS})"
                );
            }
            layers += 1;
            let decoded = gunzip_bounded_with_metadata(
                current.as_ref(),
                MAX_DECOMPRESSED_BODY_BYTES,
                Some((&mut metadata, &mut total_bytes)),
            )?;
            current = std::borrow::Cow::Owned(decoded);
        } else if is_zstd_frame_magic(current.as_ref()) {
            if layers >= MAX_CONTENT_ENCODING_LAYERS {
                bail!(
                    "compressed stream exceeds maximum stacked layers ({MAX_CONTENT_ENCODING_LAYERS})"
                );
            }
            layers += 1;
            extract_zstd_skippable_metadata(current.as_ref(), &mut metadata, &mut total_bytes)?;
            let decoded =
                crate::http::zstd_decode_bounded(current.as_ref(), MAX_DECOMPRESSED_BODY_BYTES)?;
            current = std::borrow::Cow::Owned(decoded);
        } else {
            break;
        }
    }
    Ok(metadata)
}

/// Decodes an HTTP request body across `identity`, `zstd`, `gzip`, and `x-gzip`
/// (case-insensitive, comma-separated stacked encodings up to `MAX_CONTENT_ENCODING_LAYERS`),
/// enforcing `MAX_DECOMPRESSED_BODY_BYTES` across every layer and collecting any out-of-band
/// compressed wrapper metadata (gzip `FEXTRA`/`FNAME`/`FCOMMENT`, zstd skippable frames).
///
/// When `Content-Encoding` is absent, empty, or exclusively `identity`, sniffs `zstd`
/// (`\x28\xb5\x2f\xfd` or RFC 8878 skippable frame magic `0x184D2A50..=0x184D2A5F`) and `gzip`
/// (`\x1f\x8b`) magic bytes up to 4 layers and decodes them.
/// Fails closed on any unsupported encoding token, >4 layers, oversized wrapper metadata, or
/// corrupt compressed stream.
///
/// Returns `(decoded_bytes, is_single_declared_zstd, wrapper_metadata_chunks)`.
fn decode_request_body(
    body: &[u8],
    content_encoding: Option<&str>,
) -> Result<(Vec<u8>, bool, Vec<Vec<u8>>)> {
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
            _ => {
                bail!("PII guard refused unsupported Content-Encoding");
            }
        }
    }

    if non_identity_count > MAX_CONTENT_ENCODING_LAYERS {
        bail!(
            "PII guard refused Content-Encoding exceeding {MAX_CONTENT_ENCODING_LAYERS} stacked layers ({non_identity_count})"
        );
    }

    let mut current = body.to_vec();
    let mut wrapper_metadata: Vec<Vec<u8>> = Vec::new();
    let mut wrapper_metadata_bytes = 0usize;

    // RFC 9110 §8.4: encodings are listed in the order applied; decode outermost-first.
    for coding in tokens.iter().rev() {
        match coding.as_str() {
            "identity" => {}
            "zstd" => {
                extract_zstd_skippable_metadata(
                    &current,
                    &mut wrapper_metadata,
                    &mut wrapper_metadata_bytes,
                )
                .context("PII guard failed to inspect zstd request frame headers")?;
                current = crate::http::zstd_decode_bounded(&current, MAX_DECOMPRESSED_BODY_BYTES)
                    .context("PII guard failed to decode zstd request body")?;
            }
            "gzip" | "x-gzip" => {
                current = gunzip_bounded_with_metadata(
                    &current,
                    MAX_DECOMPRESSED_BODY_BYTES,
                    Some((&mut wrapper_metadata, &mut wrapper_metadata_bytes)),
                )
                .context("PII guard failed to decode gzip request body")?;
            }
            _ => unreachable!("validated above"),
        }
    }

    // Magic-byte sniffing when Content-Encoding is absent / empty / identity.
    let mut sniffed_layers = 0usize;
    if non_identity_count == 0 {
        loop {
            if is_zstd_frame_magic(&current) {
                sniffed_layers += 1;
                if sniffed_layers > MAX_CONTENT_ENCODING_LAYERS {
                    bail!(
                        "PII guard refused request body exceeding {MAX_CONTENT_ENCODING_LAYERS} sniffed compression layers"
                    );
                }
                extract_zstd_skippable_metadata(
                    &current,
                    &mut wrapper_metadata,
                    &mut wrapper_metadata_bytes,
                )
                .context("PII guard failed to inspect magic-sniffed zstd request frame headers")?;
                current = crate::http::zstd_decode_bounded(&current, MAX_DECOMPRESSED_BODY_BYTES)
                    .context("PII guard failed to decode magic-sniffed zstd request body")?;
            } else if current.starts_with(&GZIP_MAGIC) {
                sniffed_layers += 1;
                if sniffed_layers > MAX_CONTENT_ENCODING_LAYERS {
                    bail!(
                        "PII guard refused request body exceeding {MAX_CONTENT_ENCODING_LAYERS} sniffed compression layers"
                    );
                }
                current = gunzip_bounded_with_metadata(
                    &current,
                    MAX_DECOMPRESSED_BODY_BYTES,
                    Some((&mut wrapper_metadata, &mut wrapper_metadata_bytes)),
                )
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
    Ok((current, is_single_declared_zstd, wrapper_metadata))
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
    gunzip_bounded_with_metadata(data, max_bytes, None)
}

fn gunzip_bounded_with_metadata(
    data: &[u8],
    max_bytes: usize,
    mut metadata_out: Option<(&mut Vec<Vec<u8>>, &mut usize)>,
) -> Result<Vec<u8>> {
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
            if xlen > 0 {
                if let Some((meta_vec, meta_bytes)) = metadata_out.as_mut() {
                    push_wrapper_metadata_chunk(meta_vec, meta_bytes, &data[pos..pos + xlen])?;
                }
            }
            pos += xlen;
        }
        if flg & 0x08 != 0 {
            // FNAME (NUL-terminated)
            let nul = data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated gzip FNAME"))?;
            if nul > 0 {
                if let Some((meta_vec, meta_bytes)) = metadata_out.as_mut() {
                    push_wrapper_metadata_chunk(meta_vec, meta_bytes, &data[pos..pos + nul])?;
                }
            }
            pos += nul + 1;
        }
        if flg & 0x10 != 0 {
            // FCOMMENT (NUL-terminated)
            let nul = data[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| anyhow::anyhow!("unterminated gzip FCOMMENT"))?;
            if nul > 0 {
                if let Some((meta_vec, meta_bytes)) = metadata_out.as_mut() {
                    push_wrapper_metadata_chunk(meta_vec, meta_bytes, &data[pos..pos + nul])?;
                }
            }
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum HuffmanTableKind {
    CodeLengths,
    LitLen,
    Dist,
}

struct GzipHuffmanTable {
    counts: [u16; 16],
    max_len: usize,
    symbols: Vec<u16>,
}

impl GzipHuffmanTable {
    fn from_lengths(lengths: &[u8], kind: HuffmanTableKind) -> Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_len = 0usize;
        for &len in lengths {
            if len > 15 {
                bail!("DEFLATE Huffman code length > 15");
            }
            if len > 0 {
                let l = len as usize;
                counts[l] += 1;
                if l > max_len {
                    max_len = l;
                }
            }
        }
        if max_len == 0 {
            match kind {
                HuffmanTableKind::Dist => {
                    return Ok(Self {
                        counts,
                        max_len: 0,
                        symbols: Vec::new(),
                    });
                }
                HuffmanTableKind::CodeLengths | HuffmanTableKind::LitLen => {
                    bail!("empty DEFLATE Huffman table");
                }
            }
        }
        let mut left: i32 = 1;
        for &c in &counts[1..=max_len] {
            left = (left << 1) - (c as i32);
            if left < 0 {
                bail!("oversubscribed DEFLATE Huffman tree");
            }
        }
        // Match zlib `inftrees.c` completeness validation:
        // - Code-length trees (`CodeLengths`) must always be complete (`left == 0`).
        // - Literal/length and distance trees may be incomplete ONLY when there is a single
        //   1-bit symbol (`max_len == 1`, `counts[1] == 1`), plus unused empty distance trees
        //   handled above.
        if left > 0 && (kind == HuffmanTableKind::CodeLengths || max_len != 1) {
            bail!("incomplete DEFLATE Huffman tree");
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for len in 1..=max_len {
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
        Ok(Self {
            counts,
            max_len,
            symbols,
        })
    }

    fn decode(&self, br: &mut GzipBitReader<'_>) -> Result<u16> {
        if self.max_len == 0 {
            bail!("invalid DEFLATE Huffman code (empty distance table)");
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for &c in &self.counts[1..=self.max_len] {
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
            GzipHuffmanTable::from_lengths(&ll, HuffmanTableKind::LitLen)
                .expect("valid RFC 1951 fixed litlen table"),
            GzipHuffmanTable::from_lengths(&dl, HuffmanTableKind::Dist)
                .expect("valid RFC 1951 fixed dist table"),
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
                        let cl_table = GzipHuffmanTable::from_lengths(
                            &cl_lengths,
                            HuffmanTableKind::CodeLengths,
                        )?;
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
                            GzipHuffmanTable::from_lengths(
                                &lengths[..hlit],
                                HuffmanTableKind::LitLen,
                            )?,
                            GzipHuffmanTable::from_lengths(
                                &lengths[hlit..],
                                HuffmanTableKind::Dist,
                            )?,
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

const METADATA_HEADER_SCRUB_ERROR_SENTINEL: &str = "<noldor-metadata-scrub-error>";

/// Extracts lowercased HTTP header field names explicitly listed as covered component identifiers
/// inside syntactically valid RFC 9421 `Signature-Input` dictionary members
/// (`sig1=("@method" "x-request-id";sf);created=...`). Quoted strings in parameters (e.g.
/// `;keyid="baggage"`) and malformed/unterminated declarations are ignored so malformed headers
/// cannot exempt trace headers from PII scrubbing.
fn extract_signature_input_covered_headers(headers: &[(String, String)]) -> HashSet<String> {
    fn is_sf_key_start(b: u8) -> bool {
        b.is_ascii_lowercase() || b == b'*'
    }
    fn is_sf_key_char(b: u8) -> bool {
        b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-' | b'.' | b'*')
    }
    fn skip_ows(bytes: &[u8], i: &mut usize) {
        while *i < bytes.len() && (bytes[*i] == b' ' || bytes[*i] == b'\t') {
            *i += 1;
        }
    }
    fn parse_sf_string(bytes: &[u8], i: &mut usize) -> Option<String> {
        if *i >= bytes.len() || bytes[*i] != b'"' {
            return None;
        }
        *i += 1;
        let mut out = String::new();
        while *i < bytes.len() {
            let b = bytes[*i];
            if b == b'\\' {
                if *i + 1 >= bytes.len() || !matches!(bytes[*i + 1], b'"' | b'\\') {
                    return None;
                }
                out.push(bytes[*i + 1] as char);
                *i += 2;
            } else if b == b'"' {
                *i += 1;
                return Some(out);
            } else if !(0x20..=0x7e).contains(&b) {
                return None;
            } else {
                out.push(b as char);
                *i += 1;
            }
        }
        None
    }

    fn skip_sf_params(bytes: &[u8], i: &mut usize, stop_at_rparen: bool) -> bool {
        while *i < bytes.len() && bytes[*i] == b';' {
            *i += 1;
            skip_ows(bytes, i);
            if *i >= bytes.len() || !is_sf_key_start(bytes[*i]) {
                return false;
            }
            while *i < bytes.len() && is_sf_key_char(bytes[*i]) {
                *i += 1;
            }
            if *i < bytes.len() && bytes[*i] == b'=' {
                *i += 1;
                if *i >= bytes.len() {
                    return false;
                }
                if bytes[*i] == b'"' {
                    if parse_sf_string(bytes, i).is_none() {
                        return false;
                    }
                } else {
                    let start = *i;
                    while *i < bytes.len() {
                        let b = bytes[*i];
                        if b == b';' || b == b',' || b == b' ' || b == b'\t' || (stop_at_rparen && b == b')') {
                            break;
                        }
                        if !b.is_ascii_graphic() {
                            return false;
                        }
                        *i += 1;
                    }
                    if *i == start {
                        return false;
                    }
                }
            }
        }
        true
    }

    let mut covered = HashSet::new();
    for (name, value) in headers {
        if !name.eq_ignore_ascii_case("signature-input") {
            continue;
        }
        let bytes = value.as_bytes();
        let mut i = 0usize;
        let mut header_candidates: Vec<String> = Vec::new();
        let mut header_valid = true;
        while i < bytes.len() {
            skip_ows(bytes, &mut i);
            if i >= bytes.len() {
                break;
            }
            // RFC 8941 dictionary member: `member-key "=" "(" *SP ... ")" parameters`
            if !is_sf_key_start(bytes[i]) {
                header_valid = false;
                break;
            }
            while i < bytes.len() && is_sf_key_char(bytes[i]) {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b'=' {
                header_valid = false;
                break;
            }
            i += 1;
            if i >= bytes.len() || bytes[i] != b'(' {
                header_valid = false;
                break;
            }
            i += 1;
            let mut member_candidates: Vec<String> = Vec::new();
            let mut closed_inner = false;
            while i < bytes.len() {
                skip_ows(bytes, &mut i);
                if i >= bytes.len() {
                    break;
                }
                if bytes[i] == b')' {
                    i += 1;
                    closed_inner = true;
                    break;
                }
                let Some(unescaped) = parse_sf_string(bytes, &mut i) else {
                    header_valid = false;
                    break;
                };
                if !skip_sf_params(bytes, &mut i, true) {
                    header_valid = false;
                    break;
                }
                if !unescaped.is_empty() && !unescaped.starts_with('@') {
                    member_candidates.push(unescaped.to_ascii_lowercase());
                }
                // Next inside inner list must be SP/TAB or ')'
                if i < bytes.len() && bytes[i] != b')' && bytes[i] != b' ' && bytes[i] != b'\t' {
                    header_valid = false;
                    break;
                }
            }
            if !header_valid || !closed_inner || !skip_sf_params(bytes, &mut i, false) {
                header_valid = false;
                break;
            }
            skip_ows(bytes, &mut i);
            if i < bytes.len() {
                if bytes[i] != b',' {
                    header_valid = false;
                    break;
                }
                i += 1;
                skip_ows(bytes, &mut i);
                if i >= bytes.len() {
                    header_valid = false;
                    break;
                }
            }
            header_candidates.extend(member_candidates);
        }
        if header_valid {
            covered.extend(header_candidates);
        }
    }
    covered
}

fn is_structured_metadata_header(lower: &str) -> bool {
    matches!(
        lower,
        "x-codex-turn-metadata"
            | "x-anthropic-additional-metadata"
            | "x-claude-code-metadata"
            | "x-client-metadata"
    )
}

/// Dedicated outbound PII-audit exemption list restricted strictly to real authentication /
/// session-credential headers (deliberately NOT reusing `http::is_secret_request_header`,
/// so user-identifying headers such as `From`, `Referer`, `Forwarded`, and telemetry headers
/// are NEVER exempted from outbound PII checks).
fn is_skipped_secret_header_for_pii_audit(lower: &str) -> bool {
    matches!(
        lower,
        "authorization"
            | "proxy-authorization"
            | "x-api-key"
            | "api-key"
            | "x-anthropic-api-key"
            | "x-goog-api-key"
            | "cookie"
            | "x-auth-token"
            | "chatgpt-account-id"
            | "x-codex-turn-state"
            | "sec-websocket-key"
            | "sec-websocket-protocol"
    )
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
    // Never flag ephemeral temp/sandbox directories as personal home paths (component-wise check
    // so sibling paths like `/tmpdata/profile` are NOT mistakenly excluded).
    let path = Path::new(trimmed);
    if path.starts_with(Path::new("/tmp"))
        || path.starts_with(Path::new("/private/tmp"))
        || path.starts_with(Path::new("/var/folders"))
        || path.starts_with(Path::new("/private/var/folders"))
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Full Unicode standard case folding (CaseFolding.txt `C` + `F`, Unicode Standard §3.13)
/// so caseless equivalents (`ß`/`ẞ`/`SS`, `ſ`/`s`, `ﬁ`/`fi`, `ς`/`Σ`/`σ`, `µ`/`μ`, `İ`/`i\u{0307}`,
/// etc.) normalize identically for `--forbid-pii` matching without external crates (`[R11-SC-M9]`).
fn unicode_case_fold(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
            continue;
        }
        match c {
            '\u{1E9E}' => out.push_str("ss"),
            '\u{0131}' => out.push('\u{0131}'),
            '\u{13A0}'..='\u{13FF}' | '\u{AB70}'..='\u{ABBF}' => {
                for u in c.to_uppercase() {
                    out.push(u);
                }
            }
            _ => {
                for u in c.to_uppercase() {
                    for l in u.to_lowercase() {
                        out.push(l);
                    }
                }
            }
        }
    }
    out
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
            || w == "duplicate_json_key"
            || w == "json_limit_exceeded"
            || w == "response_body_decode_error"
            || w == "response_duplicate_json_key"
            || w == "response_json_limit_exceeded"
            || w == "response_sse_event_over_budget"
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

/// Zero-allocation lazy iterator over SSE/NDJSON lines delimited by CRLF (`\r\n`), LF (`\n`),
/// AND lone CR (`\r`) in accordance with the WHATWG HTML Server-Sent Events specification.
struct SseLines<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> SseLines<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, pos: 0 }
    }
}

impl<'a> Iterator for SseLines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();
        if self.pos >= bytes.len() {
            return None;
        }
        let start = self.pos;
        let mut i = start;
        while i < bytes.len() {
            if bytes[i] == b'\r' {
                let line = &self.text[start..i];
                if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    self.pos = i + 2;
                } else {
                    self.pos = i + 1;
                }
                return Some(line);
            } else if bytes[i] == b'\n' {
                let line = &self.text[start..i];
                self.pos = i + 1;
                return Some(line);
            }
            i += 1;
        }
        self.pos = bytes.len();
        Some(&self.text[start..])
    }
}

fn scan_json_value_for_extra_secrets(
    val: &Value,
    label: &str,
    secret_slices: &[crate::http::TypedSecretSlice<'_>],
    warnings: &mut Vec<String>,
) {
    if secret_slices.is_empty() {
        return;
    }
    let mut json_strings = Vec::new();
    collect_json_strings_for_secret_scan(val, 0, &mut json_strings, warnings);
    if !json_strings.is_empty() {
        let hay_refs: Vec<(&str, &[u8])> = json_strings
            .iter()
            .map(|s| (label, s.as_bytes()))
            .collect();
        scan_haystacks_for_extra_secrets(&hay_refs, secret_slices, warnings);
    }
}

fn collect_json_strings_for_secret_scan(
    val: &Value,
    depth: usize,
    out: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    match val {
        Value::String(s) => {
            if !s.is_empty() {
                out.push(s.clone());
                let trimmed = s.trim_start();
                if trimmed.starts_with('{') || trimmed.starts_with('[') {
                    match parse_strict_json_str(s) {
                        Ok(inner) => {
                            if depth < MAX_STRINGIFIED_JSON_DEPTH {
                                collect_json_strings_for_secret_scan(
                                    &inner,
                                    depth + 1,
                                    out,
                                    warnings,
                                );
                            } else {
                                push_unique(warnings, "response_json_limit_exceeded");
                            }
                        }
                        Err(StrictJsonParseError::DuplicateKey(_)) => {
                            push_unique(warnings, "response_duplicate_json_key");
                        }
                        Err(StrictJsonParseError::LimitExceeded(_)) => {
                            push_unique(warnings, "response_json_limit_exceeded");
                        }
                        Err(StrictJsonParseError::Syntax(_)) => {}
                    }
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_json_strings_for_secret_scan(item, depth, out, warnings);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if !k.is_empty() {
                    out.push(k.clone());
                }
                collect_json_strings_for_secret_scan(v, depth, out, warnings);
            }
        }
        _ => {}
    }
}

fn scan_haystacks_for_extra_secrets(
    haystacks: &[(&str, &[u8])],
    secret_slices: &[crate::http::TypedSecretSlice<'_>],
    warnings: &mut Vec<String>,
) {
    if haystacks.is_empty() || secret_slices.is_empty() {
        return;
    }
    let leaks = crate::http::scan_for_typed_secret_leaks(haystacks, secret_slices);
    if !leaks.is_empty() {
        for leak in leaks {
            push_unique(warnings, format!("secret:turn_credential:{leak}"));
        }
        return;
    }
    // Also check ASCII case-insensitive echoes (raw and percent-decoded) for secrets with len >= 8,
    // strictly preserving request `Cookie` (RFC 6265 §4.2.1: all pairs including `Path=...`) vs
    // response `Set-Cookie` (RFC 6265 §4.1.1: first pair only) vs `Sec-WebSocket-Protocol` (`[R9-SC-H3]`).
    for &(label, hay) in haystacks {
        if hay.is_empty() {
            continue;
        }
        let hay_pct = if hay.contains(&b'%') {
            Some(percent_decode_for_scan(&String::from_utf8_lossy(hay)))
        } else {
            None
        };
        for (idx, typed) in secret_slices.iter().enumerate() {
            let sec = typed.value;
            let norm_hdr = typed.header_name.to_ascii_lowercase().replace('_', "-");
            let is_request_cookie = norm_hdr == "cookie";
            let is_response_set_cookie = norm_hdr == "set-cookie";
            let is_ws_protocol = norm_hdr == "sec-websocket-protocol";
            let is_untyped = norm_hdr.is_empty();
            let mut needles: Vec<&[u8]> = Vec::new();
            fn extract_cookie_val(pair: &[u8]) -> &[u8] {
                let mut val = if let Some(eq) = pair.iter().position(|&b| b == b'=') {
                    pair[eq + 1..].trim_ascii()
                } else {
                    pair.trim_ascii()
                };
                if val.len() >= 2 && val.first() == Some(&b'"') && val.last() == Some(&b'"') {
                    val = &val[1..val.len() - 1];
                }
                val
            }
            if is_ws_protocol {
                if sec.len() >= 8 {
                    needles.push(sec);
                }
                for part in sec.split(|&b| b == b',') {
                    let tok = part.trim_ascii();
                    if tok.len() >= 8 && tok != sec {
                        needles.push(tok);
                    }
                }
            } else if is_response_set_cookie {
                // RFC 6265 §4.1.1: ONLY the first `;`-delimited component is the cookie-pair;
                // never skip it even if its name matches an attribute like `Path`.
                if let Some(first_pair) = sec.split(|&b| b == b';').next() {
                    let val = extract_cookie_val(first_pair.trim_ascii());
                    if val.len() >= 8 {
                        needles.push(val);
                    }
                }
            } else if is_request_cookie {
                // RFC 6265 §4.2.1: request `Cookie` headers contain ONLY `name=value` cookie pairs
                // (never `Set-Cookie` attributes), so cookies named `Path`, `Domain`, etc. MUST be scanned.
                for pair in sec.split(|&b| b == b';') {
                    let val = extract_cookie_val(pair.trim_ascii());
                    if val.len() >= 8 {
                        needles.push(val);
                    }
                }
            } else if is_untyped
                && sec.contains(&b';')
                && sec.split(|&b| b == b';').any(|part| part.contains(&b'='))
            {
                for (pair_idx, pair) in sec.split(|&b| b == b';').enumerate() {
                    let pair = pair.trim_ascii();
                    if let Some(eq) = pair.iter().position(|&b| b == b'=') {
                        let key = pair[..eq].trim_ascii();
                        let is_attr = pair_idx > 0
                            && (key.eq_ignore_ascii_case(b"path")
                                || key.eq_ignore_ascii_case(b"domain")
                                || key.eq_ignore_ascii_case(b"expires")
                                || key.eq_ignore_ascii_case(b"max-age")
                                || key.eq_ignore_ascii_case(b"samesite")
                                || key.eq_ignore_ascii_case(b"priority"));
                        if is_attr {
                            continue;
                        }
                        let val = extract_cookie_val(pair);
                        if val.len() >= 8 {
                            needles.push(val);
                        }
                    }
                }
            } else {
                if sec.len() >= 8 {
                    needles.push(sec);
                }
                if let Some(sp) = sec.iter().position(|&b| b == b' ') {
                    let tail = sec[sp + 1..].trim_ascii();
                    if tail.len() >= 8 && tail != sec {
                        needles.push(tail);
                    }
                }
            }
            for needle in needles {
                let hit = bytes_contain_ignore_ascii_case(hay, needle)
                    || hay_pct
                        .as_deref()
                        .is_some_and(|p| bytes_contain_ignore_ascii_case(p.as_bytes(), needle));
                if hit {
                    push_unique(
                        warnings,
                        format!(
                            "secret:turn_credential:{label}: leaked secret #{idx} (case-insensitive)"
                        ),
                    );
                    break;
                }
            }
        }
    }
}

/// Forward ASCII-case-folded byte matcher returning the earliest `(start_byte, end_byte)` match
/// of valid UTF-8 `needle` in valid UTF-8 `haystack`.
///
/// Because UTF-8 is self-synchronizing and `eq_ignore_ascii_case` only folds ASCII bytes while
/// comparing non-ASCII bytes identically, every match is guaranteed to land on valid UTF-8 char
/// boundaries and advance monotonically in O(N) time even for non-ASCII home paths.
fn find_pattern_ignore_case(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    let n = needle.as_bytes();
    if n.is_empty() {
        return Some((0, 0));
    }
    let h = haystack.as_bytes();
    if n.len() > h.len() {
        return None;
    }
    let first_lower = n[0].to_ascii_lowercase();
    let last = h.len() - n.len();
    for i in 0..=last {
        if h[i].to_ascii_lowercase() == first_lower && h[i..i + n.len()].eq_ignore_ascii_case(n) {
            debug_assert!(haystack.is_char_boundary(i));
            debug_assert!(haystack.is_char_boundary(i + n.len()));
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
/// (only ASCII horizontal whitespace/CR before it since the preceding `\n`, and followed
/// through the end of the line ONLY by horizontal whitespace and complete `<...>` XML tag
/// tokens with zero non-whitespace prose outside `<...>` and NO same-tag opening `<tag_name`
/// / `<rule[` on that same line).
fn is_line_anchored_close(bytes: &[u8], lt: usize, end: usize, tag_name: &str) -> bool {
    if !is_line_anchored_open(bytes, lt) {
        return false;
    }
    let tag_bytes = tag_name.as_bytes();
    let tag_len = tag_bytes.len();
    let is_rule = tag_name.eq_ignore_ascii_case("rule");
    let mut j = end;
    while j < bytes.len() {
        match bytes[j] {
            b'\n' | b'\r' => return true,
            b' ' | b'\t' => {
                j += 1;
            }
            b'<' => {
                let Some(&next) = bytes.get(j + 1) else {
                    return false;
                };
                if next == b'/' {
                    if !bytes.get(j + 2).is_some_and(|b| b.is_ascii_alphabetic()) {
                        return false;
                    }
                } else if !next.is_ascii_alphabetic() {
                    return false;
                } else {
                    let is_same_tag_open = (is_rule
                        && j + 6 <= bytes.len()
                        && bytes[j..j + 6].eq_ignore_ascii_case(b"<rule["))
                        || (j + 1 + tag_len <= bytes.len()
                            && bytes[j + 1..j + 1 + tag_len].eq_ignore_ascii_case(tag_bytes)
                            && is_tag_name_boundary(bytes.get(j + 1 + tag_len).copied()));
                    if is_same_tag_open {
                        return false;
                    }
                }

                let mut k = j + 2;
                let mut closed = false;
                while k < bytes.len() {
                    match bytes[k] {
                        b'>' => {
                            j = k + 1;
                            closed = true;
                            break;
                        }
                        b'\n' | b'\r' | b'<' => return false,
                        _ => k += 1,
                    }
                }
                if !closed {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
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
                if is_line_anchored_close(bytes, lt, end, tag_name) {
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
                    line_anchored: is_line_anchored_close(bytes, lt, end, tag_name),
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
                    line_anchored: is_line_anchored_close(bytes, lt, end, "rule"),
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
/// Tracks nesting depth and, when a block's initial close is non-line-anchored (or when an
/// unmatched closing tag follows at `depth == 0` with no intervening opener), extends stripping
/// through the final matching closing tag before any intervening line-anchored opener
/// (using `no_extend_until` so balanced repeated blocks stay O(N)).
///
/// Never silently deletes orphaned closing tags: any surviving unmatched closing tag is
/// intentionally preserved so post-scrub `audit_for_residual_pii` fails closed instead of
/// erasing the tag and leaking truncated private content.
fn strip_tokenized_blocks_unconditionally(
    text: &str,
    tokens: &[BlockTagToken],
    label: &str,
    scrubbed: &mut Vec<String>,
) -> (String, bool) {
    if tokens.is_empty() {
        return (text.to_string(), false);
    }

    let mut stripped_spans: Vec<(usize, usize)> = Vec::new();
    let mut no_extend_until = 0usize;
    let mut i = 0usize;

    while i < tokens.len() {
        match tokens[i].kind {
            BlockTagKind::Close { .. } => {
                // Leave orphaned closing tags intact so post-scrub audit fails closed.
                i += 1;
            }
            BlockTagKind::Open {
                self_closing: true, ..
            } => {
                stripped_spans.push((tokens[i].start, tokens[i].end));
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
                                // opener: always extend through it so blocks like
                                // `<user_rules>\n</user_rules>\nSECRET </user_rules>` strip cleanly.
                                extended_close = Some((j, tokens[j].end, line_anchored));
                            }
                        }
                        BlockTagKind::Open {
                            self_closing,
                            line_anchored,
                        } => {
                            if depth == 0 {
                                if line_anchored
                                    || first_close.is_some_and(|(_, _, anchored)| anchored)
                                    || extended_close.is_some_and(|(_, _, anchored)| anchored)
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

                if first_close.is_some() && extended_close.is_none() {
                    no_extend_until = no_extend_until.max(j);
                }

                match extended_close.or(first_close) {
                    Some((close_idx, close_end, _)) => {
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

/// Unconditionally removes every `<tag_name ...>...</tag_name>` block in O(N) time while
/// leaving standalone orphaned closing `</tag_name>` tags intact so post-scrub
/// `audit_for_residual_pii` fails closed instead of silently leaking content.
fn strip_tagged_blocks_unconditionally(
    text: &str,
    tag_name: &str,
    label: &str,
    scrubbed: &mut Vec<String>,
) -> (String, bool) {
    let tokens = tokenize_named_xml_tags(text, tag_name);
    strip_tokenized_blocks_unconditionally(text, &tokens, label, scrubbed)
}

/// Unconditionally strips standalone `<RULE[...]>...</RULE>` / `</RULE[...]>` / `</RULE >` blocks
/// with nesting-depth tracking and line-anchored close extension in O(N) time.
///
/// Leaves standalone orphaned `</RULE[...]>` / `</RULE>` tags intact so post-scrub
/// `audit_for_residual_pii` fails closed instead of silently leaking truncated rule content.
fn strip_rule_blocks(text: &str, scrubbed: &mut Vec<String>) -> (String, bool) {
    let tokens = tokenize_rule_tags(text);
    strip_tokenized_blocks_unconditionally(text, &tokens, "user_rules_block", scrubbed)
}

fn contains_user_email_marker(text: &str) -> bool {
    contains_ascii_ignore_case(text, "# useremail")
        || contains_ascii_ignore_case(text, "useremail:")
}

const STANDALONE_INSTRUCTION_FILENAMES: &[&str] = &[
    "claude.local.md",
    "claude.md",
    "agents.override.md",
    "agents.md",
    "instructions.md",
    "gemini.md",
    "memory.md",
    ".cursorrules",
];

/// Shared predicate used by BOTH the scrubber (`scrub_standalone_contents_of_instructions`) and
/// the residual-PII auditor (`contains_instruction_injection_marker`) to detect standalone
/// `Contents of <file>` instruction headers while ignoring mid-sentence prose such as
/// `"Compare the contents of MEMORY.md with the index."`.
///
/// Requires:
/// 1. Start-of-line anchoring: before `start` on the current line, only ASCII horizontal
///    whitespace/CR and optional Markdown `#` heading markers are allowed.
/// 2. Known instruction filename on the same line (within 256 bytes, bounded cleanly on the left
///    by `"contents of "`, `/`, `\`, whitespace, or quote/backtick).
/// 3. Header framing after the filename: end-of-line (with optional closing quote/backtick),
///    trailing `:`, or an optional parenthetical label `( ... )` / `( ... ):` at end-of-line.
///
/// Returns `Some((line_start, line_end))` in byte offsets of `text` for the next line-anchored
/// standalone `"Contents of <file>"` instruction header at or after byte offset `from`.
/// Strictly O(N) forward line scan (zero backward scans).
fn find_next_standalone_contents_of_instruction_header(
    text: &str,
    from: usize,
) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut line_start = if from == 0 || bytes.get(from.wrapping_sub(1)) == Some(&b'\n') {
        from
    } else {
        // `from` is mid-line; a line-anchored header cannot begin until the next line.
        let nl_rel = text[from..].find('\n')?;
        from + nl_rel + 1
    };

    while line_start < text.len() {
        let nl_rel = text[line_start..].find('\n');
        let line_end = nl_rel.map_or(text.len(), |r| line_start + r);
        let next_line_start = nl_rel.map_or(text.len(), |r| line_start + r + 1);

        let line = &text[line_start..line_end];
        let lb = line.as_bytes();
        let mut p = 0usize;
        while p < lb.len() && matches!(lb[p], b' ' | b'\t' | b'\r') {
            p += 1;
        }
        while p < lb.len() && lb[p] == b'#' {
            p += 1;
        }
        while p < lb.len() && matches!(lb[p], b' ' | b'\t' | b'\r') {
            p += 1;
        }

        let rest = &line[p..];
        if rest
            .as_bytes()
            .get(.."contents of ".len())
            .is_some_and(|hdr| hdr.eq_ignore_ascii_case(b"contents of "))
        {
            // [R8-SC-M6] Consume the validated `"contents of "` prefix FIRST so bare `"Contents of "`
            // cannot panic when trailing whitespace is trimmed, then search across the FULL header
            // line for a recognized instruction-file basename BEFORE checking any optional trailing
            // parenthetical label `(...)` / `(...):` so arbitrarily long nested project paths can
            // never bypass scrubbing or residual-PII auditing.
            let after_raw = &rest["contents of ".len()..];
            let after_prefix =
                after_raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\r'));
            if !after_prefix.is_empty() {
                for &fname in STANDALONE_INSTRUCTION_FILENAMES {
                    let mut search = 0usize;
                    while let Some(rel) = find_ascii_ignore_case(&after_prefix[search..], fname) {
                        let name_start = search + rel;
                        let name_end = name_start + fname.len();
                        let left_ok = name_start == 0
                            || matches!(
                                after_prefix.as_bytes()[name_start - 1],
                                b'/' | b'\\' | b' ' | b'\t' | b'`' | b'\'' | b'"' | b'['
                            );
                        let right_boundary = after_prefix.as_bytes().get(name_end).copied();
                        let right_ok = matches!(
                            right_boundary,
                            None | Some(b':' | b' ' | b'\t' | b'`' | b'\'' | b'"' | b')' | b']' | b'(')
                        );
                        if left_ok && right_ok {
                            let after_name = after_prefix[name_end..]
                                .trim_start_matches(|c: char| matches!(c, '`' | '\'' | '"' | ']'))
                                .trim_start();
                            let header_framed = after_name.is_empty()
                                || after_name == ":"
                                || (after_name.starts_with('(')
                                    && (after_name.ends_with("):") || after_name.ends_with(')')));
                            if header_framed {
                                return Some((line_start, line_end));
                            }
                        }
                        search = name_end;
                    }
                }
            }
        }

        line_start = next_line_start;
    }
    None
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

    // Check line-anchored standalone `"Contents of <file>"` instruction headers using the exact
    // same O(N) forward line scanner as `scrub_standalone_contents_of_instructions`.
    if find_next_standalone_contents_of_instruction_header(text, 0).is_some() {
        return true;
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

/// Scans forward from a non-line-anchored closing tag of an instruction-carrying block
/// (`<system-reminder>` / `<instructions>` / `<user_instructions>`) to locate its true
/// line-anchored closing tag.
///
/// Ignores inline (non-line-anchored) opening tags while searching at `depth == 0` so prose like
/// `</system-reminder> <system-reminder>` inside `CLAUDE.md` / `AGENTS.md` cannot split and leak
/// the remainder of the instruction block, while stopping at any line-anchored opener at
/// `depth == 0` (or at any opener once a line-anchored closing tag has been found) so separate
/// sibling blocks are preserved.
///
/// Returns `(extended_block_end, scanned_until)` for strictly O(N) scanning via a monotonic
/// `no_extend_until` watermark.
fn extend_instruction_block_close(
    text: &str,
    start_cursor: usize,
    tag_name: &str,
) -> (Option<usize>, usize) {
    let bytes = text.as_bytes();
    let tag_bytes = tag_name.as_bytes();
    let tag_len = tag_bytes.len();
    let mut cursor = start_cursor;
    let mut depth = 0usize;
    let mut extended_end: Option<usize> = None;

    while cursor < bytes.len() {
        let Some(rel_lt) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            return (extended_end, bytes.len());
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
            if depth > 0 {
                depth -= 1;
            } else if is_line_anchored_close(bytes, lt, end, tag_name) {
                extended_end = Some(end);
            }
            cursor = end;
            continue;
        }

        // Check opening tag `<tag_name` with valid tag-name boundary.
        if lt + 1 + tag_len <= bytes.len()
            && bytes[lt + 1..lt + 1 + tag_len].eq_ignore_ascii_case(tag_bytes)
            && is_tag_name_boundary(bytes.get(lt + 1 + tag_len).copied())
        {
            let after_name = lt + 1 + tag_len;
            let (end, self_close) =
                if let Some(rel_gt) = bytes[after_name..].iter().position(|&b| b == b'>') {
                    let gt = after_name + rel_gt;
                    (gt + 1, text[after_name..gt].trim_end().ends_with('/'))
                } else {
                    (bytes.len(), false)
                };
            if depth == 0 {
                if is_line_anchored_open(bytes, lt) || extended_end.is_some() {
                    return (extended_end, lt);
                }
                // Inline non-line-anchored opener while searching for the true line-anchored
                // closing tag: ignore it so `</tag> <tag>` prose mentions cannot split the block.
            } else if !self_close {
                depth += 1;
            }
            cursor = end;
            continue;
        }

        cursor = lt + 1;
    }

    (extended_end, bytes.len())
}

/// Walks every `<tag_name ...>...</tag_name>` block in `text` (attribute-aware and
/// embedded-close-tag-aware):
/// - Drops the entire block if it carries personal `CLAUDE.md` / `AGENTS.md` / `GEMINI.md` /
///   `MEMORY.md` instruction leaks (extending past inline `</tag> <tag>` mentions to the true
///   line-anchored closing tag).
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
    let mut no_instruction_extend_until = 0usize;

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

        let open_span = &text[open_start..inner_start];
        let open_attrs = &text[after_name..inner_start];

        if is_self_closing {
            if block_contains_personal_instructions(open_attrs) {
                out.push_str(&text[pos..open_start]);
                push_unique(scrubbed, "system-reminder:instruction-file");
                changed = true;
                pos = inner_start;
                continue;
            }
            if redact_emails_inside {
                let (redacted_open, open_email_changed) = redact_emails(open_span);
                if open_email_changed {
                    out.push_str(&text[pos..open_start]);
                    out.push_str(&redacted_open);
                    push_unique(scrubbed, "system-reminder:email");
                    changed = true;
                    pos = inner_start;
                    continue;
                }
            }
            out.push_str(&text[pos..inner_start]);
            pos = inner_start;
            continue;
        }

        let (inner_end, mut block_end) =
            match find_matching_close_tag(text, inner_start, tag_name) {
                Some((ie, be)) => (ie, be),
                None => (text.len(), text.len()),
            };

        let inner = &text[inner_start..inner_end];

        if block_contains_personal_instructions(open_attrs)
            || block_contains_personal_instructions(inner)
        {
            if inner_end < block_end
                && !is_line_anchored_close(text.as_bytes(), inner_end, block_end, tag_name)
                && block_end >= no_instruction_extend_until
            {
                let (ext, scanned_until) =
                    extend_instruction_block_close(text, block_end, tag_name);
                if let Some(ext_end) = ext {
                    block_end = ext_end;
                } else {
                    no_instruction_extend_until = no_instruction_extend_until.max(scanned_until);
                }
            }
            out.push_str(&text[pos..open_start]);
            push_unique(scrubbed, "system-reminder:instruction-file");
            changed = true;
            pos = block_end;
            continue;
        }

        let (cleaned_open, open_changed) = if redact_emails_inside {
            let (no_email_open, email_changed) = redact_emails(open_span);
            if email_changed {
                push_unique(scrubbed, "system-reminder:email");
            }
            (no_email_open, email_changed)
        } else {
            (String::new(), false)
        };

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

        if inner_changed || open_changed {
            changed = true;
            out.push_str(&text[pos..open_start]);
            if !cleaned_inner.trim().is_empty() {
                if open_changed {
                    out.push_str(&cleaned_open);
                } else {
                    out.push_str(open_span);
                }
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
/// Codex AGENTS.md block (extending past inline `</INSTRUCTIONS> <INSTRUCTIONS>` prose mentions
/// to the true line-anchored closing tag in O(N) amortized time).
fn find_codex_agents_block_end(
    text: &str,
    search_from: usize,
    no_extend_until: &mut usize,
) -> usize {
    const TAG: &[u8] = b"instructions";
    let bytes = text.as_bytes();
    let mut cursor = search_from;
    let resolve_close = |match_res: Option<(usize, usize)>, no_ext: &mut usize| -> usize {
        match match_res {
            Some((ie, close_end)) => {
                if !is_line_anchored_close(bytes, ie, close_end, "instructions")
                    && close_end >= *no_ext
                {
                    let (ext, scanned_until) =
                        extend_instruction_block_close(text, close_end, "instructions");
                    if let Some(ext_end) = ext {
                        return ext_end;
                    }
                    *no_ext = (*no_ext).max(scanned_until);
                }
                close_end
            }
            None => text.len(),
        }
    };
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
            return resolve_close(
                find_matching_close_tag(text, lt, "instructions"),
                no_extend_until,
            );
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
                resolve_close(
                    find_matching_close_tag(text, inner_start, "instructions"),
                    no_extend_until,
                )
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
        let mut no_extend_until = 0usize;

        while let Some(rel_hdr) = find_ascii_ignore_case(&text[pos..], AGENTS_HDR) {
            let hdr_start = pos + rel_hdr;
            let search_from = hdr_start + AGENTS_HDR.len();
            let end = find_codex_agents_block_end(text, search_from, &mut no_extend_until);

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

fn is_structural_sentinel_boundary(
    bytes: &[u8],
    tag_start: usize,
    tag_end: usize,
    is_close_tag: bool,
) -> bool {
    let mut p = tag_start;
    while p > 0 && matches!(bytes[p - 1], b' ' | b'\t' | b'\r') {
        p -= 1;
    }
    let left_ok =
        p == 0 || bytes[p - 1] == b'\n' || (p == tag_start && bytes[p - 1] == b'>');
    if !left_ok {
        return false;
    }
    if is_close_tag {
        let mut q = tag_end;
        while q < bytes.len() && matches!(bytes[q], b' ' | b'\t' | b'\r') {
            q += 1;
        }
        q == bytes.len() || bytes[q] == b'\n' || (q == tag_end && bytes[q] == b'<')
    } else {
        true
    }
}

fn find_next_structural_sentinel(text: &str, from: usize, tag: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let is_close_tag = tag.starts_with("</");
    let mut cursor = from;
    while cursor < text.len() {
        let rel = find_ascii_ignore_case(&text[cursor..], tag)?;
        let abs_pos = cursor + rel;
        let abs_end = abs_pos + tag.len();
        if is_structural_sentinel_boundary(bytes, abs_pos, abs_end, is_close_tag) {
            return Some(abs_pos);
        }
        cursor = abs_end;
    }
    None
}

/// Finds the earliest explicit structural boundary tag at or after `from` after a standalone
/// `Contents of .../CLAUDE.md` (or `AGENTS.md` / `instructions.md`) header, requiring a true
/// structural boundary (start of line after optional horizontal whitespace, or immediately
/// adjacent to a closing tag `>`) and caching each sentinel's next hit so repeated headers
/// remain strictly O(N).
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
                let found = find_next_structural_sentinel(text, from, tag);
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

    while let Some((line_start, line_end)) =
        find_next_standalone_contents_of_instruction_header(text, pos)
    {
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

    // 2. `The current local time is: YYYY-MM-DDTHH:MM:SS±HH:MM` -> convert parsed timestamp to
    //    its exact UTC instant (or redact cleanly if unparseable, never corrupting the instant).
    const LOCAL_TIME_PREFIX: &str = "the current local time is:";
    let mut pos = 0usize;
    let mut out2 = String::with_capacity(current.len());
    let mut lt_changed = false;
    while let Some(rel) = find_ascii_ignore_case(&current[pos..], LOCAL_TIME_PREFIX) {
        let start = pos + rel;
        let line_end = current[start..].find('\n').map_or(current.len(), |r| start + r);
        let line = &current[start..line_end];
        let b = line.as_bytes();
        let mut ts_start = LOCAL_TIME_PREFIX.len();
        while ts_start < b.len() && matches!(b[ts_start], b' ' | b'\t') {
            ts_start += 1;
        }
        // Look for `±HH:MM` offset at end of ISO-8601 timestamp (optionally followed by `.`).
        let mut replaced_line: Option<String> = None;
        for idx in ts_start..b.len().saturating_sub(5) {
            if matches!(b[idx], b'+' | b'-')
                && b[idx + 1].is_ascii_digit()
                && b[idx + 2].is_ascii_digit()
                && b[idx + 3] == b':'
                && b[idx + 4].is_ascii_digit()
                && b[idx + 5].is_ascii_digit()
            {
                let offset_end = idx + 6;
                // Identify the timestamp span ending at `offset_end`: try from `ts_start`,
                // then from the start of the contiguous token (with optional preceding `YYYY-MM-DD `).
                let parse_rfc3339_from = |cand_start: usize| -> Option<(usize, String)> {
                    if cand_start >= idx {
                        return None;
                    }
                    let cand = line.get(cand_start..offset_end)?;
                    let dt = chrono::DateTime::parse_from_rfc3339(cand).ok()?;
                    let utc = dt
                        .with_timezone(&chrono::Utc)
                        .to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true);
                    Some((cand_start, utc))
                };
                let mut parsed_span = parse_rfc3339_from(ts_start);

                let mut tok_start = idx;
                while tok_start > ts_start && !b[tok_start - 1].is_ascii_whitespace() {
                    tok_start -= 1;
                }
                if parsed_span.is_none() {
                    parsed_span = parse_rfc3339_from(tok_start);
                }
                if parsed_span.is_none() && tok_start > ts_start + 1 {
                    let mut date_end = tok_start;
                    while date_end > ts_start && b[date_end - 1].is_ascii_whitespace() {
                        date_end -= 1;
                    }
                    let mut date_start = date_end;
                    while date_start > ts_start && !b[date_start - 1].is_ascii_whitespace() {
                        date_start -= 1;
                    }
                    parsed_span = parse_rfc3339_from(date_start);
                }

                let (rep_start, replacement) = match parsed_span {
                    Some((s, utc)) => (s, utc),
                    None => (tok_start, "[redacted-local-time]".to_string()),
                };
                let mut s = String::with_capacity(line.len());
                s.push_str(&line[..rep_start]);
                s.push_str(&replacement);
                s.push_str(&line[offset_end..]);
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

fn is_home_path_boundary_at_str(text: &str, after: usize) -> bool {
    let Some(next_ch) = text[after..].chars().next() else {
        return true;
    };
    if next_ch == '.' {
        // Treat sentence-ending `.` (e.g. `/Users/alice.`) as a boundary unless immediately
        // followed by a username continuation character (e.g. `/Users/alice.smith` or `/Users/alice.é`).
        return !text[after + 1..]
            .chars()
            .next()
            .is_some_and(|c| c != '.' && is_path_username_char(c));
    }
    !is_path_username_char(next_ch)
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

fn is_home_path_boundary_for_pattern(text: &str, after: usize, is_slug: bool) -> bool {
    if is_slug && text.as_bytes().get(after) == Some(&b'-') {
        return true;
    }
    is_home_path_boundary_at_str(text, after)
}

fn contains_personal_home_path(text: &str, home_prefix: &str) -> bool {
    if home_prefix.is_empty() {
        return false;
    }
    for (variant, _) in home_prefix_variants(home_prefix, SANITIZED_WORKSPACE_PREFIX) {
        let is_slug = is_slug_home_pattern(&variant);
        let mut offset = 0usize;
        while let Some((_rel_start, rel_end)) = find_pattern_ignore_case(&text[offset..], &variant)
        {
            let after = offset + rel_end;
            if is_home_path_boundary_for_pattern(text, after, is_slug) {
                return true;
            }
            offset = after;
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
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    let mut search = 0usize;
    let mut changed = false;

    while let Some((rel_start, rel_end)) = find_pattern_ignore_case(&text[search..], pattern) {
        let start = search + rel_start;
        let after = search + rel_end;
        if is_home_path_boundary_for_pattern(text, after, is_slug) {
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

const MAX_GENERIC_HOME_USERNAME_BYTES: usize = 128;

fn is_path_username_char(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
    } else {
        !c.is_whitespace()
            && !c.is_control()
            && !matches!(
                c,
                '\u{00A0}'
                    | '\u{2018}'..='\u{201F}'
                    | '\u{2026}'
                    | '\u{3000}'..='\u{303F}'
                    | '\u{FF01}'..='\u{FF0F}'
                    | '\u{FF1A}'..='\u{FF20}'
                    | '\u{FF3B}'..='\u{FF40}'
                    | '\u{FF5B}'..='\u{FF65}'
                    | '«'
                    | '»'
            )
    }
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
            for (rel_idx, ch) in text[user_start..].char_indices() {
                if !is_path_username_char(ch) {
                    break;
                }
                let next_end = user_start + rel_idx + ch.len_utf8();
                if next_end - user_start > MAX_GENERIC_HOME_USERNAME_BYTES {
                    break;
                }
                user_end = next_end;
            }
            // Trim trailing sentence period if not followed by a username char.
            while user_end > user_start && bytes[user_end - 1] == b'.' {
                user_end -= 1;
            }
            let user = &text[user_start..user_end];
            if !user.is_empty()
                && !is_generic_home_exempt_user(user)
                && is_home_path_boundary_at_str(text, user_end)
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
    // Cache `(run_end, run_last_tc0)` per contiguous `[A-Za-z0-9_-]+` run so repeated
    // non-matching prefixes (e.g. `"-var-folders-".repeat(50_000)`) scan strictly in O(N).
    let mut cached_run_end = 0usize;
    let mut cached_run_last_tc0: Option<usize> = None;

    while let Some(rel) = find_ascii_ignore_case(&text[search..], prefix) {
        let start = search + rel;
        let after_pfx = start + prefix.len();
        if after_pfx > cached_run_end {
            let mut end = after_pfx;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'-' | b'_'))
            {
                end += 1;
            }
            let mut last_tc0: Option<usize> = None;
            if end >= after_pfx + 3 {
                let mut k = end - 3;
                loop {
                    if bytes[k] == b'-'
                        && bytes[k + 2] == b'-'
                        && matches!(bytes[k + 1], b't' | b'T' | b'c' | b'C' | b'0')
                    {
                        last_tc0 = Some(k);
                        break;
                    }
                    if k == after_pfx {
                        break;
                    }
                    k -= 1;
                }
            }
            cached_run_end = end;
            cached_run_last_tc0 = last_tc0;
        }

        let end = cached_run_end;
        let slug = &text[after_pfx..end];
        let structured_slug = {
            let mut slug_parts = slug.split('-');
            let sp1 = slug_parts.next().unwrap_or("");
            sp1.len() == 2
                && sp1.bytes().all(|b| b.is_ascii_alphanumeric())
                && slug_parts.next().is_some_and(|sp2| {
                    sp2.len() >= 8
                        && sp2.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                })
                && slug_parts.next().is_some_and(|sp3| {
                    sp3.len() == 1 && sp3.as_bytes()[0].is_ascii_alphanumeric()
                })
        };
        let has_tc0 = cached_run_last_tc0.is_some_and(|k| k >= after_pfx);
        if slug.len() >= 13 && (structured_slug || has_tc0) {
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
    let mut cached_run_end = 0usize;
    while let Some(rel) = text[off..].find(prefix) {
        let start = off + rel;
        let tail_start = start + prefix.len();
        if is_token_left_boundary(bytes, start) {
            if tail_start > cached_run_end {
                cached_run_end = tail_start
                    + count_following_token_chars(bytes, tail_start, is_secret_token_char);
            }
            let tail_len = cached_run_end - tail_start;
            if tail_len < min_tail_len {
                off = cached_run_end;
                continue;
            }
            // Bound this candidate's segment at the next left-bounded `prefix` in the same
            // contiguous token run so every byte is scanned at most O(1) times (strictly O(N))
            // and a real key preceding `-<prefix>redacted` is never masked by a later placeholder.
            let mut seg_end = cached_run_end;
            let mut search = tail_start;
            while let Some(next_rel) = text[search..cached_run_end].find(prefix) {
                let next_pos = search + next_rel;
                if is_token_left_boundary(bytes, next_pos) {
                    seg_end = next_pos;
                    break;
                }
                search = next_pos + prefix.len();
            }
            let seg = &text[tail_start..seg_end];
            if seg.len() < min_tail_len {
                off = seg_end;
                continue;
            }
            // Only treat `"redacted"` as a placeholder marker when it appears near the start of
            // the candidate tail (within the first 28 ASCII bytes) so appending `-redacted` or
            // `-sk-ant-redacted` after a real secret never masks it.
            let redacted_window = &seg[..seg.len().min(28)];
            if let Some(r) = find_ascii_ignore_case(redacted_window, "redacted") {
                off = tail_start + r + "redacted".len();
                continue;
            }
            if seg.bytes().all(|b| matches!(b, b'x' | b'X' | b'*')) {
                off = seg_end;
                continue;
            }
            return true;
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
            // Advance past the entire b64url segment (and past `.` if present so an `"eyJ"`
            // immediately after `.` is still tested as a fresh segment 1) for strict O(N) runtime.
            off = if bytes.get(dot1) == Some(&b'.') {
                dot1 + 1
            } else {
                dot1
            };
        } else {
            off = start + 3;
        }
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

/// Returns `true` for non-ASCII opening typographic/fullwidth quotes and guillemets that commonly
/// wrap free-text email addresses (`“alice@example.com”`, `‘alice@example.com’`,
/// `«alice@example.com»`, `＂alice@example.com＂`, `＇alice@example.com＇`) and should be stripped
/// only at the outer span boundary rather than rejected inside RFC 6531 §3.3 SMTPUTF8 local parts
/// (`[R13-SC-M2 / R15-SC-M2]`).
fn is_non_ascii_email_quote_opener(c: char) -> bool {
    matches!(
        c,
        '\u{00AB}' // «
            | '\u{2018}' // ‘
            | '\u{201A}' // ‚
            | '\u{201B}' // ‛
            | '\u{201C}' // “
            | '\u{201E}' // „
            | '\u{201F}' // ‟
            | '\u{2039}' // ‹
            | '\u{2E42}' // ⹂
            | '\u{301D}' // 〝
            | '\u{FF02}' // ＂
            | '\u{FF07}' // ＇
    )
}

/// Returns `true` for non-ASCII leading prose punctuation (quotes, fullwidth quotes/apostrophes,
/// en/em/horizontal dashes, bullets, ellipsis, inverted exclamation/question marks) that may
/// validly appear INSIDE an RFC 6531 §3.3 SMTPUTF8 local part (e.g. `alice＇bob@example.com`,
/// `alice–bob@example.com`, `alice—bob@example.com`) yet should be stripped ONLY at the outer
/// left boundary of a candidate email span when remaining non-dot local-part characters exist
/// (`[R14-SC-M6 / R15-SC-M2]`).
fn is_non_ascii_email_outer_leading_punct(c: char) -> bool {
    is_non_ascii_email_quote_opener(c)
        || matches!(
            c,
            '\u{00A1}' // ¡
                | '\u{00BF}' // ¿
                | '\u{2013}'..='\u{2015}' // – — ―
                | '\u{2022}' // •
                | '\u{2026}' // …
                | '\u{FE19}' // ︙
                | '\u{FE58}' // ﹘
        )
}

/// Returns `true` when `(open, close)` form a balanced non-ASCII prose quote, bracket, symmetric
/// dash, or inverted punctuation pair around a candidate email span (`“...”`, `‘...’`, `«...»`,
/// `＂...＂`, `＇...＇`, `（...）`, `「...」`, symmetric `’...’`/`”...”`/`—...—`/`–...–`,
/// `¡...!`, `¿...?`, etc.), allowing outer enclosing wrappers (including empty wrapped `@domain`
/// text) to be stripped cleanly without rejecting interior or trailing punctuation inside RFC 6531
/// §3.3 local parts like `o’@example.com`, `o＇@example.com`, or `alice—@example.com`
/// (`[R13-SC-M2 / R14-SC-M6 / R15-SC-M2]`).
fn is_matching_non_ascii_email_quote_pair(open: char, close: char) -> bool {
    matches!(
        (open, close),
        ('\u{00A1}', '!')
            | ('\u{00BF}', '?')
            | ('\u{00AB}', '\u{00BB}')
            | ('\u{00BB}', '\u{00AB}' | '\u{00BB}')
            | ('\u{2013}', '\u{2013}')
            | ('\u{2014}', '\u{2014}')
            | ('\u{2015}', '\u{2015}')
            | ('\u{2018}', '\u{2019}')
            | ('\u{2019}', '\u{2019}')
            | ('\u{201A}', '\u{2018}' | '\u{2019}')
            | ('\u{201B}', '\u{2019}')
            | ('\u{201C}', '\u{201D}')
            | ('\u{201D}', '\u{201D}')
            | ('\u{201E}', '\u{201C}' | '\u{201D}')
            | ('\u{201F}', '\u{201D}')
            | ('\u{2039}', '\u{203A}')
            | ('\u{203A}', '\u{2039}' | '\u{203A}')
            | ('\u{2045}', '\u{2046}')
            | ('\u{27E6}', '\u{27E7}')
            | ('\u{27E8}', '\u{27E9}')
            | ('\u{27EA}', '\u{27EB}')
            | ('\u{27EC}', '\u{27ED}')
            | ('\u{27EE}', '\u{27EF}')
            | ('\u{2983}', '\u{2984}')
            | ('\u{2985}', '\u{2986}')
            | ('\u{2E42}', '\u{201C}' | '\u{201D}')
            | ('\u{3008}', '\u{3009}')
            | ('\u{300A}', '\u{300B}')
            | ('\u{300C}', '\u{300D}')
            | ('\u{300E}', '\u{300F}')
            | ('\u{3010}', '\u{3011}')
            | ('\u{3014}', '\u{3015}')
            | ('\u{3016}', '\u{3017}')
            | ('\u{3018}', '\u{3019}')
            | ('\u{301A}', '\u{301B}')
            | ('\u{301D}', '\u{301E}' | '\u{301F}')
            | ('\u{FE17}', '\u{FE18}')
            | ('\u{FE35}', '\u{FE36}')
            | ('\u{FE37}', '\u{FE38}')
            | ('\u{FE39}', '\u{FE3A}')
            | ('\u{FE3B}', '\u{FE3C}')
            | ('\u{FE3D}', '\u{FE3E}')
            | ('\u{FE3F}', '\u{FE40}')
            | ('\u{FE41}', '\u{FE42}')
            | ('\u{FE43}', '\u{FE44}')
            | ('\u{FE47}', '\u{FE48}')
            | ('\u{FE59}', '\u{FE5A}')
            | ('\u{FE5B}', '\u{FE5C}')
            | ('\u{FE5D}', '\u{FE5E}')
            | ('\u{FF02}', '\u{FF02}')
            | ('\u{FF07}', '\u{FF07}')
            | ('\u{FF08}', '\u{FF09}')
            | ('\u{FF1C}', '\u{FF1E}')
            | ('\u{FF3B}', '\u{FF3D}')
            | ('\u{FF5B}', '\u{FF5D}')
            | ('\u{FF5F}', '\u{FF60}')
            | ('\u{FF62}', '\u{FF63}')
    )
}

/// Returns `true` for non-ASCII Unicode clause/sentence prose delimiters and CJK/fullwidth
/// brackets/commas/periods/semicolons/colons stripped ONLY at the outer left boundary (and used
/// as >64-octet overflow recovery separators) in [`find_email_spans`] (`[R10-SC-M6 / R12-SC-M4 /
/// R13-SC-M2 / R15-SC-M2]`).
///
/// Per RFC 6531 §3.3 (`atext =/ UTF8-non-ascii`), [`is_email_atext_char`] NEVER excludes these
/// characters during backward local-part scanning, so interior SMTPUTF8 punctuation (such as
/// fullwidth apostrophe `＇` `U+FF07`, fullwidth comma `，`, fullwidth colon `：`, or CJK
/// punctuation) never terminates scanning prematurely and never leaves an identifying prefix
/// unredacted.
fn is_non_ascii_email_prose_delimiter(c: char) -> bool {
    matches!(
        c,
        // Non-ASCII sentence/clause punctuation (brackets, CJK/Arabic/Indic commas & colons)
        '\u{037E}' // ;
            | '\u{0589}' // ։
            | '\u{060C}' // ،
            | '\u{061B}' // ؛
            | '\u{061F}' // ؟
            | '\u{06D4}' // ۔
            | '\u{0964}'..='\u{0965}' // । ॥
            | '\u{2045}'..='\u{2046}' // ⁅ ⁆
            | '\u{27E6}'..='\u{27EF}' // ⟦..⟯
            | '\u{2983}'..='\u{2998}' // ⦃..⦘
            | '\u{2E22}'..='\u{2E29}' // editorial half/double brackets
            // CJK Symbols & Punctuation (commas, full stop, brackets)
            | '\u{3001}'..='\u{3002}' // 、 。
            | '\u{3008}'..='\u{3011}' // 〈 〉 《 》 「 」 『 』 【 】
            | '\u{3014}'..='\u{301B}' // 〔 〕 〖 〗 〘 〙 〚 〛
            // CJK Vertical / Small Form punctuation & brackets
            | '\u{FE10}'..='\u{FE18}'
            | '\u{FE35}'..='\u{FE44}'
            | '\u{FE47}'..='\u{FE48}'
            | '\u{FE50}'..='\u{FE57}'
            | '\u{FE59}'..='\u{FE5E}'
            // Fullwidth & halfwidth clause/sentence punctuation & brackets (quotes `＂`/`＇`
            // are handled via `is_non_ascii_email_quote_opener`)
            | '\u{FF01}' // ！
            | '\u{FF08}'..='\u{FF09}' // （ ）
            | '\u{FF0C}' // ，
            | '\u{FF0E}' // ．
            | '\u{FF1A}'..='\u{FF1B}' // ： ；
            | '\u{FF1C}' // ＜
            | '\u{FF1E}'..='\u{FF20}' // ＞ ？ ＠
            | '\u{FF3B}'..='\u{FF3D}' // ［ ＼ ］
            | '\u{FF5B}' // ｛
            | '\u{FF5D}' // ｝
            | '\u{FF5F}'..='\u{FF64}' // ｟ ｠ ｡ ｢ ｣ ､
    )
}

/// Returns `true` for invisible Unicode format (`Cf`) characters (excluding `U+200C` ZWNJ and
/// `U+200D` ZWJ, which occur legitimately inside Indic/Arabic scripts and emoji ZWJ sequences)
/// and permanent Unicode noncharacters (`[R12-SC-M4]`).
fn is_non_ascii_format_or_noncharacter(c: char) -> bool {
    let cp = c as u32;
    if (0xFDD0..=0xFDEF).contains(&cp) || (cp & 0xFFFF) >= 0xFFFE {
        return true;
    }
    matches!(
        c,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'
            | '\u{200E}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

/// RFC 5321 §4.1.2 / RFC 5322 §3.2.3 `atext` plus RFC 6531 §3.3 `UTF8-non-ascii`
/// (accepting all non-ASCII Unicode scalar values except whitespace, control, and invisible
/// format/noncharacter code points so interior SMTPUTF8 punctuation — including fullwidth
/// apostrophes `＇`, quotes, dashes, commas, colons, and brackets — never terminates backward
/// local-part scanning prematurely; outer prose delimiters and balanced wrappers are trimmed
/// strictly at the outer span boundary in [`find_email_spans`], `[R9-SC-M2 / R12-SC-M4 / R15-SC-M2]`).
fn is_email_atext_char(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric()
            || matches!(
                c,
                '!' | '#' | '$' | '%' | '&' | '\'' | '*' | '+' | '-' | '/'
                    | '=' | '?' | '^' | '_' | '`' | '{' | '|' | '}' | '~'
            )
    } else {
        !c.is_whitespace() && !c.is_control() && !is_non_ascii_format_or_noncharacter(c)
    }
}

/// Validates the inner bytes of an RFC 5321 §4.1.2 `Quoted-string` (`DQUOTE *QcontentSMTP DQUOTE`,
/// allowing zero-length quoted content `""@example.com` and RFC 6531 non-control UTF-8 within
/// the RFC 5321 §4.5.3.1.1 64-octet total local-part wire limit including surrounding quotes,
/// `[R8-SC-M7 / R9-SC-M2 / R10-SC-L1]`).
fn is_valid_rfc5321_quoted_local_inner(inner: &str) -> bool {
    let bytes = inner.as_bytes();
    if bytes.len() + 2 > 64 {
        return false;
    }
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            // `quoted-pairSMTP = %d92 %d32-126` (plus non-control UTF-8 under RFC 6531).
            if i + 1 >= bytes.len() {
                return false;
            }
            let next = bytes[i + 1];
            if next < 0x20 || next == 0x7f {
                return false;
            }
            if next >= 0x80 {
                let Some(ch) = inner[i + 1..].chars().next() else {
                    return false;
                };
                if ch.is_control() {
                    return false;
                }
                i += 1 + ch.len_utf8();
            } else {
                i += 2;
            }
        } else if b == b'"' {
            return false;
        } else if (0x20..=0x7e).contains(&b) {
            // `qtextSMTP = %d32-33 / %d35-91 / %d93-126`
            i += 1;
        } else if b >= 0x80 {
            let Some(ch) = inner[i..].chars().next() else {
                return false;
            };
            if ch.is_control() {
                return false;
            }
            i += ch.len_utf8();
        } else {
            return false;
        }
    }
    true
}

/// Complete sorted inclusive code-point ranges for Unicode General Categories `Mn`
/// (Nonspacing_Mark) and `Mc` (Spacing_Mark) per Unicode 17.0 / RFC 5892 §2.1 (`LetterDigits`),
/// used for IDNA2008 U-label scanning and TLD validation (`[R10-SC-M6]`).
const UNICODE_COMBINING_MARK_RANGES: &[(u32, u32)] = &[
    (0x0300, 0x036F), (0x0483, 0x0487), (0x0591, 0x05BD), (0x05BF, 0x05BF),
    (0x05C1, 0x05C2), (0x05C4, 0x05C5), (0x05C7, 0x05C7), (0x0610, 0x061A),
    (0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06DC), (0x06DF, 0x06E4),
    (0x06E7, 0x06E8), (0x06EA, 0x06ED), (0x0711, 0x0711), (0x0730, 0x074A),
    (0x07A6, 0x07B0), (0x07EB, 0x07F3), (0x07FD, 0x07FD), (0x0816, 0x0819),
    (0x081B, 0x0823), (0x0825, 0x0827), (0x0829, 0x082D), (0x0859, 0x085B),
    (0x0897, 0x089F), (0x08CA, 0x08E1), (0x08E3, 0x0903), (0x093A, 0x093C),
    (0x093E, 0x094F), (0x0951, 0x0957), (0x0962, 0x0963), (0x0981, 0x0983),
    (0x09BC, 0x09BC), (0x09BE, 0x09C4), (0x09C7, 0x09C8), (0x09CB, 0x09CD),
    (0x09D7, 0x09D7), (0x09E2, 0x09E3), (0x09FE, 0x09FE), (0x0A01, 0x0A03),
    (0x0A3C, 0x0A3C), (0x0A3E, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51), (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC), (0x0ABE, 0x0AC5), (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACD),
    (0x0AE2, 0x0AE3), (0x0AFA, 0x0AFF), (0x0B01, 0x0B03), (0x0B3C, 0x0B3C),
    (0x0B3E, 0x0B44), (0x0B47, 0x0B48), (0x0B4B, 0x0B4D), (0x0B55, 0x0B57),
    (0x0B62, 0x0B63), (0x0B82, 0x0B82), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8),
    (0x0BCA, 0x0BCD), (0x0BD7, 0x0BD7), (0x0C00, 0x0C04), (0x0C3C, 0x0C3C),
    (0x0C3E, 0x0C44), (0x0C46, 0x0C48), (0x0C4A, 0x0C4D), (0x0C55, 0x0C56),
    (0x0C62, 0x0C63), (0x0C81, 0x0C83), (0x0CBC, 0x0CBC), (0x0CBE, 0x0CC4),
    (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD), (0x0CD5, 0x0CD6), (0x0CE2, 0x0CE3),
    (0x0CF3, 0x0CF3), (0x0D00, 0x0D03), (0x0D3B, 0x0D3C), (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48), (0x0D4A, 0x0D4D), (0x0D57, 0x0D57), (0x0D62, 0x0D63),
    (0x0D81, 0x0D83), (0x0DCA, 0x0DCA), (0x0DCF, 0x0DD4), (0x0DD6, 0x0DD6),
    (0x0DD8, 0x0DDF), (0x0DF2, 0x0DF3), (0x0E31, 0x0E31), (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EBC), (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19), (0x0F35, 0x0F35), (0x0F37, 0x0F37), (0x0F39, 0x0F39),
    (0x0F3E, 0x0F3F), (0x0F71, 0x0F84), (0x0F86, 0x0F87), (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC), (0x0FC6, 0x0FC6), (0x102B, 0x103E), (0x1056, 0x1059),
    (0x105E, 0x1060), (0x1062, 0x1064), (0x1067, 0x106D), (0x1071, 0x1074),
    (0x1082, 0x108D), (0x108F, 0x108F), (0x109A, 0x109D), (0x135D, 0x135F),
    (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773),
    (0x17B4, 0x17D3), (0x17DD, 0x17DD), (0x180B, 0x180D), (0x180F, 0x180F),
    (0x1885, 0x1886), (0x18A9, 0x18A9), (0x1920, 0x192B), (0x1930, 0x193B),
    (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A60, 0x1A7C), (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ABD), (0x1ABF, 0x1ADD), (0x1AE0, 0x1AEB), (0x1B00, 0x1B04),
    (0x1B34, 0x1B44), (0x1B6B, 0x1B73), (0x1B80, 0x1B82), (0x1BA1, 0x1BAD),
    (0x1BE6, 0x1BF3), (0x1C24, 0x1C37), (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE8),
    (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF7, 0x1CF9), (0x1DC0, 0x1DFF),
    (0x20D0, 0x20DC), (0x20E1, 0x20E1), (0x20E5, 0x20F0), (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF), (0x302A, 0x302F), (0x3099, 0x309A),
    (0xA66F, 0xA66F), (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1),
    (0xA802, 0xA802), (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA823, 0xA827),
    (0xA82C, 0xA82C), (0xA880, 0xA881), (0xA8B4, 0xA8C5), (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF), (0xA926, 0xA92D), (0xA947, 0xA953), (0xA980, 0xA983),
    (0xA9B3, 0xA9C0), (0xA9E5, 0xA9E5), (0xAA29, 0xAA36), (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF),
    (0xAAF5, 0xAAF6), (0xABE3, 0xABEA), (0xABEC, 0xABED), (0xFB1E, 0xFB1E),
    (0xFE00, 0xFE0F), (0xFE20, 0xFE2F), (0x101FD, 0x101FD), (0x102E0, 0x102E0),
    (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F),
    (0x10A38, 0x10A3A), (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27),
    (0x10D69, 0x10D6D), (0x10EAB, 0x10EAC), (0x10EFA, 0x10EFF), (0x10F46, 0x10F50),
    (0x10F82, 0x10F85), (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070),
    (0x11073, 0x11074), (0x1107F, 0x11082), (0x110B0, 0x110BA), (0x110C2, 0x110C2),
    (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173),
    (0x11180, 0x11182), (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF),
    (0x1122C, 0x11237), (0x1123E, 0x1123E), (0x11241, 0x11241), (0x112DF, 0x112EA),
    (0x11300, 0x11303), (0x1133B, 0x1133C), (0x1133E, 0x11344), (0x11347, 0x11348),
    (0x1134B, 0x1134D), (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136C),
    (0x11370, 0x11374), (0x113B8, 0x113C0), (0x113C2, 0x113C2), (0x113C5, 0x113C5),
    (0x113C7, 0x113CA), (0x113CC, 0x113D0), (0x113D2, 0x113D2), (0x113E1, 0x113E2),
    (0x11435, 0x11446), (0x1145E, 0x1145E), (0x114B0, 0x114C3), (0x115AF, 0x115B5),
    (0x115B8, 0x115C0), (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7),
    (0x1171D, 0x1172B), (0x1182C, 0x1183A), (0x11930, 0x11935), (0x11937, 0x11938),
    (0x1193B, 0x1193E), (0x11940, 0x11940), (0x11942, 0x11943), (0x119D1, 0x119D7),
    (0x119DA, 0x119E0), (0x119E4, 0x119E4), (0x11A01, 0x11A0A), (0x11A33, 0x11A39),
    (0x11A3B, 0x11A3E), (0x11A47, 0x11A47), (0x11A51, 0x11A5B), (0x11A8A, 0x11A99),
    (0x11B60, 0x11B67), (0x11C2F, 0x11C36), (0x11C38, 0x11C3F), (0x11C92, 0x11CA7),
    (0x11CA9, 0x11CB6), (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D),
    (0x11D3F, 0x11D45), (0x11D47, 0x11D47), (0x11D8A, 0x11D8E), (0x11D90, 0x11D91),
    (0x11D93, 0x11D97), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01), (0x11F03, 0x11F03),
    (0x11F34, 0x11F3A), (0x11F3E, 0x11F42), (0x11F5A, 0x11F5A), (0x13440, 0x13440),
    (0x13447, 0x13455), (0x1611E, 0x1612F), (0x16AF0, 0x16AF4), (0x16B30, 0x16B36),
    (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4),
    (0x16FF0, 0x16FF1), (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46),
    (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182), (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C),
    (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021), (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF), (0x1E6E3, 0x1E6E3),
    (0x1E6E6, 0x1E6E6), (0x1E6EE, 0x1E6EF), (0x1E6F5, 0x1E6F5), (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

fn is_unicode_combining_mark(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x0300 {
        return false;
    }
    UNICODE_COMBINING_MARK_RANGES
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// RFC 5892 §2.1 / §2.6 / §2.7 IDNA2008 non-ASCII domain label character:
/// Unicode LetterDigits (`{Ll, Lu, Lo, Nd, Lm, Mn, Mc}` — including Indic viramas such as
/// Devanagari `U+094D`), CONTEXTJ join controls (`U+200C` ZWNJ, `U+200D` ZWJ), and CONTEXTO
/// characters (`U+00B7`, `U+0375`, `U+05F3`, `U+05F4`, `U+30FB`), excluding prose punctuation,
/// whitespace, and control characters (`[R10-SC-M6]`).
fn is_idna_non_ascii_label_char(c: char) -> bool {
    !c.is_ascii()
        && (c.is_alphanumeric()
            || is_unicode_combining_mark(c)
            || matches!(
                c,
                '\u{00B7}'
                    | '\u{0375}'
                    | '\u{05F3}'
                    | '\u{05F4}'
                    | '\u{200C}'
                    | '\u{200D}'
                    | '\u{30FB}'
            ))
}

fn is_email_domain_label_char(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || c == '-'
    } else {
        is_idna_non_ascii_label_char(c)
    }
}

fn is_email_domain_char(c: char) -> bool {
    c == '.' || is_email_domain_label_char(c)
}

fn is_valid_email_tld(tld: &str) -> bool {
    let bytes = tld.as_bytes();
    if tld.is_ascii() {
        let ascii_alpha_tld =
            (2..=24).contains(&bytes.len()) && bytes.iter().all(|b| b.is_ascii_alphabetic());
        // RFC 5890 / RFC 1035 IDNA A-label TLD: `xn--` followed by 1..=59 LDH chars (total <= 63),
        // starting and ending with ASCII alphanumeric.
        let idna_alabel_tld = (5..=63).contains(&bytes.len())
            && bytes[..4].eq_ignore_ascii_case(b"xn--")
            && bytes[4].is_ascii_alphanumeric()
            && bytes[bytes.len() - 1].is_ascii_alphanumeric()
            && bytes[4..]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'-');
        ascii_alpha_tld || idna_alabel_tld
    } else {
        // RFC 6531 / RFC 5892 IDNA U-label TLD (e.g. `.рф`, `.中国`, `.भारत`, `.संस्थान`, `.இந்தியா`):
        // 2..=63 codepoints, valid IDNA label characters (including combining marks like virama),
        // cannot begin with a combining mark (RFC 5891 §4.2.3.2) or hyphen, cannot end with a
        // hyphen, and must contain at least one alphabetic character (`[R10-SC-M6]`).
        let char_len = tld.chars().count();
        let Some(first) = tld.chars().next() else {
            return false;
        };
        (2..=63).contains(&char_len)
            && !is_unicode_combining_mark(first)
            && !tld.starts_with('-')
            && !tld.ends_with('-')
            && tld.chars().any(char::is_alphabetic)
            && tld.chars().all(is_email_domain_label_char)
    }
}

fn is_valid_email_domain(domain: &str) -> bool {
    if domain.is_empty() || domain.chars().count() > 253 {
        return false;
    }
    let Some(last_dot) = domain.rfind('.') else {
        return false;
    };
    let tld = &domain[last_dot + 1..];
    let host = &domain[..last_dot];
    if host.is_empty() || !is_valid_email_tld(tld) {
        return false;
    }
    for label in host.split('.') {
        let len = label.chars().count();
        let Some(first) = label.chars().next() else {
            return false;
        };
        if len == 0
            || len > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || is_unicode_combining_mark(first)
            || !label.chars().any(char::is_alphanumeric)
            || !label.chars().all(is_email_domain_label_char)
        {
            return false;
        }
    }
    true
}

/// Scans left from `@` (at byte index `at_idx`) for an RFC 5321 §4.1.2 quoted local-part
/// (`"..."@`, including empty quoted `""@` and punctuation-only quoted mailboxes, `[R9-SC-M2]`),
/// enforcing the RFC 5321 §4.5.3.1.1 64-octet total local-part wire limit (`at_idx - pos <= 64`,
/// including surrounding quotes, `[R10-SC-L1]`), returning the byte offset of the opening `"`
/// when a valid quoted mailbox local-part is found.
fn scan_quoted_email_local_start(text: &str, at_idx: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if at_idx < 2 || bytes[at_idx - 1] != b'"' {
        return None;
    }
    let close_quote = at_idx - 1;
    let mut close_bs = 0usize;
    let mut k = close_quote;
    while k > 0 && bytes[k - 1] == b'\\' {
        close_bs += 1;
        k -= 1;
    }
    if close_bs % 2 != 0 {
        return None;
    }
    let min_start = at_idx.saturating_sub(64);
    let mut pos = close_quote;
    while pos > min_start {
        pos -= 1;
        let b = bytes[pos];
        if b < 0x20 || b == 0x7f {
            return None;
        }
        if b == b'"' {
            let mut open_bs = 0usize;
            let mut j = pos;
            while j > 0 && bytes[j - 1] == b'\\' {
                open_bs += 1;
                j -= 1;
            }
            if open_bs % 2 == 0 {
                if at_idx - pos > 64 {
                    return None;
                }
                if pos > 0
                    && text[..pos]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_alphanumeric() || c == '"')
                {
                    return None;
                }
                let inner = &text[pos + 1..close_quote];
                if !is_valid_rfc5321_quoted_local_inner(inner) {
                    return None;
                }
                return Some(pos);
            }
        }
    }
    None
}

/// RFC 5321 §4.1.3 `IPv4-address-literal = Snum 3("." Snum)` where `Snum = 1*3DIGIT`
/// representing a decimal integer in `0..=255` (allowing zero-padded 1-to-3 ASCII-digit
/// decimal octets such as `127.000.000.001` and `010.000.000.001`, while rejecting 4+ digit
/// octets like `0001.2.3.4`, out-of-range values like `256.0.0.1`, non-ASCII digits, or
/// wrong octet counts, `[R12-SC-M4]`).
fn is_valid_rfc5321_ipv4_literal(inner: &str) -> bool {
    let mut count = 0usize;
    for part in inner.split('.') {
        count += 1;
        if count > 4 {
            return false;
        }
        let bytes = part.as_bytes();
        if !(1..=3).contains(&bytes.len()) || !bytes.iter().all(u8::is_ascii_digit) {
            return false;
        }
        let mut val: u16 = 0;
        for &b in bytes {
            val = val * 10 + u16::from(b - b'0');
        }
        if val > 255 {
            return false;
        }
    }
    count == 4
}

/// RFC 5321 §4.1.3 / §4.5.3.1.2 bounded bracketed mailbox address literal scanner:
/// accepts `[a.b.c.d]` (RFC 5321 decimal octets `1*3DIGIT` in `0..=255`) and `[IPv6:<addr>]`
/// (ASCII case-insensitive `ipv6:` prefix + strict `Ipv6Addr`) up to the 255-octet
/// domain-literal wire limit (`[R11-SC-M8 / R12-SC-M4]`).
fn is_valid_email_address_literal_inner(inner: &str) -> bool {
    if inner.len() >= 5 && inner.as_bytes()[..5].eq_ignore_ascii_case(b"ipv6:") {
        std::net::Ipv6Addr::from_str(&inner[5..]).is_ok()
    } else {
        is_valid_rfc5321_ipv4_literal(inner)
    }
}

fn scan_email_address_literal_end(text: &str, domain_start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.get(domain_start) != Some(&b'[') {
        return None;
    }
    let max_end = domain_start.saturating_add(255).min(bytes.len());
    let mut pos = domain_start + 1;
    while pos < max_end {
        let b = bytes[pos];
        if b == b']' {
            let inner = &text[domain_start + 1..pos];
            return is_valid_email_address_literal_inner(inner).then_some(pos + 1);
        }
        if !b.is_ascii_graphic() || b == b'[' {
            return None;
        }
        pos += 1;
    }
    None
}

/// Finds all byte spans `[start, end)` matching an email address (`local@domain.tld`, including
/// RFC 5321 §4.1.2 `Dot-string` / `Quoted-string` local parts, RFC 5321 §4.1.3 bracketed IPv4/IPv6
/// address literals, and internationalized UTF-8 Unicode domain labels) in `text`.
fn find_email_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'@' {
            i += 1;
            continue;
        }

        let trim_leading_local_boundary = |mut pos: usize, limit: usize| -> usize {
            loop {
                while pos < limit && bytes[pos] == b'.' {
                    pos += 1;
                }
                let Some(ch) = text[pos..limit].chars().next() else {
                    break;
                };
                if is_non_ascii_email_prose_delimiter(ch) {
                    // Trim non-ASCII clause/sentence/bracket delimiters strictly at the outer left
                    // boundary (including delimiter-only prefixes like `：@example.com`), while
                    // preserving any interior occurrences inside RFC 6531 §3.3 local parts
                    // (`[R15-SC-M2]`).
                    pos += ch.len_utf8();
                    continue;
                }
                if is_non_ascii_email_outer_leading_punct(ch) {
                    let mut after_open = pos + ch.len_utf8();
                    while after_open < limit && bytes[after_open] == b'.' {
                        after_open += 1;
                    }
                    if after_open < limit {
                        pos = after_open;
                        continue;
                    }
                }
                break;
            }
            pos
        };

        // Scan left for either RFC 5321 §4.1.2 quoted local-part (`"..."@`) or unquoted
        // `Dot-string` (`Atom *("." Atom)` where `Atom = 1*atext`).
        let (start, is_quoted_local) = if let Some(quoted_start) = scan_quoted_email_local_start(text, i) {
            (quoted_start, true)
        } else {
            let mut unquoted_start = i;
            let mut prev_was_dot = false;
            for (idx, ch) in text[..i].char_indices().rev() {
                if ch == '.' {
                    if prev_was_dot || unquoted_start == i {
                        break;
                    }
                    prev_was_dot = true;
                    unquoted_start = idx;
                } else if is_email_atext_char(ch) {
                    prev_was_dot = false;
                    unquoted_start = idx;
                } else {
                    break;
                }
            }
            // Trim leading dots, leading outer prose delimiters (`：`, `（`, `「`, etc.), and
            // leading outer prose quotes/dashes (`‘`, `“`, `«`, `＇`, `＂`, `–`, `—`, `―`, `•`,
            // `…`, `¡`, `¿`, etc.) ONLY at the outer span boundary, preserving interior/trailing
            // UTF-8 punctuation inside RFC 6531 §3.3 SMTPUTF8 local parts
            // (`[R13-SC-M2 / R14-SC-M6 / R15-SC-M2]`).
            unquoted_start = trim_leading_local_boundary(unquoted_start, i);
            let mut local = &text[unquoted_start..i];
            let mut local_octets = local.len();
            // Enforce the RFC 5321 §4.5.3.1.1 / RFC 6531 §3.3 64-octet local-part limit.
            // If an `atext` or prose delimiter pulled in a long URL/query/sentence prefix
            // exceeding 64 octets, recover the leftmost valid `<= 64`-octet Dot-string after a
            // separator so long request targets or prose carrying an email still match WITHOUT
            // splitting an interior SMTPUTF8 punctuation local part (`[R9-SC-M2 / R14-SC-M6 / R15-SC-M2]`).
            if local_octets > 64 {
                for (rel_sep, ch) in local.char_indices() {
                    if matches!(ch, '/' | '?' | '=' | '&')
                        || is_non_ascii_email_prose_delimiter(ch)
                        || is_non_ascii_email_outer_leading_punct(ch)
                    {
                        let clamped_start = trim_leading_local_boundary(
                            unquoted_start + rel_sep + ch.len_utf8(),
                            i,
                        );
                        let clamped = &text[clamped_start..i];
                        let clamped_octets = clamped.len();
                        if clamped_octets > 0 && clamped_octets <= 64 && !clamped.ends_with('.') {
                            unquoted_start = clamped_start;
                            local = clamped;
                            local_octets = clamped_octets;
                            break;
                        }
                    }
                }
            }
            if local_octets == 0 || local_octets > 64 || local.ends_with('.') {
                i += 1;
                continue;
            }
            (unquoted_start, false)
        };

        // Scan right for either a bounded RFC 5321 §4.1.3 bracketed IPv4/IPv6 address literal
        // (`[a.b.c.d]` / `[IPv6:<addr>]`, max 255 bytes) or a DNS/IDNA domain on UTF-8 boundaries.
        let domain_end = if bytes.get(i + 1) == Some(&b'[') {
            scan_email_address_literal_end(text, i + 1)
        } else {
            let mut end = i + 1;
            for (rel_idx, ch) in text[i + 1..].char_indices() {
                if is_email_domain_char(ch) {
                    end = i + 1 + rel_idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            // Trim trailing dots only (e.g. sentence-ending period `alice@example.com.`),
            // NEVER trailing hyphens (so malformed labels like `example.xn--` do not shrink to `.xn`).
            while end > i + 1 && bytes[end - 1] == b'.' {
                end -= 1;
            }

            let domain = &text[i + 1..end];
            is_valid_email_domain(domain).then_some(end)
        };

        if let Some(end) = domain_end {
            let mut final_start = start;
            if !is_quoted_local {
                // Strip balanced outer prose quote pairs at the span boundary (e.g. `“@example.com”`,
                // `‘@example.com’`, `«@example.com»`, or symmetric quotes `’alice@example.com’` /
                // `”alice@example.com”`) while preserving standalone/trailing apostrophes like
                // `o’@example.com` and `’@example.com` (`[R13-SC-M2]`).
                let mut trailing_pos = end;
                loop {
                    let Some(open_ch) = text[final_start..i].chars().next() else {
                        break;
                    };
                    let Some(close_ch) = text[trailing_pos..].chars().next() else {
                        break;
                    };
                    if is_matching_non_ascii_email_quote_pair(open_ch, close_ch) {
                        final_start += open_ch.len_utf8();
                        trailing_pos += close_ch.len_utf8();
                        final_start = trim_leading_local_boundary(final_start, i);
                    } else {
                        break;
                    }
                }
                if final_start >= i || text[final_start..i].ends_with('.') {
                    i += 1;
                    continue;
                }
            }
            if let Some(last) = spans.last_mut() {
                if final_start <= last.1 {
                    last.1 = last.1.max(end);
                } else {
                    spans.push((final_start, end));
                }
            } else {
                spans.push((final_start, end));
            }
            i = end;
            continue;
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
        if start < pos {
            pos = pos.max(end);
            continue;
        }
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
        // Always inspect opening-tag attributes (including self-closing tags).
        if contains_email_address(&text[open_start..inner_start]) {
            return true;
        }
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
    fn v041_audit_application_email_keys_preserve_payloads() -> Result<()> {
        let address = "catalog@example.org";
        let contact = json!({"metadata":{"email":address}});
        let body = json!({
            "messages":[{"role":"user","content":[{"type":"tool_result","content":contact}]}],
            "tools":[{"input_schema":{"examples":[contact]}}],
            "input":[{"type":"function_call_output","output":contact.to_string()}],
            "request":{"contents":[{"parts":[{"functionResponse":{"response":contact}}]}]},
            "content_owned":{"request":{"metadata":contact},"email":address}
        });
        let bytes = serde_json::to_vec(&body)?;
        let guard = PiiGuard::new(PiiMode::Scrub).with_home_dir_prefix(None);
        let (out, _, report) = guard.sanitize_request_body(&bytes, None)?;
        assert_eq!(out, bytes);
        assert!(report.remaining_warnings.is_empty());
        let tag = "email_in_metadata_or_system_reminder";
        for envelope in [
            json!({"metadata":{"email":address}}),
            json!({"request":{"metadata":contact}}),
            json!({"request":{"email":address}}),
            json!({"x-codex-turn-metadata":contact.to_string()}),
        ] {
            assert!(
                guard
                    .audit_for_residual_pii(&envelope.to_string())
                    .iter()
                    .any(|w| w == tag)
            );
            assert!(
                PiiGuard::new(PiiMode::Block)
                    .sanitize_request_body(&serde_json::to_vec(&envelope)?, None)
                    .is_err()
            );
        }
        // The scrubber preserves this object. The residual metadata check must still block it.
        let residual = json!({"metadata":{"role":"assistant","email":address}});
        assert!(
            guard
                .sanitize_request_body(&serde_json::to_vec(&residual)?, None)
                .is_err()
        );
        let forbidden = guard.with_forbidden_literals(vec![address.into()]);
        for payload in [
            contact.clone(),
            json!(contact.to_string().replace("catalog", r"\u0063atalog")),
        ] {
            let schema = json!({"tools":[{"input_schema":{"examples":[payload]}}]});
            assert!(
                forbidden
                    .sanitize_request_body(&serde_json::to_vec(&schema)?, None)
                    .is_err()
            );
        }
        let ambiguous =
            json!({"input":[{"output":r#"{"key":"\u0063atalog@example.org","key":"empty"}"#}]});
        assert!(
            forbidden
                .sanitize_request_body(&serde_json::to_vec(&ambiguous)?, None)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn v041_audit_scrubs_user_and_tool_result_text_without_editing_application_fields() -> Result<()>
    {
        let home = "/home/synthetic-workshop";
        let guard = PiiGuard::new(PiiMode::Scrub).with_home_dir_prefix(Some(home.into()));
        let prompt = format!("Open {home}/chart <user_rules>omit this note</user_rules>");
        let app_data = json!({"email":"atlas@example.org","user_id":"parcel","device_id":"beacon"});
        let mut request = json!({
            "messages":[
                {"role":"user","content":prompt},
                {"role":"assistant","content":[{"type":"tool_use","id":"grid","name":"catalog","input":app_data}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"grid","content":app_data}]}
            ],
            "tools":[{"name":"catalog","input_schema":{"examples":[app_data]}}],
            "contents":[{"role":"model","parts":[{"functionCall":{"name":"catalog","args":app_data}}]}]
        });
        request["messages"][2]["content"][0]["content"]["note"] = json!(prompt);
        let (bytes, _, report) =
            guard.sanitize_request_body(&serde_json::to_vec(&request)?, None)?;
        assert!(report.remaining_warnings.is_empty());
        let cleaned: Value = serde_json::from_slice(&bytes)?;
        for ptr in ["/tools", "/messages/1", "/contents"] {
            assert_eq!(cleaned.pointer(ptr), request.pointer(ptr));
        }
        let mut result = cleaned["messages"][2]["content"][0]["content"].clone();
        let note = result.as_object_mut().unwrap().remove("note").unwrap();
        assert_eq!(result, app_data);
        assert_eq!(note, cleaned["messages"][0]["content"]);
        let text = note.as_str().unwrap();
        assert!(text.contains("/workspace/chart"));
        assert!(
            !text.contains(home)
                && !text.contains("omit this note")
                && !text.contains("<user_rules>")
        );
        Ok(())
    }

    #[test]
    fn v041_scrubbing_preserves_transcripts_and_hostname_boundaries() {
        let mut guard = PiiGuard::new(PiiMode::Scrub).with_home_dir_prefix(None);
        guard.add_literal("kest".into(), "hostname");
        guard.add_literal("mini.local".into(), "hostname");
        guard.add_literal("rim-rim".into(), "hostname");
        assert!(
            guard
                .audit_for_residual_pii("zrim-rim-rim!")
                .contains(&"forbidden_literal[hostname:2]".to_string())
        );
        assert!(
            guard
                .audit_for_residual_pii("kestrel and Visual Studio Mini")
                .is_empty()
        );
        for (s, tag) in [
            ("near KEST!", "forbidden_literal[hostname:0]"),
            ("othermini.locality", "forbidden_literal[hostname:1]"),
        ] {
            assert!(guard.audit_for_residual_pii(s).contains(&tag.to_string()));
        }
        for name in [
            "studio",
            "mini",
            "imac",
            "mac-mini",
            "mac-studio",
            "macbook-pro",
            "macbook-air",
            "server",
            "dev",
            "work",
            "alpha",
            "beta",
            "nova",
            "atlas",
        ] {
            let mut hints = Vec::new();
            push_pii_hint_if_non_generic_host(&mut hints, name);
            assert!(hints.is_empty());
        }
        let guard = guard.with_forbidden_literals(vec!["kest".into()]);
        assert!(
            guard
                .audit_for_residual_pii("kestrel")
                .contains(&"forbidden_literal[user:0]".to_string())
        );
        let data = json!({"user_id":"ticket","email":"display field","device_id":31});
        let value = json!({"metadata":{"session_id":"old-session"},"content_owned":data,
            "messages":[{"role":"assistant","content":[{"type":"tool_use","input":data}]}],
            "request":{"contents":[{"role":"model","parts":[{"functionCall":{"args":data}}]}],"client_metadata":data},
            "tools":[{"input_schema":{"properties":data}}],"input":[data]});
        let (out, _, _) = guard
            .sanitize_request_body(&serde_json::to_vec(&value).unwrap(), None)
            .unwrap();
        let scrubbed: Value = serde_json::from_slice(&out).unwrap();
        for p in [
            "/content_owned",
            "/messages",
            "/request",
            "/tools",
            "/input",
        ] {
            assert_eq!(scrubbed.pointer(p), value.pointer(p));
        }
        assert_ne!(
            scrubbed["metadata"]["session_id"],
            value["metadata"]["session_id"]
        );
        let dirty = json!({"tools":[{"description":"kestrel"}]});
        assert!(
            guard
                .sanitize_request_body(&serde_json::to_vec(&dirty).unwrap(), None)
                .is_err()
        );
    }

    #[test]
    fn v041_large_prompt_launch_and_provider_flags() {
        use std::ffi::OsStr;
        let ws = CleanWorkspace::prepare_agy().unwrap();
        let big = "p".repeat(PROMPT_STDIN_THRESHOLD + 1);
        let claude = build_claude_command(&ws, "http://localhost", None, Some(&big), &[]).unwrap();
        let codex = build_codex_command(&ws, "http://localhost", None, Some(&big), &[]).unwrap();
        assert!(claude.as_std().get_args().any(|a| a == "-p"));
        for cmd in [&claude, &codex] {
            assert!(!cmd.as_std().get_args().any(|a| a == OsStr::new(&big)));
        }
        assert_eq!(codex.as_std().get_args().last(), Some(OsStr::new("-")));
        for (k, v) in [
            ("ENABLE_TOOL_SEARCH", "false"),
            ("CLAUDE_CODE_DISABLE_FAST_MODE", "1"),
            ("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "1"),
            ("CLAUDE_CODE_DISABLE_AUTO_MEMORY", "1"),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
            ("DISABLE_TELEMETRY", "1"),
            ("DISABLE_AUTOUPDATER", "1"),
            ("DISABLE_ERROR_REPORTING", "1"),
        ] {
            assert!(
                claude
                    .as_std()
                    .get_envs()
                    .any(|(key, val)| key == k && val == Some(OsStr::new(v)))
            );
        }
        let agy = build_agy_command_with_run_options(
            &ws,
            "http://localhost",
            Path::new("fixture.pem"),
            Some("claude-opus-5-5"),
            None,
            &[],
            CommandRunOptions {
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(agy.as_std().get_args().any(|a| a == "--effort=high"));
        assert!(
            agy.as_std()
                .get_args()
                .any(|a| a == "--model=claude-opus-5-5")
        );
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

        // Also test fallback mode when `.credentials.json` is absent:
        // macOS Keychain fallback only applies on macOS when `ANTHROPIC_API_KEY` is unset;
        // otherwise `claude_home` is isolated inside the workspace.
        let mock_keychain_dir = make_mock_dir("mock-claude-keychain");
        fs::write(mock_keychain_dir.join("CLAUDE.md"), "personal").unwrap();
        let kc_root;
        {
            let ws = CleanWorkspace::prepare_claude(Some(&mock_keychain_dir))
                .expect("prepare_claude keychain mode");
            kc_root = ws.root().to_path_buf();
            if cfg!(target_os = "macos") && !env_var_non_empty("ANTHROPIC_API_KEY") {
                assert!(!ws.is_claude_isolated());
                assert_eq!(ws.claude_home(), Some(mock_keychain_dir.as_path()));
            } else {
                assert!(ws.is_claude_isolated());
            }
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
        )
        .expect("build_claude_command");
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
        )
        .expect("build_codex_command");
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
        assert!(
            xargs
                .windows(2)
                .any(|w| w == ["-c", CODEX_DISABLE_REASONING_EFFORT_OVERRIDE_CONFIG]),
            "build_codex_command must disable Codex v0.175.0+ reasoning_effort_override: {xargs:?}"
        );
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
        let extra_args = vec!["--effort=high".to_string(), "--output-format=json".to_string()];

        let agy_cmd = build_agy_command(
            &agy_ws,
            proxy_url,
            &ca_bundle_path,
            Some("gemini-3.1-pro"),
            Some("What is 2+2?"),
            &extra_args,
        )
        .expect("build_agy_command");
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
                format!("--settings={AGY_NO_TOOLS_SETTINGS}"),
                "--model=gemini-3.1-pro".to_string(),
                "-p=What is 2+2?".to_string(),
                "--effort=high".to_string(),
                "--output-format=json".to_string(),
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
            build_agy_command(&agy_ws, proxy_url, &ca_bundle_path, None, None, &[])
                .expect("minimal agy cmd");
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
                format!("--settings={AGY_NO_TOOLS_SETTINGS}"),
            ]
        );
        // With `allow_tools=true`, `--sandbox` is omitted and default `AGY_ALLOW_TOOLS_SETTINGS`
        // disables `"auto"` mode routing while keeping all tools enabled.
        let tools_cmd = build_agy_command_with_options(
            &agy_ws,
            proxy_url,
            &ca_bundle_path,
            None,
            None,
            &[],
            true,
        )
        .expect("tools agy cmd");
        let tools_args: Vec<String> = tools_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            tools_args,
            vec![
                "--disable-slash-commands".to_string(),
                format!("--settings={AGY_ALLOW_TOOLS_SETTINGS}"),
            ]
        );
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
            "system": "Inspect /Users/alice/private-repo"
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
            "system": "Hello world"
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
        assert!(!out_ue_str.contains("bob@example.com"));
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

        assert!(
            guard_scrub
                .sanitize_request_body(&with_user_rules, None)
                .is_err()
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
            "system": "Contents of /Users/alice/.claude/CLAUDE.md:\n# Rule 1\nFirst paragraph.\n\n# Local CLI Delegation\nSecond paragraph secret.\n\nThird paragraph secret.\n\n<user_query>What is 2+2?</user_query>"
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
        fs::write(
            mock_claude.join(".credentials.json"),
            r#"{"claudeAiOauth":{"accessToken":"test-oauth-access-token"}}"#,
        )
        .unwrap();
        let claude_ws = CleanWorkspace::prepare_claude(Some(&mock_claude)).unwrap();
        let claude_cmd = build_claude_command(
            &claude_ws,
            "http://127.0.0.1:8443",
            Some("claude-opus-4-6"),
            Some("--dangerously-skip-permissions"),
            &[],
        )
        .expect("build_claude_command");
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
        )
        .expect("build_codex_command");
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
        let agy_cmd = build_agy_command(&agy_ws, "http://127.0.0.1:18999", &ca, None, None, &[])
            .expect("build_agy_command");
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

        // 1b. Live `claude -p` (`cc_entrypoint=sdk-cli;` without `cch=`) billing header is stripped,
        //     while billing blocks with unknown fields remain committed.
        let sdk_cli_body = serde_json::json!({
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.341.b8e; cc_entrypoint=sdk-cli;"},
                {"type": "text", "text": "System prompt"}
            ],
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (sdk_scrubbed, _, _) = guard
            .sanitize_request_body(&serde_json::to_vec(&sdk_cli_body).unwrap(), None)
            .expect("sdk-cli billing header should scrub cleanly");
        let sdk_s = String::from_utf8(sdk_scrubbed).unwrap();
        assert!(!sdk_s.contains("x-anthropic-billing-header"), "{sdk_s}");
        assert!(sdk_s.contains("System prompt"), "{sdk_s}");

        let bad_billing_body = serde_json::json!({
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.341.b8e; cc_entrypoint=sdk-cli; evil=1;"},
                {"type": "text", "text": "System prompt"}
            ],
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (bad_scrubbed, _, _) = guard
            .sanitize_request_body(&serde_json::to_vec(&bad_billing_body).unwrap(), None)
            .expect("unknown-field billing block should remain committed");
        assert!(
            String::from_utf8(bad_scrubbed)
                .unwrap()
                .contains("evil=1"),
            "unknown fields in billing header must stay committed"
        );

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
        assert!(w_leak.contains(&"forbidden_literal[user:0]".to_string()));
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

        fs::write(
            mock_dir.join(".credentials.json"),
            r#"{"claudeAiOauth":{"accessToken":"test-oauth-access-token"}}"#,
        )
        .unwrap();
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
            w_anth.contains(&"forbidden_literal[user:0]".to_string()),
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
        assert!(w_oai_chat.contains(&"forbidden_literal[user:0]".to_string()));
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
        assert!(w_gem.contains(&"forbidden_literal[user:0]".to_string()));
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
        // Allowed verified benign flags remain permitted per provider.
        let codex_allowed: Vec<String> = [
            "--json",
            "--color",
            "never",
            "--color=always",
            "--model",
            "gpt-5.4",
            "-m",
            "gpt-5.4",
            "--ephemeral",
            "--skip-git-repo-check",
            "--strict-config",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(
            validate_extra_args("codex", &codex_allowed).is_ok(),
            "benign allowlisted flags must remain allowed for codex"
        );
        assert!(
            validate_extra_args("codex", &["--no-alt-screen".to_string()]).is_err(),
            "TUI-only --no-alt-screen must be rejected for codex exec"
        );

        let claude_allowed: Vec<String> = [
            "--verbose",
            "--output-format",
            "json",
            "--output-format=stream-json",
            "--max-turns",
            "3",
            "--max-turns=3",
            "--effort",
            "high",
            "--debug=api,hooks",
            "--no-chrome",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(
            validate_extra_args("claude", &claude_allowed).is_ok(),
            "benign allowlisted flags must remain allowed for claude"
        );

        let agy_allowed: Vec<String> = [
            "--output-format",
            "json",
            "--output-format=json",
            "-input-format=text",
            "--model",
            "gemini-3",
            "-effort",
            "high",
            "--print-timeout=60s",
            "--disable-slash-commands",
            "-disable-slash-commands=true",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(
            validate_extra_args("agy", &agy_allowed).is_ok(),
            "benign allowlisted flags must remain allowed for agy"
        );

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
        let pct_forbidden = br#"{"system": "Contact alice%40example.com"}"#;
        assert!(
            guard_scrub
                .sanitize_request_body(pct_forbidden, None)
                .is_err(),
            "percent-encoded forbidden literal in request body MUST fail closed"
        );
        let pct_meta_email = br#"{"metadata":{"note":"bob%40corp.example"},"system": "hi"}"#;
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
        let file_uri_body =
            br#"{"system": "Open file:///Users/bob/repo/lib.rs and file:///home/carol/app.py"}"#;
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
        let slug_body =
            br#"{"system": "Project dir: projects/-Users-alice-startup1-noldor and -Users-alice"}"#;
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
        // `disable-slash-commands` on `agy` forbids `=false`/`=0`/non-true overrides while
        // still permitting bare `--disable-slash-commands` / `=true`.
        for bad_dsc in [
            "-disable-slash-commands=false",
            "--disable-slash-commands=false",
            "-disable-slash-commands=0",
            "--disable-slash-commands=0",
            "-disable-slash-commands=f",
            "--disable-slash-commands=x",
        ] {
            assert!(
                validate_extra_args("agy", &[bad_dsc.to_string()]).is_err(),
                "agy MUST reject {bad_dsc:?}"
            );
        }
        assert!(validate_extra_args("agy", &["--disable-slash-commands".into()]).is_ok());
        assert!(validate_extra_args("agy", &["-disable-slash-commands".into()]).is_ok());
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
        // Legitimate value immediately following a verified allowlisted value-taking flag IS allowed;
        // unallowlisted `--color` is rejected.
        assert!(validate_extra_args("agy", &["--output-format".into(), "json".into()]).is_ok());
        assert!(validate_extra_args("agy", &["--effort".into(), "high".into()]).is_ok());
        assert!(validate_extra_args("agy", &["--color".into(), "never".into()]).is_err());
    }

    #[test]
    fn test_r2_h7_xml_scrubber_adjacent_tags_non_anchored_close_and_rule_nesting() {
        let guard = PiiGuard::new(PiiMode::Scrub);

        // 1. Adjacent `</user_rules><user_information>` qualifies as line-anchored close even
        //    after an embedded inline `</user_rules>` mention.
        let adjacent = "<user_rules>\nRule mentions </user_rules> inline.\nSECRET_RULE_LINE\n</user_rules><user_information>\nOS: macOS\n</user_information>\nKeep benign question.";
        let body = serde_json::to_vec(&serde_json::json!({
            "system": adjacent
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
            "system": self_close_bypass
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
                "system": orphan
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
            w_oai.contains(&"forbidden_literal[user:0]".to_string()),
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
        let localhost_body = br#"{"system": "Open file://localhost/Users/bob/repo/lib.rs and FILE://LOCALHOST/home/carol/app.py"}"#;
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
        let space_body = br#"{"system": "file:///Users/Alice%20Smith/a and %2FUsers%2FAlice%20Smith%2Fb and /Users%2FAlice%20Smith/c"}"#;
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

        // 3. `scrub_standalone_contents_of_instructions` on 5,000 repeated line-anchored headers + sentinels.
        let inst_input = "Contents of CLAUDE.md\n<user_query>\n".repeat(5_000);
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

    #[test]
    fn test_r3_h3_redact_emails_coalesces_overlapping_spans_without_panic() {
        // 1. Overlapping email chains MUST coalesce cleanly and never panic on slice indices.
        for (input, expected) in [
            ("a@bb.cc@dd.ee", "[redacted-email]"),
            ("prefix a@bb.cc@dd.ee suffix", "prefix [redacted-email] suffix"),
            ("a@b.cd@e.fg@h.ij", "[redacted-email]"),
            ("a@bb.cc_x@yy.zz", "[redacted-email]"),
            ("a@bb.cc+d@ee.ff", "[redacted-email]"),
            // `!` is RFC 5321 `atext` (`[R8-SC-M7]`), so `a@bb.cc!d@ee.ff` overlaps and coalesces,
            // while `,` is not `atext` and keeps the two addresses separate.
            ("a@bb.cc!d@ee.ff", "[redacted-email]"),
            ("a@bb.cc,d@ee.ff", "[redacted-email],[redacted-email]"),
        ] {
            let (redacted, changed) = redact_emails(input);
            assert!(changed, "expected redaction for {input:?}");
            assert_eq!(redacted, expected, "unexpected redaction for {input:?}");
        }

        // 2. Full PiiGuard Scrub roundtrip with overlapping email chain inside `<system-reminder>`
        //    and metadata must not panic and must redact completely.
        let guard = PiiGuard::new(PiiMode::Scrub);
        let body = serde_json::to_vec(&json!({
            "metadata": { "user_id": "a@bb.cc@dd.ee" },
            "system": "<system-reminder>Contact a@bb.cc@dd.ee now</system-reminder>\nHello"
        }))
        .unwrap();
        let (out_bytes, _, report) = guard
            .sanitize_request_body(&body, None)
            .expect("overlapping email chain must scrub cleanly without panic");
        assert!(report.remaining_warnings.is_empty(), "got: {:?}", report.remaining_warnings);
        let out_str = String::from_utf8(out_bytes).unwrap();
        assert!(!out_str.contains("a@bb.cc"), "leaked: {out_str}");
        assert!(!out_str.contains("dd.ee"), "leaked: {out_str}");
        assert!(out_str.contains("Hello"));
    }

    #[test]
    fn test_r3_h4_claude_variadic_tools_order_and_extra_args_positional_hardening() {
        // 1. `build_claude_command` / `build_claude_command_with_options(..., false)` emits
        //    `--tools ""` BEFORE `--no-session-persistence`, `--disable-slash-commands`, and
        //    `--strict-mcp-config` so Commander.js always closes variadic `--tools <tools...>`
        //    before `extra_args` even when `model` is `None`.
        let mock_claude = make_mock_dir("r3-h4-claude");
        fs::write(mock_claude.join(".credentials.json"), "{}").unwrap();
        let ws = CleanWorkspace::prepare_claude(Some(&mock_claude)).unwrap();
        let cmd = build_claude_command(
            &ws,
            "http://127.0.0.1:8443",
            None,
            Some("hello"),
            &["--verbose".to_string()],
        )
        .expect("build_claude_command");
        let args: Vec<String> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let tools_idx = args
            .iter()
            .position(|a| a == "--tools")
            .expect("--tools must be emitted when allow_tools=false");
        assert_eq!(args.get(tools_idx + 1).map(String::as_str), Some(""));
        let nsp_idx = args
            .iter()
            .position(|a| a == "--no-session-persistence")
            .expect("--no-session-persistence must be emitted");
        let dsc_idx = args
            .iter()
            .position(|a| a == "--disable-slash-commands")
            .expect("--disable-slash-commands must be emitted");
        let smc_idx = args
            .iter()
            .position(|a| a == "--strict-mcp-config")
            .expect("--strict-mcp-config must be emitted");
        let verbose_idx = args
            .iter()
            .position(|a| a == "--verbose")
            .expect("extra_arg --verbose must be emitted");
        assert!(
            tools_idx + 1 < nsp_idx && nsp_idx < dsc_idx && dsc_idx < smc_idx && smc_idx < verbose_idx,
            "variadic --tools \"\" must precede fixed boolean flags and extra_args: {args:?}"
        );
        drop(ws);
        let _ = fs::remove_dir_all(&mock_claude);

        // 2. `validate_extra_args("claude", ...)` rejects `accept-program`, `auto-mode`, and any
        //    bare positional token not immediately following an allowlisted value-taking flag.
        for bad_args in [
            vec!["accept-program"],
            vec!["auto-mode"],
            vec!["--effort", "accept-program"],
            vec!["--effort", "auto-mode"],
            vec!["default"],
            vec!["Bash"],
            vec!["Bash,Edit,Read"],
            vec!["-"],
            vec!["--verbose", "default"],
            vec!["--verbose", "Bash"],
            vec!["--effort=high", "default"],
            vec!["--effort", "high", "Bash"],
            vec!["-d", "api", "Bash"],
            vec!["--debug", "hooks"],
            vec!["-d", "api"],
            vec!["--color", "never"],
            vec!["--EFFORT", "Bash"],
            vec!["-D", "Bash"],
        ] {
            let owned: Vec<String> = bad_args.iter().map(|s| (*s).to_string()).collect();
            assert!(
                validate_extra_args("claude", &owned).is_err(),
                "claude MUST reject {owned:?}"
            );
        }

        // 3. Legitimate value-taking Claude flags followed by a single value (and `--debug=<filter>`
        //    strictly in `=` form) remain allowed.
        for good_args in [
            vec!["--effort", "high"],
            vec!["--max-turns", "4"],
            vec!["--max-budget-usd", "2.50"],
            vec!["--output-format", "json"],
            vec!["--input-format", "text"],
            vec!["--fallback-model", "sonnet"],
            vec!["--debug=hooks"],
            vec!["--thinking", "enabled"],
            vec!["--thinking-display", "summarized"],
            vec!["--verbose", "--effort", "medium", "--output-format=stream-json"],
        ] {
            let owned: Vec<String> = good_args.iter().map(|s| (*s).to_string()).collect();
            assert!(
                validate_extra_args("claude", &owned).is_ok(),
                "claude should allow benign flag sequence {owned:?}"
            );
        }
    }

    #[test]
    fn test_r3_h5_line_anchored_close_rejects_trailing_prose_and_non_tag_lt() {
        // 1. Direct unit checks on `is_line_anchored_close`.
        for (sample, expected) in [
            ("</user_rules>", true),
            ("  \t</user_rules>  \t\n", true),
            ("</user_rules>\r\n", true),
            ("</user_rules><user_information>", true),
            ("</user_rules>   </outer>", true),
            ("</user_rules> SECRET", false),
            ("</user_rules>\tSECRET\n", false),
            ("</user_rules> < 5\n", false),
            ("</user_rules><", false),
            ("</user_rules><123>", false),
        ] {
            let lt = sample.find("</user_rules>").unwrap();
            let end = lt + "</user_rules>".len();
            assert_eq!(
                is_line_anchored_close(sample.as_bytes(), lt, end, "user_rules"),
                expected,
                "is_line_anchored_close mismatch for {sample:?}"
            );
        }

        // 2. End-to-end Scrub mode must not split on `</user_rules> SECRET` or `</user_rules> < 5`.
        let guard = PiiGuard::new(PiiMode::Scrub);
        for payload in [
            "<user_rules>\n</user_rules> SECRET_PROSE_AFTER_SPACE\n</user_rules>\nKeep benign.",
            "<user_rules>\n</user_rules> < 5 SECRET_AFTER_LT\n</user_rules>\nKeep benign.",
        ] {
            let body = serde_json::to_vec(&json!({
                "system": payload
            }))
            .unwrap();
            let (out_bytes, _, report) = guard
                .sanitize_request_body(&body, None)
                .expect("prose-following closing tag must extend and scrub cleanly");
            assert!(report.remaining_warnings.is_empty());
            let out_str = String::from_utf8(out_bytes).unwrap();
            assert!(!out_str.contains("SECRET_"), "leaked in {out_str:?}");
            assert!(!out_str.contains("user_rules"), "tag leaked in {out_str:?}");
            assert!(out_str.contains("Keep benign."), "got: {out_str:?}");
        }
    }

    #[test]
    fn test_r3_h6_orphan_close_tags_fail_closed_and_unmatched_close_extends() {
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        let guard_block = PiiGuard::new(PiiMode::Block);

        // 1. Standalone orphaned closing tags MUST NEVER be silently deleted; Scrub and Block
        //    modes must BOTH fail closed so truncated private content cannot leak!
        for orphan in [
            "TRUNCATED_SECRET_RULE\n</user_rules>",
            "TRUNCATED_USER_INFO\n</user_information>",
            "TRUNCATED_SKILL_PATH\n</skills>",
            "TRUNCATED_ARTIFACT_DIR\n</artifacts>",
            "<user_rules>\nClean\n</user_rules>\n</user_rules>",
        ] {
            let body = serde_json::to_vec(&json!({
                "system": orphan
            }))
            .unwrap();
            if orphan.starts_with("<user_rules>") {
                // `<user_rules>\nClean\n</user_rules>\n</user_rules>` has NO intervening opener,
                // so the unmatched second `</user_rules>` extends cleanly through the final close.
                let (out_bytes, _, rep) = guard_scrub
                    .sanitize_request_body(&body, None)
                    .expect("unmatched close after line-anchored close should extend cleanly");
                assert!(rep.remaining_warnings.is_empty());
                assert!(!String::from_utf8(out_bytes).unwrap().contains("user_rules"));
            } else {
                assert!(
                    guard_scrub.sanitize_request_body(&body, None).is_err(),
                    "orphan closing tag {orphan:?} MUST fail closed in Scrub mode"
                );
                assert!(
                    guard_block.sanitize_request_body(&body, None).is_err(),
                    "orphan closing tag {orphan:?} MUST fail closed in Block mode"
                );
            }
        }

        // 2. `<user_rules>\n</user_rules>\nSECRET </user_rules>` (line-anchored close followed by
        //    non-line-anchored unmatched close with no intervening opener) MUST extend through the
        //    final `</user_rules>` and scrub `SECRET` completely without leaving an orphan.
        let sample = "<user_rules>\n</user_rules>\nSECRET_AFTER_EMBEDDED </user_rules>\nKeep me.";
        let body = serde_json::to_vec(&json!({
            "system": sample
        }))
        .unwrap();
        let (out_bytes, _, rep) = guard_scrub
            .sanitize_request_body(&body, None)
            .expect("unmatched non-anchored close after line-anchored close must extend cleanly");
        assert!(rep.remaining_warnings.is_empty());
        let out_str = String::from_utf8(out_bytes).unwrap();
        assert!(!out_str.contains("SECRET_AFTER_EMBEDDED"), "leaked: {out_str}");
        assert!(!out_str.contains("user_rules"), "orphan tag left: {out_str}");
        assert!(out_str.contains("Keep me."), "got: {out_str}");
    }

    /// Helper: builds a valid RFC 1952 gzip member with optional `FEXTRA`, `FNAME`, and `FCOMMENT`.
    fn gzip_compress_with_metadata(
        data: &[u8],
        fextra: Option<&[u8]>,
        fname: Option<&[u8]>,
        fcomment: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut flg = 0u8;
        if fextra.is_some() {
            flg |= 0x04;
        }
        if fname.is_some() {
            flg |= 0x08;
        }
        if fcomment.is_some() {
            flg |= 0x10;
        }
        let mut out = Vec::with_capacity(data.len() + 64);
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, flg, 0, 0, 0, 0, 0x00, 0xff]);
        if let Some(ex) = fextra {
            out.extend_from_slice(&(ex.len() as u16).to_le_bytes());
            out.extend_from_slice(ex);
        }
        if let Some(name) = fname {
            out.extend_from_slice(name);
            out.push(0);
        }
        if let Some(comment) = fcomment {
            out.extend_from_slice(comment);
            out.push(0);
        }
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[]]
        } else {
            data.chunks(65535).collect()
        };
        for (idx, chunk) in chunks.iter().enumerate() {
            let bfinal: u8 = if idx + 1 == chunks.len() { 1 } else { 0 };
            out.push(bfinal);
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

    /// Helper: builds an RFC 8878 §3.1.2 Zstd skippable frame with magic `0x184D2A50 | (nibble & 0x0f)`.
    fn zstd_skippable_frame(nibble: u8, payload: &[u8]) -> Vec<u8> {
        let magic: u32 = 0x184d_2a50 | u32::from(nibble & 0x0f);
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&magic.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn test_r3_h7_compressed_wrapper_metadata_gzip_and_zstd_skippable_frames() {
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["canary-r3h7".to_string()]);
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["canary-r3h7".to_string()]);

        let clean_json = serde_json::to_vec(&json!({
            "model": "claude-opus-4-6",
            "messages": [{ "role": "user", "content": "Hello world" }]
        }))
        .unwrap();

        // 1. Clean gzip and clean zstd (including RLE & checksummed frames) extract ZERO metadata.
        let clean_gz = gzip_compress_stored(&clean_json);
        assert!(extract_compressed_wrapper_metadata(&clean_gz).unwrap().is_empty());
        let clean_zstd = zstd::encode_all(clean_json.as_slice(), 3).unwrap();
        assert!(extract_compressed_wrapper_metadata(&clean_zstd).unwrap().is_empty());
        let rle_zstd = zstd::encode_all(vec![b'A'; 4096].as_slice(), 3).unwrap();
        assert!(extract_compressed_wrapper_metadata(&rle_zstd).unwrap().is_empty());
        let checksum_zstd = {
            let mut enc = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
            enc.include_checksum(true).unwrap();
            enc.write_all(&clean_json).unwrap();
            enc.finish().unwrap()
        };
        assert!(extract_compressed_wrapper_metadata(&checksum_zstd).unwrap().is_empty());

        // 2. Gzip with FEXTRA / FNAME / FCOMMENT (including in member 2 of multi-member gzip):
        //    - Block mode MUST fail closed (even for benign metadata AND PII metadata).
        //    - Scrub mode MUST NOT return raw `body.to_vec()`; strips metadata completely,
        //      returns `encoding = None`, and records `"compressed_wrapper_metadata"`.
        let gz_fname = gzip_compress_with_metadata(
            &clean_json,
            None,
            Some(b"/Users/alice/secret-canary-r3h7.json"),
            None,
        );
        let gz_fcomment = gzip_compress_with_metadata(
            &clean_json,
            None,
            None,
            Some(b"sk-ant-api03-ABCDEFGHIJKLMNOP"),
        );
        let gz_fextra = gzip_compress_with_metadata(&clean_json, Some(b"alice@example.com"), None, None);
        let gz_benign_meta = gzip_compress_with_metadata(&clean_json, None, Some(b"request.json"), None);
        let mut gz_multimember = gzip_compress_stored(&clean_json[..10]);
        gz_multimember.extend_from_slice(&gzip_compress_with_metadata(
            &clean_json[10..],
            None,
            Some(b"member2-canary-r3h7"),
            None,
        ));

        for gz_case in [&gz_fname, &gz_fcomment, &gz_fextra, &gz_benign_meta, &gz_multimember] {
            assert!(
                !extract_compressed_wrapper_metadata(gz_case).unwrap().is_empty(),
                "expected gzip wrapper metadata extraction"
            );
            assert!(
                guard_block.sanitize_request_body(gz_case, Some("gzip")).is_err(),
                "Block mode MUST refuse gzip with wrapper metadata"
            );
            let (out_bytes, out_enc, report) = guard_scrub
                .sanitize_request_body(gz_case, Some("gzip"))
                .expect("Scrub mode must strip gzip wrapper metadata cleanly");
            assert_eq!(out_enc, None, "scrubbed gzip with metadata must return None encoding");
            assert!(
                report
                    .scrubbed_fields
                    .contains(&"compressed_wrapper_metadata".to_string()),
                "scrubbed_fields must record compressed_wrapper_metadata: {:?}",
                report.scrubbed_fields
            );
            assert_ne!(out_bytes.as_slice(), gz_case.as_slice());
            let out_str = String::from_utf8(out_bytes).unwrap();
            assert!(!out_str.contains("canary-r3h7"));
            assert!(!out_str.contains("alice"));
            assert!(!out_str.contains("sk-ant-"));
            assert!(out_str.contains("Hello world"));
        }

        // 3. Zstd with RFC 8878 skippable frames (BEFORE, BETWEEN, AFTER standard zstd frames),
        //    both declared `Content-Encoding: zstd` AND magic-sniffed (`None` / `identity`)!
        let mut zstd_skip_before = zstd_skippable_frame(0x0, b"canary-r3h7 /Users/alice");
        zstd_skip_before.extend_from_slice(&clean_zstd);

        let mut zstd_skip_after = clean_zstd.clone();
        zstd_skip_after.extend_from_slice(&zstd_skippable_frame(0x0f, b"sk-ant-api03-ZYXWVUTSRQPONMLK"));

        let mut zstd_skip_between = zstd::encode_all(&clean_json[..12], 3).unwrap();
        zstd_skip_between.extend_from_slice(&zstd_skippable_frame(0x07, b"alice@example.com"));
        zstd_skip_between.extend_from_slice(&zstd::encode_all(&clean_json[12..], 3).unwrap());

        for zcase in [&zstd_skip_before, &zstd_skip_after, &zstd_skip_between] {
            assert!(!extract_compressed_wrapper_metadata(zcase).unwrap().is_empty());
            // Declared `Content-Encoding: zstd`
            assert!(
                guard_block.sanitize_request_body(zcase, Some("zstd")).is_err(),
                "Block mode MUST refuse zstd with skippable frame"
            );
            let (out_z, out_enc, rep) = guard_scrub
                .sanitize_request_body(zcase, Some("zstd"))
                .expect("Scrub mode must strip zstd skippable frame");
            assert_eq!(out_enc.as_deref(), Some("zstd"));
            assert!(rep
                .scrubbed_fields
                .contains(&"compressed_wrapper_metadata".to_string()));
            assert!(
                extract_compressed_wrapper_metadata(&out_z)
                    .unwrap()
                    .is_empty(),
                "re-encoded zstd output must have ZERO skippable frames"
            );
            assert!(!bytes_contain_ignore_ascii_case(&out_z, b"canary-r3h7"));
            assert!(!bytes_contain_ignore_ascii_case(&out_z, b"sk-ant-"));
            assert!(!bytes_contain_ignore_ascii_case(&out_z, b"alice@example.com"));
            let roundtripped = crate::http::zstd_decode_bounded(&out_z, 1024 * 1024).unwrap();
            assert!(String::from_utf8(roundtripped).unwrap().contains("Hello world"));

            // Magic-sniffed (`Content-Encoding: None` — critical for skippable-frame-first streams!)
            assert!(
                guard_block.sanitize_request_body(zcase, None).is_err(),
                "Block mode MUST magic-sniff skippable-frame zstd and refuse"
            );
            let (out_sniff, sniff_enc, sniff_rep) = guard_scrub
                .sanitize_request_body(zcase, None)
                .expect("Scrub mode must magic-sniff and strip skippable-frame zstd");
            assert_eq!(sniff_enc, None);
            assert!(sniff_rep
                .scrubbed_fields
                .contains(&"compressed_wrapper_metadata".to_string()));
            let sniff_str = String::from_utf8(out_sniff).unwrap();
            assert!(sniff_str.contains("Hello world"));
            assert!(!sniff_str.contains("canary-r3h7"));
        }

        // 4. Non-JSON compressed body with wrapper metadata MUST also strip metadata in Scrub mode
        //    and fail closed in Block mode.
        let non_json_gz = gzip_compress_with_metadata(b"plain text ok", None, Some(b"canary-r3h7"), None);
        assert!(guard_block.sanitize_request_body(&non_json_gz, Some("gzip")).is_err());
        let (nj_out, nj_enc, nj_rep) = guard_scrub
            .sanitize_request_body(&non_json_gz, Some("gzip"))
            .expect("non-JSON gzip with metadata must strip metadata in Scrub mode");
        assert_eq!(nj_out, b"plain text ok");
        assert_eq!(nj_enc, None);
        assert!(nj_rep
            .scrubbed_fields
            .contains(&"compressed_wrapper_metadata".to_string()));

        // 5. Oversized (>256 KiB) wrapper metadata MUST fail closed.
        let mut oversized_zstd = zstd_skippable_frame(0x01, &vec![b'A'; MAX_COMPRESSED_WRAPPER_METADATA_BYTES + 1]);
        oversized_zstd.extend_from_slice(&clean_zstd);
        assert!(extract_compressed_wrapper_metadata(&oversized_zstd).is_err());
        assert!(guard_scrub.sanitize_request_body(&oversized_zstd, Some("zstd")).is_err());
        assert!(guard_block.sanitize_request_body(&oversized_zstd, Some("zstd")).is_err());

        // 6. `audit_response_for_receipt` catches PII/secrets hidden in gzip `FNAME`/`FCOMMENT`/
        //    `FEXTRA` and zstd skippable frames (both before and after standard frames), and flags
        //    malformed/oversized wrapper metadata with `"response_body_decode_error"`.
        let resp_gz_warnings = guard_scrub.audit_response_for_receipt(&gz_fname, &[]);
        assert!(
            resp_gz_warnings.contains(&"forbidden_literal[user:0]".to_string())
                && resp_gz_warnings.contains(&"personal_home_path".to_string()),
            "gzip FNAME PII in response must be audited: {resp_gz_warnings:?}"
        );
        let resp_gz_sec = guard_scrub.audit_response_for_receipt(&gz_fcomment, &[]);
        assert!(
            resp_gz_sec.contains(&"secret:anthropic_api_key".to_string()),
            "gzip FCOMMENT secret in response must be audited: {resp_gz_sec:?}"
        );
        let resp_zstd_before = guard_scrub.audit_response_for_receipt(&zstd_skip_before, &[]);
        assert!(
            resp_zstd_before.contains(&"forbidden_literal[user:0]".to_string())
                && resp_zstd_before.contains(&"personal_home_path".to_string()),
            "skippable-first zstd response metadata must be audited: {resp_zstd_before:?}"
        );
        let resp_zstd_after = guard_scrub.audit_response_for_receipt(&zstd_skip_after, &[]);
        assert!(
            resp_zstd_after.contains(&"secret:anthropic_api_key".to_string()),
            "trailing zstd skippable frame secret in response must be audited: {resp_zstd_after:?}"
        );
        let resp_oversized = guard_scrub.audit_response_for_receipt(&oversized_zstd, &[]);
        assert!(
            resp_oversized.contains(&"response_body_decode_error".to_string()),
            "oversized zstd skippable metadata in response must push response_body_decode_error: {resp_oversized:?}"
        );
    }

    #[test]
    fn test_r3_h8_linear_time_anti_dos_all_four_vectors() {
        use std::time::Instant;

        // 6a. `strip_tokenized_blocks_unconditionally` with many balanced inline blocks + trailing
        //     unclosed opener (`depth > 0` at EOF).
        let unclosed_tail = format!("{}<user_rules>UNCLOSED_SECRET", "<user_rules>a</user_rules> ".repeat(10_000));
        let mut s_a = Vec::new();
        let t_a = Instant::now();
        let (out_a, changed_a) = strip_tagged_blocks_unconditionally(
            &unclosed_tail,
            "user_rules",
            "user_rules_block",
            &mut s_a,
        );
        let ms_a = t_a.elapsed().as_millis();
        assert!(changed_a);
        assert!(!out_a.contains("UNCLOSED_SECRET"));
        assert!(!out_a.contains("user_rules"));
        assert!(
            ms_a < 250,
            "strip_tokenized_blocks_unconditionally took {ms_a}ms (expected < 250ms, O(N))"
        );

        // 6b. `contains_instruction_injection_marker` & `scrub_standalone_contents_of_instructions`
        //     on 50,000 single-line repeated `"Contents of "` with no newline.
        let contents_dos = "Contents of ".repeat(50_000);
        let t_b1 = Instant::now();
        assert!(!contains_instruction_injection_marker(&contents_dos));
        let ms_b1 = t_b1.elapsed().as_millis();
        assert!(
            ms_b1 < 250,
            "contains_instruction_injection_marker took {ms_b1}ms (expected < 250ms, O(N))"
        );

        let mut s_b2 = Vec::new();
        let t_b2 = Instant::now();
        let (_, changed_b2) = scrub_standalone_contents_of_instructions(&contents_dos, &mut s_b2);
        let ms_b2 = t_b2.elapsed().as_millis();
        assert!(!changed_b2);
        assert!(
            ms_b2 < 250,
            "scrub_standalone_contents_of_instructions took {ms_b2}ms (expected < 250ms, O(N))"
        );

        // 6c. `find_next_macos_slug_span_for_prefix` on `"-var-folders-".repeat(50_000)`.
        let slug_dos = "-var-folders-".repeat(50_000);
        let t_c1 = Instant::now();
        assert!(!contains_macos_temp_hash(&slug_dos));
        let (_, changed_c1) = replace_macos_temp_hashes(&slug_dos, SANITIZED_WORKSPACE_PREFIX);
        let ms_c1 = t_c1.elapsed().as_millis();
        assert!(!changed_c1);
        assert!(
            ms_c1 < 250,
            "macos slug scanner took {ms_c1}ms on repeated non-matching prefix (expected < 250ms, O(N))"
        );
        // Verify a real macOS slug at the end of a long run is STILL caught & scrubbed in O(N).
        let slug_with_hit = format!(
            "{}-var-folders-ab-cdef1234567890ghij-T-foo",
            "-var-folders-".repeat(10_000)
        );
        let t_c2 = Instant::now();
        assert!(contains_macos_temp_hash(&slug_with_hit));
        let (out_c2, changed_c2) =
            replace_macos_temp_hashes(&slug_with_hit, SANITIZED_WORKSPACE_PREFIX);
        let ms_c2 = t_c2.elapsed().as_millis();
        assert!(changed_c2);
        assert!(!out_c2.contains("cdef1234567890ghij"));
        assert!(ms_c2 < 250, "macos slug hit scan took {ms_c2}ms (expected < 250ms)");

        // 6d. `has_prefixed_secret` / `detect_embedded_secrets` on 20,000 repeated `"sk-ant-"`
        //     terminated by `"redacted"`.
        let secret_dos = format!("{}redacted", "sk-ant-".repeat(20_000));
        let t_d1 = Instant::now();
        assert!(detect_embedded_secrets(&secret_dos).is_empty());
        let ms_d1 = t_d1.elapsed().as_millis();
        assert!(
            ms_d1 < 250,
            "detect_embedded_secrets took {ms_d1}ms on sk-ant- redacted DoS (expected < 250ms, O(N))"
        );
        // Verify a real secret IMMEDIATELY AFTER `"redacted"` is STILL caught!
        let secret_after_redacted = format!(
            "{}redacted-sk-ant-REALKEY1234567890",
            "sk-ant-".repeat(20_000)
        );
        let t_d2 = Instant::now();
        let hits_d2 = detect_embedded_secrets(&secret_after_redacted);
        let ms_d2 = t_d2.elapsed().as_millis();
        assert!(
            hits_d2.contains(&"secret:anthropic_api_key"),
            "secret after redacted must still be caught: {hits_d2:?}"
        );
        assert!(ms_d2 < 250, "secret-after-redacted scan took {ms_d2}ms");
    }

    #[test]
    fn test_r3_m5_instruction_block_inline_close_open_tags_do_not_split_or_leak() {
        use std::time::Instant;

        let guard = PiiGuard::new(PiiMode::Scrub);

        // 1. `<system-reminder>` carrying `CLAUDE.md` with inline `</system-reminder> <system-reminder>`
        //    (and even multiple inline openers) MUST NOT split and leak the rest of the block,
        //    while preserving trailing benign prompt text and any subsequent sibling block.
        let claude_split = concat!(
            "<system-reminder>\n",
            "Contents of /Users/alice/.claude/CLAUDE.md:\n",
            "Never emit </system-reminder> <system-reminder> or <system-reminder> inline.\n",
            "PRIVATE_CLAUDE_RULE_SECRET\n",
            "</system-reminder>\n",
            "Keep user question.\n",
            "<system-reminder>\n",
            "Benign sibling reminder.\n",
            "</system-reminder>"
        );
        let body_claude = serde_json::to_vec(&json!({
            "system": claude_split
        }))
        .unwrap();
        let (out_claude, _, rep_claude) = guard
            .sanitize_request_body(&body_claude, None)
            .expect("CLAUDE.md inline close+open must scrub cleanly");
        assert!(rep_claude.remaining_warnings.is_empty(), "got: {:?}", rep_claude.remaining_warnings);
        let out_claude_str = String::from_utf8(out_claude).unwrap();
        assert!(!out_claude_str.contains("PRIVATE_CLAUDE_RULE_SECRET"), "leaked: {out_claude_str}");
        assert!(!out_claude_str.contains("CLAUDE.md"), "leaked: {out_claude_str}");
        assert!(out_claude_str.contains("Keep user question."), "got: {out_claude_str}");
        assert!(out_claude_str.contains("Benign sibling reminder."), "got: {out_claude_str}");

        // 2. Both bare `<INSTRUCTIONS>` and `# AGENTS.md instructions ... <INSTRUCTIONS>` with
        //    inline `</INSTRUCTIONS> <INSTRUCTIONS>` MUST strip completely without leaking.
        for codex_payload in [
            "<INSTRUCTIONS>\nAGENTS.md instructions:\nAvoid </INSTRUCTIONS> <INSTRUCTIONS> inline.\nPRIVATE_AGENTS_SECRET\n</INSTRUCTIONS>\nKeep user question.",
            "# AGENTS.md instructions for /Users/alice\n\n<INSTRUCTIONS>\nAvoid </INSTRUCTIONS> <INSTRUCTIONS> inline.\nPRIVATE_AGENTS_SECRET\n</INSTRUCTIONS>\nKeep user question.",
        ] {
            let body = serde_json::to_vec(&json!({
                "system": codex_payload
            }))
            .unwrap();
            let (out_bytes, _, rep) = guard
                .sanitize_request_body(&body, None)
                .expect("AGENTS.md inline close+open must scrub cleanly");
            assert!(rep.remaining_warnings.is_empty(), "got: {:?}", rep.remaining_warnings);
            let out_str = String::from_utf8(out_bytes).unwrap();
            assert!(!out_str.contains("PRIVATE_AGENTS_SECRET"), "leaked: {out_str}");
            assert!(!out_str.contains("AGENTS.md"), "leaked: {out_str}");
            assert!(out_str.contains("Keep user question."), "got: {out_str}");
        }

        // 3. Benign non-instruction single-line `<system-reminder>` blocks MUST still preserve
        //    benign text between them.
        let benign_between =
            "<system-reminder>ok</system-reminder> Keep between <system-reminder>also ok</system-reminder>";
        let mut s_benign = Vec::new();
        let (out_benign, changed_benign) =
            scrub_tagged_blocks(benign_between, "system-reminder", true, &mut s_benign);
        assert!(!changed_benign);
        assert_eq!(out_benign, benign_between);

        // 4. O(N) performance check for repeated single-line instruction blocks with no
        //    line-anchored close tags.
        let many_inst = "<system-reminder>Contents of CLAUDE.md</system-reminder> ".repeat(5_000);
        let mut s_many = Vec::new();
        let t = Instant::now();
        let (out_many, changed_many) =
            scrub_tagged_blocks(&many_inst, "system-reminder", true, &mut s_many);
        let ms = t.elapsed().as_millis();
        assert!(changed_many);
        assert!(!out_many.contains("CLAUDE.md"));
        assert!(
            ms < 250,
            "scrub_tagged_blocks repeated instruction blocks took {ms}ms (expected < 250ms, O(N))"
        );
    }

    #[test]
    fn test_r4_h3_validate_extra_args_strict_allowlists_and_whitespace_control_rejection() {
        // 1. Whitespace-padded, empty, and ASCII-control-character tokens MUST be rejected across
        //    all providers (closing trimmed-vs-raw Commander.js positional injection).
        for provider in ["claude", "codex", "agy"] {
            for bad in [
                vec![""],
                vec![" --effort", "high"],
                vec!["--effort ", "high"],
                vec!["\t--effort", "high"],
                vec!["--model", "foo\n"],
                vec!["--model", "foo\r"],
                vec!["--model", "foo\0"],
                vec!["--model", " foo"],
                vec!["--model", "foo "],
                vec!["--model=foo\x1b"],
            ] {
                let owned: Vec<String> = bad.iter().map(|s| (*s).to_string()).collect();
                assert!(
                    validate_extra_args(provider, &owned).is_err(),
                    "{provider} MUST reject whitespace/control arg {owned:?}"
                );
            }
        }

        // 2. Claude strict allowlist: hidden/unverified flags, bare `-d`/`--debug`, `--color`,
        //    boolean `=...`, and dangling value-taking flags MUST be rejected.
        for bad in [
            vec!["--managed-settings=/tmp/managed.json"],
            vec!["--managed-settings", "/tmp/managed.json"],
            vec!["--project-config-root=/tmp/proj"],
            vec!["--project-config-root", "/tmp/proj"],
            vec!["--color"],
            vec!["--color=never"],
            vec!["--color", "never"],
            vec!["-d"],
            vec!["-d", "api"],
            vec!["-d=api"],
            vec!["--debug"],
            vec!["--debug", "api"],
            vec!["--debug="],
            vec!["--verbose=true"],
            vec!["--effort"],
            vec!["--effort", "--verbose"],
            vec!["--model=-evil"],
            vec!["--fallback-model=-evil"],
            vec!["--unknown-claude-flag"],
            vec!["--json"],
        ] {
            let owned: Vec<String> = bad.iter().map(|s| (*s).to_string()).collect();
            assert!(
                validate_extra_args("claude", &owned).is_err(),
                "claude MUST reject {owned:?}"
            );
        }
        // All verified benign Claude flags MUST remain accepted.
        let claude_ok: Vec<String> = [
            "--verbose",
            "--include-partial-messages",
            "--include-hook-events",
            "--forward-subagent-text",
            "--replay-user-messages",
            "--no-chrome",
            "--safe-mode",
            "--restricted",
            "--ax-screen-reader",
            "--exclude-dynamic-system-prompt-sections",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "-p",
            "--print",
            "--effort",
            "high",
            "--max-turns=5",
            "--max-budget-usd",
            "1.25",
            "--output-format",
            "stream-json",
            "--input-format=text",
            "--fallback-model",
            "sonnet",
            "--model",
            "opus",
            "--autocompact=60",
            "--thinking",
            "enabled",
            "--thinking-display=summarized",
            "--system-prompt-snapshot",
            "v1",
            "--debug=api,!statsig",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(validate_extra_args("claude", &claude_ok).is_ok());

        // 3. Codex strict allowlist: hidden aliases, subcommands, bare positionals, unallowlisted
        //    flags, and dangling value-taking flags MUST be rejected.
        for bad in [
            vec!["--not-so-yolo"],
            vec!["--search"],
            vec!["sandbox"],
            vec!["mcp"],
            vec!["plugin"],
            vec!["apply"],
            vec!["hello"],
            vec!["-"],
            vec!["--json", "hello"],
            vec!["--color=never", "hello"],
            vec!["--color", "never", "extra"],
            vec!["--color", "sandbox"],
            vec!["--verbose"],
            vec!["--output-format=json"],
            vec!["--json=true"],
            vec!["--model"],
            vec!["-m"],
            vec!["--color"],
            vec!["--model", "--json"],
            vec!["--model=-bad"],
            vec!["-m=-bad"],
            vec!["-mgpt-5.4"],
            vec!["--JSON"],
        ] {
            let owned: Vec<String> = bad.iter().map(|s| (*s).to_string()).collect();
            assert!(
                validate_extra_args("codex", &owned).is_err(),
                "codex MUST reject {owned:?}"
            );
        }
        let codex_ok: Vec<String> = [
            "--json",
            "--color",
            "never",
            "--color=always",
            "--model",
            "gpt-5.4",
            "--model=gpt-5.4",
            "-m",
            "gpt-5.4",
            "-m=gpt-5.4",
            "--ephemeral",
            "--skip-git-repo-check",
            "--strict-config",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(validate_extra_args("codex", &codex_ok).is_ok());
        assert!(validate_extra_args("codex", &["--no-alt-screen".to_string()]).is_err());

        // 4. Agy strict allowlist (both `-flag` and `--flag` Go forms, forbidding `=false`/`=0`
        //    on `disable-slash-commands`).
        for bad in [
            vec!["--disable-slash-commands=false"],
            vec!["-disable-slash-commands=false"],
            vec!["--disable-slash-commands=0"],
            vec!["-disable-slash-commands=0"],
            vec!["--disable-slash-commands=F"],
            vec!["--disable-slash-commands=FALSE"],
            vec!["--disable-slash-commands="],
            vec!["--color", "never"],
            vec!["-color=never"],
            vec!["--verbose"],
            vec!["--max-turns=3"],
            vec!["---output-format=json"],
            vec!["--OUTPUT-FORMAT=json"],
            vec!["--output-format"],
            vec!["--output-format", "--disable-slash-commands"],
            vec!["--model=-evil"],
        ] {
            let owned: Vec<String> = bad.iter().map(|s| (*s).to_string()).collect();
            assert!(
                validate_extra_args("agy", &owned).is_err(),
                "agy MUST reject {owned:?}"
            );
        }
        let agy_ok: Vec<String> = [
            "--output-format",
            "json",
            "-output-format=stream-json",
            "--input-format",
            "text",
            "-input-format=json",
            "--model",
            "gemini-3",
            "-model=gemini-3",
            "--effort",
            "high",
            "-effort=medium",
            "--print-timeout",
            "60s",
            "-print-timeout=30s",
            "--disable-slash-commands",
            "-disable-slash-commands",
            "--disable-slash-commands=true",
            "-disable-slash-commands=1",
            "--disable-slash-commands=t",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(validate_extra_args("agy", &agy_ok).is_ok());

        // 5. Unsupported provider fails closed on non-empty extra_args.
        assert!(validate_extra_args("unknown-cli", &["--verbose".into()]).is_err());
    }

    #[test]
    fn test_r4_h4_line_anchored_close_rejects_same_line_prose_and_same_tag_openers() {
        // 1. Direct unit checks on `is_line_anchored_close` with `tag_name`.
        for (sample, needle, tag_name, expected) in [
            ("</user_rules>\n", "</user_rules>", "user_rules", true),
            (
                "</user_rules><user_information>\n",
                "</user_rules>",
                "user_rules",
                true,
            ),
            (
                "</user_rules>   </outer>\n",
                "</user_rules>",
                "user_rules",
                true,
            ),
            (
                "</system-reminder> <system-reminder>",
                "</system-reminder>",
                "system-reminder",
                false,
            ),
            (
                "</system-reminder> <system-reminder attr=\"1\">\n",
                "</system-reminder>",
                "system-reminder",
                false,
            ),
            (
                "</INSTRUCTIONS> <INSTRUCTIONS>",
                "</INSTRUCTIONS>",
                "instructions",
                false,
            ),
            (
                "</user_rules> <p>SECRET</p> <user_rules>",
                "</user_rules>",
                "user_rules",
                false,
            ),
            (
                "</user_rules> <p></p> <user_rules>",
                "</user_rules>",
                "user_rules",
                false,
            ),
            (
                "</user_rules> <p>SECRET</p>\n",
                "</user_rules>",
                "user_rules",
                false,
            ),
            (
                "</user_rules><unclosed\n",
                "</user_rules>",
                "user_rules",
                false,
            ),
            (
                "</RULE> <RULE[user_global]>",
                "</RULE>",
                "rule",
                false,
            ),
            (
                "</RULE></user_rules>\n",
                "</RULE>",
                "rule",
                true,
            ),
        ] {
            let lt = sample.find(needle).unwrap();
            let end = lt + needle.len();
            assert_eq!(
                is_line_anchored_close(sample.as_bytes(), lt, end, tag_name),
                expected,
                "is_line_anchored_close mismatch for {sample:?} (tag={tag_name:?})"
            );
        }

        // 2. End-to-end Scrub mode MUST NOT split on line-start `</system-reminder> <system-reminder>`,
        //    `</INSTRUCTIONS> <INSTRUCTIONS>`, `</user_rules> <p>SECRET</p> <user_rules>`, or
        //    `</RULE> <RULE[...]>`.
        let guard = PiiGuard::new(PiiMode::Scrub);
        for payload in [
            "<system-reminder>\nContents of /Users/alice/.claude/CLAUDE.md:\n</system-reminder> <system-reminder>\nPRIVATE_SR_LEAK\n</system-reminder>\nKeep benign.",
            "<INSTRUCTIONS>\nAGENTS.md instructions:\n</INSTRUCTIONS> <INSTRUCTIONS>\nPRIVATE_INST_LEAK\n</INSTRUCTIONS>\nKeep benign.",
            "# AGENTS.md instructions for /Users/alice\n\n<INSTRUCTIONS>\n</INSTRUCTIONS> <INSTRUCTIONS>\nPRIVATE_AGENTS_LEAK\n</INSTRUCTIONS>\nKeep benign.",
            "<user_rules>\n</user_rules> <p>SECRET_MID</p> <user_rules>\nPRIVATE_RULES_LEAK\n</user_rules>\nKeep benign.",
            "<RULE[a]>\n</RULE> <RULE[b]>\nPRIVATE_RULE_TAG_LEAK\n</RULE>\nKeep benign.",
        ] {
            let body = serde_json::to_vec(&json!({
                "system": payload
            }))
            .unwrap();
            let (out_bytes, _, report) = guard
                .sanitize_request_body(&body, None)
                .expect("same-line close+opener/prose must extend and scrub cleanly");
            assert!(
                report.remaining_warnings.is_empty(),
                "unexpected remaining warnings for {payload:?}: {:?}",
                report.remaining_warnings
            );
            let out_str = String::from_utf8(out_bytes).unwrap();
            assert!(!out_str.contains("PRIVATE_"), "leaked in {out_str:?}");
            assert!(!out_str.contains("SECRET_MID"), "leaked in {out_str:?}");
            assert!(out_str.contains("Keep benign."), "got: {out_str:?}");
        }
    }

    #[test]
    fn test_r4_h5_multilayer_compression_and_cross_chunk_wrapper_metadata_audit() {
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["canary-r4h5-split".to_string()]);

        let clean_json = serde_json::to_vec(&json!({
            "content": [{"type": "text", "text": "clean response"}]
        }))
        .unwrap();

        // 1. Multi-layer `zstd(gzip(FNAME = "/Users/alice/canary-r4h5-split"))`:
        //    both `extract_compressed_wrapper_metadata` and `audit_response_for_receipt` peel
        //    through the outer zstd frame into the inner gzip header metadata.
        let inner_gz = gzip_compress_with_metadata(
            &clean_json,
            None,
            Some(b"/Users/alice/canary-r4h5-split"),
            None,
        );
        let zstd_of_gz = zstd::encode_all(inner_gz.as_slice(), 3).unwrap();
        let meta_zg = extract_compressed_wrapper_metadata(&zstd_of_gz).unwrap();
        assert_eq!(meta_zg, vec![b"/Users/alice/canary-r4h5-split".to_vec()]);
        let w_zg = guard.audit_response_for_receipt(&zstd_of_gz, &[]);
        assert!(
            w_zg.contains(&"forbidden_literal[user:0]".to_string())
                && w_zg.contains(&"personal_home_path".to_string()),
            "zstd(gzip(FNAME)) must be audited: {w_zg:?}"
        );

        // 2. Multi-layer `gzip(zstd(skippable_frame))`:
        let mut inner_zstd = zstd_skippable_frame(0x02, b"sk-ant-api03-MULTILAYERSECRET99");
        inner_zstd.extend_from_slice(&zstd::encode_all(clean_json.as_slice(), 3).unwrap());
        let gz_of_zstd = gzip_compress_stored(&inner_zstd);
        let meta_gz = extract_compressed_wrapper_metadata(&gz_of_zstd).unwrap();
        assert_eq!(meta_gz, vec![b"sk-ant-api03-MULTILAYERSECRET99".to_vec()]);
        let w_gz = guard.audit_response_for_receipt(&gz_of_zstd, &[]);
        assert!(
            w_gz.contains(&"secret:anthropic_api_key".to_string()),
            "gzip(zstd(skippable)) secret must be audited: {w_gz:?}"
        );

        // 3. Cross-chunk split secret across TWO zstd skippable frames:
        let mut split_zstd = zstd_skippable_frame(0x00, b"sk-ant-api03-");
        split_zstd.extend_from_slice(&zstd::encode_all(clean_json.as_slice(), 3).unwrap());
        split_zstd.extend_from_slice(&zstd_skippable_frame(0x01, b"SPLITSECRET1234567890"));
        let w_split_zstd = guard.audit_response_for_receipt(&split_zstd, &[]);
        assert!(
            w_split_zstd.contains(&"secret:anthropic_api_key".to_string()),
            "secret split across two zstd skippable frames must be detected: {w_split_zstd:?}"
        );

        // 4. Cross-chunk split forbidden literal across gzip `FNAME` + `FCOMMENT` and across
        //    outer zstd skippable frame + inner gzip `FNAME`:
        let split_gz = gzip_compress_with_metadata(
            &clean_json,
            None,
            Some(b"canary-r4h5-"),
            Some(b"split"),
        );
        let w_split_gz = guard.audit_response_for_receipt(&split_gz, &[]);
        assert!(
            w_split_gz.contains(&"forbidden_literal[user:0]".to_string()),
            "literal split across gzip FNAME+FCOMMENT must be detected: {w_split_gz:?}"
        );

        let inner_gz_part2 =
            gzip_compress_with_metadata(&clean_json, None, Some(b"ce/private"), None);
        let mut cross_layer = zstd_skippable_frame(0x03, b"/Users/ali");
        cross_layer.extend_from_slice(&zstd::encode_all(inner_gz_part2.as_slice(), 3).unwrap());
        let w_cross_layer = guard.audit_response_for_receipt(&cross_layer, &[]);
        assert!(
            w_cross_layer.contains(&"personal_home_path".to_string()),
            "path split across outer zstd skippable frame + inner gzip FNAME must be detected: {w_cross_layer:?}"
        );

        // 5. >4 stacked compression layers (`MAX_CONTENT_ENCODING_LAYERS`) MUST fail closed.
        let mut five_layers = clean_json.clone();
        for _ in 0..5 {
            five_layers = zstd::encode_all(five_layers.as_slice(), 3).unwrap();
        }
        assert!(
            extract_compressed_wrapper_metadata(&five_layers).is_err(),
            "5 stacked layers must fail closed in extract_compressed_wrapper_metadata"
        );
        let w_five = guard.audit_response_for_receipt(&five_layers, &[]);
        assert!(
            w_five.contains(&"response_body_decode_error".to_string()),
            "5 stacked layers must push response_body_decode_error: {w_five:?}"
        );
    }

    #[test]
    fn test_r4_h6_prefixed_secret_and_jwt_scanner_linear_time_anti_dos() {
        use std::time::Instant;

        // 1. `"sk-ant-redacted-".repeat(20_000)` and `"sk-ant-api03-redacted-".repeat(20_000)`
        //    must stay strictly O(N) (< 250ms) and produce no false positives.
        for dos in [
            "sk-ant-redacted-".repeat(20_000),
            "sk-ant-api03-redacted-".repeat(20_000),
        ] {
            let t = Instant::now();
            let hits = detect_embedded_secrets(&dos);
            let ms = t.elapsed().as_millis();
            assert!(hits.is_empty(), "redacted DoS should not false-positive: {hits:?}");
            assert!(
                ms < 250,
                "detect_embedded_secrets took {ms}ms on repeated redacted prefix (expected < 250ms, O(N))"
            );
        }

        // 2. A real key immediately BEFORE `-sk-ant-redacted` or `-redacted`, or AFTER 20,000
        //    repeated `sk-ant-redacted-`, MUST still be detected in O(N) time.
        let real_before_same = concat!(
            "sk-ant-api03-",
            "REALKEY1234567890",
            "-sk-ant-redacted"
        );
        assert!(
            detect_embedded_secrets(real_before_same).contains(&"secret:anthropic_api_key"),
            "real key before -sk-ant-redacted must not be masked"
        );
        let real_before_other = concat!(
            "sk-proj-",
            "REALKEY1234567890",
            "-sk-ant-redacted"
        );
        assert!(
            detect_embedded_secrets(real_before_other).contains(&"secret:openai_api_key"),
            "real key before trailing -sk-ant-redacted must not be masked"
        );
        let real_after_dos = format!(
            "{}sk-ant-api03-REALKEY1234567890",
            "sk-ant-redacted-".repeat(20_000)
        );
        let t_real = Instant::now();
        assert!(
            detect_embedded_secrets(&real_after_dos).contains(&"secret:anthropic_api_key"),
            "real key after repeated sk-ant-redacted- must still be detected"
        );
        assert!(t_real.elapsed().as_millis() < 250);

        // 3. JWT scanner O(N) DoS vectors:
        //    (a) `"-eyJ".repeat(50_000)`
        //    (b) `"-eyJ".repeat(20_000) + ".eyJ" + "a".repeat(200_000)`
        let jwt_dos_1 = "-eyJ".repeat(50_000);
        let t_j1 = Instant::now();
        assert!(detect_embedded_secrets(&jwt_dos_1).is_empty());
        let ms_j1 = t_j1.elapsed().as_millis();
        assert!(
            ms_j1 < 250,
            "JWT scanner took {ms_j1}ms on -eyJ repeat (expected < 250ms, O(N))"
        );

        let jwt_dos_2 = format!("{}.eyJ{}", "-eyJ".repeat(20_000), "a".repeat(200_000));
        let t_j2 = Instant::now();
        assert!(detect_embedded_secrets(&jwt_dos_2).is_empty());
        let ms_j2 = t_j2.elapsed().as_millis();
        assert!(
            ms_j2 < 250,
            "JWT scanner took {ms_j2}ms on -eyJ + .eyJ + 200k 'a' (expected < 250ms, O(N))"
        );

        // 4. Real JWT immediately after a dot following a short `eyJ` or long `-eyJ` run MUST
        //    still be caught!
        let jwt_after_short = concat!(
            "eyJ1234.",
            "eyJhbGciOiJIUzI1NiJ9.",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0.",
            "signature123456"
        );
        assert!(
            detect_embedded_secrets(jwt_after_short).contains(&"secret:jwt"),
            "real JWT after short eyJ1234. must still be detected"
        );
        let jwt_after_dos = format!(
            "{}.{}.{}.{}",
            "-eyJ".repeat(20_000),
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "signature123456"
        );
        let t_j3 = Instant::now();
        assert!(
            detect_embedded_secrets(&jwt_after_dos).contains(&"secret:jwt"),
            "real JWT after -eyJ repeat + dot must still be detected"
        );
        assert!(t_j3.elapsed().as_millis() < 250);
    }

    #[test]
    fn test_r4_m3_strip_tokenized_blocks_stops_on_extended_close_and_preserves_conversation() {
        // Block 1 has an inline `</user_rules>` mention followed by a true line-anchored
        // `</user_rules>` (`extended_close`), then benign user conversation followed by a
        // non-line-anchored `<user_rules>` opener for Block 2. `extended_close` MUST stop Block 1
        // before Block 2's opener so the benign user conversation is NOT swallowed!
        let sample = concat!(
            "<user_rules>\n",
            "Rule mentions </user_rules> inline.\n",
            "SECRET_RULE_1\n",
            "</user_rules>\n",
            "Benign user conversation before inline block <user_rules>\n",
            "SECRET_RULE_2\n",
            "</user_rules>\n",
            "Final benign sentence."
        );
        let mut scrubbed = Vec::new();
        let (out, changed) =
            strip_tagged_blocks_unconditionally(sample, "user_rules", "user_rules_block", &mut scrubbed);
        assert!(changed);
        assert!(!out.contains("SECRET_RULE_1"), "leaked block 1: {out:?}");
        assert!(!out.contains("SECRET_RULE_2"), "leaked block 2: {out:?}");
        assert!(!out.contains("user_rules"), "leaked tag: {out:?}");
        assert!(
            out.contains("Benign user conversation before inline block"),
            "benign text between extended_close and inline sibling opener was swallowed: {out:?}"
        );
        assert!(out.contains("Final benign sentence."), "got: {out:?}");

        // Multiple inline closes before the true line-anchored close, then benign conversation +
        // inline sibling opener on `<skills>`.
        let skills_sample = concat!(
            "<skills>\n",
            "Mentions </skills> and </skills> inline.\n",
            "SECRET_SKILL_1\n",
            "</skills>\n",
            "User asks a question <skills>SECRET_SKILL_2</skills>"
        );
        let mut scrubbed_skills = Vec::new();
        let (out_skills, changed_skills) = strip_tagged_blocks_unconditionally(
            skills_sample,
            "skills",
            "skills_block",
            &mut scrubbed_skills,
        );
        assert!(changed_skills);
        assert!(!out_skills.contains("SECRET_SKILL_1"), "leaked: {out_skills:?}");
        assert!(!out_skills.contains("SECRET_SKILL_2"), "leaked: {out_skills:?}");
        assert!(
            out_skills.contains("User asks a question"),
            "benign text swallowed on skills extended_close: {out_skills:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_a6_h1_l5_descriptor_relative_cleanup_resists_rename_and_deep_trees() {
        let victim_dir = make_mock_dir("a6-h1-victim");
        let victim_file = victim_dir.join("precious.txt");
        fs::write(&victim_file, b"DO NOT TOUCH VICTIM DATA").unwrap();

        let renamed_orig = victim_dir.with_file_name(format!(
            "a6-h1-renamed-{}",
            random_hex(6)
        ));
        let hardlink_target = victim_dir.join("hardlink_host.txt");
        fs::write(&hardlink_target, b"HOST HARDLINK MUST SURVIVE").unwrap();

        let old_root: PathBuf;
        {
            let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
            old_root = ws.root().to_path_buf();

            // 1. Create a deeply nested directory (depth 15 > old depth-8 cutoff) with a secret file.
            let mut deep = ws.root().join("codex_home");
            fs::create_dir_all(&deep).unwrap();
            for i in 0..15 {
                deep = deep.join(format!("d{i}"));
                fs::create_dir(&deep).unwrap();
            }
            let deep_secret = deep.join("deep_secret.json");
            fs::write(&deep_secret, b"DEEP_SECRET_PAYLOAD_12345").unwrap();

            // 2. Also plant a hardlink (`nlink == 2`) inside the workspace; Drop must unlink it
            //    without zero-overwriting the host inode.
            let link_in_ws = ws.root().join("codex_home").join("linked.txt");
            let _ = fs::hard_link(&hardlink_target, &link_in_ws);

            // 3. Adversarial rename attack: move `old_root` aside and symlink `old_root` -> `victim_dir`!
            fs::rename(&old_root, &renamed_orig).expect("rename workspace root");
            std::os::unix::fs::symlink(&victim_dir, &old_root).expect("plant symlink at old root");
        }

        // Victim directory and file MUST be completely untouched, AND the symlink at `old_root`
        // must NOT have been traversed or removed by `remove_dir_all`.
        assert!(
            victim_file.is_file(),
            "victim file must survive workspace root rename/symlink attack"
        );
        assert_eq!(
            fs::read(&victim_file).unwrap(),
            b"DO NOT TOUCH VICTIM DATA"
        );
        assert_eq!(
            fs::read(&hardlink_target).unwrap(),
            b"HOST HARDLINK MUST SURVIVE",
            "hardlinked host file must not be zero-filled"
        );

        // Original workspace (now at `renamed_orig`) MUST have all its children wiped & unlinked
        // via `root_dir_fd`, even at depth 15!
        let remaining_in_orig: Vec<_> = fs::read_dir(&renamed_orig)
            .expect("renamed orig root dir still exists (empty)")
            .flatten()
            .collect();
        assert!(
            remaining_in_orig.is_empty(),
            "all entries in original workspace must be wiped/unlinked via root_dir_fd: {remaining_in_orig:?}"
        );

        // Clean up test fixtures.
        let _ = fs::remove_file(&old_root);
        let _ = fs::remove_dir_all(&renamed_orig);
        let _ = fs::remove_dir_all(&victim_dir);

        // Also verify normal (un-renamed) deep workspace cleanup deletes root completely.
        let normal_root: PathBuf;
        {
            let ws = CleanWorkspace::prepare_empty().expect("prepare_empty normal");
            normal_root = ws.root().to_path_buf();
            let mut deep = ws.root().join("tmp");
            for i in 0..14 {
                deep = deep.join(format!("n{i}"));
            }
            fs::create_dir_all(&deep).unwrap();
            fs::write(deep.join("cred.txt"), b"secret_depth_14").unwrap();
        }
        assert!(
            !normal_root.exists(),
            "normal un-renamed workspace root must be removed completely on drop"
        );
    }

    #[test]
    fn test_a6_h5_m13_response_audit_turn_secrets_bom_and_lone_cr_sse() {
        let turn_bearer = "Bearer custom-turn-opaque-token-XYZ987654";

        // 1. SSE-split turn credential across text_delta chunks with leading UTF-8 BOM + lone CR (`\r`),
        //    detected EVEN WHEN `PiiMode::Off`!
        let sse_bom_cr = concat!(
            "\u{FEFF}",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"leaked custom-turn-op\"}}\r",
            "\r",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"aque-token-XYZ987654!\"}}\r",
            "\r"
        );
        let guard_off = PiiGuard::new(PiiMode::Off);
        let hits_off = guard_off.audit_response_for_receipt_with_secrets(
            sse_bom_cr.as_bytes(),
            &[],
            &[turn_bearer],
        );
        assert!(
            hits_off.iter().any(|w| w.starts_with("secret:turn_credential:")),
            "SSE-split turn credential with BOM+CR must be caught even in PiiMode::Off: {hits_off:?}"
        );

        // 2. Turn credential split across JSON `partial_json` tool arguments with JSON escaping.
        let sse_tool = concat!(
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"arg\\\":\\\"custom-turn-op\"}}\r",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"aque-token-\\u0058YZ987654\\\"}\"}}\r"
        );
        let hits_tool = guard_off.audit_response_for_receipt_with_secrets(
            sse_tool.as_bytes(),
            &[],
            &[turn_bearer],
        );
        assert!(
            hits_tool.iter().any(|w| w.starts_with("secret:turn_credential:")),
            "JSON-escaped tool-argument turn credential must be caught: {hits_tool:?}"
        );

        // 3. Leading BOM + lone CR SSE also catches `--forbid-pii` literals in Scrub mode.
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["BOM-CR-CANARY-42".to_string()]);
        let sse_canary = concat!(
            "\u{FEFF}data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"BOM-CR-\"}}\r\r",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"CANARY-42\"}}\r\r"
        );
        let hits_canary = guard_scrub.audit_response_for_receipt(sse_canary.as_bytes(), &[]);
        assert!(
            hits_canary.iter().any(|w| w.starts_with("forbidden_literal[")),
            "BOM + lone CR SSE must reassemble and detect forbidden literal: {hits_canary:?}"
        );

        // 4. Clean response with unrelated text does NOT false-positive on turn secrets.
        let clean_sse = "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello world\"}}\n\n";
        assert!(
            guard_off
                .audit_response_for_receipt_with_secrets(
                    clean_sse.as_bytes(),
                    &[],
                    &[turn_bearer]
                )
                .is_empty()
        );
    }

    #[test]
    fn test_a6_h7_claude_macos_keychain_fallback_and_api_key_isolation() {
        let host_dir = make_mock_dir("a6-h7-claude-no-creds");
        fs::write(host_dir.join("CLAUDE.md"), "host private instructions").unwrap();

        // When `ANTHROPIC_API_KEY` is explicitly present (even on macOS) and `.credentials.json`
        // is absent, `prepare_claude_inner` MUST isolate `claude_home` and `build_claude_command`
        // MUST use isolated `fake_home` (NEVER preserving real `HOME`).
        let ws_api = CleanWorkspace::prepare_claude_inner(Some(&host_dir), true)
            .expect("prepare_claude_inner api key mode");
        assert!(
            ws_api.is_claude_isolated(),
            "ANTHROPIC_API_KEY mode must isolate claude_home even on macOS"
        );
        assert!(
            ws_api.claude_home().unwrap().starts_with(ws_api.root()),
            "isolated claude_home must live inside sandbox root"
        );
        let cmd_api = build_claude_command_with_options_inner(
            &ws_api,
            "http://127.0.0.1:9999",
            None,
            Some("hi"),
            &[],
            CommandRunOptions::default(),
            true,
        )
        .expect("build_claude_command_with_options_inner api");
        let env_api: BTreeMap<_, _> = cmd_api
            .as_std()
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_string_lossy().into_owned())))
            .collect();
        assert_eq!(
            env_api.get("HOME").map(String::as_str),
            Some(ws_api.root().join("fake_home").to_string_lossy().as_ref()),
            "ANTHROPIC_API_KEY mode must isolate HOME to fake_home"
        );
        assert_eq!(
            env_api.get("CLAUDE_CONFIG_DIR").map(String::as_str),
            Some(ws_api.claude_home().unwrap().to_string_lossy().as_ref())
        );

        // When `ANTHROPIC_API_KEY` is absent and `.credentials.json` is absent:
        // macOS allows Keychain fallback; non-macOS MUST remain isolated!
        let ws_no_key = CleanWorkspace::prepare_claude_inner(Some(&host_dir), false)
            .expect("prepare_claude_inner no api key");
        #[cfg(target_os = "macos")]
        {
            assert!(!ws_no_key.is_claude_isolated());
            assert_eq!(ws_no_key.claude_home(), Some(host_dir.as_path()));
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert!(ws_no_key.is_claude_isolated());
            let cmd_linux = build_claude_command_with_options_inner(
                &ws_no_key,
                "http://127.0.0.1:9999",
                None,
                Some("hi"),
                &[],
                CommandRunOptions::default(),
                false,
            )
            .expect("build_claude_command_with_options_inner linux");
            let env_linux: BTreeMap<_, _> = cmd_linux
                .as_std()
                .get_envs()
                .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_string_lossy().into_owned())))
                .collect();
            assert_eq!(
                env_linux.get("HOME").map(String::as_str),
                Some(ws_no_key.root().join("fake_home").to_string_lossy().as_ref())
            );
        }

        drop(ws_api);
        drop(ws_no_key);
        let _ = fs::remove_dir_all(&host_dir);
    }

    #[test]
    fn test_a6_m14_json_key_collision_fails_closed() {
        let mut guard = PiiGuard::new(PiiMode::Scrub);
        guard.home_dir_prefixes = vec!["/Users/alice".to_string(), "/Users/bob".to_string()];

        // 1. Two scrubbed keys colliding with each other MUST fail closed (not silently overwrite).
        let collide_two = br#"{"/Users/alice/cfg": "val1", "/Users/bob/cfg": "val2"}"#;
        let err1 = guard.sanitize_request_body(collide_two, None);
        assert!(
            err1.is_err(),
            "colliding scrubbed object keys must fail closed: {err1:?}"
        );

        // 2. Scrubbed key colliding with an untouched key MUST fail closed regardless of key order.
        let collide_existing = br#"{"/workspace/cfg": "orig", "/Users/alice/cfg": "scrubbed"}"#;
        let err2 = guard.sanitize_request_body(collide_existing, None);
        assert!(
            err2.is_err(),
            "scrubbed key colliding with untouched key must fail closed: {err2:?}"
        );

        // 3. Metadata email key collision MUST also fail closed.
        let collide_meta = br#"{"metadata":{"alice@example.com":"a","bob@example.com":"b"}}"#;
        let err3 = guard.sanitize_request_body(collide_meta, None);
        assert!(
            err3.is_err(),
            "colliding metadata email keys must fail closed: {err3:?}"
        );

        // 4. Non-colliding scrubbed keys succeed cleanly.
        let ok_body = br#"{"/Users/alice/a": 1, "/Users/bob/b": 2}"#;
        let (out, _, _) = guard
            .sanitize_request_body(ok_body, None)
            .expect("distinct scrubbed keys must succeed");
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["/workspace/a"], 1);
        assert_eq!(parsed["/workspace/b"], 2);
    }

    #[test]
    fn test_a6_m15_standalone_contents_of_header_framing_parity() {
        // Mid-sentence prose and unframed sentences MUST NOT trigger scrubber or auditor.
        for benign in [
            "Compare the contents of MEMORY.md with the index.",
            "Please summarize the contents of CLAUDE.md for me.",
            "Contents of MEMORY.md are described in section 2.",
            "Contents of AGENTS.md include the following guidelines:",
            "Check contents of .cursorrules before editing.",
        ] {
            assert!(
                !contains_instruction_injection_marker(benign),
                "auditor must NOT false-positive on prose: {benign:?}"
            );
            let mut scrubbed = Vec::new();
            let (out, changed) = scrub_standalone_contents_of_instructions(benign, &mut scrubbed);
            assert!(
                !changed && out == benign,
                "scrubber must NOT alter prose: {benign:?} -> {out:?}"
            );
        }

        // True line-anchored header-framed standalone headers MUST trigger BOTH auditor & scrubber.
        for header in [
            "Contents of /workspace/CLAUDE.md:\nPrivate rules here",
            "Intro line\nContents of /workspace/AGENTS.md (project rules):\nSecret rule",
            "# Contents of MEMORY.md:\nRemember secret",
            "Contents of CLAUDE.md\nPrivate line\n<user_query>hello</user_query>",
        ] {
            assert!(
                contains_instruction_injection_marker(header),
                "auditor MUST detect standalone instruction header: {header:?}"
            );
            let mut scrubbed = Vec::new();
            let (out, changed) = scrub_standalone_contents_of_instructions(header, &mut scrubbed);
            assert!(
                changed && !contains_instruction_injection_marker(&out),
                "scrubber MUST remove standalone instruction header cleanly: {header:?} -> {out:?}"
            );
        }
    }

    #[test]
    fn test_a6_m16_m17_l2_m1_non_ascii_home_deflate_huffman_temp_roots_and_zstd_magic() {
        // A6-M16: Non-ASCII home prefix with ASCII-case-folded occurrence BEFORE exact-case match
        // MUST replace BOTH occurrences in one forward monotonic pass.
        let non_ascii_home = "/Users/José";
        let input = "first=/users/José/a.rs second=/Users/José/b.rs third=/USERS/José/c.rs";
        let (replaced, changed) =
            replace_personal_home_path(input, non_ascii_home, SANITIZED_WORKSPACE_PREFIX);
        assert!(changed);
        assert_eq!(
            replaced,
            "first=/workspace/a.rs second=/workspace/b.rs third=/workspace/c.rs"
        );
        assert!(!contains_personal_home_path(&replaced, non_ascii_home));

        // Non-ASCII O(N) check with many non-boundary matches.
        let t = std::time::Instant::now();
        let repeated = "/users/JoséXYZ ".repeat(10_000);
        assert!(!contains_personal_home_path(&repeated, non_ascii_home));
        assert!(
            t.elapsed().as_millis() < 250,
            "non-ASCII home matcher must stay O(N)"
        );

        // A6-M17: DEFLATE Huffman table completeness matching zlib `inftrees.c`.
        // - Code-length table: must be complete (even single 1-bit symbol is rejected).
        assert!(GzipHuffmanTable::from_lengths(&[1, 0, 0], HuffmanTableKind::CodeLengths).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[0, 0, 0], HuffmanTableKind::CodeLengths).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[1, 1, 0], HuffmanTableKind::CodeLengths).is_ok());
        assert!(GzipHuffmanTable::from_lengths(&[2, 2, 2, 0], HuffmanTableKind::CodeLengths).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[2, 2, 2, 2], HuffmanTableKind::CodeLengths).is_ok());

        // - LitLen table: allows single 1-bit symbol (e.g. EOB only), rejects empty and incomplete max>1.
        assert!(GzipHuffmanTable::from_lengths(&[1], HuffmanTableKind::LitLen).is_ok());
        assert!(GzipHuffmanTable::from_lengths(&[0, 0], HuffmanTableKind::LitLen).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[2, 2, 0], HuffmanTableKind::LitLen).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[1, 2, 2], HuffmanTableKind::LitLen).is_ok());

        // - Dist table: allows unused all-zero table AND single 1-bit symbol, rejects incomplete max>1.
        let empty_dist = GzipHuffmanTable::from_lengths(&[0, 0], HuffmanTableKind::Dist)
            .expect("unused empty distance table must be permitted");
        let mut br = GzipBitReader::new(&[0u8; 4]);
        assert!(empty_dist.decode(&mut br).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[1, 0], HuffmanTableKind::Dist).is_ok());
        assert!(GzipHuffmanTable::from_lengths(&[2, 0], HuffmanTableKind::Dist).is_err());
        assert!(GzipHuffmanTable::from_lengths(&[2, 2, 2], HuffmanTableKind::Dist).is_err());

        // A6-L2: Component-wise temp root check MUST NOT exclude `/tmpdata/profile`.
        assert_eq!(normalize_personal_home_prefix("/tmp"), None);
        assert_eq!(normalize_personal_home_prefix("/tmp/w-1234"), None);
        assert_eq!(normalize_personal_home_prefix("/private/tmp/w-1234"), None);
        assert_eq!(normalize_personal_home_prefix("/var/folders/aa/bb/T"), None);
        assert_eq!(
            normalize_personal_home_prefix("/tmpdata/profile"),
            Some("/tmpdata/profile".to_string())
        );
        assert_eq!(
            normalize_personal_home_prefix("/var/folders_custom/alice"),
            Some("/var/folders_custom/alice".to_string())
        );

        // A6-M1: Public `is_zstd_frame_magic` recognizes both standard and skippable zstd frames.
        assert!(is_zstd_frame_magic(&[0x28, 0xb5, 0x2f, 0xfd]));
        assert!(is_zstd_frame_magic(&0x184d_2a50u32.to_le_bytes()));
        assert!(is_zstd_frame_magic(&0x184d_2a5fu32.to_le_bytes()));
        assert!(!is_zstd_frame_magic(&0x184d_2a60u32.to_le_bytes()));
        assert!(!is_zstd_frame_magic(&[0x1f, 0x8b, 0x08, 0x00]));
    }

    #[test]
    fn test_r6_sandbox_duplicate_json_header_errors_sse_secrets_and_fixed_tags() {
        let mut guard_scrub = PiiGuard::new(PiiMode::Scrub);
        guard_scrub.home_dir_prefixes = vec!["/Users/alice".to_string(), "/Users/bob".to_string()];
        let mut guard_block = PiiGuard::new(PiiMode::Block);
        guard_block.home_dir_prefixes = vec!["/Users/alice".to_string(), "/Users/bob".to_string()];

        // [R6-S-H4] Duplicate JSON keys in request body MUST fail closed in both Scrub and Block.
        let dup_body =
            br#"{"metadata":{"email":"alice@example.com","email":"clean"},"messages":[{"role":"user","content":"hi"}]}"#;
        assert!(
            guard_scrub.sanitize_request_body(dup_body, None).is_err(),
            "Scrub mode must reject duplicate JSON keys"
        );
        assert!(
            guard_block.sanitize_request_body(dup_body, None).is_err(),
            "Block mode must reject duplicate JSON keys"
        );
        let dup_nested_meta =
            br#"{"metadata":{"user_id":"{\"device_id\":\"real\",\"device_id\":\"clean\"}"}}"#;
        assert!(
            guard_scrub
                .sanitize_request_body(dup_nested_meta, None)
                .is_err(),
            "Scrub mode must reject duplicate JSON keys in stringified metadata.user_id"
        );

        // [R6-S-H5] Metadata-header key collision MUST propagate Err from strict API and NEVER
        // forward original tracking IDs via compatibility API.
        let colliding_meta =
            r#"{"/Users/alice/cfg":"v1","/Users/bob/cfg":"v2","installation_id":"real-inst-999"}"#;
        let mut strict_headers = vec![(
            "x-codex-turn-metadata".to_string(),
            colliding_meta.to_string(),
        )];
        assert!(
            guard_scrub
                .sanitize_request_headers_strict(&mut strict_headers)
                .is_err(),
            "sanitize_request_headers_strict must fail closed on metadata key collision"
        );
        assert!(
            !strict_headers[0].1.contains("real-inst-999"),
            "colliding metadata header value must be scrubbed/replaced before returning Err"
        );

        let mut compat_headers = vec![(
            "x-codex-turn-metadata".to_string(),
            colliding_meta.to_string(),
        )];
        let compat_changed = guard_scrub.sanitize_request_headers(&mut compat_headers);
        assert!(!compat_changed.is_empty());
        assert!(!compat_headers[0].1.contains("real-inst-999"));
        assert!(
            guard_scrub
                .audit_request_head("POST /v1/responses HTTP/1.1", &compat_headers)
                .is_err(),
            "compat sanitize_request_headers + audit_request_head must fail closed on collision"
        );

        // Duplicate JSON keys in structured metadata header MUST fail closed.
        let mut dup_hdr = vec![(
            "x-anthropic-additional-metadata".to_string(),
            r#"{"installation_id":"real-id","installation_id":"clean"}"#.to_string(),
        )];
        assert!(
            guard_scrub
                .sanitize_request_headers_strict(&mut dup_hdr)
                .is_err(),
            "duplicate JSON keys in x-anthropic-additional-metadata must fail closed"
        );

        // [R6-S-H6] Streamed SSE and NDJSON event metadata MUST receive decoded-value credential scan.
        let guard_off = PiiGuard::new(PiiMode::Off);
        // Secret hidden via JSON \u00XX escape inside nested stringified event metadata (not delta text!)
        let secret = "MyOpaqueTurnCred1234";
        let sse_event = "data: {\"type\":\"meta\",\"extra\":\"{\\\"note\\\":\\\"\\u004dyOpaqueTurnCred1234\\\"}\"}\n\n";
        let sse_warnings = guard_off.audit_response_for_receipt_with_secrets(
            sse_event.as_bytes(),
            &[],
            &[secret],
        );
        assert!(
            sse_warnings
                .iter()
                .any(|w| w.starts_with("secret:turn_credential:")),
            "SSE decoded nested metadata credential must be detected: {sse_warnings:?}"
        );
        let ndjson_event = "{\"type\":\"meta\",\"extra\":\"{\\\"k\\\":\\\"\\u004dyOpaqueTurnCred1234\\\"}\"}\n";
        let ndjson_warnings = guard_off.audit_response_for_receipt_with_secrets(
            ndjson_event.as_bytes(),
            &[],
            &[secret],
        );
        assert!(
            ndjson_warnings
                .iter()
                .any(|w| w.starts_with("secret:turn_credential:")),
            "NDJSON decoded nested metadata credential must be detected: {ndjson_warnings:?}"
        );

        // [R6-S-H7] Caller-controlled email key names MUST NOT leak into scrubbed_fields or errors.
        let key_leak_body = serde_json::json!({
            "user_alice@example.com_email": "x",
            "metadata": {
                "owner_bob@corp.org_email": "y",
                "user_id": "{\"carol@priv.net_email\":\"z\"}"
            },
            "client_metadata": {
                "dave@secret.io_email": "w"
            },
            "messages": [{"role": "user", "content": "hello"}]
        });
        let raw_key_leak = serde_json::to_vec(&key_leak_body).unwrap();
        let (_out, _, rep) = guard_scrub
            .sanitize_request_body(&raw_key_leak, None)
            .expect("scrub email keys");
        let joined_fields = rep.scrubbed_fields.join(",");
        for private in ["alice@example.com", "bob@corp.org", "carol@priv.net", "dave@secret.io"] {
            assert!(
                !joined_fields.contains(private),
                "scrubbed_fields must never retain caller key identifier {private}: {:?}",
                rep.scrubbed_fields
            );
        }
        assert!(rep.scrubbed_fields.contains(&"email".to_string()));
        assert!(rep.scrubbed_fields.contains(&"metadata.email".to_string()));
        assert!(rep.scrubbed_fields.contains(&"metadata.user_id.email".to_string()));
        assert!(rep.scrubbed_fields.contains(&"client_metadata.email".to_string()));

        let block_err = guard_block
            .sanitize_request_body(&raw_key_leak, None)
            .expect_err("Block mode must refuse email keys");
        let block_msg = format!("{block_err:#}");
        for private in ["alice@example.com", "bob@corp.org", "carol@priv.net", "dave@secret.io"] {
            assert!(
                !block_msg.contains(private),
                "Block error must never echo caller key identifier {private}: {block_msg}"
            );
        }
    }

    #[test]
    fn test_r6_sandbox_parsers_scanners_utc_and_command_builders() {
        // [R6-S-M7 + R6-S-M8] Bare `"Contents of "` must not panic, and trailing padding must not bypass.
        assert_eq!(
            find_next_standalone_contents_of_instruction_header("Contents of ", 0),
            None
        );
        assert_eq!(
            find_next_standalone_contents_of_instruction_header("Contents of   \t\r", 0),
            None
        );
        let padded = format!("Contents of CLAUDE.md{}\nSecret body", " ".repeat(400));
        assert!(
            find_next_standalone_contents_of_instruction_header(&padded, 0).is_some(),
            "trailing whitespace padding must not disable standalone instruction detection"
        );

        // [R6-S-M9] Inline prose mention of `<user_query>` must NOT prematurely terminate redaction.
        let prose_sentinel = "Contents of /Users/alice/CLAUDE.md:\nDo not use <user_query> tags in prose.\nPRIVATE_SECRET_LINE\n\n<user_query>Real prompt</user_query>";
        let mut scrubbed = Vec::new();
        let (out, changed) = scrub_standalone_contents_of_instructions(prose_sentinel, &mut scrubbed);
        assert!(changed);
        assert!(
            !out.contains("PRIVATE_SECRET_LINE"),
            "inline <user_query> mention must not end instruction redaction: {out:?}"
        );
        assert!(
            out.contains("<user_query>Real prompt</user_query>"),
            "line-anchored <user_query> must still be preserved: {out:?}"
        );

        // [R6-S-M10] Generic home-path redaction must match full Unicode account names (NFC & NFD).
        for sample in [
            "path=/Users/josé/project/main.rs",
            "path=/home/名前/repo/lib.rs",
            "path=/Users/jose\u{0301}/notes.txt",
        ] {
            assert!(
                contains_generic_home_path(sample),
                "generic home detector must match Unicode username in {sample:?}"
            );
            let (redacted, did) = replace_generic_home_paths(sample, SANITIZED_WORKSPACE_PREFIX);
            assert!(did, "generic home scrubber must redact {sample:?}");
            assert!(
                !contains_generic_home_path(&redacted),
                "no residual home path after redaction: {redacted:?}"
            );
            assert!(
                !redacted.contains("josé") && !redacted.contains("名前") && !redacted.contains('\u{0301}'),
                "no partial Unicode suffix may remain: {redacted:?}"
            );
        }

        // [R6-S-M11] Opening & self-closing sensitive-tag attributes must be scrubbed and audited.
        let attr_open = r#"<system-reminder owner="alice@example.com">Keep note</system-reminder>"#;
        let attr_self = r#"<system-reminder owner="bob@example.org" />"#;
        assert!(contains_email_in_tagged_block(attr_open, "system-reminder"));
        assert!(contains_email_in_tagged_block(attr_self, "system-reminder"));
        let mut tag_scrubbed = Vec::new();
        let (out_open, ch_open) = scrub_tagged_blocks(attr_open, "system-reminder", true, &mut tag_scrubbed);
        assert!(ch_open && !out_open.contains("alice@example.com") && out_open.contains("Keep note"));
        let (out_self, ch_self) = scrub_tagged_blocks(attr_self, "system-reminder", true, &mut tag_scrubbed);
        assert!(ch_self && !out_self.contains("bob@example.org"));
        assert!(!contains_email_in_tagged_block(&out_open, "system-reminder"));
        assert!(!contains_email_in_tagged_block(&out_self, "system-reminder"));

        // [R6-S-M12] IDNA A-label TLDs must be detected and redacted.
        for idna_email in [
            "alice@example.xn--p1ai",
            "bob@xn--bcher-kva.xn--vermgensberatung-pwb",
            "carol@sub.xn--fiqs8s",
        ] {
            assert!(
                contains_email_address(idna_email),
                "IDNA A-label email must be detected: {idna_email}"
            );
            let (red, did) = redact_emails(idna_email);
            assert!(did && red == "[redacted-email]", "got {red:?}");
        }
        assert!(!contains_email_address("bad@example.xn--"));
        assert!(!contains_email_address("bad@example.xn---foo"));

        // [R6-S-M13] Lazy SseLines iterator matches CR, LF, and CRLF boundaries accurately.
        let sse_sample = "data: a\r\ndata: b\rdata: c\n\r\ndata: d";
        let lines: Vec<&str> = SseLines::new(sse_sample).collect();
        assert_eq!(lines, vec!["data: a", "data: b", "data: c", "", "data: d"]);

        // [R6-S-L3] Timezone normalization converts parsed offset to exact UTC instant (including date rollover).
        let mut tz_scrubbed = Vec::new();
        let (utc_out, utc_changed) = normalize_timezone_and_local_time(
            "The current local time is: 2026-04-14T22:30:00-04:00.",
            &mut tz_scrubbed,
        );
        assert!(utc_changed);
        assert_eq!(
            utc_out,
            "The current local time is: 2026-04-15T02:30:00Z."
        );
        let (bad_ts_out, bad_ts_changed) = normalize_timezone_and_local_time(
            "The current local time is: 99:99:99+05:30.",
            &mut tz_scrubbed,
        );
        assert!(bad_ts_changed);
        assert_eq!(
            bad_ts_out,
            "The current local time is: [redacted-local-time]."
        );

        // [R6-S-M6] Public command builders MUST reject forbidden extra_args and invalid models.
        let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        assert!(
            build_claude_command(
                &ws,
                "http://127.0.0.1:8443",
                None,
                Some("hi"),
                &["--dangerously-skip-permissions".to_string()],
            )
            .is_err(),
            "build_claude_command must reject forbidden extra_args"
        );
        assert!(
            build_codex_command(
                &ws,
                "http://127.0.0.1:8443",
                None,
                Some("hi"),
                &["-c".to_string(), "sandbox_mode=danger-full-access".to_string()],
            )
            .is_err(),
            "build_codex_command must reject forbidden extra_args"
        );
        let ca = ws.root().join("ca.pem");
        assert!(
            build_agy_command(
                &ws,
                "http://127.0.0.1:18999",
                &ca,
                None,
                Some("hi"),
                &["--sandbox=false".to_string()],
            )
            .is_err(),
            "build_agy_command must reject forbidden extra_args"
        );
        // Internal runner reasoning_effort works on Codex WITHOUT allowing user `-c` args.
        let codex_eff = build_codex_command_with_run_options(
            &ws,
            "http://127.0.0.1:8443",
            Some("gpt-6.2-astra"),
            Some("hi"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                allow_unsafe_extra_args: false,
            },
        )
        .expect("internal reasoning_effort must be allowed via CommandRunOptions");
        let codex_args: Vec<String> = codex_eff
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(codex_args
            .windows(2)
            .any(|w| w == ["-c", "model_reasoning_effort=\"high\""]));
    }

    #[cfg(unix)]
    #[test]
    fn test_r6_sandbox_temp_containment_unreadable_000_dir_and_sparse_skip() {
        // [R6-S-M1] Containment check applies to EVERY temp base candidate (including fallback),
        // and creation fails closed when no isolated base outside HOME exists.
        let base = make_mock_dir("r6-m1-home");
        let fake_home = base.join("home");
        let inside_tmp = fake_home.join("tmp");
        let sym_tmp = base.join("sym-tmp");
        let outside_tmp = base.join("outside-tmp");
        fs::create_dir_all(&inside_tmp).unwrap();
        fs::create_dir_all(&outside_tmp).unwrap();
        std::os::unix::fs::symlink(&inside_tmp, &sym_tmp).unwrap();

        let none_qualify =
            select_isolated_temp_bases_from(&[inside_tmp.clone(), sym_tmp.clone()], Some(&fake_home));
        assert!(
            none_qualify.is_empty(),
            "all temp bases inside HOME (direct or symlinked) must be rejected: {none_qualify:?}"
        );
        assert!(
            create_isolated_root_from_bases(&none_qualify).is_err(),
            "workspace creation must fail closed when no temp base outside HOME qualifies"
        );
        let only_outside = select_isolated_temp_bases_from(
            &[inside_tmp, sym_tmp, outside_tmp.clone()],
            Some(&fake_home),
        );
        assert_eq!(only_outside, vec![outside_tmp]);
        let _ = fs::remove_dir_all(&base);

        // [R6-S-M3] Nonempty owned directory with mode `000` inside sandbox MUST be repaired and
        // completely removed on Drop!
        let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        let root_path = ws.root().to_path_buf();
        let locked_dir = ws.workdir().join("locked_000");
        fs::create_dir(&locked_dir).unwrap();
        let inner_file = locked_dir.join("child.txt");
        fs::write(&inner_file, b"trapped inside 000 dir").unwrap();
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();
        drop(ws);
        assert!(
            !root_path.exists(),
            "Drop must repair mode 000 owned nonempty directory and remove workspace root"
        );

        // [R6-S-M4] Sparse regular files are detected and skipped for zero-fill, and workdir files
        // are not classified as staged credential subtrees.
        assert!(is_sparse_regular_file_stat(1024 * 1024 * 1024, 0));
        assert!(!is_sparse_regular_file_stat(128, 0));
        assert!(!is_sparse_regular_file_stat(8192, 16));
        assert!(is_staged_credential_subtree(&[CString::new("fake_home").unwrap()]));
        assert!(is_staged_credential_subtree(&[CString::new("codex_home").unwrap()]));
        assert!(is_staged_credential_subtree(&[CString::new("claude_home").unwrap()]));
        assert!(!is_staged_credential_subtree(&[CString::new("workdir").unwrap()]));
        assert!(!is_staged_credential_subtree(&[CString::new("tmp").unwrap()]));
    }

    #[test]
    fn test_r7_sandbox_security_hardening() {
        // 1. [R7-S-H1 + R7-S-H2] Linux statx mount-boundary fallback MUST fail closed whenever
        //    mount IDs are unavailable, differ, or STATX_ATTR_MOUNT_ROOT is set.
        assert!(!linux_statx_indicates_mount_boundary(Some(42), Some(42), false));
        assert!(linux_statx_indicates_mount_boundary(Some(42), Some(43), false));
        assert!(linux_statx_indicates_mount_boundary(Some(42), None, false));
        assert!(linux_statx_indicates_mount_boundary(None, Some(42), false));
        assert!(linux_statx_indicates_mount_boundary(None, None, false));
        assert!(linux_statx_indicates_mount_boundary(Some(42), Some(42), true));

        // 2. [R7-S-H3] Dedicated outbound PII header exemption list: `From` (and non-auth headers)
        //    MUST NOT be exempted; Scrub strips `From`, Block rejects `From`, and direct
        //    `audit_request_head` rejects `From` carrying an email or forbidden literal.
        assert!(is_skipped_secret_header_for_pii_audit("authorization"));
        assert!(is_skipped_secret_header_for_pii_audit("x-api-key"));
        assert!(is_skipped_secret_header_for_pii_audit("x-goog-api-key"));
        assert!(is_skipped_secret_header_for_pii_audit("cookie"));
        assert!(!is_skipped_secret_header_for_pii_audit("from"));
        assert!(!is_skipped_secret_header_for_pii_audit("referer"));
        assert!(!is_skipped_secret_header_for_pii_audit("x-forwarded-for"));

        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["canary-r7-secret".to_string()]);
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_home_dir_prefix(Some("/Users/alice".to_string()))
            .with_forbidden_literals(vec!["canary-r7-secret".to_string()]);

        let mut from_hdrs = vec![
            ("From".to_string(), "alice@example.com".to_string()),
            ("User-Agent".to_string(), "codex_exec/0.1".to_string()),
        ];
        assert!(
            guard_scrub
                .audit_request_head("POST /v1/messages HTTP/1.1", &from_hdrs)
                .is_err(),
            "direct audit_request_head must reject From header carrying email in Scrub mode"
        );
        assert!(
            guard_block
                .audit_request_head("POST /v1/messages HTTP/1.1", &from_hdrs)
                .is_err(),
            "direct audit_request_head must reject From header carrying email in Block mode"
        );
        let scrubbed_from = guard_scrub
            .sanitize_request_headers_strict(&mut from_hdrs)
            .expect("Scrub mode strips From cleanly");
        assert!(scrubbed_from.contains(&"from".to_string()));
        assert!(
            !from_hdrs.iter().any(|(k, _)| k.eq_ignore_ascii_case("from")),
            "From header must be stripped in Scrub mode"
        );
        guard_scrub
            .audit_request_head("POST /v1/messages HTTP/1.1", &from_hdrs)
            .expect("head after stripping From passes");

        // 3. [R7-S-H4] ALL non-exempt JSON-valued headers MUST be recursively audited & scrubbed,
        //    catching JSON \uXXXX Unicode-escaped forbidden literals, emails, and paths.
        let unicode_escaped_lit_hdr = vec![(
            "X-Custom-Json".to_string(),
            r#"{"tag":"can\u0061ry-r7-secret"}"#.to_string(),
        )];
        assert!(
            guard_scrub
                .audit_request_head("POST /v1/messages HTTP/1.1", &unicode_escaped_lit_hdr)
                .is_err(),
            "audit_request_head must catch JSON \\uXXXX forbidden literal in ordinary JSON header"
        );
        assert!(
            guard_block
                .audit_request_head("POST /v1/messages HTTP/1.1", &unicode_escaped_lit_hdr)
                .is_err(),
            "Block audit_request_head must catch JSON \\uXXXX forbidden literal"
        );
        let mut lit_hdr_mut = unicode_escaped_lit_hdr.clone();
        assert!(
            guard_scrub
                .sanitize_request_headers_strict(&mut lit_hdr_mut)
                .is_err(),
            "sanitize_request_headers_strict must fail closed on un-scrubbable forbidden literal in JSON header"
        );

        let mut email_json_hdr = vec![(
            "X-Custom-Array".to_string(),
            r#"["alice\u0040example.com","/Users/alice/app"]"#.to_string(),
        )];
        assert!(
            guard_block
                .audit_request_head("POST /v1/messages HTTP/1.1", &email_json_hdr)
                .is_err(),
            "Block mode must catch \\u0040 email in JSON array header"
        );
        let scrubbed_arr = guard_scrub
            .sanitize_request_headers_strict(&mut email_json_hdr)
            .expect("Scrub mode scrubs email and home path inside ordinary JSON array header");
        assert!(
            scrubbed_arr.contains(&"json_header#1".to_string())
                && !scrubbed_arr.contains(&"x-custom-array".to_string()),
            "arbitrary JSON header must report fixed ordinal tag rather than raw header name: {scrubbed_arr:?}"
        );
        assert!(!email_json_hdr[0].1.contains("alice"));
        guard_scrub
            .audit_request_head("POST /v1/messages HTTP/1.1", &email_json_hdr)
            .expect("scrubbed JSON array header passes audit");

        let mut benign_json_hdr = vec![("X-App-Opts".to_string(), r#"{"v":1}"#.to_string())];
        let benign_changed = guard_scrub
            .sanitize_request_headers_strict(&mut benign_json_hdr)
            .expect("benign JSON header ok");
        assert!(benign_changed.is_empty());
        assert_eq!(benign_json_hdr[0].1, r#"{"v":1}"#);

        // 4. [R7-S-H5] Duplicate JSON keys in JSON, SSE, and NDJSON responses emit hard-block tag.
        let dup_json_resp = br#"{"text":"can\u0061ry-r7-secret","text":"clean"}"#;
        let w_dup_json = guard_scrub.audit_response_for_receipt(dup_json_resp, &[]);
        assert!(
            w_dup_json.iter().any(|w| w == "response_duplicate_json_key"),
            "duplicate key in JSON response must emit response_duplicate_json_key: {w_dup_json:?}"
        );
        assert!(has_hard_fail_residual(&w_dup_json));

        let dup_sse_resp =
            b"data: {\"delta\":{\"text\":\"can\\u0061ry-r7-secret\"},\"delta\":{\"text\":\"ok\"}}\n\n";
        let w_dup_sse = guard_scrub.audit_response_for_receipt(dup_sse_resp, &[]);
        assert!(
            w_dup_sse.iter().any(|w| w == "response_duplicate_json_key"),
            "duplicate key in SSE response must emit response_duplicate_json_key: {w_dup_sse:?}"
        );

        let dup_ndjson_resp =
            b"{\"a\":1}\n{\"text\":\"can\\u0061ry-r7-secret\",\"text\":\"ok\"}\n";
        let w_dup_ndjson = guard_scrub.audit_response_for_receipt(dup_ndjson_resp, &[]);
        assert!(
            w_dup_ndjson
                .iter()
                .any(|w| w == "response_duplicate_json_key"),
            "duplicate key in NDJSON response must emit response_duplicate_json_key: {w_dup_ndjson:?}"
        );

        // 5. [R7-S-M1] Over-budget SSE event (>4096 data lines without blank line) fails closed.
        let mut over_budget_sse = String::from("data: {\"delta\":\n");
        for _ in 0..4100 {
            over_budget_sse.push_str("data:  \n");
        }
        over_budget_sse.push_str("data: \"can\\u0061ry-r7-secret\"}\n\n");
        let w_over = guard_scrub.audit_response_for_receipt(over_budget_sse.as_bytes(), &[]);
        assert!(
            w_over.iter().any(|w| w == "response_sse_event_over_budget"),
            "over-budget SSE event must emit response_sse_event_over_budget: {w_over:?}"
        );
        assert!(has_hard_fail_residual(&w_over));

        // 6. [R7-S-M2] Standalone `Contents of CLAUDE.md (<long label>):` > 256 bytes is still detected.
        let long_label = "x".repeat(320);
        let long_hdr = format!("Contents of CLAUDE.md ({long_label}):\nPrivate rule line\n");
        assert!(
            find_next_standalone_contents_of_instruction_header(&long_hdr, 0).is_some(),
            "long parenthetical label after filename within 256 bytes must still match"
        );
        assert!(contains_instruction_injection_marker(&long_hdr));
        let mut scrubbed_fields = Vec::new();
        let (scrubbed_long, changed_long) =
            guard_scrub.scrub_prompt_string(&long_hdr, &mut scrubbed_fields);
        assert!(changed_long);
        assert!(!scrubbed_long.contains("Private rule line"));

        // [R8-SC-M6] Long nested path > 256 bytes IS now matched across the full header line,
        // whereas mid-sentence prose that is not line-anchored does NOT match.
        let deep_path = format!(
            "Contents of /Users/dev/{}/CLAUDE.md:\nSecret rule\n",
            "nested-workspace-dir/".repeat(16)
        );
        assert!(
            find_next_standalone_contents_of_instruction_header(&deep_path, 0).is_some(),
            "long nested path > 256 bytes must still match after R8-SC-M6"
        );
        let mid_sentence = "Please inspect the Contents of CLAUDE.md tomorrow.\n";
        assert!(
            find_next_standalone_contents_of_instruction_header(mid_sentence, 0).is_none(),
            "mid-sentence prose must not match standalone instruction header"
        );

        // 7. [R7-S-M3] Quoted local parts and Unicode domain labels in `find_email_spans`.
        for valid_email in [
            r#""alice.smith"@example.com"#,
            r#""alice \"boss\" smith"@example.com"#,
            r#""a@b"@example.com"#,
            "alice@münchen.de",
            "alice@пример.рф",
            r#""alice.smith"@münchen.de"#,
        ] {
            assert!(
                contains_email_address(valid_email),
                "must detect email {valid_email:?}"
            );
            let (red, did) = redact_emails(valid_email);
            assert!(did && red == "[redacted-email]", "got {red:?} for {valid_email:?}");
        }
        let (red_ctx, did_ctx) =
            redact_emails(r#"Contact "alice.smith"@münchen.de. Thanks!"#);
        assert!(did_ctx);
        assert_eq!(red_ctx, "Contact [redacted-email]. Thanks!");
        for non_email in [
            "bad@example.xn--",
            "bad@example.xn---foo",
            r#"{"x":"@example.com"}"#,
            r#"say "hi", "@example.com""#,
            r#""""@example.com"#,
        ] {
            assert!(
                !contains_email_address(non_email),
                "must NOT falsely match {non_email:?}"
            );
        }

        // 8. [R7-S-M4] Unsupported Content-Encoding error MUST NOT interpolate caller token.
        let ce_err = decode_request_body(b"{}", Some("canary-r7-secret-encoding"))
            .expect_err("unsupported Content-Encoding must fail closed");
        let ce_err_str = ce_err.to_string();
        assert!(
            ce_err_str.contains("Content-Encoding") && !ce_err_str.contains("canary-r7-secret"),
            "error must be fixed category without raw token: {ce_err_str:?}"
        );

        // 9. [R7-S-M10] `build_codex_command*` MUST pass `-s read-only` whenever `!allow_tools`,
        //    including interactive mode (`prompt: None`).
        let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        let interactive_ro = build_codex_command(
            &ws,
            "http://127.0.0.1:8444/v1",
            Some("gpt-6.2-astra"),
            None,
            &[],
        )
        .expect("interactive codex command");
        let interactive_args: Vec<String> = interactive_ro
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            !interactive_args.iter().any(|a| a == "exec"),
            "interactive mode should not pass exec: {interactive_args:?}"
        );
        assert!(
            interactive_args.windows(2).any(|w| w == ["-s", "read-only"]),
            "interactive codex with allow_tools=false MUST pass -s read-only: {interactive_args:?}"
        );
        let interactive_tools = build_codex_command_with_options(
            &ws,
            "http://127.0.0.1:8444/v1",
            Some("gpt-6.2-astra"),
            None,
            &[],
            true,
        )
        .expect("interactive codex with allow_tools=true");
        let tools_args: Vec<String> = interactive_tools
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            !tools_args.windows(2).any(|w| w == ["-s", "read-only"]),
            "allow_tools=true should not pass -s read-only: {tools_args:?}"
        );

        // 10. [R7-S-M11] Deeply nested workspace (> MAX_CACHED_CLEANUP_DIR_FDS = 64) cleans up
        //     completely with O(depth) shared component stack.
        #[cfg(unix)]
        {
            let deep_ws = CleanWorkspace::prepare_empty().expect("deep ws");
            let deep_root = deep_ws.root().to_path_buf();
            let mut cur = deep_ws.root().join("codex_home");
            fs::create_dir(&cur).unwrap();
            for i in 0..80 {
                cur = cur.join(format!("d{i}"));
                fs::create_dir(&cur).unwrap();
            }
            fs::write(cur.join("auth.json"), b"{\"token\":\"secret-deep\"}").unwrap();
            drop(deep_ws);
            assert!(
                !deep_root.exists(),
                "O(depth) cleanup stack must completely remove 80-deep workspace tree"
            );
        }
    }

    #[test]
    fn test_pass8_sandbox_hardening_regressions() {
        let secret = "canary-r8-secret";
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec![secret.to_string()]);
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_forbidden_literals(vec![secret.to_string()]);

        // 1. [R8-SC-M3] Distinct `StrictJsonParseError::LimitExceeded` hard-blocks in EVERY JSON
        //    audit path (headers, request head, JSON/SSE/NDJSON responses) instead of failing open.
        let deep_payload = format!(
            "{}\"can\\u0061ry-r8-secret\"{}",
            "[".repeat(140),
            "]".repeat(140)
        );
        assert!(matches!(
            parse_strict_json_str(&deep_payload),
            Err(StrictJsonParseError::LimitExceeded(_))
        ));
        assert!(matches!(
            parse_strict_json_str(r#"{"a":1,"a":2}"#),
            Err(StrictJsonParseError::DuplicateKey(_))
        ));
        assert!(matches!(
            parse_strict_json_str("not valid json"),
            Err(StrictJsonParseError::Syntax(_))
        ));

        // 1a. Ordinary JSON header exceeding nesting depth MUST fail closed in both
        //     `audit_request_head` and `sanitize_request_headers_strict`.
        let deep_hdrs = vec![("X-Deep-Json".to_string(), deep_payload.clone())];
        assert!(
            guard_scrub
                .audit_request_head("POST /v1/messages HTTP/1.1", &deep_hdrs)
                .is_err(),
            "audit_request_head (Scrub) must hard-block deep JSON LimitExceeded"
        );
        assert!(
            guard_block
                .audit_request_head("POST /v1/messages HTTP/1.1", &deep_hdrs)
                .is_err(),
            "audit_request_head (Block) must hard-block deep JSON LimitExceeded"
        );
        let mut deep_hdrs_mut = deep_hdrs.clone();
        let deep_hdr_err = guard_scrub
            .sanitize_request_headers_strict(&mut deep_hdrs_mut)
            .expect_err("sanitize_request_headers_strict must hard-block deep JSON LimitExceeded");
        assert!(
            deep_hdr_err.to_string().contains("header #1")
                && !deep_hdr_err.to_string().contains("x-deep-json"),
            "deep JSON header error must use header ordinal without raw header name: {deep_hdr_err}"
        );
        assert_eq!(deep_hdrs_mut[0].1, METADATA_HEADER_SCRUB_ERROR_SENTINEL);

        // 1b. Node-budget overflow (> MAX_JSON_NODES) also classifies as `LimitExceeded`.
        let mut wide_json = String::with_capacity((crate::policy::MAX_JSON_NODES + 8) * 2);
        wide_json.push('[');
        for i in 0..=crate::policy::MAX_JSON_NODES {
            if i > 0 {
                wide_json.push(',');
            }
            wide_json.push('0');
        }
        wide_json.push(']');
        assert!(matches!(
            parse_strict_json_str(&wide_json),
            Err(StrictJsonParseError::LimitExceeded(_))
        ));
        let w_wide_resp = guard_scrub.audit_response_for_receipt(wide_json.as_bytes(), &[]);
        assert!(
            w_wide_resp.iter().any(|w| w == "response_json_limit_exceeded"),
            "node-budget overflow in JSON response must emit response_json_limit_exceeded: {w_wide_resp:?}"
        );
        assert!(has_hard_fail_residual(&w_wide_resp));

        // 1c. Deep JSON in single JSON response, SSE `data:` event, and NDJSON line MUST emit
        //     `response_json_limit_exceeded` (hard-fail).
        let w_deep_json = guard_scrub.audit_response_for_receipt(deep_payload.as_bytes(), &[]);
        assert!(w_deep_json.iter().any(|w| w == "response_json_limit_exceeded"));
        let deep_sse = format!("data: {deep_payload}\n\n");
        let w_deep_sse = guard_scrub.audit_response_for_receipt(deep_sse.as_bytes(), &[]);
        assert!(
            w_deep_sse.iter().any(|w| w == "response_json_limit_exceeded"),
            "deep SSE JSON must emit response_json_limit_exceeded: {w_deep_sse:?}"
        );
        let deep_ndjson = format!("{{\"ok\":true}}\n{deep_payload}\n");
        let w_deep_ndjson = guard_scrub.audit_response_for_receipt(deep_ndjson.as_bytes(), &[]);
        assert!(
            w_deep_ndjson.iter().any(|w| w == "response_json_limit_exceeded"),
            "deep NDJSON line must emit response_json_limit_exceeded: {w_deep_ndjson:?}"
        );

        // 2. [R8-SC-M4] WHATWG SSE event boundaries: whitespace-only lines MUST NOT flush/reset
        //    an active SSE event, and SSE field names MUST be matched literally (`data`).
        let sse_ws_split_json =
            "data: {\n   \ndata: \"text\": \"can\\u0061ry-r8-secret\"\ndata: }\n\n";
        let w_ws_split = guard_scrub.audit_response_for_receipt(sse_ws_split_json.as_bytes(), &[]);
        assert!(
            w_ws_split.iter().any(|w| w == "forbidden_literal[user:0]"),
            "whitespace-only line inside SSE event must NOT split event before JSON decode: {w_ws_split:?}"
        );
        // 4100 `data:` lines separated by `"   "` (whitespace-only) with NO blank line MUST still
        // trigger `response_sse_event_over_budget`.
        let mut sse_ws_budget = String::new();
        for i in 0..4100 {
            if i == 2000 {
                sse_ws_budget.push_str("   \n");
            }
            sse_ws_budget.push_str("data: x\n");
        }
        sse_ws_budget.push('\n');
        let w_ws_budget = guard_scrub.audit_response_for_receipt(sse_ws_budget.as_bytes(), &[]);
        assert!(
            w_ws_budget.iter().any(|w| w == "response_sse_event_over_budget"),
            "whitespace-only line must NOT reset SSE event-line budget: {w_ws_budget:?}"
        );
        // Non-literal leading-whitespace `  data:` is an unknown SSE field per WHATWG and must
        // NOT count as a `data` field or flush an active event.
        let sse_comment_and_indented =
            "data: {\n: keepalive comment\n  data: ignored\ndata: \"k\":\"can\\u0061ry-r8-secret\"\ndata: }\n\n";
        let w_comment =
            guard_scrub.audit_response_for_receipt(sse_comment_and_indented.as_bytes(), &[]);
        assert!(
            w_comment.iter().any(|w| w == "forbidden_literal[user:0]"),
            "comments and unknown indented fields must keep SSE event intact: {w_comment:?}"
        );

        // 3. [R8-SC-M5] Arbitrary header name containing forbidden literal MUST NEVER appear in
        //    error strings or `sanitized` tags returned by `sanitize_request_headers_strict`.
        let mut leak_name_pii_hdr = vec![
            ("X-Normal".to_string(), "ok".to_string()),
            (
                format!("X-Meta-{secret}"),
                r#"{"tag":"can\u0061ry-r8-secret"}"#.to_string(),
            ),
        ];
        let err_pii = guard_scrub
            .sanitize_request_headers_strict(&mut leak_name_pii_hdr)
            .expect_err("must reject forbidden literal in JSON header");
        let err_pii_s = err_pii.to_string();
        assert!(
            err_pii_s.contains("header #2") && !err_pii_s.to_ascii_lowercase().contains(secret),
            "rejected PII JSON header error must not leak arbitrary header name: {err_pii_s}"
        );

        let mut leak_name_dup_hdr = vec![(
            format!("X-Dup-{secret}"),
            r#"{"a":1,"a":2}"#.to_string(),
        )];
        let err_dup = guard_scrub
            .sanitize_request_headers_strict(&mut leak_name_dup_hdr)
            .expect_err("must reject duplicate key in JSON header");
        let err_dup_s = err_dup.to_string();
        assert!(
            err_dup_s.contains("header #1") && !err_dup_s.to_ascii_lowercase().contains(secret),
            "rejected duplicate-key JSON header error must not leak arbitrary header name: {err_dup_s}"
        );

        let mut leak_name_scrubbed_hdr = vec![(
            format!("X-Scrub-{secret}"),
            r#"{"device_id":"real-device-123"}"#.to_string(),
        )];
        let scrubbed_tags = guard_scrub
            .sanitize_request_headers_strict(&mut leak_name_scrubbed_hdr)
            .expect("scrubbing device_id in arbitrary JSON header succeeds");
        assert!(
            scrubbed_tags.iter().all(|t| !t.to_ascii_lowercase().contains(secret))
                && scrubbed_tags.contains(&"json_header#1".to_string()),
            "sanitized tags must not echo arbitrary header names: {scrubbed_tags:?}"
        );

        // 4. [R8-SC-M6] Long (>256-byte) nested project paths in standalone `Contents of ...`
        //    instruction headers MUST be caught by both the residual audit and the scrubber.
        let deep_path = format!("/workspace/{}CLAUDE.md", "nested_project_dir/".repeat(20));
        assert!(deep_path.len() > 300);
        let long_inst_text = format!(
            "Contents of {deep_path} (user's private global instructions):\n\nSecret personal workflow rule.\n\n<user_query>\nReal question."
        );
        assert!(
            find_next_standalone_contents_of_instruction_header(&long_inst_text, 0).is_some(),
            "long nested path (>300 B) must match standalone instruction header"
        );
        assert!(
            contains_instruction_injection_marker(&long_inst_text),
            "residual audit must detect instruction header with >256-byte path"
        );
        let mut scrubbed_inst_fields = Vec::new();
        let (scrubbed_long, changed_long) =
            scrub_standalone_contents_of_instructions(&long_inst_text, &mut scrubbed_inst_fields);
        assert!(changed_long);
        assert!(!scrubbed_long.contains("Secret personal workflow rule"));
        assert!(scrubbed_long.contains("Real question."));

        // 5. [R8-SC-M7] Full RFC 5321 §4.1.2 SMTP local-part grammar (punctuation-only quoted
        //    mailboxes AND full unquoted `atext` punctuation including apostrophes).
        for rfc5321_email in [
            r#""..."@example.com"#,
            r#""!"@example.com"#,
            r#""!#$%"@example.com"#,
            r#"" "@example.com"#,
            "o'connor@example.com",
            "first.o'connor+tag!#$%&'*+-/=?^_`{|}~@example.com",
        ] {
            assert!(
                contains_email_address(rfc5321_email),
                "must detect RFC 5321 email {rfc5321_email:?}"
            );
            let (red, did) = redact_emails(rfc5321_email);
            assert_eq!(
                (did, red.as_str()),
                (true, "[redacted-email]"),
                "full RFC 5321 local-part must be redacted with zero leftover prefix for {rfc5321_email:?}"
            );
        }
        let (red_sentence, did_sentence) =
            redact_emails("Contact o'connor@example.com or \"...\"@example.com today.");
        assert!(did_sentence);
        assert_eq!(
            red_sentence,
            "Contact [redacted-email] or [redacted-email] today."
        );
        let long_url_with_email = format!(
            "POST /{}/items?email=alice@example.com HTTP/1.1",
            "segment".repeat(12)
        );
        assert!(
            contains_email_address(&long_url_with_email),
            "email in >64-char URL query must still be detected"
        );
        for non_email in [
            r#"{"x":"@example.com"}"#,
            r#"say "hi", "@example.com""#,
            r#""""@example.com"#,
            r#"["", "@example.com"]"#,
        ] {
            assert!(
                !contains_email_address(non_email),
                "must NOT falsely match non-email {non_email:?}"
            );
        }

        // 6. [R8-SC-M8] Linux mount-safe cleanup probe viability predicate fails closed when
        //    neither `openat2` nor matching `STATX_MNT_ID` is available.
        assert!(linux_cleanup_probe_viable(true, None, None, true));
        assert!(linux_cleanup_probe_viable(false, Some(42), Some(42), false));
        assert!(!linux_cleanup_probe_viable(false, None, Some(42), false));
        assert!(!linux_cleanup_probe_viable(false, Some(42), None, false));
        assert!(!linux_cleanup_probe_viable(false, None, None, false));
        assert!(!linux_cleanup_probe_viable(false, Some(42), Some(99), false));
        assert!(!linux_cleanup_probe_viable(false, Some(42), Some(42), true));

        // 7. [R8-SC-M9] Bounded-batch directory enumeration caps each `readdir` pass and cleanly
        //    tears down wide directories (> 2x CLEANUP_DIR_BATCH_SIZE files + subdirs).
        #[cfg(unix)]
        {
            let wide_ws = CleanWorkspace::prepare_empty().expect("wide ws");
            let wide_root = wide_ws.root().to_path_buf();
            let wide_dir = wide_ws.root().join("wide_work");
            fs::create_dir(&wide_dir).unwrap();
            for i in 0..(CLEANUP_DIR_BATCH_SIZE * 2 + 37) {
                fs::write(wide_dir.join(format!("f_{i:04}.tmp")), b"data").unwrap();
            }
            for i in 0..(CLEANUP_DIR_BATCH_SIZE + 25) {
                let sd = wide_dir.join(format!("d_{i:04}"));
                fs::create_dir(&sd).unwrap();
                fs::write(sd.join("leaf"), b"x").unwrap();
            }
            // Verify `list_dir_entries_batch_at` strictly respects `max_entries` and `skip_names`.
            let dir_file = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&wide_dir)
                .unwrap();
            let mut skip = HashSet::new();
            let (batch1, more1) = list_dir_entries_batch_at(dir_file.as_raw_fd(), &skip, 32)
                .expect("bounded batch read");
            assert_eq!(batch1.len(), 32);
            assert!(more1);
            skip.extend(batch1.iter().cloned());
            let (batch2, more2) = list_dir_entries_batch_at(dir_file.as_raw_fd(), &skip, 32)
                .expect("second bounded batch read skipping first batch");
            assert_eq!(batch2.len(), 32);
            assert!(more2);
            assert!(batch2.iter().all(|name| !skip.contains(name)));
            drop(dir_file);

            drop(wide_ws);
            assert!(
                !wide_root.exists(),
                "bounded-batch cleanup must completely remove wide workspace directory"
            );
        }
    }

    #[test]
    fn test_r9_sandbox_hardening_fixes() {
        // 1. [R9-SC-H2] Separate SSE and NDJSON delta reconstruction buffers so an injected
        //    standalone JSON line between genuine SSE events can NEVER break up or conceal a
        //    forbidden literal spanning two genuine SSE deltas (and vice versa).
        let guard = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec!["canary-r9-split-literal".to_string()]);
        let sse_with_injected_ndjson = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"canary-r9-\"}}]}\n",
            "\n",
            "{\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NOISE-INJECTED\"}}]}\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"split-literal\"}}]}\n",
            "\n"
        );
        let w_sse_sep = guard.audit_response_for_receipt(sse_with_injected_ndjson.as_bytes(), &[]);
        assert!(
            w_sse_sep.iter().any(|w| w == "forbidden_literal[user:0]"),
            "standalone NDJSON line between SSE events must NOT break up SSE delta reconstruction: {w_sse_sep:?}"
        );
        let ndjson_with_injected_sse = concat!(
            "{\"choices\":[{\"index\":0,\"delta\":{\"content\":\"canary-r9-\"}}]}\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"SSE-NOISE\"}}]}\n",
            "\n",
            "{\"choices\":[{\"index\":0,\"delta\":{\"content\":\"split-literal\"}}]}\n"
        );
        let w_ndjson_sep =
            guard.audit_response_for_receipt(ndjson_with_injected_sse.as_bytes(), &[]);
        assert!(
            w_ndjson_sep
                .iter()
                .any(|w| w == "forbidden_literal[user:0]"),
            "interleaved SSE data event must NOT break up NDJSON delta reconstruction: {w_ndjson_sep:?}"
        );

        // 2. [R9-SC-H3] Typed credential slices distinguish request `Cookie` (where a later
        //    cookie named `Path` carries a real secret!) from response `Set-Cookie` attributes,
        //    including when split across streamed SSE deltas and echoed case-insensitively.
        let guard_off = PiiGuard::new(PiiMode::Off);
        let req_cookie_secret = crate::http::TypedSecretSlice {
            header_name: "cookie",
            value: b"sid=short; Path=SuperSecretCookie99",
        };
        let sse_split_path_cookie = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"prefix SuperSecret\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Cookie99 suffix\"}}]}\n\n"
        );
        let hits_req_cookie = guard_off.audit_response_for_receipt_with_typed_secrets(
            sse_split_path_cookie.as_bytes(),
            &[],
            &[req_cookie_secret],
        );
        assert!(
            hits_req_cookie
                .iter()
                .any(|w| w.starts_with("secret:turn_credential:")),
            "typed request Cookie named Path split across SSE deltas MUST be detected: {hits_req_cookie:?}"
        );
        // Case-insensitive echo of request Cookie named `Path` must also be caught.
        let sse_split_path_cookie_ci = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"supersecret\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"cookie99\"}}]}\n\n"
        );
        let hits_req_cookie_ci = guard_off.audit_response_for_receipt_with_typed_secrets(
            sse_split_path_cookie_ci.as_bytes(),
            &[],
            &[req_cookie_secret],
        );
        assert!(
            hits_req_cookie_ci
                .iter()
                .any(|w| w.starts_with("secret:turn_credential:")),
            "case-insensitive echo of request Cookie named Path MUST be detected: {hits_req_cookie_ci:?}"
        );
        // Conversely, a response `Set-Cookie` `Path=` attribute must NOT false-positive on
        // benign path text, while its actual cookie value IS detected!
        let resp_set_cookie = crate::http::TypedSecretSlice {
            header_name: "set-cookie",
            value: b"session=RealSetCookieVal88; Path=/v1/messages/longpath; HttpOnly",
        };
        let benign_path_sse =
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"endpoint /v1/messages/longpath ok\"}}]}\n\n";
        let hits_set_cookie_attr = guard_off.audit_response_for_receipt_with_typed_secrets(
            benign_path_sse.as_bytes(),
            &[],
            &[resp_set_cookie],
        );
        assert!(
            hits_set_cookie_attr.is_empty(),
            "response Set-Cookie Path attribute must NOT false-positive: {hits_set_cookie_attr:?}"
        );
        let leaked_set_cookie_sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"RealSet\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"CookieVal88\"}}]}\n\n"
        );
        let hits_set_cookie_val = guard_off.audit_response_for_receipt_with_typed_secrets(
            leaked_set_cookie_sse.as_bytes(),
            &[],
            &[resp_set_cookie],
        );
        assert!(
            hits_set_cookie_val
                .iter()
                .any(|w| w.starts_with("secret:turn_credential:")),
            "response Set-Cookie primary value split across SSE deltas MUST be detected: {hits_set_cookie_val:?}"
        );

        // 3. [R9-SC-M1] Nested stringified JSON exceeding `MAX_STRINGIFIED_JSON_DEPTH` MUST
        //    hard-block in request audit, response audit, AND metadata scrubbing (never silently
        //    falling back to escaped-text scanning), while plain non-JSON prose at the cap does not.
        let mut nested = r#"{"hidden":"can\u0061ry-r9-split-literal"}"#.to_string();
        for _ in 0..MAX_STRINGIFIED_JSON_DEPTH {
            nested = serde_json::json!({"wrap": nested}).to_string();
        }
        let req_over_cap = serde_json::json!({"messages": [{"role": "user", "content": nested}]}).to_string();
        let req_audit_warnings = guard.audit_for_residual_pii(&req_over_cap);
        assert!(
            req_audit_warnings.iter().any(|w| w == "json_limit_exceeded"),
            "stringified JSON container remaining at depth cap MUST emit json_limit_exceeded: {req_audit_warnings:?}"
        );
        let resp_over_cap = serde_json::json!({"text": nested}).to_string();
        let resp_audit_warnings = guard.audit_response_for_receipt(resp_over_cap.as_bytes(), &[]);
        assert!(
            resp_audit_warnings
                .iter()
                .any(|w| w == "response_json_limit_exceeded"),
            "response stringified JSON container at depth cap MUST emit response_json_limit_exceeded: {resp_audit_warnings:?}"
        );
        let meta_over_cap = serde_json::json!({"metadata": {"blob": nested}}).to_string();
        assert!(
            guard
                .sanitize_request_body(meta_over_cap.as_bytes(), None)
                .is_err(),
            "scrub_json_value MUST fail closed on nested metadata JSON exceeding stringified depth cap"
        );
        // Plain prose starting with `[` inside depth == MAX_STRINGIFIED_JSON_DEPTH must NOT false-positive.
        let mut nested_prose = serde_json::json!({"note": "[status] all clear"}).to_string();
        for _ in 1..MAX_STRINGIFIED_JSON_DEPTH {
            nested_prose = serde_json::json!({"wrap": nested_prose}).to_string();
        }
        let benign_resp = serde_json::json!({"text": nested_prose}).to_string();
        let benign_warnings = guard.audit_response_for_receipt(benign_resp.as_bytes(), &[]);
        assert!(
            benign_warnings.is_empty(),
            "non-JSON prose starting with '[' at depth cap must NOT false-positive: {benign_warnings:?}"
        );

        // 4. [R9-SC-M2] RFC 5321 empty quoted local-part (`""@example.com`), RFC 6531 SMTPUTF8
        //    combining marks immediately before `@`, and 64-octet local-part limit.
        for valid_addr in [
            r#"""@example.com"#,
            "e\u{0301}@example.com",
            "jose\u{0301}@example.com",
            "u\u{0308}ser@example.com",
            "\u{0915}\u{093E}@example.com",
        ] {
            assert!(
                contains_email_address(valid_addr),
                "must detect RFC 5321/6531 address {valid_addr:?}"
            );
            let (redacted, changed) = redact_emails(valid_addr);
            assert_eq!(
                (changed, redacted.as_str()),
                (true, "[redacted-email]"),
                "must redact full RFC 5321/6531 address {valid_addr:?}"
            );
        }
        let (ctx_redacted, ctx_changed) =
            redact_emails("Send to \"\"@example.com and jose\u{0301}@example.com today.");
        assert!(ctx_changed);
        assert_eq!(
            ctx_redacted,
            "Send to [redacted-email] and [redacted-email] today."
        );
        let exact_64_octets = format!("{}@example.com", "é".repeat(32)); // 32 * 2 = 64 UTF-8 octets
        assert!(
            contains_email_address(&exact_64_octets),
            "64-octet UTF-8 local-part must be accepted"
        );
        let over_64_octets = format!("{}@example.com", "é".repeat(33)); // 33 * 2 = 66 UTF-8 octets
        assert!(
            !contains_email_address(&over_64_octets),
            "66-octet UTF-8 local-part (> 64 octets) must be rejected"
        );

        // 5. [R9-SC-M8] Do NOT stage empty `.credentials.json` when source lacks usable
        //    `claudeAiOauth`, preserving `ANTHROPIC_API_KEY` usability in `build_claude_command`.
        for empty_src_json in [
            r#"{}"#,
            r#"{"mcpOAuth":{"github":{"accessToken":"gho_secret"}}}"#,
            r#"{"claudeAiOauth":{}}"#,
            r#"{"claudeAiOauth":null}"#,
            r#"{"claudeAiOauth":{"accessToken":"   ","expiresAt":12345}}"#,
        ] {
            let mock_dir = make_mock_dir("r9-claude-empty-oauth");
            fs::write(mock_dir.join(".credentials.json"), empty_src_json).unwrap();
            let ws = CleanWorkspace::prepare_claude_inner(Some(&mock_dir), true)
                .expect("prepare_claude_inner with empty oauth");
            let claude_home = ws.claude_home().expect("isolated claude_home");
            assert!(
                !claude_home.join(".credentials.json").exists(),
                "must NOT stage empty .credentials.json for source {empty_src_json}"
            );
            assert!(
                claude_home.join(".claude.json").is_file(),
                "isolated .claude.json must still be staged"
            );
            let cmd = build_claude_command_with_options_inner(
                &ws,
                "http://127.0.0.1:8443",
                None,
                Some("hi"),
                &[],
                CommandRunOptions::default(),
                true,
            )
            .expect("build_claude_command_with_options_inner");
            let cstd = cmd.as_std();
            assert!(
                cstd.get_envs()
                    .any(|(k, v)| k == "CLAUDE_CONFIG_DIR" && v == Some(claude_home.as_os_str())),
                "CLAUDE_CONFIG_DIR must point to isolated claude_home"
            );
            drop(ws);
            let _ = fs::remove_dir_all(&mock_dir);
        }
        // Usable `claudeAiOauth` MUST still be staged cleanly.
        {
            let mock_dir = make_mock_dir("r9-claude-real-oauth");
            fs::write(
                mock_dir.join(".credentials.json"),
                r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat-usable-999"},"mcpOAuth":{"gh":{"accessToken":"drop-me"}}}"#,
            )
            .unwrap();
            let ws = CleanWorkspace::prepare_claude_inner(Some(&mock_dir), true)
                .expect("prepare_claude_inner with usable oauth");
            let staged_path = ws.claude_home().unwrap().join(".credentials.json");
            assert!(
                staged_path.is_file(),
                "usable claudeAiOauth MUST stage .credentials.json"
            );
            let staged_text = fs::read_to_string(&staged_path).unwrap();
            assert!(staged_text.contains("sk-ant-oat-usable-999"));
            assert!(!staged_text.contains("mcpOAuth"));
            drop(ws);
            let _ = fs::remove_dir_all(&mock_dir);
        }

        // 6. [R9-SC-L1] Linux `openat2` `EPERM` (seccomp filter) fallback probe selects
        //    `OpenatWithStatxFallback` iff `statx(STATX_MNT_ID)` confirms same mount and non-root.
        #[cfg(unix)]
        {
            assert_eq!(
                select_linux_cleanup_strategy(None, None, None, true),
                Ok(LinuxOpenStrategy::Openat2)
            );
            assert_eq!(
                select_linux_cleanup_strategy(Some(libc::EPERM), Some(77), Some(77), false),
                Ok(LinuxOpenStrategy::OpenatWithStatxFallback)
            );
            assert_eq!(
                select_linux_cleanup_strategy(Some(libc::ENOSYS), Some(77), Some(77), false),
                Ok(LinuxOpenStrategy::OpenatWithStatxFallback)
            );
            assert_eq!(
                select_linux_cleanup_strategy(Some(libc::EPERM), None, Some(77), false),
                Err(libc::EXDEV)
            );
            assert_eq!(
                select_linux_cleanup_strategy(Some(libc::EPERM), Some(77), Some(99), false),
                Err(libc::EXDEV)
            );
            assert_eq!(
                select_linux_cleanup_strategy(Some(libc::EPERM), Some(77), Some(77), true),
                Err(libc::EXDEV)
            );
            assert_eq!(
                select_linux_cleanup_strategy(Some(libc::EACCES), Some(77), Some(77), false),
                Err(libc::EACCES)
            );
        }
    }

    #[test]
    fn test_r10_sandbox_hardening_fixes() {
        // 1. [R10-SC-M5] `claude_oauth_value_has_usable_auth` requires a non-blank supported
        //    OAuth token string field inside `claudeAiOauth`, rejecting scopes-only or
        //    metadata-only records, and `prepare_claude_inner` falls through cleanly to
        //    Keychain / `ANTHROPIC_API_KEY` when nothing is staged.
        for unusable_json in [
            r#"{"scopes":["user:inference"]}"#,
            r#"{"subscriptionType":"max","expiresAt":1700000000}"#,
            r#"{"accessToken":"   ","scopes":["user:inference"]}"#,
            r#"{"accessToken":{"nested":"not-a-string"}}"#,
            r#"["raw-array-string"]"#,
            r#""raw-top-level-string""#,
            r#"{}"#,
        ] {
            let v: Value = serde_json::from_str(unusable_json).unwrap();
            assert!(
                !claude_oauth_value_has_usable_auth(&v),
                "must reject unusable claudeAiOauth value {unusable_json}"
            );
        }
        for field in CLAUDE_OAUTH_TOKEN_FIELDS {
            let tok = concat!("tok_", "r10_usable_999");
            let mut map = serde_json::Map::new();
            map.insert((*field).to_string(), Value::String(tok.to_string()));
            let v = Value::Object(map);
            assert!(
                claude_oauth_value_has_usable_auth(&v),
                "must accept supported OAuth token field {field:?}"
            );
        }

        {
            let mock_dir = make_mock_dir("r10-claude-scopes-only");
            fs::write(
                mock_dir.join(".credentials.json"),
                r#"{"claudeAiOauth":{"scopes":["user:inference"],"subscriptionType":"max"}}"#,
            )
            .unwrap();

            // With ANTHROPIC_API_KEY present: isolate claude_home WITHOUT staging `.credentials.json`
            // so `build_claude_command_with_options_inner` forwards `ANTHROPIC_API_KEY`.
            let ws_api = CleanWorkspace::prepare_claude_inner(Some(&mock_dir), true)
                .expect("prepare_claude_inner scopes-only with api key");
            let api_claude_home = ws_api.claude_home().expect("isolated claude_home");
            assert!(ws_api.is_claude_isolated());
            assert!(
                !api_claude_home.join(".credentials.json").exists(),
                "scopes-only claudeAiOauth MUST NOT stage .credentials.json"
            );
            assert!(api_claude_home.join(".claude.json").is_file());

            // Without ANTHROPIC_API_KEY: macOS falls through cleanly to Keychain mode
            // (`!is_claude_isolated()` and `claude_home == Some(mock_dir)`), while non-macOS
            // stays isolated without staging `.credentials.json`.
            let ws_no_key = CleanWorkspace::prepare_claude_inner(Some(&mock_dir), false)
                .expect("prepare_claude_inner scopes-only without api key");
            #[cfg(target_os = "macos")]
            {
                assert!(
                    !ws_no_key.is_claude_isolated(),
                    "macOS with unusable .credentials.json and no API key MUST fall through to Keychain"
                );
                assert_eq!(ws_no_key.claude_home(), Some(mock_dir.as_path()));
                assert!(
                    !ws_no_key.root().join("claude_home").exists(),
                    "unused empty isolated claude_home should be cleaned up on Keychain fallthrough"
                );
            }
            #[cfg(not(target_os = "macos"))]
            {
                assert!(ws_no_key.is_claude_isolated());
                assert!(
                    !ws_no_key
                        .claude_home()
                        .unwrap()
                        .join(".credentials.json")
                        .exists()
                );
            }

            drop(ws_api);
            drop(ws_no_key);
            let _ = fs::remove_dir_all(&mock_dir);
        }

        // 2. [R10-SC-M6] IDNA-aware domain label scanning & TLD validation accepts Unicode
        //    combining marks (including Devanagari virama `U+094D`, Tamil pulli `U+0BCD`, and
        //    NFD diacritics) in BOTH host labels and IDN TLDs, while stopping before prose
        //    punctuation and rejecting labels beginning with a combining mark.
        for idna_email in [
            "alice@\u{0926}\u{093F}\u{0932}\u{094D}\u{0932}\u{0940}.\u{092D}\u{093E}\u{0930}\u{0924}", // alice@दिल्ली.भारत
            "alice@\u{0909}\u{0926}\u{093E}\u{0939}\u{0930}\u{0923}.\u{0938}\u{0902}\u{0938}\u{094D}\u{0925}\u{093E}\u{0928}", // alice@उदाहरण.संस्थान (virama in TLD!)
            "alice@example.\u{0B87}\u{0BA8}\u{0BCD}\u{0BA4}\u{0BBF}\u{0BAF}\u{0BBE}", // Tamil pulli U+0BCD in TLD
            "alice@mu\u{0308}nchen.de", // NFD combining diaeresis
        ] {
            assert!(
                contains_email_address(idna_email),
                "IDNA email {idna_email:?} MUST be detected"
            );
            let (red, changed) = redact_emails(idna_email);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "full IDNA email {idna_email:?} MUST be redacted cleanly"
            );
        }
        // Prose punctuation following an IDNA or ASCII domain must NOT be consumed.
        let (cjk_red, cjk_changed) = redact_emails(
            "联系 alice@\u{0926}\u{093F}\u{0932}\u{094D}\u{0932}\u{0940}.\u{092D}\u{093E}\u{0930}\u{0924}。谢谢",
        );
        assert!(cjk_changed);
        assert_eq!(cjk_red, "联系 [redacted-email]。谢谢");
        let (quote_red, quote_changed) = redact_emails("“alice@example.com”");
        assert!(quote_changed);
        assert_eq!(quote_red, "“[redacted-email]”");

        // Request-header audit MUST catch Devanagari virama domain emails!
        let guard_block = PiiGuard::new(PiiMode::Block);
        let idna_hdr = vec![(
            "X-Contact".to_string(),
            "alice@\u{0926}\u{093F}\u{0932}\u{094D}\u{0932}\u{0940}.\u{092D}\u{093E}\u{0930}\u{0924}"
                .to_string(),
        )];
        assert!(
            guard_block
                .audit_request_head("POST /v1/messages HTTP/1.1", &idna_hdr)
                .is_err(),
            "PiiGuard::audit_request_head MUST block Devanagari virama domain email"
        );

        // RFC 5891 §4.2.3.2: domain labels beginning with a combining mark MUST be rejected.
        for bad_idna in [
            "alice@\u{094D}delhi.com",
            "alice@delhi.\u{094D}\u{092D}\u{093E}\u{0930}\u{0924}",
        ] {
            assert!(
                !contains_email_address(bad_idna),
                "domain label starting with combining mark MUST be rejected: {bad_idna:?}"
            );
        }

        // 3. [R10-SC-L1] RFC 5321 §4.5.3.1.1 64-octet total quoted local-part limit (including
        //    surrounding quotes and escape backslashes).
        let quoted_exact_64 = format!("\"{}\"@example.com", "a".repeat(62));
        assert_eq!(quoted_exact_64.find('@'), Some(64));
        assert!(
            contains_email_address(&quoted_exact_64),
            "64-octet quoted local-part (62 inner + 2 quotes) MUST be accepted"
        );
        let quoted_65 = format!("\"{}\"@example.com", "a".repeat(63));
        assert!(
            !contains_email_address(&quoted_65),
            "65-octet quoted local-part (63 inner + 2 quotes) MUST be rejected"
        );
        let quoted_66 = format!("\"{}\"@example.com", "a".repeat(64));
        assert!(
            !contains_email_address(&quoted_66),
            "66-octet quoted local-part (64 inner + 2 quotes) MUST be rejected"
        );
        let quoted_escaped_64 = format!("\"{}\"@example.com", r#"\""#.repeat(31));
        assert_eq!(quoted_escaped_64.find('@'), Some(64));
        assert!(
            contains_email_address(&quoted_escaped_64),
            "64-octet escaped quoted local-part MUST be accepted"
        );
        let quoted_escaped_66 = format!("\"{}\"@example.com", r#"\""#.repeat(32));
        assert!(
            !contains_email_address(&quoted_escaped_66),
            "66-octet escaped quoted local-part MUST be rejected"
        );
    }

    #[test]
    fn test_r11_m8_bracketed_ipv4_and_ipv6_mailbox_address_literals() {
        // Valid RFC 5321 §4.1.3 bracketed IPv4 (including zero-padded 1..=3 digit decimal octets,
        // `[R12-SC-M4]`) and IPv6 address literals MUST be detected and redacted.
        for valid in [
            "user@[127.0.0.1]",
            "user@[01.2.3.4]",
            "user@[127.000.000.001]",
            "alice.smith@[192.0.2.1]",
            "\"quoted user\"@[127.0.0.1]",
            "user@[IPv6:2001:db8::1]",
            "user@[ipv6:::1]",
            "user@[IPV6:::ffff:192.0.2.128]",
        ] {
            assert!(
                contains_email_address(valid),
                "bracketed address literal {valid:?} MUST be detected"
            );
            let (red, changed) = redact_emails(valid);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "bracketed address literal {valid:?} MUST redact cleanly"
            );
        }

        // Trailing sentence punctuation after `]` must stay intact.
        let (sent_red, sent_changed) =
            redact_emails("Notify user@[127.0.0.1] and ops@[IPv6:2001:db8::1].");
        assert!(sent_changed);
        assert_eq!(sent_red, "Notify [redacted-email] and [redacted-email].");

        // Percent-encoded bracketed literals MUST also be detected.
        assert!(contains_email_address_or_percent_decoded(
            "user%40%5B127.0.0.1%5D"
        ));
        assert!(contains_email_address_or_percent_decoded(
            "user%40%5BIPv6%3A2001%3Adb8%3A%3A1%5D"
        ));

        // End-to-end PiiGuard request-head & body Scrub/Block coverage.
        let guard_block = PiiGuard::new(PiiMode::Block);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        for addr in ["user@[127.0.0.1]", "user@[IPv6:2001:db8::1]"] {
            assert!(
                guard_block
                    .audit_request_head(
                        "POST /v1/messages HTTP/1.1",
                        &[("X-Contact".to_string(), addr.to_string())],
                    )
                    .is_err(),
                "Block mode audit_request_head MUST reject {addr:?}"
            );
            let payload = serde_json::json!({
                "model": "claude-opus-4-6",
                "metadata": { "user_id": format!("acct {addr}") },
                "system": format!("<system-reminder>Contact {addr}</system-reminder>\nhello")
            });
            let body = serde_json::to_vec(&payload).unwrap();
            assert!(
                guard_block.sanitize_request_body(&body, None).is_err(),
                "Block mode sanitize_request_body MUST reject {addr:?}"
            );
            let (scrubbed_bytes, _, report) = guard_scrub
                .sanitize_request_body(&body, None)
                .expect("Scrub mode should redact bracketed address literal cleanly");
            assert!(report.remaining_warnings.is_empty());
            let scrubbed_text = String::from_utf8(scrubbed_bytes).unwrap();
            assert!(
                !scrubbed_text.contains(addr),
                "Scrubbed body must not contain raw {addr:?}: {scrubbed_text}"
            );
        }

        // Malformed/non-IP bracketed expressions MUST NOT falsely match.
        let oversized_bracket = format!("user@[{}]", "a".repeat(300));
        for invalid in [
            "user@[foo]",
            "user@[999.999.999.999]",
            "user@[256.0.0.1]",
            "user@[0001.2.3.4]",
            "user@[1.2.3]",
            "user@[]",
            "user@[127.0.0.1",
            "user@[2001:db8::1]",
            "user@[IPv6:]",
            "user@[IPv6:not-an-ip]",
            "user@[127.0.0.1 ]",
            "user@[[127.0.0.1]]",
            oversized_bracket.as_str(),
        ] {
            assert!(
                !contains_email_address(invalid),
                "invalid bracketed literal {invalid:?} MUST NOT match"
            );
        }
    }

    #[test]
    fn test_r11_m9_unicode_case_folding_for_forbid_pii() {
        // Direct Unicode full case folding (C+F) checks.
        assert_eq!(unicode_case_fold("ß"), "ss");
        assert_eq!(unicode_case_fold("ẞ"), "ss");
        assert_eq!(unicode_case_fold("SS"), "ss");
        assert_eq!(unicode_case_fold("ſ"), "s");
        assert_eq!(unicode_case_fold("İ"), "i\u{0307}");
        assert_eq!(unicode_case_fold("ı"), "ı");
        assert_ne!(unicode_case_fold("ı"), unicode_case_fold("i"));
        assert_eq!(unicode_case_fold("ς"), "σ");
        assert_eq!(unicode_case_fold("Σ"), "σ");
        assert_eq!(unicode_case_fold("µ"), "μ");
        assert_eq!(unicode_case_fold("ŉ"), "\u{02BC}n");
        assert_eq!(unicode_case_fold("ǰ"), "j\u{030C}");
        assert_eq!(unicode_case_fold("ﬀﬁﬂﬃﬄﬅﬆ"), "fffiflffifflstst");

        // `--forbid-pii` with `straße` MUST catch `STRASSE`, `STRAẞE`, `Straße`, and `%C3%9F`
        // across request residual checks, request bodies, request heads, and response receipts.
        let guard_block = PiiGuard::new(PiiMode::Block)
            .with_forbidden_literals(vec![
                "straße".to_string(),
                "file-secret".to_string(),
                "οδος".to_string(),
            ]);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub)
            .with_forbidden_literals(vec![
                "straße".to_string(),
                "file-secret".to_string(),
                "οδος".to_string(),
            ]);

        for (variant, expected_tag) in [
            ("STRASSE", "forbidden_literal[user:0]"),
            ("STRA\u{1E9E}E", "forbidden_literal[user:0]"),
            ("Stra\u{00DF}e", "forbidden_literal[user:0]"),
            ("STRA%C3%9FE", "forbidden_literal[user:0]"),
            ("\u{FB01}le-secret", "forbidden_literal[user:1]"),
            (
                "\u{039F}\u{0394}\u{039F}\u{03A3}\u{03A7}",
                "forbidden_literal[user:2]",
            ), // ΟΔΟΣΧ (final vs medial sigma)
        ] {
            let req_warnings = guard_block.audit_for_residual_pii(variant);
            assert!(
                req_warnings.iter().any(|w| w == expected_tag),
                "audit_for_residual_pii must match {variant:?} -> {expected_tag}, got {req_warnings:?}"
            );

            let resp_warnings = guard_block.audit_response_for_receipt(variant.as_bytes(), &[]);
            assert!(
                resp_warnings.iter().any(|w| w == expected_tag),
                "audit_response_for_receipt must match {variant:?} -> {expected_tag}, got {resp_warnings:?}"
            );

            let body = serde_json::to_vec(&serde_json::json!({
                "model": "claude-opus-4-6",
                "messages": [{"role": "user", "content": format!("token {variant}")}]
            }))
            .unwrap();
            assert!(
                guard_block.sanitize_request_body(&body, None).is_err(),
                "Block mode must reject case-folded variant {variant:?}"
            );
            assert!(
                guard_scrub.sanitize_request_body(&body, None).is_err(),
                "Scrub mode must fail-closed on forbidden literal variant {variant:?}"
            );
        }

        // Reverse direction: uppercase configured literal `STRASSE` MUST catch `straße` & `straẞe`.
        let rev_guard = PiiGuard::new(PiiMode::Block)
            .with_forbidden_literals(vec!["STRASSE".to_string()]);
        for lower_variant in ["straße", "stra\u{1E9E}e"] {
            assert!(
                rev_guard
                    .audit_for_residual_pii(lower_variant)
                    .iter()
                    .any(|w| w == "forbidden_literal[user:0]"),
                "uppercase STRASSE must match {lower_variant:?}"
            );
            assert!(
                rev_guard
                    .audit_response_for_receipt(lower_variant.as_bytes(), &[])
                    .iter()
                    .any(|w| w == "forbidden_literal[user:0]"),
                "response check for STRASSE must match {lower_variant:?}"
            );
        }

        // Dotless `ı` remains distinct from ASCII `i` per Unicode CaseFolding.txt.
        let dotless_guard = PiiGuard::new(PiiMode::Block)
            .with_forbidden_literals(vec!["\u{0131}sland".to_string()]);
        assert!(dotless_guard.audit_for_residual_pii("island").is_empty());
        assert!(
            dotless_guard
                .audit_for_residual_pii("\u{0131}SLAND")
                .iter()
                .any(|w| w == "forbidden_literal[user:0]")
        );
    }

    #[test]
    fn test_r11_m10_validate_extra_args_redacts_inline_option_values() {
        let canary = "inline-secret-value-r11-m10";
        let cases: &[(&str, Vec<String>, Option<&str>)] = &[
            (
                "claude",
                vec![format!(
                    "--mcp-config={{\"mcpServers\":{{\"s\":{{\"env\":{{\"K\":\"{canary}\"}}}}}}}}"
                )],
                Some("--mcp-config"),
            ),
            (
                "claude",
                vec![format!("--settings={{\"apiKey\":\"{canary}\"}}")],
                Some("--settings"),
            ),
            ("claude", vec![format!("-r{canary}")], Some("-r")),
            (
                "claude",
                vec![format!("--unknown-flag={canary}")],
                Some("--unknown-flag"),
            ),
            (
                "claude",
                vec![format!("--model=-{canary}")],
                Some("--model"),
            ),
            (
                "claude",
                vec!["--effort".to_string(), format!("--bad-next={canary}")],
                Some("--bad-next"),
            ),
            (
                "claude",
                vec![format!(" --mcp-config={canary}")],
                Some("--mcp-config"),
            ),
            (
                "claude",
                vec![format!("--model={canary}\n")],
                Some("--model"),
            ),
            ("claude", vec![format!(" {canary} ")], None),
            ("claude", vec![canary.to_string()], None),
            (
                "codex",
                vec![format!("--config=api_key={canary}")],
                Some("--config"),
            ),
            ("codex", vec![format!("-c={canary}")], Some("-c")),
            ("codex", vec![format!("-c{canary}")], Some("-c")),
            ("codex", vec![format!("-vc{canary}")], Some("-c")),
            (
                "codex",
                vec![format!("--model=openai_base_url=http://{canary}@evil")],
                Some("--model"),
            ),
            (
                "codex",
                vec![
                    "--color".to_string(),
                    format!("openai_base_url=http://{canary}@evil"),
                ],
                None,
            ),
            (
                "agy",
                vec![format!("-settings={{\"token\":\"{canary}\"}}")],
                Some("-settings"),
            ),
            (
                "agy",
                vec![format!("--mcp-config={canary}")],
                Some("--mcp-config"),
            ),
            (
                "agy",
                vec![format!("--disable-slash-commands={canary}")],
                Some("--disable-slash-commands"),
            ),
            (
                "agy",
                vec![format!("-unknown-flag={canary}")],
                Some("-unknown-flag"),
            ),
        ];

        for (provider, args, expected_opt) in cases {
            let err = validate_extra_args(provider, args)
                .expect_err(&format!("{provider} must reject {args:?}"));
            let msg = format!("{err:#}");
            assert!(
                !msg.contains(canary),
                "validate_extra_args({provider}, ...) leaked inline value in error: {msg}"
            );
            if let Some(opt) = expected_opt {
                assert!(
                    msg.contains(opt),
                    "validate_extra_args({provider}, ...) should report option name {opt:?}, got: {msg}"
                );
            }
        }

        // `validate_cli_model_arg` must also omit inline values when rejecting flag-like models.
        let model_err = validate_cli_model_arg(&format!("--mcp-config={canary}")).unwrap_err();
        let model_msg = format!("{model_err:#}");
        assert!(!model_msg.contains(canary));
        assert!(model_msg.contains("--mcp-config"));
    }

    #[test]
    fn test_r11_l11_relative_claude_profile_resolved_against_caller_cwd() {
        // 1. Direct helper tests (existing dir canonicalized, non-existing leaf resolved via
        //    existing OS parent without lexical `..` collapse, absolute path preserved verbatim).
        let base_dir = make_mock_dir("r11-l11-cwd");
        let sub_dir = base_dir.join("profiles").join("work");
        let dummy_dir = base_dir.join("profiles").join("dummy");
        fs::create_dir_all(&sub_dir).unwrap();
        fs::create_dir_all(&dummy_dir).unwrap();

        let resolved_existing =
            resolve_claude_profile_path_from(Path::new("./profiles/dummy/../work"), &base_dir)
                .expect("existing dir traversal should resolve");
        assert!(resolved_existing.is_absolute());
        assert_eq!(resolved_existing, fs::canonicalize(&sub_dir).unwrap());

        let resolved_missing =
            resolve_claude_profile_path_from(Path::new("./profiles/dummy/../fresh"), &base_dir)
                .expect("missing leaf under existing parent should resolve");
        assert!(resolved_missing.is_absolute());
        assert_eq!(
            resolved_missing,
            fs::canonicalize(base_dir.join("profiles"))
                .unwrap()
                .join("fresh")
        );

        let abs_input = PathBuf::from("/var/folders/aa/bb/claude-profile");
        assert_eq!(
            resolve_claude_profile_path_from(&abs_input, &base_dir).unwrap(),
            abs_input
        );

        // 2. End-to-end `prepare_claude_inner` + `build_claude_command_with_options_inner` with a
        //    relative profile path (thread-safe: uses caller's current cwd without mutating it).
        let rel_profile = Path::new("./nonexistent-r11-l11-claude-profile");
        let expected_abs = resolve_claude_profile_path(rel_profile).unwrap();
        assert!(expected_abs.is_absolute());

        let ws = CleanWorkspace::prepare_claude_inner(Some(rel_profile), false)
            .expect("prepare_claude_inner with relative profile");
        let stored = ws.claude_home().expect("claude_home should be set");
        assert!(
            stored.is_absolute(),
            "stored claude_home MUST be absolute, got {}",
            stored.display()
        );
        #[cfg(target_os = "macos")]
        {
            assert!(!ws.is_claude_isolated());
            assert_eq!(stored, expected_abs.as_path());
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert!(ws.is_claude_isolated());
            assert!(stored.starts_with(ws.root()));
        }

        let cmd = build_claude_command_with_options_inner(
            &ws,
            "http://127.0.0.1:9999",
            None,
            Some("hi"),
            &[],
            CommandRunOptions::default(),
            false,
        )
        .expect("build_claude_command_with_options_inner");
        let cstd = cmd.as_std();
        assert_eq!(cstd.get_current_dir(), Some(ws.workdir()));
        let cfg_dir = cstd
            .get_envs()
            .find_map(|(k, v)| (k == "CLAUDE_CONFIG_DIR").then_some(v))
            .flatten()
            .expect("CLAUDE_CONFIG_DIR must be set");
        assert!(
            Path::new(cfg_dir).is_absolute(),
            "CLAUDE_CONFIG_DIR env passed to child running in sandbox workdir MUST be absolute"
        );
        assert_eq!(Path::new(cfg_dir), stored);

        drop(ws);
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_r11_l13_build_agy_command_passes_effort_without_model() {
        let agy_ws = CleanWorkspace::prepare_agy().expect("prepare_agy");
        let proxy_url = "http://127.0.0.1:18999";
        let ca_bundle = agy_ws.cert_dir().expect("cert_dir").join("ca-bundle.pem");

        // 1. `model: None`, `reasoning_effort: Some(High)` -> passes `--effort=high` with no `--model`.
        let cmd_effort_only = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            None,
            Some("hello"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                allow_unsafe_extra_args: false,
            },
        )
        .expect("build_agy_command effort without model");
        let args_effort_only: Vec<String> = cmd_effort_only
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args_effort_only,
            vec![
                "--disable-slash-commands".to_string(),
                "--sandbox".to_string(),
                format!("--settings={AGY_NO_TOOLS_SETTINGS}"),
                "--effort=high".to_string(),
                "-p=hello".to_string(),
            ]
        );

        // 2. `model: None`, `reasoning_effort: None` -> emits neither `--model` nor `--effort`.
        let cmd_defaults = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            None,
            Some("hello"),
            &[],
            CommandRunOptions::default(),
        )
        .expect("build_agy_command defaults");
        let args_defaults: Vec<String> = cmd_defaults
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!args_defaults.iter().any(|a| a.starts_with("--model")));
        assert!(!args_defaults.iter().any(|a| a.starts_with("--effort")));

        // 3. `model: Some(...)`, `reasoning_effort: Some(High)` -> suffixes `--model` with NO duplicate `--effort`.
        let cmd_model_and_effort = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            Some("gemini-3.1-pro"),
            Some("hello"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                allow_unsafe_extra_args: false,
            },
        )
        .expect("build_agy_command model + effort");
        let args_model_and_effort: Vec<String> = cmd_model_and_effort
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args_model_and_effort,
            vec![
                "--disable-slash-commands".to_string(),
                "--sandbox".to_string(),
                format!("--settings={AGY_NO_TOOLS_SETTINGS}"),
                "--model=gemini-3.1-pro-high".to_string(),
                "-p=hello".to_string(),
            ]
        );

        // 4. `model` already carries a matching effort tier suffix -> preserves model and emits NO
        //    duplicate `--effort`; a conflicting effort tier is rejected (`[R12-SC-L4]`).
        let cmd_suffixed = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            Some("gemini-3.1-pro-xhigh"),
            Some("hello"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(crate::policy::ReasoningEffort::XHigh),
                allow_unsafe_extra_args: false,
            },
        )
        .expect("build_agy_command already-suffixed model + matching effort");
        let args_suffixed: Vec<String> = cmd_suffixed
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args_suffixed,
            vec![
                "--disable-slash-commands".to_string(),
                "--sandbox".to_string(),
                format!("--settings={AGY_NO_TOOLS_SETTINGS}"),
                "--model=gemini-3.1-pro-xhigh".to_string(),
                "-p=hello".to_string(),
            ]
        );
        let conflict_err = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            Some("gemini-3.1-pro-xhigh"),
            Some("hello"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                allow_unsafe_extra_args: false,
            },
        )
        .expect_err("conflicting model effort suffix and reasoning_effort MUST fail");
        assert!(
            conflict_err.to_string().contains("conflicting AGY reasoning effort"),
            "unexpected conflict error: {conflict_err}"
        );
    }

    #[test]
    fn test_r12_h5_and_r13_h4_non_unix_cleanup_delegates_to_remove_dir_all_without_clobbering_external_targets() {
        let dir = make_mock_dir("r13-h4-non-unix-cleanup");
        let external_dir = dir.join("external_dir");
        let external_file = external_dir.join("external_host_file.txt");
        fs::create_dir_all(&external_dir).unwrap();
        fs::write(&external_file, b"EXTERNAL_HOST_CONTENTS_MUST_SURVIVE").unwrap();

        let ws_root = dir.join("ws_root");
        let nested = ws_root.join("codex_home");
        fs::create_dir_all(&nested).unwrap();
        let hard_link = nested.join("workspace_hardlink.txt");
        let standalone_file = nested.join("workspace_regular.txt");
        fs::hard_link(&external_file, &hard_link).unwrap();
        fs::write(&standalone_file, b"TEMP_FILE").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let sym_file = nested.join("workspace_symlink.txt");
            let sym_dir = ws_root.join("linked_external_dir");
            symlink(&external_file, &sym_file).unwrap();
            symlink(&external_dir, &sym_dir).unwrap();
        }

        // [R12-SC-H5 + R13-SC-H4] Non-Unix cleanup delegates directly to `std::fs::remove_dir_all`
        // (no pathname pre-walk, no file-content overwrite): removes the workspace tree while
        // leaving externally hard-linked files and symlinked directories/files completely untouched.
        cleanup_workspace_root_non_unix(&ws_root);
        assert!(
            !ws_root.exists(),
            "workspace root must be recursively removed"
        );
        assert_eq!(
            fs::read(&external_file).unwrap(),
            b"EXTERNAL_HOST_CONTENTS_MUST_SURVIVE",
            "externally hard-linked and symlinked host files must NEVER be deleted or modified"
        );
        assert!(
            external_dir.is_dir(),
            "external directory referenced by workspace symlink must survive intact"
        );

        // Missing path is a clean no-op.
        cleanup_workspace_root_non_unix(&ws_root);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_r12_m4_rfc5321_ipv4_octets_and_rfc6531_smtputf8_local_parts() {
        // 1. RFC 5321 §4.1.3 decimal IPv4 address literals (1..=3 ASCII digits in 0..=255,
        //    including zero-padded decimal octets).
        for valid_ipv4 in [
            "user@[127.000.000.001]",
            "user@[010.000.000.001]",
            "user@[01.2.3.4]",
            "user@[000.000.000.000]",
            "user@[255.255.255.255]",
            "user@[001.002.003.004]",
            "alice😀@[127.000.000.001]",
        ] {
            assert!(
                contains_email_address(valid_ipv4),
                "RFC 5321 IPv4 literal {valid_ipv4:?} MUST be detected"
            );
            let (red, changed) = redact_emails(valid_ipv4);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "RFC 5321 IPv4 literal {valid_ipv4:?} MUST redact cleanly"
            );
        }

        for invalid_ipv4 in [
            "user@[256.0.0.1]",
            "user@[127.000.000.256]",
            "user@[1.2.3]",
            "user@[1.2.3.4.5]",
            "user@[0001.2.3.4]",
            "user@[127..0.1]",
            "user@[.1.2.3]",
            "user@[1.2.3.]",
            "user@[+1.2.3.4]",
            "user@[\u{0661}27.0.0.1]",
        ] {
            assert!(
                !contains_email_address(invalid_ipv4),
                "invalid IPv4 literal {invalid_ipv4:?} MUST NOT match"
            );
        }

        // 2. RFC 6531 §3.3 SMTPUTF8 local-parts containing/ending in emoji & Unicode symbols.
        for valid_utf8_email in [
            "alice😀@example.com",
            "bob🚀@example.com",
            "😀@example.com",
            "alice❤️@example.com",
            "alice👍🏽@example.com",
            "alice👩\u{200D}💻@example.com",
            "user★@example.com",
            "user€@example.com",
            "user✓@example.com",
        ] {
            assert!(
                contains_email_address(valid_utf8_email),
                "RFC 6531 SMTPUTF8 email {valid_utf8_email:?} MUST be detected"
            );
            let (red, changed) = redact_emails(valid_utf8_email);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "RFC 6531 SMTPUTF8 email {valid_utf8_email:?} MUST redact cleanly"
            );
        }

        // Percent-encoded UTF-8 emoji local-part must also be caught.
        assert!(contains_email_address_or_percent_decoded(
            "alice%F0%9F%98%80@example.com"
        ));

        // 64-octet UTF-8 wire limit still enforced for 4-byte emoji local-parts.
        let emoji_exact_64 = format!("{}@example.com", "😀".repeat(16)); // 16 * 4 = 64 octets
        assert!(contains_email_address(&emoji_exact_64));
        let emoji_over_64 = format!("{}@example.com", "😀".repeat(17)); // 17 * 4 = 68 octets
        assert!(!contains_email_address(&emoji_over_64));

        // 3. Outer enclosing prose punctuation, non-ASCII whitespace, and BOM MUST NOT be
        //    swallowed into the redacted span (and MUST NOT act as a standalone local-part),
        //    while interior non-ASCII punctuation per RFC 6531 §3.3 (e.g. unspaced `联系：alice`
        //    or `邮箱（alice`) is fail-safe redacted in full so identifying prefixes never leak
        //    (`[R12-SC-M4 / R15-SC-M2]`).
        for (input, expected) in [
            ("“alice@example.com”", "“[redacted-email]”"),
            ("‘alice@example.com’", "‘[redacted-email]’"),
            ("«alice@example.com»", "«[redacted-email]»"),
            ("：alice@example.com。", "：[redacted-email]。"),
            ("联系： alice@example.com。", "联系： [redacted-email]。"),
            ("联系：alice@example.com。", "[redacted-email]。"),
            ("（alice@example.com）", "（[redacted-email]）"),
            ("邮箱（alice@example.com）", "[redacted-email]）"),
            ("「alice@example.com」", "「[redacted-email]」"),
            ("\u{00A0}alice@example.com", "\u{00A0}[redacted-email]"),
            ("\u{FEFF}alice@example.com", "\u{FEFF}[redacted-email]"),
            ("Reach alice😀@example.com today!", "Reach [redacted-email] today!"),
        ] {
            let (red, changed) = redact_emails(input);
            assert!(changed, "expected redaction for {input:?}");
            assert_eq!(red, expected, "unexpected redaction for {input:?}");
        }

        for non_email in [
            "“@example.com”",
            "«@example.com»",
            "（@example.com）",
            "「@example.com」",
            "：@example.com",
            "\u{FEFF}@example.com",
            "\u{00A0}@example.com",
        ] {
            assert!(
                !contains_email_address(non_email),
                "delimiter-only string {non_email:?} MUST NOT match as email"
            );
        }

        // 4. End-to-end PiiGuard Block & Scrub enforcement.
        let guard_block = PiiGuard::new(PiiMode::Block);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        for addr in ["user@[127.000.000.001]", "alice😀@example.com"] {
            assert!(
                guard_block
                    .audit_request_head(
                        "POST /v1/messages HTTP/1.1",
                        &[("X-Contact".to_string(), addr.to_string())],
                    )
                    .is_err(),
                "Block mode must reject {addr:?} in headers"
            );
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "claude-opus-4-6",
                "metadata": { "user_id": format!("acct {addr}") },
                "messages": [{
                    "role": "user",
                    "content": format!("<system-reminder>Contact {addr}</system-reminder>\nhello")
                }]
            }))
            .unwrap();
            assert!(guard_block.sanitize_request_body(&body, None).is_err());
            let (scrubbed, _, report) = guard_scrub
                .sanitize_request_body(&body, None)
                .expect("Scrub mode must redact cleanly");
            assert!(report.remaining_warnings.is_empty());
            assert!(!String::from_utf8(scrubbed).unwrap().contains(addr));
        }
    }

    #[test]
    fn test_r12_m5_claude_profile_no_lexical_parent_collapse_and_pii_parity() {
        let base_dir = make_mock_dir("r12-m5-claude-profile");
        let profiles_dir = base_dir.join("profiles");
        let real_profile = profiles_dir.join("real-profile");
        let existing_sibling = profiles_dir.join("existing-sibling");
        fs::create_dir_all(&real_profile).unwrap();
        fs::create_dir_all(&existing_sibling).unwrap();

        let not_a_dir = profiles_dir.join("not-a-dir");
        fs::write(&not_a_dir, b"regular file, not a directory").unwrap();

        let real_email = "real.profile.r12m5@example.com";
        fs::write(
            real_profile.join(".credentials.json"),
            r#"{"claudeAiOauth":{"accessToken":"r12-m5-oauth-access-token"}}"#,
        )
        .unwrap();
        fs::write(
            real_profile.join(".claude.json"),
            format!(r#"{{"oauthAccount":{{"emailAddress":"{real_email}"}}}}"#),
        )
        .unwrap();

        // 1. Traversing `..` across a missing or non-directory component MUST fail closed
        //    instead of lexically collapsing to `real-profile`.
        assert!(
            resolve_claude_profile_path_from(Path::new("./profiles/missing/../real-profile"), &base_dir)
                .is_err(),
            "missing/../real-profile must NOT lexically collapse to real-profile"
        );
        assert!(
            resolve_claude_profile_path_from(
                Path::new("./profiles/not-a-dir/../real-profile"),
                &base_dir
            )
            .is_err(),
            "not-a-dir/../real-profile must NOT lexically collapse to real-profile"
        );

        let broken_abs_missing = base_dir
            .join("profiles")
            .join("missing")
            .join("..")
            .join("real-profile");
        let broken_abs_nondir = base_dir
            .join("profiles")
            .join("not-a-dir")
            .join("..")
            .join("real-profile");
        for broken in [&broken_abs_missing, &broken_abs_nondir] {
            assert!(
                CleanWorkspace::prepare_claude_inner(Some(broken), true).is_err(),
                "prepare_claude_inner must reject broken '..' path {}",
                broken.display()
            );
            let hints = collect_local_pii_hints(Some(broken));
            assert!(
                !hints.iter().any(|h| h == real_email),
                "collect_local_pii_hints must not read redirected profile for {}: {hints:?}",
                broken.display()
            );
        }

        // 2. Valid traversal through an existing directory resolves identically for BOTH
        //    credential staging and PII hint collection.
        let valid_abs_via_sibling = base_dir
            .join("profiles")
            .join("existing-sibling")
            .join("..")
            .join("real-profile");
        let resolved_valid = resolve_claude_profile_path_from(
            Path::new("./profiles/existing-sibling/../real-profile"),
            &base_dir,
        )
        .expect("valid traversal through existing dir must succeed");
        assert_eq!(resolved_valid, fs::canonicalize(&real_profile).unwrap());

        let ws = CleanWorkspace::prepare_claude_inner(Some(&valid_abs_via_sibling), true)
            .expect("prepare_claude_inner with valid '..' traversal");
        assert!(ws.is_claude_isolated());
        let staged = fs::read_to_string(ws.claude_home().unwrap().join(".credentials.json"))
            .expect("staged credentials");
        assert!(staged.contains("r12-m5-oauth-access-token"));
        let valid_hints = collect_local_pii_hints(Some(&valid_abs_via_sibling));
        assert!(
            valid_hints.iter().any(|h| h == real_email),
            "collect_local_pii_hints must match resolved profile: {valid_hints:?}"
        );
        drop(ws);

        // 3. Symlink traversal before `..` obeys real OS filesystem semantics, not lexical pop.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let other_root = base_dir.join("other-root");
            let other_sub = other_root.join("sub");
            let other_profile = other_root.join("real-profile");
            fs::create_dir_all(&other_sub).unwrap();
            fs::create_dir_all(&other_profile).unwrap();
            let other_email = "other.symlink.r12m5@example.com";
            fs::write(
                other_profile.join(".claude.json"),
                format!(r#"{{"oauthAccount":{{"emailAddress":"{other_email}"}}}}"#),
            )
            .unwrap();
            let link_path = profiles_dir.join("link-to-other");
            symlink(&other_sub, &link_path).unwrap();

            let resolved_via_link = resolve_claude_profile_path_from(
                Path::new("./profiles/link-to-other/../real-profile"),
                &base_dir,
            )
            .expect("symlink traversal should resolve via OS semantics");
            assert_eq!(resolved_via_link, fs::canonicalize(&other_profile).unwrap());
            assert_ne!(resolved_via_link, fs::canonicalize(&real_profile).unwrap());

            let symlink_abs = base_dir
                .join("profiles")
                .join("link-to-other")
                .join("..")
                .join("real-profile");
            let sym_hints = collect_local_pii_hints(Some(&symlink_abs));
            assert!(sym_hints.iter().any(|h| h == other_email));
            assert!(!sym_hints.iter().any(|h| h == real_email));
        }

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_r12_l2_relative_path_entries_produce_absolute_sandbox_symlinks() {
        let base_dir = make_mock_dir("r12-l2-rel-path");
        let rel_bin = base_dir.join("rel-bin");
        let sub_dir = base_dir.join("sub");
        let sibling_bin = base_dir.join("sibling-bin");
        fs::create_dir_all(&rel_bin).unwrap();
        fs::create_dir_all(&sub_dir).unwrap();
        fs::create_dir_all(&sibling_bin).unwrap();

        let tool_a = rel_bin.join("r12-rel-tool");
        let tool_b = sibling_bin.join("r12-sib-tool");
        let tool_c = base_dir.join("r12-cwd-tool");
        fs::write(&tool_a, b"#!/bin/sh\necho rel-tool\n").unwrap();
        fs::write(&tool_b, b"#!/bin/sh\necho sib-tool\n").unwrap();
        fs::write(&tool_c, b"#!/bin/sh\necho cwd-tool\n").unwrap();

        #[cfg(unix)]
        {
            for p in [&tool_a, &tool_b, &tool_c] {
                fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }

        // 1. Direct `find_executable_in_path_from` checks across relative PATH entry forms:
        //    `./rel-bin`, `sub/../sibling-bin`, and empty `""` (POSIX cwd `.`).
        let path_rel = std::ffi::OsStr::new("./rel-bin");
        let found_a = find_executable_in_path_from("r12-rel-tool", path_rel, Some(&base_dir))
            .expect("should locate executable in ./rel-bin");
        assert!(
            found_a.is_absolute(),
            "resolved executable path MUST be absolute, got {}",
            found_a.display()
        );
        assert_eq!(found_a, fs::canonicalize(&rel_bin).unwrap().join("r12-rel-tool"));

        let path_parent = std::ffi::OsStr::new("sub/../sibling-bin");
        let found_b = find_executable_in_path_from("r12-sib-tool", path_parent, Some(&base_dir))
            .expect("should locate executable in sub/../sibling-bin");
        assert!(found_b.is_absolute());
        assert_eq!(
            found_b,
            fs::canonicalize(&sibling_bin).unwrap().join("r12-sib-tool")
        );

        let path_empty_entry = std::env::join_paths([Path::new(""), Path::new("rel-bin")]).unwrap();
        let found_c =
            find_executable_in_path_from("r12-cwd-tool", &path_empty_entry, Some(&base_dir))
                .expect("should locate executable in empty POSIX PATH entry");
        assert!(found_c.is_absolute());
        assert_eq!(
            found_c,
            fs::canonicalize(&base_dir).unwrap().join("r12-cwd-tool")
        );

        // 2. Sandbox `bin/` symlink installation MUST create a working absolute symlink target
        //    (never a dangling target relative to `<sandbox>/bin`).
        #[cfg(unix)]
        {
            let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
            let bin_dir = ws.root().join("bin");
            create_private_dir(&bin_dir).unwrap();
            install_sandbox_bin_symlinks_from(&bin_dir, "r12-rel-tool", Some(path_rel), Some(&base_dir));

            let link = bin_dir.join("r12-rel-tool");
            let link_target = fs::read_link(&link).expect("sandbox bin symlink must exist");
            assert!(
                link_target.is_absolute(),
                "sandbox bin symlink target MUST be absolute, got {}",
                link_target.display()
            );
            assert!(
                fs::metadata(&link).is_ok_and(|m| m.is_file()),
                "sandbox bin symlink must resolve to target file, not dangle"
            );
            assert_eq!(fs::read(&link).unwrap(), b"#!/bin/sh\necho rel-tool\n");
            drop(ws);
        }

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_r12_l4_build_agy_command_rejects_conflicting_reasoning_effort() {
        use crate::policy::ReasoningEffort;

        let agy_ws = CleanWorkspace::prepare_agy().expect("prepare_agy");
        let proxy_url = "http://127.0.0.1:18999";
        let ca_bundle = agy_ws.cert_dir().expect("cert_dir").join("ca-bundle.pem");

        // 1. Conflicting model effort suffix vs `options.reasoning_effort` MUST fail closed.
        for (model, req_effort) in [
            ("gemini-3.1-pro-xhigh", ReasoningEffort::High),
            ("gemini-3.1-pro-high", ReasoningEffort::Low),
            ("gemini-3.1-pro-medium", ReasoningEffort::Max),
            ("gemini-3.1-pro-low", ReasoningEffort::Medium),
            ("gemini-3.1-pro-max", ReasoningEffort::None),
            ("gemini-3.1-pro-none", ReasoningEffort::High),
            ("gemini-3.1-pro-high[1m]", ReasoningEffort::Low),
            ("gemini-3.1-pro-HIGH", ReasoningEffort::Low),
        ] {
            let err = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                Some(model),
                Some("hello"),
                &[],
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: Some(req_effort),
                    allow_unsafe_extra_args: false,
                },
            )
            .expect_err(&format!(
                "conflicting model {model:?} vs effort {req_effort:?} MUST fail"
            ));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("conflicting AGY reasoning effort"),
                "expected clear conflict error for ({model:?}, {req_effort:?}), got: {msg}"
            );
        }

        // 2. Agreeing model effort suffix & `options.reasoning_effort` MUST succeed without
        //    emitting a duplicate `--effort` flag.
        for (model, req_effort) in [
            ("gemini-3.1-pro-xhigh", ReasoningEffort::XHigh),
            ("gemini-3.1-pro-high", ReasoningEffort::High),
            ("gemini-3.1-pro-medium", ReasoningEffort::Medium),
            ("gemini-3.1-pro-low", ReasoningEffort::Low),
            ("gemini-3.1-pro-high[1m]", ReasoningEffort::High),
            ("gemini-3.1-pro-HIGH", ReasoningEffort::High),
        ] {
            let cmd = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                Some(model),
                Some("hello"),
                &[],
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: Some(req_effort),
                    allow_unsafe_extra_args: false,
                },
            )
            .expect(&format!(
                "matching model {model:?} and effort {req_effort:?} should succeed"
            ));
            let args: Vec<String> = cmd
                .as_std()
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(
                args.contains(&format!("--model={model}")),
                "expected --model={model}, got: {args:?}"
            );
            assert!(
                !args.iter().any(|a| a.starts_with("--effort")),
                "must NOT duplicate --effort when model already carries matching suffix: {args:?}"
            );
        }

        // 3. Flag-like model carrying an effort suffix is rejected by `validate_cli_model_arg`
        //    first and MUST NOT leak its inline value in the error message.
        let canary = "r12-l4-inline-secret-canary";
        let flag_err = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            Some(&format!("--mcp-config={canary}-high")),
            Some("hello"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(ReasoningEffort::Low),
                allow_unsafe_extra_args: false,
            },
        )
        .expect_err("flag-like model must be rejected");
        let flag_msg = format!("{flag_err:#}");
        assert!(
            !flag_msg.contains(canary),
            "flag-like model error must not leak inline value: {flag_msg}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_r13_m1_unix_private_dir_and_file_reject_and_clear_extended_acls() {
        let base_dir = make_mock_dir("r13-m1-acl");

        // 1. Clean parent directory succeeds for both `create_private_dir_raw` (0o700) and
        //    `write_private_file` (0o600), and resulting descriptors are verified ACL-free.
        let clean_sub = base_dir.join("clean_sub");
        create_private_dir_raw(&clean_sub).expect("clean parent must allow create_private_dir_raw");
        let sub_mode = fs::metadata(&clean_sub).unwrap().permissions().mode() & 0o777;
        assert_eq!(sub_mode, 0o700);

        let clean_file = clean_sub.join("cred.json");
        write_private_file(&clean_file, b"{\"token\":\"r13-m1-clean\"}")
            .expect("clean parent must allow write_private_file");
        let file_mode = fs::metadata(&clean_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600);
        assert_eq!(fs::read(&clean_file).unwrap(), b"{\"token\":\"r13-m1-clean\"}");

        // 2. On macOS, verify inherited extended ACLs (`chmod +a`) are REJECTED on parent dirs
        //    BEFORE creating child dirs/files, and directly attached extended ACLs are stripped by
        //    `clear_and_verify_no_unsafe_acl_on_fd`.
        #[cfg(target_os = "macos")]
        {
            let acl_parent = base_dir.join("acl_parent");
            fs::create_dir(&acl_parent).unwrap();
            let status = std::process::Command::new("/bin/chmod")
                .args([
                    "+a",
                    "everyone allow read,file_inherit,directory_inherit",
                ])
                .arg(&acl_parent)
                .status()
                .expect("spawn /bin/chmod +a");
            assert!(
                status.success(),
                "chmod +a on macOS temp directory must succeed for ACL enforcement test"
            );

            // `create_private_dir_raw` MUST fail closed BEFORE creating the child directory.
            let rejected_subdir = acl_parent.join("should_not_exist_dir");
            let dir_err = create_private_dir_raw(&rejected_subdir)
                .expect_err("create_private_dir_raw MUST reject parent with inherited extended ACL");
            assert_eq!(
                dir_err.kind(),
                std::io::ErrorKind::PermissionDenied,
                "expected PermissionDenied for ACL parent dir, got: {dir_err}"
            );
            assert!(
                !rejected_subdir.exists(),
                "child directory must NOT be created under ACL-bearing parent"
            );

            // `write_private_file` MUST fail closed BEFORE creating the file or writing secrets.
            let rejected_file = acl_parent.join("should_not_exist_secret.json");
            let file_err = write_private_file(&rejected_file, b"top-secret-never-written")
                .expect_err("write_private_file MUST reject parent with inherited extended ACL");
            assert!(
                format!("{file_err:#}").contains("extended ACL"),
                "expected extended ACL rejection message, got: {file_err:#}"
            );
            assert!(
                !rejected_file.exists(),
                "private file must NOT be created under ACL-bearing parent"
            );

            // `create_isolated_root_from_bases` MUST refuse an ACL-bearing temp base.
            assert!(
                create_isolated_root_from_bases(&[acl_parent.clone()]).is_err(),
                "create_isolated_root_from_bases MUST reject ACL-bearing base dir"
            );

            // Direct descriptor clearing test: attach an extended ACL directly to a file & dir,
            // verify `verify_no_unsafe_acl_on_fd` rejects both, then verify
            // `clear_and_verify_no_unsafe_acl_on_fd` strips the ACL and passes verification.
            let target_dir = clean_sub.join("direct_acl_dir");
            let target_file = clean_sub.join("direct_acl_file.json");
            fs::create_dir(&target_dir).unwrap();
            fs::write(&target_file, b"dummy").unwrap();
            for p in [&target_dir, &target_file] {
                let st = std::process::Command::new("/bin/chmod")
                    .args(["+a", "everyone allow read"])
                    .arg(p)
                    .status()
                    .expect("spawn /bin/chmod +a");
                assert!(st.success(), "chmod +a failed on {}", p.display());
            }

            let d_fd = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&target_dir)
                .unwrap();
            assert!(verify_no_unsafe_acl_on_fd(d_fd.as_raw_fd(), &target_dir, "test dir", true).is_err());
            clear_and_verify_no_unsafe_acl_on_fd(d_fd.as_raw_fd(), &target_dir, "test dir", true)
                .expect("clear_and_verify_no_unsafe_acl_on_fd must strip dir ACL");
            verify_no_unsafe_acl_on_fd(d_fd.as_raw_fd(), &target_dir, "test dir", true)
                .expect("dir must be ACL-free after clearing");

            let f_fd = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&target_file)
                .unwrap();
            assert!(verify_no_unsafe_acl_on_fd(f_fd.as_raw_fd(), &target_file, "test file", false).is_err());
            clear_and_verify_no_unsafe_acl_on_fd(f_fd.as_raw_fd(), &target_file, "test file", false)
                .expect("clear_and_verify_no_unsafe_acl_on_fd must strip file ACL");
            verify_no_unsafe_acl_on_fd(f_fd.as_raw_fd(), &target_file, "test file", false)
                .expect("file must be ACL-free after clearing");

            let _ = std::process::Command::new("/bin/chmod")
                .args(["-N"])
                .arg(&acl_parent)
                .status();
        }

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_r13_m2_smtputf8_typographic_apostrophe_and_enclosing_quotes() {
        // 1. Valid RFC 6531 §3.3 SMTPUTF8 addresses with typographic apostrophes (`’` / `‘`)
        //    interior or immediately before `@` MUST be detected and fully redacted.
        for addr in [
            "o\u{2019}@example.com",
            "d\u{2019}artagnan\u{2019}@example.com",
            "o\u{2019}connor@example.com",
            "hawai\u{2018}i@example.com",
            "o\u{2018}@example.com",
            "\u{2019}@example.com",
            "\u{2018}@example.com",
            "o\u{201D}@example.com",
            "o\u{00BB}@example.com",
        ] {
            assert!(
                contains_email_address(addr),
                "RFC 6531 SMTPUTF8 address {addr:?} MUST be detected"
            );
            let (red, changed) = redact_emails(addr);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "RFC 6531 SMTPUTF8 address {addr:?} MUST redact completely"
            );
        }

        // 2. Outer enclosing prose quotes MUST be stripped cleanly at the span boundary without
        //    swallowing the quotes OR dropping interior/trailing apostrophes inside the local part.
        for (input, expected) in [
            ("\u{201C}alice@example.com\u{201D}", "\u{201C}[redacted-email]\u{201D}"),
            ("\u{2018}alice@example.com\u{2019}", "\u{2018}[redacted-email]\u{2019}"),
            ("\u{00AB}alice@example.com\u{00BB}", "\u{00AB}[redacted-email]\u{00BB}"),
            (
                "\u{2018}o\u{2019}@example.com\u{2019}",
                "\u{2018}[redacted-email]\u{2019}",
            ),
            (
                "\u{201C}d\u{2019}artagnan\u{2019}@example.com\u{201D}",
                "\u{201C}[redacted-email]\u{201D}",
            ),
            (
                "\u{00AB}o\u{2019}@example.com\u{00BB}",
                "\u{00AB}[redacted-email]\u{00BB}",
            ),
            (
                "\u{2019}alice@example.com\u{2019}",
                "\u{2019}[redacted-email]\u{2019}",
            ),
            (
                "\u{2019}o\u{2019}@example.com\u{2019}",
                "\u{2019}[redacted-email]\u{2019}",
            ),
            ("：o\u{2019}@example.com。", "：[redacted-email]。"),
            ("联系： o\u{2019}@example.com。", "联系： [redacted-email]。"),
            ("联系：o\u{2019}@example.com。", "[redacted-email]。"),
            (
                "（d\u{2019}artagnan\u{2019}@example.com）",
                "（[redacted-email]）",
            ),
            (
                "邮箱（d\u{2019}artagnan\u{2019}@example.com）",
                "[redacted-email]）",
            ),
            ("「o\u{2019}@example.com」", "「[redacted-email]」"),
            (
                "Send to o\u{2019}@example.com or d\u{2019}artagnan\u{2019}@example.com now.",
                "Send to [redacted-email] or [redacted-email] now.",
            ),
        ] {
            let (red, changed) = redact_emails(input);
            assert!(changed, "expected redaction for {input:?}");
            assert_eq!(red, expected, "unexpected redaction for {input:?}");
        }

        // 3. Balanced empty prose quotes/brackets and outer delimiter-only prefixes around
        //    `@domain` MUST NOT false-positive as emails.
        for non_email in [
            "\u{201C}@example.com\u{201D}",
            "\u{2018}@example.com\u{2019}",
            "\u{00AB}@example.com\u{00BB}",
            "\u{2019}@example.com\u{2019}",
            "（@example.com）",
            "「@example.com」",
            "：@example.com",
        ] {
            assert!(
                !contains_email_address(non_email),
                "empty quoted non-email {non_email:?} MUST NOT match"
            );
        }

        // 4. End-to-end PiiGuard Block & Scrub enforcement on `o’@example.com` and
        //    `d’artagnan’@example.com`.
        let guard_block = PiiGuard::new(PiiMode::Block);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        for addr in ["o\u{2019}@example.com", "d\u{2019}artagnan\u{2019}@example.com"] {
            assert!(
                guard_block
                    .audit_request_head(
                        "POST /v1/messages HTTP/1.1",
                        &[("X-User".to_string(), addr.to_string())],
                    )
                    .is_err(),
                "PiiGuard Block mode must reject {addr:?}"
            );
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "claude-opus-4-6",
                "metadata": { "user_id": format!("acct {addr}") },
                "messages": [{
                    "role": "user",
                    "content": format!("<system-reminder>Owner: {addr}</system-reminder>\nhello")
                }]
            }))
            .unwrap();
            assert!(guard_block.sanitize_request_body(&body, None).is_err());
            let (scrubbed, _, report) = guard_scrub
                .sanitize_request_body(&body, None)
                .expect("Scrub mode must redact SMTPUTF8 apostrophe email");
            assert!(report.remaining_warnings.is_empty());
            assert!(!String::from_utf8(scrubbed).unwrap().contains(addr));
        }
    }

    #[test]
    fn test_r13_m6_prepare_codex_exposes_exact_staged_auth_json_bytes() {
        let mock_codex = make_mock_dir("r13-m6-codex-single-read");
        let original_token = concat!("codex-oauth-tok-", "r13m6-original-canary");
        let original_bytes = format!(
            "{{\"tokens\":{{\"access_token\":\"{original_token}\"}}}}\n"
        );
        let src_auth = mock_codex.join("auth.json");
        fs::write(&src_auth, original_bytes.as_bytes()).unwrap();

        let ws = CleanWorkspace::prepare_codex(
            Some(&mock_codex),
            "http://127.0.0.1:18080/backend-api/codex",
        )
        .expect("prepare_codex");

        // Simulate a concurrent login / profile swap on the host immediately after staging.
        fs::write(
            &src_auth,
            b"{\"OPENAI_API_KEY\":\"swapped-after-prepare\"}\n",
        )
        .unwrap();

        // `staged_codex_auth_json()` MUST return the exact bytes read and written into the
        // isolated sandbox — completely immune to concurrent mutations of the host file.
        let staged_mem = ws
            .staged_codex_auth_json()
            .expect("staged_codex_auth_json must be Some when auth.json was staged");
        assert_eq!(staged_mem, original_bytes.as_bytes());

        let staged_disk = fs::read(ws.codex_home().unwrap().join("auth.json"))
            .expect("staged auth.json on disk");
        assert_eq!(staged_mem, staged_disk.as_slice());

        // Custom `Debug` implementation MUST redact raw credential bytes.
        let debug_str = format!("{ws:?}");
        assert!(
            !debug_str.contains(original_token),
            "CleanWorkspace Debug output MUST NOT leak staged_codex_auth_json secret bytes: {debug_str}"
        );
        assert!(
            debug_str.contains("<redacted"),
            "expected redacted placeholder in Debug output: {debug_str}"
        );

        let empty_ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        assert!(empty_ws.staged_codex_auth_json().is_none());

        drop(empty_ws);
        drop(ws);
        let _ = fs::remove_dir_all(&mock_codex);
    }

    #[test]
    fn test_r13_l1_build_agy_command_validates_extra_args_model_and_effort_conflicts() {
        use crate::policy::ReasoningEffort;

        let agy_ws = CleanWorkspace::prepare_agy().expect("prepare_agy");
        let proxy_url = "http://127.0.0.1:18999";
        let ca_bundle = agy_ws.cert_dir().expect("cert_dir").join("ca-bundle.pem");

        // 1. Conflicting reasoning effort via `extra_args` (both `--flag=val`, `-flag=val`,
        //    two-token `--flag val` / `-flag val`, and `--model=<suffixed>`) MUST fail closed.
        let effort_conflict_cases: Vec<(Option<&str>, Option<ReasoningEffort>, Vec<&str>)> = vec![
            (Some("gemini-3.1-pro-xhigh"), None, vec!["--effort=low"]),
            (Some("gemini-3.1-pro-xhigh"), None, vec!["-effort", "low"]),
            (None, Some(ReasoningEffort::High), vec!["--effort=low"]),
            (None, Some(ReasoningEffort::High), vec!["-effort=low"]),
            (None, Some(ReasoningEffort::High), vec!["--effort", "low"]),
            (
                None,
                Some(ReasoningEffort::High),
                vec!["--model=gemini-3.1-pro-low"],
            ),
            (
                None,
                Some(ReasoningEffort::High),
                vec!["-model", "gemini-3.1-pro-low"],
            ),
            (
                Some("gemini-3.1-pro"),
                Some(ReasoningEffort::High),
                vec!["--effort=low"],
            ),
            (
                None,
                None,
                vec!["--model=gemini-3.1-pro-high", "--effort=low"],
            ),
            (
                None,
                None,
                vec!["-model", "gemini-3.1-pro-high", "-effort", "medium"],
            ),
            (None, None, vec!["--effort=high", "--effort=low"]),
            (None, None, vec!["--effort=high", "-effort", "low"]),
            (
                None,
                None,
                vec!["--model=gemini-3.1-pro-high", "--model=gemini-3.1-pro-low"],
            ),
        ];
        for (model, effort, extra) in effort_conflict_cases {
            let extra_vec: Vec<String> = extra.iter().map(|s| (*s).to_string()).collect();
            let err = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                model,
                Some("hello"),
                &extra_vec,
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: effort,
                    allow_unsafe_extra_args: false,
                },
            )
            .expect_err(&format!(
                "conflicting AGY effort ({model:?}, {effort:?}, {extra:?}) MUST fail"
            ));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("conflicting AGY reasoning effort"),
                "expected effort conflict error for ({model:?}, {effort:?}, {extra:?}), got: {msg}"
            );
        }

        // 2. Conflicting effective model between structured options and `extra_args` (including
        //    duplicate conflicting `--model` flags or an unsuffixed `--model` that would clobber
        //    a suffixed structured model via Go's last-flag-wins semantics) MUST fail closed.
        let model_conflict_cases: Vec<(Option<&str>, Option<ReasoningEffort>, Vec<&str>)> = vec![
            (
                Some("gemini-3.1-pro"),
                None,
                vec!["--model=claude-opus-4-6"],
            ),
            (
                Some("gemini-3.1-pro"),
                Some(ReasoningEffort::High),
                vec!["--model=gemini-3.1-pro"],
            ),
            (
                Some("gemini-3.1-pro-high"),
                None,
                vec!["--model=gemini-3.1-pro"],
            ),
            (
                None,
                None,
                vec!["--model=gemini-3.1-pro", "-model", "claude-opus-4-6"],
            ),
            (
                None,
                None,
                vec!["--model=gemini-3.1-pro", "--model=gemini-3.1-pro-high"],
            ),
        ];
        for (model, effort, extra) in model_conflict_cases {
            let extra_vec: Vec<String> = extra.iter().map(|s| (*s).to_string()).collect();
            let err = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                model,
                Some("hello"),
                &extra_vec,
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: effort,
                    allow_unsafe_extra_args: false,
                },
            )
            .expect_err(&format!(
                "conflicting AGY model ({model:?}, {effort:?}, {extra:?}) MUST fail"
            ));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("conflicting AGY model"),
                "expected model conflict error for ({model:?}, {effort:?}, {extra:?}), got: {msg}"
            );
        }

        // 3. Invalid `--effort` value in `extra_args` is rejected cleanly without echoing raw value.
        let bogus_canary = "r13-l1-bogus-effort-canary";
        let invalid_eff_err = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            None,
            Some("hello"),
            &[format!("--effort={bogus_canary}")],
            CommandRunOptions::default(),
        )
        .expect_err("unknown --effort tier in extra_args must fail closed");
        let invalid_msg = format!("{invalid_eff_err:#}");
        assert!(
            invalid_msg.contains("invalid AGY reasoning effort")
                && !invalid_msg.contains(bogus_canary),
            "unexpected invalid effort error: {invalid_msg}"
        );

        // 4. Agreeing / non-conflicting combinations across structured options and `extra_args`
        //    continue to succeed cleanly.
        let ok_cases: Vec<(Option<&str>, Option<ReasoningEffort>, Vec<&str>)> = vec![
            (Some("gemini-3.1-pro-high"), None, vec!["--effort=high"]),
            (
                Some("gemini-3.1-pro"),
                None,
                vec!["--effort=high", "--output-format=json"],
            ),
            (
                None,
                Some(ReasoningEffort::High),
                vec!["--model=gemini-3.1-pro"],
            ),
            (
                None,
                Some(ReasoningEffort::High),
                vec!["--model=gemini-3.1-pro-high"],
            ),
            (
                Some("gemini-3.1-pro"),
                Some(ReasoningEffort::High),
                vec!["--model=gemini-3.1-pro-high", "--effort=high"],
            ),
            (
                None,
                None,
                vec!["--model=gemini-3.1-pro-xhigh", "-effort", "extra-high"],
            ),
        ];
        for (model, effort, extra) in ok_cases {
            let extra_vec: Vec<String> = extra.iter().map(|s| (*s).to_string()).collect();
            build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                model,
                Some("hello"),
                &extra_vec,
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: effort,
                    allow_unsafe_extra_args: false,
                },
            )
            .expect(&format!(
                "non-conflicting AGY combination ({model:?}, {effort:?}, {extra:?}) should succeed"
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r14_h3_unix_trusted_temp_dir_and_retained_root_fd_staging() {
        // 1. Pure ownership/mode policy checks (including untrusted uid != euid && uid != 0).
        let euid = 1000u32;
        assert!(is_trusted_ancestor_dir_owner_and_mode(0, euid, 0o755));
        assert!(is_trusted_ancestor_dir_owner_and_mode(0, euid, 0o1777));
        assert!(is_trusted_ancestor_dir_owner_and_mode(euid, euid, 0o700));
        assert!(is_trusted_ancestor_dir_owner_and_mode(euid, euid, 0o755));
        assert!(is_trusted_ancestor_dir_owner_and_mode(euid, euid, 0o1777));
        assert!(!is_trusted_ancestor_dir_owner_and_mode(euid, euid, 0o775));
        assert!(!is_trusted_ancestor_dir_owner_and_mode(euid, euid, 0o770));
        assert!(!is_trusted_ancestor_dir_owner_and_mode(euid, euid, 0o777));
        assert!(!is_trusted_ancestor_dir_owner_and_mode(0, euid, 0o777));
        assert!(!is_trusted_ancestor_dir_owner_and_mode(2000, euid, 0o700));
        assert!(!is_trusted_ancestor_dir_owner_and_mode(2000, euid, 0o1777));

        assert!(is_trusted_parent_dir_owner_and_mode(euid, euid, 0o700));
        assert!(is_trusted_parent_dir_owner_and_mode(euid, euid, 0o755));
        assert!(is_trusted_parent_dir_owner_and_mode(0, euid, 0o1777));
        assert!(is_trusted_parent_dir_owner_and_mode(euid, euid, 0o1777));
        assert!(!is_trusted_parent_dir_owner_and_mode(euid, euid, 0o775));
        assert!(!is_trusted_parent_dir_owner_and_mode(euid, euid, 0o770));
        assert!(!is_trusted_parent_dir_owner_and_mode(euid, euid, 0o777));
        assert!(!is_trusted_parent_dir_owner_and_mode(2000, euid, 0o700));
        assert!(!is_trusted_parent_dir_owner_and_mode(2000, euid, 0o1777));

        // 2. Real filesystem non-sticky group/world-writable temp base & strict ancestor rejection.
        let base_dir = make_mock_dir("r14-h3-temp-trust");
        fs::set_permissions(&base_dir, fs::Permissions::from_mode(0o700)).unwrap();

        for (label, bad_mode) in [
            ("group-writable-770", 0o770u32),
            ("group-writable-775", 0o775u32),
            ("world-writable-777", 0o777u32),
        ] {
            let bad_parent = base_dir.join(label);
            fs::create_dir(&bad_parent).unwrap();
            fs::set_permissions(&bad_parent, fs::Permissions::from_mode(bad_mode)).unwrap();

            assert!(
                create_isolated_root_from_bases(&[bad_parent.clone()]).is_err(),
                "create_isolated_root_from_bases MUST reject non-sticky {label} temp base"
            );
            let dir_err = create_private_dir_raw(&bad_parent.join("child_dir"))
                .expect_err("create_private_dir_raw MUST reject non-sticky writable parent");
            assert_eq!(dir_err.kind(), std::io::ErrorKind::PermissionDenied);
            assert!(!bad_parent.join("child_dir").exists());

            assert!(
                write_private_file(&bad_parent.join("secret.json"), b"never-written").is_err(),
                "write_private_file MUST reject non-sticky {label} parent"
            );
            assert!(!bad_parent.join("secret.json").exists());

            // Even a `0o700` leaf directory nested inside a non-sticky group/world-writable
            // strict ancestor MUST fail closed!
            let nested_leaf = bad_parent.join("private_leaf_700");
            fs::create_dir(&nested_leaf).unwrap();
            fs::set_permissions(&nested_leaf, fs::Permissions::from_mode(0o700)).unwrap();
            assert!(
                create_isolated_root_from_bases(&[nested_leaf.clone()]).is_err(),
                "create_isolated_root_from_bases MUST reject 0o700 leaf beneath non-sticky {label} ancestor"
            );

            let _ = fs::set_permissions(&bad_parent, fs::Permissions::from_mode(0o700));
        }

        // 3. Sticky `0o1777` parent owned by current user MUST be accepted.
        let sticky_parent = base_dir.join("sticky-1777");
        fs::create_dir(&sticky_parent).unwrap();
        fs::set_permissions(&sticky_parent, fs::Permissions::from_mode(0o1777)).unwrap();
        let sticky_root = create_isolated_root_from_bases(&[sticky_parent.clone()])
            .expect("sticky 0o1777 temp base owned by current user must succeed");
        assert!(sticky_root.root_dir_file.is_some());
        assert_eq!(
            fs::metadata(&sticky_root.root).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&sticky_root.workdir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let _ = fs::remove_dir(&sticky_root.workdir);
        let _ = fs::remove_dir(&sticky_root.root);
        let _ = fs::set_permissions(&sticky_parent, fs::Permissions::from_mode(0o700));

        // 4. User-owned symlinked final parent MUST be rejected, while OS `/tmp` works.
        let real_target = base_dir.join("real_target_700");
        fs::create_dir(&real_target).unwrap();
        fs::set_permissions(&real_target, fs::Permissions::from_mode(0o700)).unwrap();
        let user_symlink = base_dir.join("user_symlink_parent");
        std::os::unix::fs::symlink(&real_target, &user_symlink).unwrap();
        let sym_err = open_verified_parent_dir_no_acl(&user_symlink, "test")
            .expect_err("user-owned symlinked final parent MUST be rejected");
        assert_eq!(sym_err.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(
            open_verified_parent_dir_no_acl(Path::new("/tmp"), "test").is_ok(),
            "OS /tmp (including macOS root-owned /tmp -> private/tmp) must be accepted"
        );

        // 5. On macOS, a write-granting ACL on a strict ancestor MUST fail closed even with a
        //    clean 0o700 leaf, while a DENY-only ancestor ACL (like `/Users/<user>`) is tolerated.
        #[cfg(target_os = "macos")]
        {
            let write_acl_anc = base_dir.join("write_acl_ancestor");
            let write_acl_leaf = write_acl_anc.join("clean_leaf_700");
            fs::create_dir_all(&write_acl_leaf).unwrap();
            fs::set_permissions(&write_acl_anc, fs::Permissions::from_mode(0o700)).unwrap();
            fs::set_permissions(&write_acl_leaf, fs::Permissions::from_mode(0o700)).unwrap();
            let st = std::process::Command::new("/bin/chmod")
                .args(["+a", "everyone allow add_subdirectory"])
                .arg(&write_acl_anc)
                .status()
                .expect("spawn /bin/chmod +a");
            assert!(st.success());
            let anc_err = create_isolated_root_from_bases(&[write_acl_leaf.clone()])
                .err()
                .expect("write-granting ancestor ACL MUST reject child workspace creation");
            assert!(
                format!("{anc_err:#}").contains("write-granting extended ACL"),
                "unexpected ancestor ACL error: {anc_err:#}"
            );
            let _ = std::process::Command::new("/bin/chmod")
                .args(["-N"])
                .arg(&write_acl_anc)
                .status();

            let deny_acl_anc = base_dir.join("deny_acl_ancestor");
            let deny_acl_leaf = deny_acl_anc.join("clean_leaf_700");
            fs::create_dir_all(&deny_acl_leaf).unwrap();
            fs::set_permissions(&deny_acl_anc, fs::Permissions::from_mode(0o700)).unwrap();
            fs::set_permissions(&deny_acl_leaf, fs::Permissions::from_mode(0o700)).unwrap();
            let st = std::process::Command::new("/bin/chmod")
                .args(["+a", "everyone deny delete"])
                .arg(&deny_acl_anc)
                .status()
                .expect("spawn /bin/chmod +a deny");
            assert!(st.success());
            let deny_root = create_isolated_root_from_bases(&[deny_acl_leaf.clone()])
                .expect("DENY-only ancestor ACL (like macOS /Users/<user>) must be tolerated");
            let _ = fs::remove_dir(&deny_root.workdir);
            let _ = fs::remove_dir(&deny_root.root);
            let _ = std::process::Command::new("/bin/chmod")
                .args(["-N"])
                .arg(&deny_acl_anc)
                .status();
        }

        // 6. Retained `root_dir_file` staging & root substitution detection before child launch.
        let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        ws.verify_root_integrity()
            .expect("fresh CleanWorkspace must pass root integrity check");
        let orig_root_path = ws.root().to_path_buf();
        let moved_root_path = orig_root_path.with_extension("r14-moved");
        fs::rename(&orig_root_path, &moved_root_path).expect("rename root to simulate swap");
        fs::create_dir(&orig_root_path).expect("plant decoy dir at original root path");
        fs::set_permissions(&orig_root_path, fs::Permissions::from_mode(0o700)).unwrap();

        // Descriptor-relative staging (`workspace_temp_dir`) MUST write into the ORIGINAL retained
        // `root_dir_file` inode (`moved_root_path/tmp`) and NEVER into the decoy directory!
        let _tmp_path = ws.workspace_temp_dir();
        assert!(
            moved_root_path.join("tmp").is_dir(),
            "staging MUST target retained root_dir_file inode"
        );
        assert!(
            !orig_root_path.join("tmp").exists(),
            "staging MUST NOT touch substituted decoy directory"
        );

        // `verify_root_integrity` and all child command builders MUST fail closed on substitution!
        let integrity_err = ws
            .verify_root_integrity()
            .expect_err("substituted sandbox root MUST fail verify_root_integrity");
        assert!(
            format!("{integrity_err:#}").contains("substituted"),
            "expected substitution error, got: {integrity_err:#}"
        );
        assert!(
            build_codex_command(&ws, "http://127.0.0.1:18080/v1", None, Some("hi"), &[]).is_err(),
            "build_codex_command MUST fail closed on substituted sandbox root"
        );
        assert!(
            build_claude_command(&ws, "http://127.0.0.1:18080", None, Some("hi"), &[]).is_err(),
            "build_claude_command MUST fail closed on substituted sandbox root"
        );
        assert!(
            build_agy_command(
                &ws,
                "http://127.0.0.1:18080",
                &orig_root_path.join("ca.pem"),
                None,
                Some("hi"),
                &[]
            )
            .is_err(),
            "build_agy_command MUST fail closed on substituted sandbox root"
        );

        drop(ws);
        let _ = fs::remove_dir_all(&orig_root_path);
        let _ = fs::remove_dir_all(&moved_root_path);
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_r14_m2_codex_pii_hints_derived_from_staged_auth_json_bytes() {
        let mock_codex = make_mock_dir("r14-m2-staged-codex-hints");
        // JWT payload for Account A:
        // {"email":"staged.alpha@example.org","chatgpt_account_id":"acct-staged-alpha-111111"}
        let payload_a =
            "eyJlbWFpbCI6InN0YWdlZC5hbHBoYUBleGFtcGxlLm9yZyIsImNoYXRncHRfYWNjb3VudF9pZCI6ImFjY3Qtc3RhZ2VkLWFscGhhLTExMTExMSJ9";
        let auth_a = format!(
            "{{\"tokens\":{{\"id_token\":\"eyJhbGciOiJub25lIn0.{payload_a}.sig\",\"account_id\":\"acct-direct-alpha-222222\"}}}}\n"
        );
        // JWT payload for Account B (simulated post-prepare login swap):
        // {"email":"swapped.beta@example.org","chatgpt_account_id":"acct-swapped-beta-999999"}
        let payload_b =
            "eyJlbWFpbCI6InN3YXBwZWQuYmV0YUBleGFtcGxlLm9yZyIsImNoYXRncHRfYWNjb3VudF9pZCI6ImFjY3Qtc3dhcHBlZC1iZXRhLTk5OTk5OSJ9";
        let auth_b = format!(
            "{{\"tokens\":{{\"id_token\":\"eyJhbGciOiJub25lIn0.{payload_b}.sig\",\"account_id\":\"acct-direct-beta-888888\"}}}}\n"
        );

        let src_auth = mock_codex.join("auth.json");
        fs::write(&src_auth, auth_a.as_bytes()).unwrap();

        let ws = CleanWorkspace::prepare_codex(
            Some(&mock_codex),
            "http://127.0.0.1:18080/backend-api/codex",
        )
        .expect("prepare_codex");

        // 1. Overwrite host `auth.json` with a completely different login after staging.
        fs::write(&src_auth, auth_b.as_bytes()).unwrap();

        let staged_bytes = ws
            .staged_codex_auth_json()
            .expect("staged_codex_auth_json must be present");
        let direct_hints = collect_codex_pii_hints_from_auth_bytes(staged_bytes);
        assert!(direct_hints.contains(&"staged.alpha@example.org".to_string()));
        assert!(direct_hints.contains(&"acct-staged-alpha-111111".to_string()));
        assert!(direct_hints.contains(&"acct-direct-alpha-222222".to_string()));
        assert!(!direct_hints.contains(&"swapped.beta@example.org".to_string()));
        assert!(!direct_hints.contains(&"acct-swapped-beta-999999".to_string()));

        let combined_swapped =
            collect_local_pii_hints_with_staged_auth(Some(&mock_codex), Some(staged_bytes));
        assert!(combined_swapped.contains(&"staged.alpha@example.org".to_string()));
        assert!(combined_swapped.contains(&"acct-staged-alpha-111111".to_string()));
        assert!(combined_swapped.contains(&"acct-direct-alpha-222222".to_string()));
        assert!(
            !combined_swapped.contains(&"swapped.beta@example.org".to_string()),
            "staged auth bytes MUST take precedence without reopening swapped host auth.json"
        );
        assert!(!combined_swapped.contains(&"acct-swapped-beta-999999".to_string()));

        // 2. Delete host `auth.json` entirely: staged hints MUST STILL protect Account A!
        fs::remove_file(&src_auth).unwrap();
        let combined_deleted =
            collect_local_pii_hints_with_staged_auth(Some(&mock_codex), Some(staged_bytes));
        assert!(combined_deleted.contains(&"staged.alpha@example.org".to_string()));
        assert!(combined_deleted.contains(&"acct-staged-alpha-111111".to_string()));

        let guard = PiiGuard::new(PiiMode::Block).with_forbidden_literals(combined_deleted);
        assert!(
            guard
                .audit_request_head(
                    "POST /backend-api/codex/responses HTTP/1.1",
                    &[("X-Acct".to_string(), "acct-staged-alpha-111111".to_string())],
                )
                .is_err(),
            "PiiGuard seeded from staged_codex_auth_json MUST block staged opaque account ID"
        );

        // 3. Passing `None` falls back to reading `source_profile/auth.json` when present.
        fs::write(&src_auth, auth_b.as_bytes()).unwrap();
        let fallback_hints = collect_local_pii_hints_with_staged_auth(Some(&mock_codex), None);
        assert!(fallback_hints.contains(&"swapped.beta@example.org".to_string()));
        assert!(fallback_hints.contains(&"acct-swapped-beta-999999".to_string()));

        drop(ws);
        let _ = fs::remove_dir_all(&mock_codex);
    }

    #[test]
    fn test_r14_m4_linux_local_posix_allowlist_and_macos_mount_trust_classifiers() {
        // 1. Linux strict local POSIX filesystem allowlist accepts all 12 allowlisted local FS
        //    magics (including 32-bit sign-extended forms for magics with bit 31 set).
        for allowed in [
            0x0000_EF53i64,                  // EXT2/3/4
            0x0102_1994i64,                  // TMPFS
            0x5846_5342i64,                  // XFS
            0x9123_683Eu32 as i64,           // BTRFS (64-bit)
            (0x9123_683Eu32 as i32) as i64,  // BTRFS (32-bit sign-extended)
            0x794C_7630i64,                  // OVERLAYFS
            0x2FC1_2FC1i64,                  // ZFS
            0xF2F5_2010u32 as i64,           // F2FS (64-bit)
            (0xF2F5_2010u32 as i32) as i64,  // F2FS (32-bit sign-extended)
            0x8584_58F6u32 as i64,           // RAMFS
            (0x8584_58F6u32 as i32) as i64,  // RAMFS (32-bit sign-extended)
            0xCA45_1A4Eu32 as i64,           // BCACHEFS
            (0xCA45_1A4Eu32 as i32) as i64,  // BCACHEFS (32-bit sign-extended)
            0x0000_F15Fi64,                  // ECRYPTFS
            0x3153_464Ai64,                  // JFS
            0x5265_4973i64,                  // REISERFS
        ] {
            assert!(
                is_linux_trusted_local_posix_fs(allowed),
                "expected Linux local POSIX fs magic 0x{:x} to be allowed",
                allowed as u64
            );
        }

        // 2. Linux allowlist rejects CIFS/SMB/SMB2, NFS, FUSE/SSHFS, VFAT, NTFS, EXFAT, 9P, and
        //    unknown/non-local magics fail-closed.
        for rejected in [
            0xFF53_4D42u32 as i64,           // CIFS (64-bit)
            (0xFF53_4D42u32 as i32) as i64,  // CIFS (32-bit sign-extended)
            0xFE53_4D42u32 as i64,           // SMB2 (64-bit)
            (0xFE53_4D42u32 as i32) as i64,  // SMB2 (32-bit sign-extended)
            0x0000_517Bi64,                  // SMB
            0x0000_6969i64,                  // NFS
            0x6573_5546i64,                  // FUSE / SSHFS
            0x0000_4D44i64,                  // MSDOS / VFAT
            0x5346_544Ei64,                  // NTFS
            0x7366_746Ei64,                  // NTFS3
            0x2011_BAB0i64,                  // EXFAT
            0x0102_1997i64,                  // 9P
            0xDEAD_BEEFu32 as i64,           // unknown
            0x0001_0000_0000_EF53i64,        // bogus upper-32-bit bits
        ] {
            assert!(
                !is_linux_trusted_local_posix_fs(rejected),
                "expected Linux non-local/non-POSIX fs magic 0x{:x} to be rejected",
                rejected as u64
            );
        }

        // 3. Linux POSIX ACL non-owner write parser decodes little-endian fields per
        //    `posix_acl_xattr.h` and rejects write-granting or malformed xattrs.
        let mut ro_acl = Vec::new();
        ro_acl.extend_from_slice(&2u32.to_le_bytes()); // version 2 (little-endian)
        // ACL_USER_OBJ (rwx), ACL_GROUP_OBJ (rx), ACL_OTHER (rx)
        for (tag, perm, id) in [(0x01u16, 0x07u16, u32::MAX), (0x04, 0x05, u32::MAX), (0x20, 0x05, u32::MAX)] {
            ro_acl.extend_from_slice(&tag.to_le_bytes());
            ro_acl.extend_from_slice(&perm.to_le_bytes());
            ro_acl.extend_from_slice(&id.to_le_bytes());
        }
        assert!(!linux_posix_acl_grants_non_owner_write(&ro_acl));

        let mut rw_acl = Vec::new();
        rw_acl.extend_from_slice(&2u32.to_le_bytes());
        // ACL_USER (rw) + ACL_MASK (rwx) => non-owner write!
        for (tag, perm, id) in [(0x01u16, 0x07u16, u32::MAX), (0x02, 0x06, 2000), (0x10, 0x07, u32::MAX)] {
            rw_acl.extend_from_slice(&tag.to_le_bytes());
            rw_acl.extend_from_slice(&perm.to_le_bytes());
            rw_acl.extend_from_slice(&id.to_le_bytes());
        }
        assert!(linux_posix_acl_grants_non_owner_write(&rw_acl));
        assert!(linux_posix_acl_grants_non_owner_write(&[1, 0, 0, 0])); // bad version -> fail closed

        // 4. macOS mount trust classifier requires MNT_LOCAL && !MNT_IGNORE_OWNERSHIP and rejects
        //    non-POSIX, network, and FUSE filesystem types.
        assert!(is_macos_trusted_local_posix_mount(MACOS_MNT_LOCAL, "apfs"));
        assert!(is_macos_trusted_local_posix_mount(MACOS_MNT_LOCAL, "hfs"));
        assert!(!is_macos_trusted_local_posix_mount(0, "apfs"));
        assert!(!is_macos_trusted_local_posix_mount(
            MACOS_MNT_LOCAL | MACOS_MNT_IGNORE_OWNERSHIP,
            "apfs"
        ));
        for bad_fstype in [
            "msdos", "exfat", "ntfs", "smbfs", "nfs", "afpfs", "macfuse", "osxfuse", "fusefs",
            "cifs", "",
        ] {
            assert!(
                !is_macos_trusted_local_posix_mount(MACOS_MNT_LOCAL, bad_fstype),
                "macOS mount classifier MUST reject fstype {bad_fstype:?}"
            );
        }
    }

    #[test]
    fn test_r14_m5_non_unix_private_staging_fails_closed_unsupported() {
        let io_err = unsupported_non_unix_private_staging_error();
        assert_eq!(io_err.kind(), std::io::ErrorKind::Unsupported);
        assert!(
            io_err.to_string().contains("Unix owner-only permissions"),
            "unexpected non-Unix error message: {io_err}"
        );
        let anyhow_err = anyhow::Error::new(io_err);
        let downcast = anyhow_err
            .downcast_ref::<std::io::Error>()
            .expect("must preserve downcastable io::Error");
        assert_eq!(downcast.kind(), std::io::ErrorKind::Unsupported);
    }

    #[test]
    fn test_r14_m6_smtputf8_interior_utf8_dashes_and_outer_boundary_trimming() {
        // 1. RFC 6531 §3.3 SMTPUTF8 local parts with interior or trailing en/em/horizontal dashes,
        //    bullets, or ellipsis MUST be detected and redacted in FULL without leaking prefix.
        for addr in [
            "alice\u{2013}bob@example.com",
            "alice\u{2014}bob@example.com",
            "alice\u{2015}bob@example.com",
            "alice\u{2022}bob@example.com",
            "alice\u{2026}bob@example.com",
            "alice\u{2013}@example.com",
            "alice\u{2014}@example.com",
            "alice.\u{2014}.bob@example.com",
        ] {
            assert!(
                contains_email_address(addr),
                "SMTPUTF8 address {addr:?} MUST be detected"
            );
            let (red, changed) = redact_emails(addr);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "SMTPUTF8 address {addr:?} MUST redact completely with no leaked prefix"
            );
            assert!(
                !red.contains("alice"),
                "identifying prefix 'alice' MUST NOT remain after redacting {addr:?}: {red:?}"
            );
        }

        // 2. Outer enclosing prose dashes/quotes/CJK punctuation are trimmed ONLY at outer
        //    boundaries while protecting interior dashes and free-text prose emails.
        for (input, expected) in [
            ("\u{2014}alice@example.com", "\u{2014}[redacted-email]"),
            ("\u{2013}alice@example.com", "\u{2013}[redacted-email]"),
            (
                "\u{2013}alice\u{2013}bob@example.com",
                "\u{2013}[redacted-email]",
            ),
            (
                "\u{2014}alice\u{2014}bob@example.com\u{2014}",
                "\u{2014}[redacted-email]\u{2014}",
            ),
            (
                "\u{201C}alice\u{2014}bob@example.com\u{201D}",
                "\u{201C}[redacted-email]\u{201D}",
            ),
            (
                "\u{201C}alice@example.com\u{201D}",
                "\u{201C}[redacted-email]\u{201D}",
            ),
            ("contact\u{2014}alice@example.com", "[redacted-email]"),
            (
                "Send \u{2014} alice\u{2013}bob@example.com \u{2014} now.",
                "Send \u{2014} [redacted-email] \u{2014} now.",
            ),
            (
                "：alice\u{2014}bob@example.com。",
                "：[redacted-email]。",
            ),
            (
                "联系： alice\u{2014}bob@example.com。",
                "联系： [redacted-email]。",
            ),
            (
                "联系：alice\u{2014}bob@example.com。",
                "[redacted-email]。",
            ),
            ("\u{2022}alice@example.com", "\u{2022}[redacted-email]"),
            ("\u{2026}alice@example.com", "\u{2026}[redacted-email]"),
            ("\u{00A1}alice@example.com!", "\u{00A1}[redacted-email]!"),
        ] {
            let (red, changed) = redact_emails(input);
            assert!(changed, "expected redaction for {input:?}");
            assert_eq!(red, expected, "unexpected redaction for {input:?}");
        }

        // 3. Long (>64-octet) prefix before an em dash recovers the trailing email address.
        let long_prefix = "x".repeat(70);
        let long_input = format!("{long_prefix}\u{2014}alice@example.com");
        let (long_red, long_changed) = redact_emails(&long_input);
        assert!(long_changed);
        assert_eq!(long_red, format!("{long_prefix}\u{2014}[redacted-email]"));

        // 4. Balanced empty outer dashes/inverted marks around bare `@domain` do NOT false-positive.
        for non_email in [
            "\u{2014}@example.com\u{2014}",
            "\u{2013}@example.com\u{2013}",
            "\u{00A1}@example.com!",
            "\u{00BF}@example.com?",
        ] {
            assert!(
                !contains_email_address(non_email),
                "balanced empty wrapper {non_email:?} MUST NOT match as email"
            );
        }

        // 5. End-to-end PiiGuard Block & Scrub enforcement on en-dash and em-dash local parts.
        let guard_block = PiiGuard::new(PiiMode::Block);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        for addr in ["alice\u{2013}bob@example.com", "alice\u{2014}bob@example.com"] {
            assert!(
                guard_block
                    .audit_request_head(
                        "POST /v1/messages HTTP/1.1",
                        &[("X-User".to_string(), addr.to_string())],
                    )
                    .is_err(),
                "PiiGuard Block mode MUST reject {addr:?}"
            );
            let body = serde_json::to_vec(&serde_json::json!({
                "model": "claude-opus-4-6",
                "metadata": { "user_id": format!("acct {addr}") },
                "messages": [{
                    "role": "user",
                    "content": format!("<system-reminder>Owner: {addr}</system-reminder>\nhello")
                }]
            }))
            .unwrap();
            assert!(guard_block.sanitize_request_body(&body, None).is_err());
            let (scrubbed, _, report) = guard_scrub
                .sanitize_request_body(&body, None)
                .expect("Scrub mode must redact dash-bearing SMTPUTF8 email");
            assert!(report.remaining_warnings.is_empty());
            let scrubbed_str = String::from_utf8(scrubbed).unwrap();
            assert!(
                !scrubbed_str.contains("alice") && !scrubbed_str.contains("bob@example.com"),
                "neither prefix nor suffix may leak after scrubbing {addr:?}: {scrubbed_str}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_r14_l1_readdir_clears_errno_and_propagates_nonzero_errors() {
        // 1. Pre-poisoning thread-local `errno` BEFORE calling `list_dir_entries_batch_at` MUST
        //    NOT trigger a spurious error on normal EOF (proves `errno = 0` is set before every
        //    `readdir` call).
        let dir = make_mock_dir("r14-l1-readdir-errno");
        fs::write(dir.join("alpha.txt"), b"a").unwrap();
        fs::write(dir.join("beta.txt"), b"b").unwrap();
        let dir_file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(&dir)
            .unwrap();
        set_unix_errno(libc::EIO);
        let (entries, has_more) =
            list_dir_entries_batch_at(dir_file.as_raw_fd(), &HashSet::new(), 16)
                .expect("pre-poisoned errno must be cleared before readdir");
        assert!(!has_more);
        let mut names: Vec<String> = entries
            .into_iter()
            .map(|c| c.to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, vec!["alpha.txt".to_string(), "beta.txt".to_string()]);
        drop(dir_file);
        let _ = fs::remove_dir_all(&dir);

        // 2. Nonzero `errno` on NULL return MUST be captured BEFORE `closedir` (even if `closedir`
        //    clobbers `errno` to 0 or another value) and returned as `Err`, not EOF!
        let mut closed = false;
        let mut step = 0usize;
        let err = read_dir_entries_batch_with(
            &HashSet::new(),
            16,
            || {
                step += 1;
                if step == 1 {
                    Some(CString::new("first_entry").unwrap())
                } else {
                    set_unix_errno(libc::EIO);
                    None
                }
            },
            || {
                closed = true;
                // Simulate `closedir` clobbering thread-local `errno` to 0!
                set_unix_errno(0);
            },
        )
        .expect_err("nonzero errno on NULL readdir MUST propagate as Err");
        assert!(closed, "closedir cleanup must still execute on readdir error");
        assert_eq!(
            err.raw_os_error(),
            Some(libc::EIO),
            "must propagate exact EIO captured before closedir, got: {err}"
        );

        // 3. Clean EOF (`errno == 0` on NULL return) returns `Ok((names, false))`.
        let mut closed_eof = false;
        let mut eof_step = 0usize;
        set_unix_errno(libc::EACCES); // stale errno before call
        let (eof_names, eof_more) = read_dir_entries_batch_with(
            &HashSet::new(),
            16,
            || {
                eof_step += 1;
                if eof_step == 1 {
                    Some(CString::new("only_entry").unwrap())
                } else {
                    None
                }
            },
            || {
                closed_eof = true;
            },
        )
        .expect("clean EOF with errno == 0 must succeed");
        assert!(closed_eof);
        assert!(!eof_more);
        assert_eq!(eof_names, vec![CString::new("only_entry").unwrap()]);
    }

    #[test]
    fn test_r15_h3_staged_credential_secrets_extracted_for_codex_agy_and_claude() {
        // 1. Codex `auth.json`: extracts refresh/access/id/API-key secrets strictly from exact
        //    staged bytes, omits non-secret metadata, survives host mutation, and redacts Debug.
        let mock_codex = make_mock_dir("r15-h3-codex-staged-secrets");
        let codex_refresh = concat!("rt_codex_", "r15h3_opaque_refresh_secret_111");
        let codex_access = concat!("at_codex_", "r15h3_access_secret_222");
        let codex_id = concat!("eyJhbGciOiJub25lIn0.", "eyJlbWFpbCI6InIxNUBleGFtcGxlLm9yZyJ9", ".sig333");
        let codex_api_key = concat!("sk-proj-", "r15h3_codex_apikey_444");
        let codex_json = serde_json::json!({
            "auth_mode": "chatgpt",
            "OPENAI_API_KEY": codex_api_key,
            "last_refresh": "2026-12-10T00:00:00Z",
            "tokens": {
                "refresh_token": codex_refresh,
                "access_token": codex_access,
                "id_token": codex_id,
                "account_id": "acct-not-a-secret-token",
                "token_type": "Bearer",
                "scope": "openid profile email"
            }
        });
        fs::write(
            mock_codex.join("auth.json"),
            serde_json::to_vec(&codex_json).unwrap(),
        )
        .unwrap();

        let codex_ws = CleanWorkspace::prepare_codex_inner(
            Some(&mock_codex),
            "http://127.0.0.1:18080/backend-api/codex",
            false,
        )
        .expect("prepare_codex_inner");

        // Mutate host auth.json after staging: retained staged secrets MUST remain original.
        fs::write(
            mock_codex.join("auth.json"),
            br#"{"tokens":{"refresh_token":"rt_swapped_after_stage"}}"#,
        )
        .unwrap();

        let has_secret = |ws: &CleanWorkspace, kind: &str, expected: &str| {
            ws.staged_credential_secrets()
                .iter()
                .any(|s| s.kind == kind && s.bytes.as_slice() == expected.as_bytes())
        };
        assert!(has_secret(&codex_ws, "oauth-refresh-token", codex_refresh));
        assert!(has_secret(&codex_ws, "oauth-access-token", codex_access));
        assert!(has_secret(&codex_ws, "oauth-id-token", codex_id));
        assert!(has_secret(&codex_ws, "oauth-api-key", codex_api_key));
        assert!(
            !codex_ws.staged_credential_secrets().iter().any(|s| {
                matches!(
                    s.bytes.as_slice(),
                    b"chatgpt"
                        | b"Bearer"
                        | b"acct-not-a-secret-token"
                        | b"openid profile email"
                        | b"rt_swapped_after_stage"
                )
            }),
            "non-secret metadata or post-staging host tokens MUST NOT be extracted"
        );
        let codex_dbg = format!("{codex_ws:?} {:?}", codex_ws.staged_credential_secrets());
        for secret in [codex_refresh, codex_access, codex_id, codex_api_key] {
            assert!(
                !codex_dbg.contains(secret),
                "Debug formatting MUST redact staged secret bytes: {codex_dbg}"
            );
        }

        // 2. AGY `.gemini/oauth_creds.json`: extracts refresh/access/id/client_secret strictly
        //    from exact staged bytes and redacts Debug.
        let mock_home = make_mock_dir("r15-h3-agy-staged-secrets");
        fs::create_dir_all(mock_home.join(".gemini")).unwrap();
        let agy_refresh = concat!("1//0gAgy_", "r15h3_opaque_refresh_secret_555");
        let agy_access = concat!("ya29.r15h3_", "agy_access_secret_666");
        let agy_client_secret = concat!("GOCSPX-", "r15h3_client_secret_777");
        fs::write(
            mock_home.join(".gemini/oauth_creds.json"),
            serde_json::to_vec(&serde_json::json!({
                "refresh_token": agy_refresh,
                "access_token": agy_access,
                "client_secret": agy_client_secret,
                "token_type": "Bearer",
                "expiry_date": 1893456000000u64
            }))
            .unwrap(),
        )
        .unwrap();

        let agy_ws = CleanWorkspace::prepare_agy_from_home(Some(&mock_home), None)
            .expect("prepare_agy_from_home");
        fs::write(
            mock_home.join(".gemini/oauth_creds.json"),
            br#"{"refresh_token":"1//0gSwappedAfterStage"}"#,
        )
        .unwrap();

        assert!(has_secret(&agy_ws, "oauth-refresh-token", agy_refresh));
        assert!(has_secret(&agy_ws, "oauth-access-token", agy_access));
        assert!(has_secret(&agy_ws, "oauth-client-secret", agy_client_secret));
        assert!(
            !agy_ws
                .staged_credential_secrets()
                .iter()
                .any(|s| s.bytes.as_slice() == b"1//0gSwappedAfterStage" || s.bytes.as_slice() == b"Bearer")
        );
        let agy_dbg = format!("{agy_ws:?} {:?}", agy_ws.staged_credential_secrets());
        assert!(!agy_dbg.contains(agy_refresh) && !agy_dbg.contains(agy_access));

        // 3. Claude `.credentials.json`: extracts staged `claudeAiOauth` tokens while excluding
        //    stripped `mcpOAuth` third-party tokens.
        let mock_claude = make_mock_dir("r15-h3-claude-staged-secrets");
        let claude_refresh = concat!("rt_claude_", "r15h3_refresh_secret_888");
        let claude_access = concat!("at_claude_", "r15h3_access_secret_999");
        let mcp_token = concat!("gho_stripped_", "mcp_token_000");
        fs::write(
            mock_claude.join(".credentials.json"),
            serde_json::to_vec(&serde_json::json!({
                "claudeAiOauth": {
                    "accessToken": claude_access,
                    "refreshToken": claude_refresh
                },
                "mcpOAuth": {
                    "github": { "accessToken": mcp_token }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let claude_ws = CleanWorkspace::prepare_claude_inner(Some(&mock_claude), false)
            .expect("prepare_claude_inner");
        assert!(has_secret(&claude_ws, "oauth-refresh-token", claude_refresh));
        assert!(has_secret(&claude_ws, "oauth-access-token", claude_access));
        assert!(
            !claude_ws
                .staged_credential_secrets()
                .iter()
                .any(|s| s.bytes.as_slice() == mcp_token.as_bytes()),
            "stripped mcpOAuth tokens MUST NOT appear in staged_credential_secrets"
        );

        // 4. API-key-only Codex (no staged auth.json) has empty staged_credential_secrets.
        let empty_codex = make_mock_dir("r15-h3-codex-empty");
        let api_only_ws = CleanWorkspace::prepare_codex_inner(
            Some(&empty_codex),
            "http://127.0.0.1:18080/v1",
            true,
        )
        .expect("prepare_codex_inner api-key-only");
        assert!(api_only_ws.staged_credential_secrets().is_empty());

        drop(codex_ws);
        drop(agy_ws);
        drop(claude_ws);
        drop(api_only_ws);
        let _ = fs::remove_dir_all(&mock_codex);
        let _ = fs::remove_dir_all(&mock_home);
        let _ = fs::remove_dir_all(&mock_claude);
        let _ = fs::remove_dir_all(&empty_codex);
    }

    #[test]
    fn test_r15_m2_smtputf8_fullwidth_apostrophe_and_interior_punctuation() {
        // 1. Interior and trailing RFC 6531 §3.3 non-ASCII punctuation (especially fullwidth
        //    apostrophe `＇` U+FF07, quotes, commas, colons, periods, brackets, Arabic/Indic
        //    punctuation) MUST NEVER terminate backward scanning prematurely or leak the
        //    identifying `alice` prefix.
        for addr in [
            "alice\u{FF07}bob@example.com",
            "o\u{FF07}@example.com",
            "alice.\u{FF07}.bob@example.com",
            "alice\u{FF02}bob@example.com",
            "alice\u{FF01}bob@example.com",
            "alice\u{FF0C}bob@example.com",
            "alice\u{FF0E}bob@example.com",
            "alice\u{FF1A}bob@example.com",
            "alice\u{FF1B}bob@example.com",
            "alice\u{FF1F}bob@example.com",
            "alice\u{FF08}bob\u{FF09}@example.com",
            "alice\u{300C}bob\u{300D}@example.com",
            "alice\u{3001}bob@example.com",
            "alice\u{3002}bob@example.com",
            "alice\u{061B}bob@example.com",
            "alice\u{0964}bob@example.com",
            "alice\u{FE58}bob@example.com",
        ] {
            assert!(
                contains_email_address(addr),
                "RFC 6531 SMTPUTF8 address {addr:?} MUST be detected"
            );
            let (red, changed) = redact_emails(addr);
            assert_eq!(
                (changed, red.as_str()),
                (true, "[redacted-email]"),
                "SMTPUTF8 address {addr:?} MUST redact completely with zero leftover prefix"
            );
            assert!(
                !red.contains("alice"),
                "identifying prefix 'alice' MUST NOT leak for {addr:?}: {red:?}"
            );
        }

        // 2. Outer prose delimiters and enclosing fullwidth quotes/brackets are trimmed strictly
        //    at the outer span boundary while preserving interior SMTPUTF8 punctuation.
        for (input, expected) in [
            ("\u{FF07}alice@example.com\u{FF07}", "\u{FF07}[redacted-email]\u{FF07}"),
            (
                "\u{FF07}alice\u{FF07}bob@example.com\u{FF07}",
                "\u{FF07}[redacted-email]\u{FF07}",
            ),
            ("\u{FF02}alice@example.com\u{FF02}", "\u{FF02}[redacted-email]\u{FF02}"),
            ("（alice@example.com）", "（[redacted-email]）"),
            ("「alice\u{FF07}bob@example.com」", "「[redacted-email]」"),
            ("：alice\u{FF07}bob@example.com。", "：[redacted-email]。"),
            ("联系： alice\u{FF07}bob@example.com。", "联系： [redacted-email]。"),
        ] {
            let (red, changed) = redact_emails(input);
            assert!(changed, "expected redaction for {input:?}");
            assert_eq!(red, expected, "unexpected outer-boundary redaction for {input:?}");
        }

        // 3. Balanced empty wrappers and standalone clause/bracket delimiters do NOT false-positive.
        for non_email in [
            "\u{FF07}@example.com\u{FF07}",
            "\u{FF02}@example.com\u{FF02}",
            "（@example.com）",
            "「@example.com」",
            "：@example.com",
            "。@example.com",
            "，@example.com",
        ] {
            assert!(
                !contains_email_address(non_email),
                "empty wrapper / delimiter-only {non_email:?} MUST NOT match as email"
            );
        }

        // 4. Long (>64-octet) prefix before a delimiter + fullwidth-apostrophe email recovers the
        //    ENTIRE email after the delimiter without splitting on the interior `＇`!
        let long_prefix = "x".repeat(70);
        let long_input = format!("{long_prefix}：alice\u{FF07}bob@example.com");
        let (long_red, long_changed) = redact_emails(&long_input);
        assert!(long_changed);
        assert_eq!(long_red, format!("{long_prefix}：[redacted-email]"));
        assert!(!long_red.contains("alice"));

        // 5. End-to-end PiiGuard Block & Scrub enforcement on fullwidth apostrophe local parts.
        let guard_block = PiiGuard::new(PiiMode::Block);
        let guard_scrub = PiiGuard::new(PiiMode::Scrub);
        let addr = "alice\u{FF07}bob@example.com";
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "claude-opus-4-6",
            "metadata": { "user_id": format!("acct {addr}") },
            "messages": [{
                "role": "user",
                "content": format!("<system-reminder>Owner: {addr}</system-reminder>\nhello")
            }]
        }))
        .unwrap();
        assert!(guard_block.sanitize_request_body(&body, None).is_err());
        let (scrubbed, _, report) = guard_scrub
            .sanitize_request_body(&body, None)
            .expect("Scrub mode must redact fullwidth-apostrophe SMTPUTF8 email");
        assert!(report.remaining_warnings.is_empty());
        let scrubbed_str = String::from_utf8(scrubbed).unwrap();
        assert!(
            !scrubbed_str.contains("alice") && !scrubbed_str.contains("bob@example.com"),
            "neither prefix nor suffix may remain after scrubbing {addr:?}: {scrubbed_str}"
        );
    }

    #[test]
    fn test_r15_m3_agy_pii_hints_retained_from_staged_bytes_without_host_reread() {
        let mock_home = make_mock_dir("r15-m3-agy-staged-hints");
        let gemini_dir = mock_home.join(".gemini");
        fs::create_dir_all(&gemini_dir).unwrap();

        // Account A JWT payload: {"email":"agy.alpha@example.org","sub":"111111111111111111111"}
        let payload_a = "eyJlbWFpbCI6ImFneS5hbHBoYUBleGFtcGxlLm9yZyIsInN1YiI6IjExMTExMTExMTExMTExMTExMTExMSJ9";
        fs::write(
            gemini_dir.join("google_accounts.json"),
            r#"{"active":"active.alpha@example.org","old":["old.alpha@example.org"]}"#,
        )
        .unwrap();
        fs::write(
            gemini_dir.join("oauth_creds.json"),
            format!(r#"{{"id_token":"eyJhbGciOiJub25lIn0.{payload_a}.sig"}}"#),
        )
        .unwrap();

        let ws = CleanWorkspace::prepare_agy_from_home(Some(&mock_home), None)
            .expect("prepare_agy_from_home");

        // 1. Overwrite host Gemini credential files with Account B AFTER staging!
        // Account B JWT payload: {"email":"agy.beta@example.org","sub":"999999999999999999999"}
        let payload_b = "eyJlbWFpbCI6ImFneS5iZXRhQGV4YW1wbGUub3JnIiwic3ViIjoiOTk5OTk5OTk5OTk5OTk5OTk5OTk5In0";
        fs::write(
            gemini_dir.join("google_accounts.json"),
            r#"{"active":"active.beta@example.org"}"#,
        )
        .unwrap();
        fs::write(
            gemini_dir.join("oauth_creds.json"),
            format!(r#"{{"id_token":"eyJhbGciOiJub25lIn0.{payload_b}.sig"}}"#),
        )
        .unwrap();

        let staged_hints = ws
            .staged_agy_auth_hints()
            .expect("AGY workspace MUST retain staged_agy_auth_hints");
        assert!(staged_hints.contains(&"active.alpha@example.org".to_string()));
        assert!(staged_hints.contains(&"old.alpha@example.org".to_string()));
        assert!(staged_hints.contains(&"agy.alpha@example.org".to_string()));
        assert!(staged_hints.contains(&"111111111111111111111".to_string()));
        assert!(!staged_hints.contains(&"active.beta@example.org".to_string()));
        assert!(!staged_hints.contains(&"999999999999999999999".to_string()));

        // Debug formatting MUST NOT leak staged AGY PII hints!
        let ws_dbg = format!("{ws:?}");
        assert!(
            !ws_dbg.contains("active.alpha@example.org")
                && !ws_dbg.contains("111111111111111111111"),
            "CleanWorkspace Debug output MUST redact staged_agy_auth_hints: {ws_dbg}"
        );

        let hints_after_swap =
            collect_local_pii_hints_for_staged_profile(Some(&mock_home), ws.staged_auth_profile());
        assert!(hints_after_swap.contains(&"active.alpha@example.org".to_string()));
        assert!(hints_after_swap.contains(&"111111111111111111111".to_string()));
        assert!(
            !hints_after_swap.contains(&"active.beta@example.org".to_string())
                && !hints_after_swap.contains(&"999999999999999999999".to_string()),
            "staged AGY profile MUST NOT reopen swapped host Gemini files: {hints_after_swap:?}"
        );

        // 2. Delete host Gemini files completely: staged Account A hints MUST still block leaks!
        fs::remove_file(gemini_dir.join("google_accounts.json")).unwrap();
        fs::remove_file(gemini_dir.join("oauth_creds.json")).unwrap();
        let hints_after_delete =
            collect_local_pii_hints_for_staged_profile(Some(&mock_home), ws.staged_auth_profile());
        assert!(hints_after_delete.contains(&"111111111111111111111".to_string()));
        let guard = PiiGuard::new(PiiMode::Block).with_forbidden_literals(hints_after_delete);
        assert!(
            guard
                .audit_request_head(
                    "POST /v1/models:generateContent HTTP/1.1",
                    &[("X-Acct".to_string(), "111111111111111111111".to_string())],
                )
                .is_err(),
            "PiiGuard seeded from staged AGY hints MUST block staged opaque Google sub ID"
        );

        // 3. AGY workspace prepared when no Gemini files existed has `Some(&[])` and ignores
        //    files created later on the host.
        let empty_home = make_mock_dir("r15-m3-agy-empty-home");
        let empty_agy_ws = CleanWorkspace::prepare_agy_from_home(Some(&empty_home), None)
            .expect("prepare_agy_from_home empty");
        assert_eq!(empty_agy_ws.staged_agy_auth_hints(), Some(&[][..]));
        fs::create_dir_all(empty_home.join(".gemini")).unwrap();
        fs::write(
            empty_home.join(".gemini/google_accounts.json"),
            r#"{"active":"created.later@example.org"}"#,
        )
        .unwrap();
        let empty_hints = collect_local_pii_hints_for_staged_profile(
            Some(&empty_home),
            empty_agy_ws.staged_auth_profile(),
        );
        assert!(
            !empty_hints.contains(&"created.later@example.org".to_string()),
            "empty staged AGY workspace MUST NOT reopen newly created host Gemini files"
        );

        drop(ws);
        drop(empty_agy_ws);
        let _ = fs::remove_dir_all(&mock_home);
        let _ = fs::remove_dir_all(&empty_home);
    }

    #[test]
    fn test_r15_l1_empty_staged_profile_does_not_rediscover_host_auth() {
        // 1. Prepare an API-key-only Codex workspace (NO `auth.json` staged).
        let codex_dir = make_mock_dir("r15-l1-codex-api-only");
        let api_only_ws = CleanWorkspace::prepare_codex_inner(
            Some(&codex_dir),
            "http://127.0.0.1:18080/v1",
            true,
        )
        .expect("prepare_codex_inner api-key-only");
        assert!(api_only_ws.staged_codex_auth_json().is_none());
        assert_eq!(
            api_only_ws.staged_auth_profile(),
            StagedAuthProfile::Staged {
                codex_auth_json: None,
                agy_hints: None,
                include_claude_profile: false,
            }
        );

        // Populate Codex `auth.json`, Claude `.claude.json`, and Gemini files in `codex_dir`
        // AFTER staging to verify empty staged profile NEVER rediscovers any of them!
        fs::write(
            codex_dir.join("auth.json"),
            r#"{"email":"unrelated.codex@example.org","account_id":"acct-unrelated-codex-111"}"#,
        )
        .unwrap();
        fs::write(
            codex_dir.join(".claude.json"),
            r#"{"userEmail":"unrelated.claude@example.org","accountUuid":"uuid-unrelated-claude-222"}"#,
        )
        .unwrap();
        fs::create_dir_all(codex_dir.join(".gemini")).unwrap();
        fs::write(
            codex_dir.join(".gemini/google_accounts.json"),
            r#"{"active":"unrelated.gemini@example.org"}"#,
        )
        .unwrap();

        let api_only_hints = collect_local_pii_hints_for_staged_profile(
            Some(&codex_dir),
            api_only_ws.staged_auth_profile(),
        );
        for unrelated in [
            "unrelated.codex@example.org",
            "acct-unrelated-codex-111",
            "unrelated.claude@example.org",
            "uuid-unrelated-claude-222",
            "unrelated.gemini@example.org",
        ] {
            assert!(
                !api_only_hints.contains(&unrelated.to_string()),
                "API-key-only staged Codex profile MUST NOT rediscover host literal {unrelated:?}: {api_only_hints:?}"
            );
        }

        // 2. Passing `StagedAuthProfile::DiscoverHost` explicitly DOES discover all host files.
        let discovered_hints = collect_local_pii_hints_for_staged_profile(
            Some(&codex_dir),
            StagedAuthProfile::DiscoverHost,
        );
        assert!(discovered_hints.contains(&"unrelated.codex@example.org".to_string()));
        assert!(discovered_hints.contains(&"acct-unrelated-codex-111".to_string()));
        assert!(discovered_hints.contains(&"unrelated.claude@example.org".to_string()));
        assert!(discovered_hints.contains(&"uuid-unrelated-claude-222".to_string()));
        assert!(discovered_hints.contains(&"unrelated.gemini@example.org".to_string()));

        // 3. Claude OAuth workspace collects ONLY `.claude.json` hints via `staged_auth_profile`,
        //    never unrelated Codex or Gemini files in the same directory.
        fs::write(
            codex_dir.join(".credentials.json"),
            r#"{"claudeAiOauth":{"accessToken":"r15-l1-claude-access-token"}}"#,
        )
        .unwrap();
        let claude_ws = CleanWorkspace::prepare_claude_inner(Some(&codex_dir), false)
            .expect("prepare_claude_inner");
        let claude_hints = collect_local_pii_hints_for_staged_profile(
            Some(&codex_dir),
            claude_ws.staged_auth_profile(),
        );
        assert!(claude_hints.contains(&"unrelated.claude@example.org".to_string()));
        assert!(claude_hints.contains(&"uuid-unrelated-claude-222".to_string()));
        assert!(!claude_hints.contains(&"unrelated.codex@example.org".to_string()));
        assert!(!claude_hints.contains(&"unrelated.gemini@example.org".to_string()));

        drop(api_only_ws);
        drop(claude_ws);
        let _ = fs::remove_dir_all(&codex_dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_r15_l2_write_codex_config_toml_uses_retained_workspace_dirfd() {
        // 1. Non-Codex workspace fails closed.
        let empty_ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        assert!(
            empty_ws
                .write_codex_config_toml("openai_base_url = \"http://127.0.0.1:1/v1\"\n")
                .is_err(),
            "write_codex_config_toml MUST fail on non-Codex workspace"
        );
        drop(empty_ws);

        // 2. Normal Codex workspace atomically rewrites `codex_home/config.toml` with 0600 perms
        //    and leaves zero temp files behind.
        let mock_codex = make_mock_dir("r15-l2-codex-config-fd");
        fs::write(
            mock_codex.join("auth.json"),
            r#"{"tokens":{"access_token":"tok-r15-l2"}}"#,
        )
        .unwrap();
        let ws = CleanWorkspace::prepare_codex_inner(
            Some(&mock_codex),
            "http://127.0.0.1:18080/v1",
            false,
        )
        .expect("prepare_codex_inner");

        let updated_cfg = "# updated via retained dirfd\nopenai_base_url = \"http://127.0.0.1:18080/backend-api/codex\"\n";
        ws.write_codex_config_toml(updated_cfg)
            .expect("write_codex_config_toml must succeed on intact workspace");

        let codex_home = ws.codex_home().expect("codex_home set");
        let cfg_path = codex_home.join("config.toml");
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), updated_cfg);
        assert_eq!(
            fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let mut entries: Vec<String> = fs::read_dir(codex_home)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(
            entries,
            vec!["auth.json".to_string(), "config.toml".to_string()],
            "atomic config write must leave no temporary files behind"
        );

        // 3. Workspace root substitution MUST fail closed without writing to the decoy directory
        //    OR mutating the original moved workspace!
        let orig_root = ws.root().to_path_buf();
        let moved_root = orig_root.with_extension("r15-l2-moved");
        fs::rename(&orig_root, &moved_root).expect("move original root");
        fs::create_dir(&orig_root).expect("create decoy root");
        fs::set_permissions(&orig_root, fs::Permissions::from_mode(0o700)).unwrap();
        let decoy_codex_home = orig_root.join("codex_home");
        fs::create_dir(&decoy_codex_home).expect("create decoy codex_home");
        fs::set_permissions(&decoy_codex_home, fs::Permissions::from_mode(0o700)).unwrap();

        let sub_err = ws
            .write_codex_config_toml("openai_base_url = \"http://127.0.0.1:9999/decoy\"\n")
            .expect_err("substituted root MUST reject write_codex_config_toml");
        assert!(
            format!("{sub_err:#}").contains("substituted"),
            "expected root substitution error, got: {sub_err:#}"
        );
        assert!(
            !decoy_codex_home.join("config.toml").exists(),
            "decoy directory MUST NOT receive config.toml"
        );
        assert_eq!(
            fs::read_to_string(moved_root.join("codex_home/config.toml")).unwrap(),
            updated_cfg,
            "moved original config.toml MUST NOT be mutated after substitution"
        );

        // 4. Replacing `codex_home` inside the real root with a symlink MUST fail closed via
        //    `openat(O_DIRECTORY | O_NOFOLLOW)` without touching the symlink target!
        let _ = fs::remove_dir_all(&orig_root);
        fs::rename(&moved_root, &orig_root).expect("restore original root");
        let external_target = make_mock_dir("r15-l2-symlink-target");
        fs::remove_dir_all(orig_root.join("codex_home")).unwrap();
        std::os::unix::fs::symlink(&external_target, orig_root.join("codex_home")).unwrap();
        assert!(
            ws.write_codex_config_toml("openai_base_url = \"http://127.0.0.1:9999/sym\"\n")
                .is_err(),
            "symlinked codex_home MUST fail closed via O_NOFOLLOW"
        );
        assert!(
            !external_target.join("config.toml").exists(),
            "symlink target MUST NOT receive config.toml"
        );

        drop(ws);
        let _ = fs::remove_dir_all(&orig_root);
        let _ = fs::remove_dir_all(&external_target);
        let _ = fs::remove_dir_all(&mock_codex);
    }

    #[test]
    fn test_r15_l4_linux_posix_acl_strict_little_endian_decoding() {
        // Explicit wire little-endian bytes per Linux `include/uapi/linux/posix_acl_xattr.h`:
        // header: a_version = 2 (__le32 => [0x02, 0x00, 0x00, 0x00])
        // entries: { e_tag (__le16), e_perm (__le16), e_id (__le32) }
        let ro_le_acl: [u8; 4 + 3 * 8] = [
            0x02, 0x00, 0x00, 0x00, // version = 2 (LE)
            0x01, 0x00, 0x07, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_USER_OBJ = rwx
            0x04, 0x00, 0x05, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_GROUP_OBJ = rx
            0x20, 0x00, 0x05, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_OTHER = rx
        ];
        assert!(
            !linux_posix_acl_grants_non_owner_write(&ro_le_acl),
            "valid little-endian read-only POSIX ACL must be accepted"
        );

        // Effective write masked off by ACL_MASK (rx = 0x05): still read-only.
        let masked_ro_le_acl: [u8; 4 + 3 * 8] = [
            0x02, 0x00, 0x00, 0x00, // version = 2 (LE)
            0x01, 0x00, 0x07, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_USER_OBJ = rwx
            0x02, 0x00, 0x06, 0x00, 0xd0, 0x07, 0x00, 0x00, // ACL_USER (uid 2000) = rw
            0x10, 0x00, 0x05, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_MASK = rx (masks off W)
        ];
        assert!(
            !linux_posix_acl_grants_non_owner_write(&masked_ro_le_acl),
            "masked-off ACL_USER write must not trigger write rejection"
        );

        // Non-owner write via ACL_OTHER = rw (0x06).
        let other_rw_le_acl: [u8; 4 + 2 * 8] = [
            0x02, 0x00, 0x00, 0x00, // version = 2 (LE)
            0x01, 0x00, 0x07, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_USER_OBJ = rwx
            0x20, 0x00, 0x06, 0x00, 0xff, 0xff, 0xff, 0xff, // ACL_OTHER = rw
        ];
        assert!(linux_posix_acl_grants_non_owner_write(&other_rw_le_acl));

        // Big-endian version (0x00000002) MUST fail closed (never accepted as LE version 2).
        let be_version_acl: [u8; 4 + 8] = [
            0x00, 0x00, 0x00, 0x02, // version encoded BE -> LE reads 0x02000000 != 2
            0x01, 0x00, 0x07, 0x00, 0xff, 0xff, 0xff, 0xff,
        ];
        assert!(
            linux_posix_acl_grants_non_owner_write(&be_version_acl),
            "big-endian ACL header version MUST fail closed"
        );

        // Valid LE version with big-endian tag (0x0001 -> LE 0x0100) MUST fail closed.
        let be_tag_acl: [u8; 4 + 8] = [
            0x02, 0x00, 0x00, 0x00, // version = 2 (LE)
            0x00, 0x01, 0x00, 0x07, 0xff, 0xff, 0xff, 0xff, // tag encoded BE
        ];
        assert!(
            linux_posix_acl_grants_non_owner_write(&be_tag_acl),
            "big-endian ACL tag MUST fail closed"
        );
    }

    #[test]
    fn test_codex_v0175_disables_reasoning_effort_override_and_allows_idempotent_extra_arg() {
        let ws = CleanWorkspace::prepare_empty().expect("prepare_empty");
        let relay_url = "http://127.0.0.1:8444/backend-api/codex";

        // 1. `build_codex_command_with_run_options` unconditionally passes
        //    `-c features.reasoning_effort_override=false` next to `-c openai_base_url=...` /
        //    `-c model_reasoning_effort=...` across all run modes (prompt/interactive,
        //    allow_tools false/true, with/without reasoning_effort).
        let cases = [
            (
                Some("hi"),
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                    allow_unsafe_extra_args: false,
                },
            ),
            (
                Some("hi"),
                CommandRunOptions {
                    allow_tools: true,
                    reasoning_effort: None,
                    allow_unsafe_extra_args: false,
                },
            ),
            (
                None,
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: None,
                    allow_unsafe_extra_args: false,
                },
            ),
        ];
        for (prompt, opts) in cases {
            let cmd = build_codex_command_with_run_options(
                &ws,
                relay_url,
                Some("gpt-6.2-astra"),
                prompt,
                &[],
                opts,
            )
            .expect("build_codex_command_with_run_options");
            let args: Vec<String> = cmd
                .as_std()
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            let base_idx = args
                .windows(2)
                .position(|w| w == ["-c", &format!("openai_base_url=\"{relay_url}\"")])
                .expect("expected -c openai_base_url=...");
            assert_eq!(
                &args[base_idx + 2..base_idx + 4],
                ["-c", CODEX_DISABLE_REASONING_EFFORT_OVERRIDE_CONFIG],
                "expected -c features.reasoning_effort_override=false immediately after openai_base_url: {args:?}"
            );
            if opts.reasoning_effort.is_some() {
                assert_eq!(
                    &args[base_idx + 4..base_idx + 6],
                    ["-c", "model_reasoning_effort=\"high\""],
                    "expected -c model_reasoning_effort=\"high\" right after feature override: {args:?}"
                );
            }
        }

        // 2. ALL user-supplied `-c` / `--config` overrides (including
        //    `-c features.reasoning_effort_override=false`, which `build_codex_command_with_run_options`
        //    already emits automatically), uppercase `-C` (`--cd`), short clusters, attached values,
        //    dangling flags, and secret values are strictly rejected without leaking inline/next-token
        //    secrets.
        let secret = "codex-cfg-secret-canary";
        let rejected_forms: &[Vec<String>] = &[
            vec!["-c".into()],
            vec!["--config".into()],
            vec!["-c".into(), "features.reasoning_effort_override=false".into()],
            vec!["-c=features.reasoning_effort_override=false".into()],
            vec![
                "--config".into(),
                "features.reasoning_effort_override=false".into(),
            ],
            vec!["--config=features.reasoning_effort_override=false".into()],
            vec![
                "--json".into(),
                "-c".into(),
                "features.reasoning_effort_override=false".into(),
            ],
            vec![
                "-c".into(),
                "features.reasoning_effort_override=false".into(),
                "--json".into(),
            ],
            vec!["-c".into(), "features.reasoning_effort_override=true".into()],
            vec!["-c=features.reasoning_effort_override=true".into()],
            vec!["--config".into(), "features.reasoning_effort_override=true".into()],
            vec!["--config=features.reasoning_effort_override=true".into()],
            vec!["-C".into(), "features.reasoning_effort_override=false".into()],
            vec!["-C=features.reasoning_effort_override=false".into()],
            vec!["-vc=features.reasoning_effort_override=false".into()],
            vec!["-cfeatures.reasoning_effort_override=false".into()],
            vec!["--CONFIG=features.reasoning_effort_override=false".into()],
            vec!["features.reasoning_effort_override=false".into()],
            vec!["-c".into(), "--json".into()],
            vec!["-c".into(), "-".into()],
            vec![
                "-c".into(),
                "features.reasoning_effort_override=false".into(),
                "extra".into(),
            ],
            vec![
                "--model".into(),
                "-c".into(),
                "features.reasoning_effort_override=false".into(),
            ],
            vec!["-c".into(), format!("api_key={secret}")],
            vec!["--config".into(), format!("api_key={secret}")],
            vec!["-c".into(), format!("--unknown={secret}")],
        ];
        for bad in rejected_forms {
            let err = validate_extra_args("codex", bad)
                .expect_err(&format!("codex MUST reject {bad:?}"));
            let msg = format!("{err:#}");
            assert!(
                !msg.contains(secret),
                "codex validate_extra_args leaked secret in error for {bad:?}: {msg}"
            );
            assert!(
                build_codex_command(&ws, relay_url, Some("gpt-6.2-astra"), Some("hi"), bad)
                    .is_err(),
                "build_codex_command MUST reject user config override {bad:?}"
            );
        }
    }

    #[test]
    fn test_agy_allow_tools_passes_default_settings_unless_caller_overrides() {
        let agy_ws = CleanWorkspace::prepare_agy().expect("prepare_agy");
        let proxy_url = "http://127.0.0.1:18999";
        let ca_bundle = agy_ws.cert_dir().expect("cert_dir").join("ca-bundle.pem");

        // 1. `allow_tools == false`: passes `--sandbox` and `AGY_NO_TOOLS_SETTINGS`.
        let no_tools_cmd = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            Some("gemini-3.1-pro"),
            Some("hi"),
            &[],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                allow_unsafe_extra_args: false,
            },
        )
        .expect("agy allow_tools=false");
        let no_tools_args: Vec<String> = no_tools_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            no_tools_args,
            vec![
                "--disable-slash-commands".to_string(),
                "--sandbox".to_string(),
                format!("--settings={AGY_NO_TOOLS_SETTINGS}"),
                "--model=gemini-3.1-pro-high".to_string(),
                "-p=hi".to_string(),
            ]
        );

        // 2. `allow_tools == true`: omits `--sandbox` and passes `AGY_ALLOW_TOOLS_SETTINGS`
        //    so headless `agy` disables `"auto"` mode helper calls while keeping tools enabled.
        let allow_tools_cmd = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            Some("gemini-3.1-pro"),
            Some("hi"),
            &["--output-format=json".to_string()],
            CommandRunOptions {
                allow_tools: true,
                reasoning_effort: Some(crate::policy::ReasoningEffort::High),
                allow_unsafe_extra_args: false,
            },
        )
        .expect("agy allow_tools=true");
        let allow_tools_args: Vec<String> = allow_tools_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            allow_tools_args,
            vec![
                "--disable-slash-commands".to_string(),
                format!("--settings={AGY_ALLOW_TOOLS_SETTINGS}"),
                "--model=gemini-3.1-pro-high".to_string(),
                "-p=hi".to_string(),
                "--output-format=json".to_string(),
            ]
        );

        // 3. `validate_extra_args("agy", ...)` still rejects caller `--settings` / `-settings`
        //    unless `allow_unsafe_extra_args` is explicitly enabled.
        for bad_settings in [
            vec!["--settings={\"agentMode\":\"\"}".to_string()],
            vec!["-settings={\"agentMode\":\"\"}".to_string()],
            vec!["--settings".to_string(), "{\"agentMode\":\"\"}".to_string()],
            vec!["-settings".to_string(), "{\"agentMode\":\"\"}".to_string()],
        ] {
            assert!(
                validate_extra_args("agy", &bad_settings).is_err(),
                "safe validate_extra_args MUST still reject {bad_settings:?}"
            );
            assert!(
                build_agy_command_with_run_options(
                    &agy_ws,
                    proxy_url,
                    &ca_bundle,
                    None,
                    Some("hi"),
                    &bad_settings,
                    CommandRunOptions {
                        allow_tools: true,
                        reasoning_effort: None,
                        allow_unsafe_extra_args: false,
                    },
                )
                .is_err(),
                "build_agy_command_with_run_options MUST reject {bad_settings:?} without allow_unsafe_extra_args"
            );
        }

        // 4. When `allow_tools == true` and `allow_unsafe_extra_args == true`, explicit caller
        //    `--settings` / `-settings` (inline or two-token) suppresses default
        //    `AGY_ALLOW_TOOLS_SETTINGS` so no duplicate `--settings` flags are emitted.
        let custom_json = r#"{"agentMode":"","toolPermission":"auto"}"#;
        let override_cases: &[Vec<String>] = &[
            vec![format!("--settings={custom_json}")],
            vec![format!("-settings={custom_json}")],
            vec!["--settings".to_string(), custom_json.to_string()],
            vec!["-settings".to_string(), custom_json.to_string()],
        ];
        for extra in override_cases {
            let cmd = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                Some("gemini-3.1-pro"),
                Some("hi"),
                extra,
                CommandRunOptions {
                    allow_tools: true,
                    reasoning_effort: None,
                    allow_unsafe_extra_args: true,
                },
            )
            .expect("agy allow_tools=true with caller --settings override");
            let args: Vec<String> = cmd
                .as_std()
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(
                !args.iter().any(|a| a == &format!("--settings={AGY_ALLOW_TOOLS_SETTINGS}")),
                "default AGY_ALLOW_TOOLS_SETTINGS must be omitted when caller passes {extra:?}: {args:?}"
            );
            let settings_count = args
                .iter()
                .filter(|a| {
                    *a == "--settings"
                        || *a == "-settings"
                        || a.starts_with("--settings=")
                        || a.starts_with("-settings=")
                })
                .count();
            assert_eq!(
                settings_count, 1,
                "must emit exactly one settings flag for {extra:?}: {args:?}"
            );
        }

        // 5. Edge cases under `allow_unsafe_extra_args == true`:
        //    - `--settings` appearing after `--` or as the value of `--output-format` is NOT a
        //      flag, so default `AGY_ALLOW_TOOLS_SETTINGS` is still emitted.
        for non_flag_extra in [
            vec!["--".to_string(), "--settings={}".to_string()],
            vec!["--output-format".to_string(), "--settings".to_string()],
        ] {
            let cmd = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                None,
                None,
                &non_flag_extra,
                CommandRunOptions {
                    allow_tools: true,
                    reasoning_effort: None,
                    allow_unsafe_extra_args: true,
                },
            )
            .expect("non-flag --settings token");
            let args: Vec<String> = cmd
                .as_std()
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(
                args.contains(&format!("--settings={AGY_ALLOW_TOOLS_SETTINGS}")),
                "non-flag token {non_flag_extra:?} must not suppress AGY_ALLOW_TOOLS_SETTINGS: {args:?}"
            );
        }

        // 6. When `allow_tools == false`, conflicting caller `--settings` / `-settings` overrides
        //    are rejected even when `allow_unsafe_extra_args == true` (preventing Go's last-flag-wins
        //    from overriding `AGY_NO_TOOLS_SETTINGS`), and validated `allow_tools == false` emits
        //    `--sandbox` and exactly one `--settings` flag (`AGY_NO_TOOLS_SETTINGS`).
        for extra in override_cases {
            let err = build_agy_command_with_run_options(
                &agy_ws,
                proxy_url,
                &ca_bundle,
                None,
                None,
                extra,
                CommandRunOptions {
                    allow_tools: false,
                    reasoning_effort: None,
                    allow_unsafe_extra_args: true,
                },
            )
            .expect_err(&format!(
                "allow_tools=false MUST reject conflicting caller settings {extra:?} even with allow_unsafe_extra_args"
            ));
            assert!(
                format!("{err:#}").contains("conflicting AGY settings"),
                "unexpected error for {extra:?}: {err:#}"
            );
        }
        let locked_cmd = build_agy_command_with_run_options(
            &agy_ws,
            proxy_url,
            &ca_bundle,
            None,
            None,
            &["--output-format=json".to_string()],
            CommandRunOptions {
                allow_tools: false,
                reasoning_effort: None,
                allow_unsafe_extra_args: false,
            },
        )
        .expect("allow_tools=false with validated extra_args");
        let locked_args: Vec<String> = locked_cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(locked_args.contains(&"--sandbox".to_string()));
        assert!(locked_args.contains(&format!("--settings={AGY_NO_TOOLS_SETTINGS}")));
        let locked_settings_count = locked_args
            .iter()
            .filter(|a| {
                *a == "--settings"
                    || *a == "-settings"
                    || a.starts_with("--settings=")
                    || a.starts_with("-settings=")
            })
            .count();
        assert_eq!(
            locked_settings_count, 1,
            "allow_tools=false must emit exactly one --settings flag: {locked_args:?}"
        );
    }

    #[test]
    fn test_sanitize_request_headers_strips_optional_trace_headers() {
        let trace_headers = vec![
            ("X-Client-Request-Id".to_string(), "req-client-123".to_string()),
            ("x-request-id".to_string(), "req-456".to_string()),
            ("X-Trace-Id".to_string(), "abcdef0123456789abcdef0123456789".to_string()),
            (
                "Traceparent".to_string(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
            ),
            ("tracestate".to_string(), "rojo=00f067aa0ba902b7".to_string()),
            (
                "X-Cloud-Trace-Context".to_string(),
                "105445aa7843bc8bf206b12000100000/1;o=1".to_string(),
            ),
            (
                "sentry-trace".to_string(),
                "12345678901234567890123456789012-1234567890123456-1".to_string(),
            ),
            ("Baggage".to_string(), "sentry-environment=prod".to_string()),
        ];
        let preserved_headers = vec![
            ("Authorization".to_string(), "Bearer sk-ant-test-token".to_string()),
            ("x-api-key".to_string(), "sk-ant-api-key-123".to_string()),
            ("Cookie".to_string(), "session=opaque-cookie-val".to_string()),
            ("anthropic-version".to_string(), "2023-06-01".to_string()),
            ("anthropic-beta".to_string(), "claude-code-20250219".to_string()),
            ("x-goog-request-params".to_string(), "project=test".to_string()),
            ("x-goog-api-client".to_string(), "gl-node/22.0.0".to_string()),
            ("OpenAI-Organization".to_string(), "org-123".to_string()),
            ("OpenAI-Project".to_string(), "proj-456".to_string()),
            ("User-Agent".to_string(), "claude-cli/2.1.0".to_string()),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];

        let mut base = Vec::new();
        base.extend(preserved_headers.clone());
        base.extend(trace_headers.clone());

        let expected_stripped = [
            "x-client-request-id",
            "x-request-id",
            "x-trace-id",
            "traceparent",
            "tracestate",
            "x-cloud-trace-context",
            "sentry-trace",
            "baggage",
        ];

        // 1. Scrub mode removes all 8 optional trace/correlation headers while keeping auth &
        //    protocol headers intact.
        let scrub = PiiGuard::new(PiiMode::Scrub);
        let mut scrub_hdrs = base.clone();
        let scrub_reported = scrub
            .sanitize_request_headers_strict(&mut scrub_hdrs)
            .expect("Scrub mode succeeds");
        for name in expected_stripped {
            assert!(
                scrub_reported.iter().any(|h| h == name),
                "Scrub mode must report stripped header {name}: {scrub_reported:?}"
            );
            assert!(
                !scrub_hdrs.iter().any(|(k, _)| k.eq_ignore_ascii_case(name)),
                "Scrub mode must remove optional trace header {name}: {scrub_hdrs:?}"
            );
        }
        assert_eq!(
            scrub_hdrs, preserved_headers,
            "auth, org, project, and protocol headers must remain untouched"
        );

        // 2. Block mode reports every optional trace/correlation header as detected so callers
        //    refuse the request (and fails closed if a caller ignores the return value).
        let block = PiiGuard::new(PiiMode::Block);
        let mut block_hdrs = base.clone();
        let block_reported = block
            .sanitize_request_headers_strict(&mut block_hdrs)
            .expect("Block mode reports detected headers for caller refusal");
        for name in expected_stripped {
            assert!(
                block_reported.iter().any(|h| h == name),
                "Block mode must report optional trace header {name}: {block_reported:?}"
            );
        }
        assert_eq!(block_hdrs, preserved_headers);

        // 3. Off mode leaves all headers untouched and reports nothing.
        let off = PiiGuard::new(PiiMode::Off);
        let mut off_hdrs = base.clone();
        let off_reported = off
            .sanitize_request_headers_strict(&mut off_hdrs)
            .expect("Off mode succeeds");
        assert!(off_reported.is_empty());
        assert_eq!(off_hdrs, base);

        // 4. RFC 9421 `Signature-Input` guard: in Scrub mode, trace headers explicitly listed as
        //    covered components inside `Signature-Input` inner lists are preserved so HTTP message
        //    signatures are never invalidated, while uncovered trace headers (including names
        //    mentioned only in `;keyid="..."` or `;key="..."` parameters) and `From` email headers
        //    are still stripped. In Block mode, signed trace headers are not silently stripped and
        //    are still reported so callers fail closed.
        let signed_base = vec![
            ("Authorization".to_string(), "Bearer sk-ant-test-token".to_string()),
            (
                "Signature-Input".to_string(),
                r#"sig1=("@method" "x-request-id";sf "Traceparent");created=1700000000;keyid="baggage", sig2=("sentry-trace";key="x-trace-id" "from");tag="foo(\"tracestate\")""#.to_string(),
            ),
            ("Signature".to_string(), "sig1=:AAAA:, sig2=:BBBB:".to_string()),
            ("X-Request-Id".to_string(), "req-signed-1".to_string()),
            (
                "Traceparent".to_string(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
            ),
            ("sentry-trace".to_string(), "1234567890abcdef-12345678-1".to_string()),
            ("Baggage".to_string(), "env=prod".to_string()),
            ("X-Trace-Id".to_string(), "uncovered-trace-id".to_string()),
            ("tracestate".to_string(), "rojo=uncovered".to_string()),
            ("From".to_string(), "alice@example.com".to_string()),
        ];

        let mut signed_scrub = signed_base.clone();
        let signed_scrub_reported = scrub
            .sanitize_request_headers_strict(&mut signed_scrub)
            .expect("Scrub mode with Signature-Input succeeds");
        for preserved_trace in ["x-request-id", "traceparent", "sentry-trace"] {
            assert!(
                signed_scrub
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case(preserved_trace)),
                "Signature-Input-covered trace header {preserved_trace} must be preserved in Scrub mode: {signed_scrub:?}"
            );
            assert!(
                !signed_scrub_reported.iter().any(|h| h == preserved_trace),
                "preserved signed trace header {preserved_trace} must not be reported as stripped: {signed_scrub_reported:?}"
            );
        }
        for stripped_hdr in ["baggage", "x-trace-id", "tracestate", "from"] {
            assert!(
                !signed_scrub
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case(stripped_hdr)),
                "uncovered/email header {stripped_hdr} must still be stripped: {signed_scrub:?}"
            );
            assert!(
                signed_scrub_reported.iter().any(|h| h == stripped_hdr),
                "stripped header {stripped_hdr} must be reported: {signed_scrub_reported:?}"
            );
        }

        let mut signed_block = signed_base;
        let signed_block_reported = block
            .sanitize_request_headers_strict(&mut signed_block)
            .expect("Block mode reports detected headers for caller refusal");
        for covered_trace in ["x-request-id", "traceparent", "sentry-trace"] {
            assert!(
                signed_block
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case(covered_trace)),
                "Block mode must not silently strip signed trace header {covered_trace}: {signed_block:?}"
            );
            assert!(
                signed_block_reported.iter().any(|h| h == covered_trace),
                "Block mode must still report signed trace header {covered_trace} so caller fails closed: {signed_block_reported:?}"
            );
        }

        // 5. Malformed RFC 8941 `Signature-Input` (invalid backslash escape `\x` in component or param)
        //    must NOT preserve trace headers in Scrub mode.
        for malformed in [
            r#"sig1=("x-\request-id")"#,
            r#"sig1=("x-request-id");tag="\x""#,
        ] {
            let mut bad_hdrs = vec![
                ("Signature-Input".to_string(), malformed.to_string()),
                ("X-Request-Id".to_string(), "req-malformed".to_string()),
            ];
            let reported = scrub
                .sanitize_request_headers_strict(&mut bad_hdrs)
                .expect("Scrub mode strips trace header on malformed Signature-Input");
            assert!(
                !bad_hdrs.iter().any(|(k, _)| k.eq_ignore_ascii_case("x-request-id")),
                "malformed Signature-Input `{malformed}` must not preserve x-request-id"
            );
            assert!(reported.iter().any(|h| h == "x-request-id"));
        }
    }
}
